"""Training validates by ear every cycle: rows are staged, rendered, scored and logged."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lance
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from lightning import Callback, LightningModule, Trainer

from synth_setter.audio_metrics import load_aggregated_metrics
from synth_setter.predict import PRED_PARAMS_EFFECTIVE_FIELD, TARGET_PARAMS_FIELD
from synth_setter.probe_check import PROBE_DIRNAME, check_probes
from synth_setter.render import RenderConfig
from synth_setter.utils import close_loggers
from tests.conftest import ACCELERATOR, PRESET_OVERRIDE, WCLAP_OVERRIDES, compose_cfg, read_metrics

pytestmark = pytest.mark.requires_surgepy

_STEPS = (6, 12)
_ROWS = 2
_CYCLES = (
    f"trainer.max_steps={_STEPS[-1]}",
    f"trainer.min_steps={_STEPS[-1]}",
    f"trainer.val_check_interval={_STEPS[0]}",
    f"trainer.accelerator={ACCELERATOR}",
)
_PROBE = (
    "training.val_audio_probe=true",
    "training.val_audio_probe_blocking=true",
    f"training.val_audio_probe_samples={_ROWS}",
    PRESET_OVERRIDE,
)
# The default path: a background probe, validations much closer together than a probe takes.
_DEFAULT_STEPS = (6, 12)
_DEFAULT_CYCLES = (
    f"trainer.max_steps={_DEFAULT_STEPS[-1]}",
    f"trainer.min_steps={_DEFAULT_STEPS[-1]}",
    f"trainer.val_check_interval={_DEFAULT_STEPS[0]}",
    f"trainer.accelerator={ACCELERATOR}",
)
_DEFAULT_PROBE = (
    "training.val_audio_probe=true",
    f"training.val_audio_probe_samples={_ROWS}",
    PRESET_OVERRIDE,
)
_CLIPS = {"reference": "target.wav", "prediction": "pred.wav"}
# One 16-bit step: parameters and WAV samples both pass through float32 on the way to disk.
_PARAM_ATOL = 1e-6
# Logged values pass through float32; the files hold float64.
_LOGGED_RTOL = 1e-5
# Spectral distance of one patch rendered twice by SurgePy, as a share of the distance
# between two patches: measured at most 0.09 here and 0.5 on 70 renders of real rows.
_RERENDER_RATIO = 0.5


class TargetsAsPredictions(Callback):
    """Stand in for the model: predict the targets, then each row's neighbour's targets.

    The first validation stages every probed row's own target as its prediction, the
    later ones the next probed row's, so the audio each must render is known.
    """

    def __init__(self, rows: int, identity_step: int) -> None:
        """Bind the probed row count.

        :param rows: Leading validation rows the probe stages.
        :param identity_step: Global step of the validation that predicts the targets.
        """
        self.rows = rows
        self.identity_step = identity_step

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Overwrite the predictions the probe is about to stage.

        :param trainer: Supplies the global step.
        :param pl_module: Unused.
        :param outputs: ``validation_step`` return value, edited in place.
        :param batch: Validation batch supplying the targets.
        :param batch_idx: Unused.
        :param dataloader_idx: Unused.
        """
        shift = 0 if trainer.global_step == self.identity_step else 1
        preds = outputs["preds"].clone()
        preds[: self.rows] = batch["params"][: self.rows].roll(shift, dims=0).to(preds.dtype)
        outputs["preds"] = preds


def _render_config(dataset_root: Path, tmp_path: Path) -> RenderConfig:
    cfg = compose_cfg(
        "train",
        tmp_path,
        ["experiment=baseline", "debug=smoke", f"datamodule.dataset_root={dataset_root}"],
    )
    return RenderConfig.from_cfg(cfg.render)


def _condition_dir(run: Path, step: int, condition: str = "") -> Path:
    return run / PROBE_DIRNAME / f"step-{step}" / condition


def _staged(run: Path, step: int, condition: str = "") -> dict[str, np.ndarray]:
    table = lance.dataset(
        str(_condition_dir(run, step, condition) / "predictions" / "predictions.lance")
    ).to_table()
    return {name: np.asarray(table[name].to_pylist()) for name in table.column_names}


def _wav(run: Path, step: int, row: int, name: str, condition: str = "") -> np.ndarray:
    path = _condition_dir(run, step, condition) / "audio" / f"sample_{row}" / name
    return sf.read(path, dtype="int16", always_2d=True)[0]


def _sample_metrics(run: Path, step: int) -> pd.DataFrame:
    return pd.read_csv(_condition_dir(run, step) / "metrics" / "metrics.csv", index_col=0)


@pytest.fixture(scope="module")
def model_run(run_training: Callable[..., Path]) -> Path:
    """Train the baseline path with a blocking probe at every validation.

    :param run_training: Training helper.
    :returns: Run directory.
    """
    return run_training("baseline", *_CYCLES, *_PROBE)


def _oracle_run(run_training: Callable[..., Path], *overrides: str) -> Path:
    return run_training(
        "baseline",
        *_CYCLES,
        *_PROBE,
        f"+callbacks.oracle._target_={__name__}.TargetsAsPredictions",
        f"+callbacks.oracle.rows={_ROWS}",
        f"+callbacks.oracle.identity_step={_STEPS[0]}",
        *overrides,
    )


@pytest.fixture(scope="module")
def oracle_run(run_training: Callable[..., Path]) -> Path:
    """Train with the targets staged as predictions, rendered by SurgePy.

    :param run_training: Training helper.
    :returns: Run directory.
    """
    return _oracle_run(run_training)


@pytest.fixture(scope="module")
def wclap_oracle_run(run_training: Callable[..., Path]) -> Path:
    """Train with the targets staged as predictions, rendered by the seeded WCLAP.

    :param run_training: Training helper.
    :returns: Run directory.
    """
    return _oracle_run(run_training, *WCLAP_OVERRIDES)


@pytest.fixture(scope="module")
def default_run(run_training: Callable[..., Path]) -> Path:
    """Train the baseline path with the default probe, logging to an offline W&B run.

    :param run_training: Training helper.
    :returns: Run directory.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("WANDB_MODE", "offline")
        try:
            return run_training(
                "baseline", *_DEFAULT_CYCLES, *_DEFAULT_PROBE, "logger=[csv,wandb]"
            )
        finally:
            close_loggers()


def _wandb_history(run: Path) -> list[dict[str, Any]]:
    """Read the history rows an offline W&B run recorded.

    :param run: Run directory holding ``wandb/offline-run-*``.
    :returns: One ``{key: value}`` mapping per logged row, in log order.
    """
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal.datastore import DataStore

    (log_file,) = run.glob("wandb/offline-run-*/run-*.wandb")
    store = DataStore()
    store.open_for_scan(str(log_file))
    rows = []
    while (data := store.scan_data()) is not None:
        # Generated at import: a type checker cannot see the message classes.
        record = vars(wandb_internal_pb2)["Record"]()
        record.ParseFromString(data)
        row: dict[str, Any] = {}
        for item in record.history.item:
            # A media value arrives as one item per field, keyed (metric, field).
            key, *field = item.nested_key or [item.key]
            value = json.loads(item.value_json)
            if field:
                row.setdefault(key, {})[field[0]] = value
            else:
                row[key] = value
        if row:
            rows.append(row)
    return rows


def _probe_dirs(run: Path) -> list[str]:
    return sorted(path.name for path in (run / PROBE_DIRNAME).glob("step-*"))


def test_default_probe_renders_every_validation(default_run: Path) -> None:
    assert _probe_dirs(default_run) == sorted(f"step-{step}" for step in _DEFAULT_STEPS)
    for step in _DEFAULT_STEPS:
        assert (_condition_dir(default_run, step) / "metrics" / "aggregated_metrics.csv").is_file()


def test_default_probe_logs_every_probe_at_the_step_it_was_staged(default_run: Path) -> None:
    metrics = read_metrics(default_run)
    validated_at = [at for at, _ in metrics["val/param_mse"]]

    assert len(validated_at) == len(_DEFAULT_STEPS)
    # Beside the validation that staged it, the last one included.
    assert metrics["val_audio/probe_step"] == [
        (at, float(step)) for at, step in zip(validated_at, _DEFAULT_STEPS, strict=True)
    ]
    for cycle, step in enumerate(_DEFAULT_STEPS):
        scored = load_aggregated_metrics(
            _condition_dir(default_run, step) / "metrics" / "aggregated_metrics.csv"
        )
        for name, value in scored.items():
            at, logged = metrics[f"val_audio/{name}"][cycle]
            assert at == validated_at[cycle], name
            assert logged == pytest.approx(value, rel=_LOGGED_RTOL), name


def test_default_probe_sends_each_probes_reference_and_prediction_audio_to_wandb(
    default_run: Path,
) -> None:
    (files,) = default_run.glob("wandb/offline-run-*/files")
    history = _wandb_history(default_run)
    validated_at = [row["trainer/global_step"] for row in history if "val/param_mse" in row]
    logged = {row["val_audio/probe_step"]: row for row in history if "val_audio/probe_step" in row}

    assert sorted(logged) == list(_DEFAULT_STEPS)
    for at, step in zip(validated_at, _DEFAULT_STEPS, strict=True):
        row = logged[step]
        assert row["trainer/global_step"] == at
        for sample in range(_ROWS):
            for label, wav in _CLIPS.items():
                clip = row[f"val_audio_clips/row_{sample}_{label}"]
                rendered = _condition_dir(default_run, step) / "audio" / f"sample_{sample}" / wav
                assert (files / clip["path"]).read_bytes() == rendered.read_bytes()


def test_default_probe_scores_every_cycle_against_one_reference_render(
    default_run: Path,
) -> None:
    first, *later = _DEFAULT_STEPS

    for row in range(_ROWS):
        reference = _wav(default_run, first, row, "target.wav")
        # SurgePy renders one patch differently each time: equal audio is one render, reused.
        assert all(
            np.array_equal(reference, _wav(default_run, step, row, "target.wav")) for step in later
        )


def test_default_probe_renders_and_scores_the_rows_it_staged(
    default_run: Path, dataset_root: Path
) -> None:
    checks = check_probes(
        default_run / PROBE_DIRNAME,
        dataset_root / "val.lance",
        _render_config(dataset_root, default_run),
    )

    assert [check.step for check in checks] == list(_DEFAULT_STEPS)
    assert all(check.rows == list(range(_ROWS)) and check.rendered for check in checks)
    assert [check.failures for check in checks] == [[]] * len(checks)


def test_every_validation_renders_and_logs_its_own_probe(model_run: Path) -> None:
    metrics = read_metrics(model_run)

    assert _probe_dirs(model_run) == sorted(f"step-{step}" for step in _STEPS)
    probe_steps = metrics["val_audio/probe_step"]
    assert [value for _, value in probe_steps] == [float(step) for step in _STEPS]
    # Logged with the validation that staged it, not a validation later.
    assert [at for at, _ in probe_steps] == [at for at, _ in metrics["val/param_mse"]]


def test_logged_audio_metrics_are_the_scored_files(model_run: Path) -> None:
    metrics = read_metrics(model_run)

    for cycle, step in enumerate(_STEPS):
        scored = load_aggregated_metrics(
            _condition_dir(model_run, step) / "metrics" / "aggregated_metrics.csv"
        )
        assert scored
        for name, value in scored.items():
            logged = metrics[f"val_audio/{name}"][cycle][1]
            assert logged == pytest.approx(value, rel=_LOGGED_RTOL), name


def test_every_probe_renders_and_scores_the_rows_it_staged(
    model_run: Path, dataset_root: Path
) -> None:
    checks = check_probes(
        model_run / PROBE_DIRNAME,
        dataset_root / "val.lance",
        _render_config(dataset_root, model_run),
    )

    assert [check.step for check in checks] == list(_STEPS)
    assert all(check.rows == list(range(_ROWS)) and check.rendered for check in checks)
    assert [check.failures for check in checks] == [[]] * len(checks)
    assert all(check.silent_references == 0 for check in checks)


def test_blocking_probe_does_not_change_the_training_run(
    model_run: Path, run_training: Callable[..., Path]
) -> None:
    on, off = read_metrics(model_run), read_metrics(run_training("baseline", *_CYCLES))

    assert on["train/loss_step"] == off["train/loss_step"]
    assert on["val/param_mse"] == off["val/param_mse"]


def test_targets_staged_as_predictions_quantize_to_themselves_then_to_their_neighbour(
    oracle_run: Path,
) -> None:
    own, neighbour = (_staged(oracle_run, step) for step in _STEPS)

    np.testing.assert_allclose(
        own[PRED_PARAMS_EFFECTIVE_FIELD], own[TARGET_PARAMS_FIELD], atol=_PARAM_ATOL
    )
    np.testing.assert_allclose(
        neighbour[PRED_PARAMS_EFFECTIVE_FIELD],
        np.roll(neighbour[TARGET_PARAMS_FIELD], 1, axis=0),
        atol=_PARAM_ATOL,
    )


def test_surgepy_scores_a_prediction_of_the_target_closer_than_a_neighbours(
    oracle_run: Path,
) -> None:
    own, neighbour = (_sample_metrics(oracle_run, step) for step in _STEPS)

    # SurgePy re-renders one patch with free oscillator phase, so the distance is not zero.
    assert (own["mss"].sort_index() < _RERENDER_RATIO * neighbour["mss"].sort_index()).all()


@pytest.mark.requires_wclap
def test_wclap_renders_a_prediction_of_the_target_to_the_target_audio(
    wclap_oracle_run: Path,
) -> None:
    own_step, neighbour_step = _STEPS

    for row in range(_ROWS):
        assert np.array_equal(
            _wav(wclap_oracle_run, own_step, row, "pred.wav"),
            _wav(wclap_oracle_run, own_step, row, "target.wav"),
        )
        other = (row - 1) % _ROWS
        predicted = _wav(wclap_oracle_run, neighbour_step, row, "pred.wav")
        assert np.array_equal(
            predicted, _wav(wclap_oracle_run, neighbour_step, other, "target.wav")
        )
        assert not np.array_equal(
            predicted, _wav(wclap_oracle_run, neighbour_step, row, "target.wav")
        )
    assert (_sample_metrics(wclap_oracle_run, own_step)["mss"] == 0).all()
    assert (_sample_metrics(wclap_oracle_run, neighbour_step)["mss"] > 0).all()
