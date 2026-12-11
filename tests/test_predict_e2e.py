"""Bulk prediction writes a render-ready Lance dataset that renders later, resumably."""

import json
from collections.abc import Callable
from pathlib import Path

import lance
import numpy as np
import pytest
from hydra import compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra

from synth_setter.params import ContinuousParameter, ParamSpec, spec_quantize_model_output
from synth_setter.predict import (
    PRED_PARAMS_EFFECTIVE_FIELD,
    PRED_PARAMS_RAW_FIELD,
    SOURCE_ROW_FIELD,
    TARGET_PARAMS_FIELD,
    PredictConfig,
    predict,
    used_config_path,
)
from synth_setter.render import RenderConfig, render_prediction_table
from synth_setter.synths import SURGE_SIMPLE_PARAM_SPEC, SYNTHS, Synth

_SHORT = ("trainer.max_steps=12", "trainer.min_steps=12", "trainer.val_check_interval=6")
_TEST_ROWS = 8


@pytest.fixture(scope="module")
def checkpoint(run_training: Callable[..., Path]) -> Path:
    """Train the sketch path for a few steps and return its checkpoint.

    :param run_training: Training helper.
    :returns: Path of ``last.ckpt``.
    """
    return run_training("sketch", *_SHORT) / "checkpoints" / "last.ckpt"


def _request(
    dataset_root: Path, checkpoint: Path, output: Path, **overrides: object
) -> PredictConfig:
    values: dict[str, object] = {
        "dataset_root": str(dataset_root),
        "ckpt_path": str(checkpoint),
        "output_path": str(output),
        "device": "cpu",
        "batch_size": 4,
        "sample_steps": 2,
    }
    return PredictConfig.model_validate({**values, **overrides})


def _column(path: Path, name: str) -> np.ndarray:
    return np.asarray(lance.dataset(str(path)).to_table(columns=[name])[name].to_pylist())


def test_composed_config_widens_an_integer_guidance_override() -> None:
    GlobalHydra.instance().clear()
    with initialize_config_module("synth_setter.configs", version_base="1.3"):
        cfg = compose(
            "predict.yaml",
            overrides=[
                "dataset_root=/data",
                "ckpt_path=/c.ckpt",
                "output_path=/o.lance",
                "cfg_strength=2",
            ],
        )

    request = PredictConfig.from_cfg(cfg)

    assert request.cfg_strength == 2.0
    assert (request.split, request.sample_steps, request.seed) == ("test", None, 0)


def test_predict_writes_one_render_ready_row_per_source_row(
    dataset_root: Path, checkpoint: Path, tmp_path: Path
) -> None:
    output = tmp_path / "predictions.lance"

    predict(_request(dataset_root, checkpoint, output))

    assert _column(output, SOURCE_ROW_FIELD).tolist() == list(range(_TEST_ROWS))
    source_params = _column(dataset_root / "test.lance", "param_array")
    np.testing.assert_allclose(
        _column(output, TARGET_PARAMS_FIELD), 2 * source_params - 1, atol=1e-6
    )
    raw = _column(output, PRED_PARAMS_RAW_FIELD).astype(np.float32)
    assert raw.shape == (_TEST_ROWS, SURGE_SIMPLE_PARAM_SPEC.encoded_width)
    effective = np.stack(
        [spec_quantize_model_output(raw[row], SURGE_SIMPLE_PARAM_SPEC) for row in range(len(raw))]
    )
    np.testing.assert_allclose(_column(output, PRED_PARAMS_EFFECTIVE_FIELD), effective, atol=1e-6)


def test_predict_refuses_another_spec_of_the_checkpoint_width(
    dataset_root: Path, checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    width = SURGE_SIMPLE_PARAM_SPEC.encoded_width
    same_width = ParamSpec([ContinuousParameter(name=f"p{column}") for column in range(width)], [])
    monkeypatch.setitem(SYNTHS, "same_width", Synth(same_width))

    with pytest.raises(ValueError, match="'same_width' is not the checkpoint's 'surge_simple'"):
        predict(
            _request(dataset_root, checkpoint, tmp_path / "out.lance", param_spec="same_width")
        )


def test_the_settings_a_run_used_are_written_beside_the_dataset_with_inherited_ones_filled_in(
    dataset_root: Path, checkpoint: Path, tmp_path: Path
) -> None:
    output = tmp_path / "predictions.lance"
    request = _request(dataset_root, checkpoint, output, limit=1)
    assert (request.cfg_strength, request.sample_method, request.source_version) == (None,) * 3
    assert request.param_spec is None

    used = predict(request)

    assert PredictConfig.model_validate(json.loads(used_config_path(output).read_text())) == used
    assert (used.sample_steps, used.limit, used.device) == (2, 1, "cpu")
    # Inherited from the checkpoint; the test split has one version.
    assert (used.cfg_strength, used.sketch_cfg_strength) == (2.0, 2.0)
    assert (used.sample_method, used.source_version) == ("rk4", 1)
    assert used.param_spec == "surge_simple"


def test_one_seed_reproduces_every_prediction_and_another_seed_does_not(
    dataset_root: Path, checkpoint: Path, tmp_path: Path
) -> None:
    for name, seed in (("first", 0), ("again", 0), ("other", 1)):
        predict(_request(dataset_root, checkpoint, tmp_path / f"{name}.lance", seed=seed))

    first = _column(tmp_path / "first.lance", PRED_PARAMS_RAW_FIELD)
    assert np.array_equal(first, _column(tmp_path / "again.lance", PRED_PARAMS_RAW_FIELD))
    assert not np.array_equal(first, _column(tmp_path / "other.lance", PRED_PARAMS_RAW_FIELD))


def test_limit_predicts_only_the_first_rows(
    dataset_root: Path, checkpoint: Path, tmp_path: Path
) -> None:
    output = tmp_path / "predictions.lance"

    predict(_request(dataset_root, checkpoint, output, limit=3))

    assert _column(output, SOURCE_ROW_FIELD).tolist() == [0, 1, 2]


def test_an_existing_prediction_dataset_is_not_overwritten(
    dataset_root: Path, checkpoint: Path, tmp_path: Path
) -> None:
    request = _request(dataset_root, checkpoint, tmp_path / "predictions.lance", limit=1)
    predict(request)

    with pytest.raises(FileExistsError, match="already exists"):
        predict(request)


@pytest.mark.requires_surgepy
def test_prediction_dataset_renders_later_and_resumes_where_it_stopped(
    dataset_root: Path, checkpoint: Path, tmp_path: Path
) -> None:
    predict(_request(dataset_root, checkpoint, tmp_path / "predictions.lance", limit=2))
    render = RenderConfig(
        sample_rate=44100,
        channels=2,
        velocity=100,
        signal_duration_seconds=4.0,
        param_spec="surge_simple",
    )
    audio = tmp_path / "audio"

    assert render_prediction_table(tmp_path / "predictions.lance", audio, render) == 2
    assert all(
        (audio / f"sample_{row}" / name).is_file()
        for row in (0, 1)
        for name in ("pred.wav", "target.wav", "params.csv")
    )
    # A finished render is not repeated; a missing row is rendered alone.
    assert render_prediction_table(tmp_path / "predictions.lance", audio, render) == 0
    (audio / "sample_1").rename(tmp_path / "moved-away")
    assert render_prediction_table(tmp_path / "predictions.lance", audio, render) == 1


@pytest.mark.requires_surgepy
def test_prediction_dataset_renders_each_row_once_across_workers(
    dataset_root: Path, checkpoint: Path, tmp_path: Path
) -> None:
    predict(_request(dataset_root, checkpoint, tmp_path / "predictions.lance", limit=3))
    render = RenderConfig(
        sample_rate=44100,
        channels=2,
        velocity=100,
        signal_duration_seconds=4.0,
        param_spec="surge_simple",
    )
    audio = tmp_path / "audio"

    rendered = render_prediction_table(tmp_path / "predictions.lance", audio, render, workers=2)

    assert rendered == 3
    assert sorted(path.name for path in audio.iterdir()) == ["sample_0", "sample_1", "sample_2"]
