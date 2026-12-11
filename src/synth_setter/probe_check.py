"""Check a run's validation audio probes against the rows they were staged from.

Every probe that rendered is checked from its staged prediction dataset to its scored
audio; the command prints one line per probe and exits non-zero on a broken one.

Typical usage::

    python -m synth_setter.probe_check logs/train/.../<run dir> --wandb-run entity/project/id
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lance
import numpy as np
import pandas as pd
import soundfile as sf

from synth_setter.audio_metrics import AGGREGATED_METRICS_FILENAME, METRICS_FILENAME
from synth_setter.params import (
    ParamSpec,
    decode_model_output,
    spec_quantize_model_output,
)
from synth_setter.predict import (
    PRED_PARAMS_EFFECTIVE_FIELD,
    PRED_PARAMS_RAW_FIELD,
    SOURCE_ROW_FIELD,
    TARGET_PARAMS_FIELD,
)
from synth_setter.probe import (
    AUDIO_CLIP_KEY,
    CLIP_FILES,
    MISMATCHED_DIRNAME,
    PREDICTIONS_DATASET,
    PROBE_STEP_KEY,
)
from synth_setter.render import RenderConfig
from synth_setter.sketch_adherence import AUDIO_DIRNAME, METRICS_DIRNAME, PREDICTIONS_DIRNAME
from synth_setter.synths import resolve_param_spec

log = logging.getLogger(__name__)

PROBE_DIRNAME = "val_audio_probe"
_STEP_PREFIX = "step-"
_CONDITIONS = ("", MISMATCHED_DIRNAME)
# Parameters pass through float32 and a decimal CSV on the way to disk.
_PARAM_ATOL = 1e-6
_MEAN_RTOL = 1e-6
# Logged values pass through float32.
_LOGGED_RTOL = 1e-5
# Full-scale peak below which a render counts as silent; a 16-bit step is 3e-5.
SILENT_PEAK = 1e-3


@dataclass
class ProbeCheck:
    """What one probe condition of one step held.

    .. attribute :: step
       Training step the probe was staged at.
    .. attribute :: condition
       ``""`` for the rows' own sketch, ``mismatched`` for a neighbour's.
    .. attribute :: rows
       Staged ``source_row`` values.
    .. attribute :: rendered
       Whether the probe reached its metrics; a run stopped mid-probe leaves one that did not.
    .. attribute :: silent_predictions
       Rendered predictions whose peak is under :data:`SILENT_PEAK`.
    .. attribute :: silent_references
       Rendered targets whose peak is under :data:`SILENT_PEAK`.
    .. attribute :: seconds
       Wall time from staging to the aggregated metrics.
    .. attribute :: metrics
       Aggregated metric means, by name.
    .. attribute :: logged_step
       Step the logger recorded the probe's metrics at; ``None`` when not compared or absent.
    .. attribute :: logged_clips
       W&B audio clips of the probe that are its rendered files; 0 when not compared.
    .. attribute :: failures
       Broken invariants; empty for a sound probe.
    """

    step: int
    condition: str
    rows: list[int]
    rendered: bool = False
    silent_predictions: int = 0
    silent_references: int = 0
    seconds: float = float("nan")
    metrics: dict[str, float] = field(default_factory=dict)
    logged_step: int | None = None
    logged_clips: int = 0
    failures: list[str] = field(default_factory=list)


def _rendered_params(spec: ParamSpec, row: np.ndarray) -> dict[str, float]:
    """Flatten one model-space row the way ``params.csv`` names it.

    :param spec: Spec the row is decoded with.
    :param row: Model-space parameter row.
    :returns: Synth value per native coordinate name.
    """
    synth, _note = decode_model_output(row, spec)
    flat: dict[str, float] = {}
    for parameter in spec.synth_params:
        values = np.asarray(synth[parameter.name], dtype=np.float64).reshape(-1)
        flat.update(zip(parameter.native_names(), values.tolist(), strict=True))
    return flat


def _check_audio(
    check: ProbeCheck, audio_dir: Path, staged: dict[str, np.ndarray], render: RenderConfig
) -> None:
    """Check the rendered samples against the staged rows and the render settings.

    :param check: Record that collects failures and silence counts.
    :param audio_dir: ``audio/`` directory of the probe condition.
    :param staged: Staged prediction columns.
    :param render: Settings the run rendered with.
    """
    spec = resolve_param_spec(render.param_spec)
    expected_format = (
        render.sample_rate,
        render.channels,
        round(render.signal_duration_seconds * render.sample_rate),
    )
    found = sorted(path.name for path in audio_dir.iterdir())
    if found != sorted(f"sample_{row}" for row in check.rows):
        check.failures.append(f"rendered {found}, staged rows {check.rows}")
        return
    for index, row in enumerate(check.rows):
        sample = audio_dir / f"sample_{row}"
        written = pd.read_csv(sample / "params.csv", index_col=0)
        for column, name in (
            ("pred_effective", PRED_PARAMS_EFFECTIVE_FIELD),
            ("target", TARGET_PARAMS_FIELD),
        ):
            expected = _rendered_params(spec, staged[name][index])
            got = written.loc[list(expected), column].astype(float).to_numpy()
            if not np.allclose(got, list(expected.values()), atol=_PARAM_ATOL):
                check.failures.append(f"sample_{row} {column} parameters are not its staged row")
        for wav, counter in (
            ("pred.wav", "silent_predictions"),
            ("target.wav", "silent_references"),
        ):
            audio, sample_rate = sf.read(sample / wav, dtype="float32", always_2d=True)
            if (sample_rate, audio.shape[1], audio.shape[0]) != expected_format:
                check.failures.append(
                    f"sample_{row}/{wav} is {(sample_rate, audio.shape[1], audio.shape[0])},"
                    f" configured {expected_format}"
                )
            if float(np.abs(audio).max(initial=0.0)) < SILENT_PEAK:
                setattr(check, counter, getattr(check, counter) + 1)


def _check_condition(
    probe_dir: Path, step: int, condition: str, targets: np.ndarray, render: RenderConfig
) -> tuple[ProbeCheck, np.ndarray]:
    """Check one probe condition from staged rows to aggregated metrics.

    :param probe_dir: Probe condition directory holding ``predictions/``.
    :param step: Training step of the probe.
    :param condition: Condition directory name, ``""`` for the rows' own sketch.
    :param targets: Model-space parameters of the validation split's leading rows.
    :param render: Settings the run rendered with.
    :returns: The record, and the staged raw predictions for the freshness check.
    """
    spec = resolve_param_spec(render.param_spec)
    table = lance.dataset(str(probe_dir / PREDICTIONS_DIRNAME / PREDICTIONS_DATASET)).to_table()
    staged = {
        name: np.asarray(table[name].to_pylist(), dtype=np.float32)
        for name in (PRED_PARAMS_RAW_FIELD, PRED_PARAMS_EFFECTIVE_FIELD, TARGET_PARAMS_FIELD)
    }
    raw = staged[PRED_PARAMS_RAW_FIELD]
    check = ProbeCheck(step=step, condition=condition, rows=table[SOURCE_ROW_FIELD].to_pylist())
    if check.rows != list(range(len(check.rows))):
        check.failures.append(f"staged rows {check.rows} are not the leading rows")
    if not np.allclose(staged[TARGET_PARAMS_FIELD], targets[: len(check.rows)], atol=_PARAM_ATOL):
        check.failures.append("staged targets are not the validation split's leading rows")
    effective = np.stack([spec_quantize_model_output(row, spec) for row in raw])
    if not np.allclose(staged[PRED_PARAMS_EFFECTIVE_FIELD], effective, atol=_PARAM_ATOL):
        check.failures.append("effective predictions are not the quantized raw predictions")

    aggregated = probe_dir / METRICS_DIRNAME / AGGREGATED_METRICS_FILENAME
    if not aggregated.is_file():
        return check, raw
    check.rendered = True
    _check_audio(check, probe_dir / AUDIO_DIRNAME, staged, render)
    means = pd.read_csv(aggregated, index_col=0)["mean"]
    per_sample = pd.read_csv(probe_dir / METRICS_DIRNAME / METRICS_FILENAME, index_col=0)
    if sorted(per_sample.index) != check.rows:
        check.failures.append(f"scored samples {sorted(per_sample.index)}, staged {check.rows}")
    if not np.allclose(means, per_sample.mean()[means.index], rtol=_MEAN_RTOL):
        check.failures.append("aggregated means are not the means of the scored samples")
    check.metrics = dict(zip(map(str, means.index), means.to_numpy(dtype=float).tolist()))
    staged_at = max(
        path.stat().st_mtime
        for path in (probe_dir / PREDICTIONS_DIRNAME / PREDICTIONS_DATASET).rglob("*")
    )
    check.seconds = aggregated.stat().st_mtime - staged_at
    return check, raw


def _matching_clips(row: dict[str, Any], probe_dir: Path) -> int:
    """Count the audio clips of one W&B history row that are the probe's rendered files.

    :param row: History row a probe was logged in.
    :param probe_dir: The probe's ``step-<global_step>/`` directory.
    :returns: Clips whose logged digest is the digest of the rendered WAV they name.
    """
    matching = 0
    for sample in sorted((probe_dir / AUDIO_DIRNAME).glob("sample_*")):
        for label, filename in CLIP_FILES.items():
            key = AUDIO_CLIP_KEY.format(row=sample.name.removeprefix("sample_"), label=label)
            clip = row.get(key)
            digest = hashlib.sha256((sample / filename).read_bytes()).hexdigest()
            matching += isinstance(clip, dict) and clip.get("sha256") == digest
    return matching


def check_probes(probe_root: Path, val_dataset: Path, render: RenderConfig) -> list[ProbeCheck]:
    """Check every staged probe under ``probe_root``, in step order.

    A probe must stage the validation split's leading rows, hold the quantized form of its
    raw predictions, render exactly those rows in the configured format, score every
    rendered sample, and stage predictions that differ from the previous probe's and from
    the other condition's.

    :param probe_root: Directory of ``step-<global_step>/`` probes.
    :param val_dataset: Validation ``.lance`` split the run read.
    :param render: Settings the run rendered with.
    :returns: One record per step and condition staged.
    """
    steps = sorted(
        int(path.name.removeprefix(_STEP_PREFIX)) for path in probe_root.glob(f"{_STEP_PREFIX}*")
    )
    checks: list[ProbeCheck] = []
    if not steps:
        return checks
    first = probe_root / f"{_STEP_PREFIX}{steps[0]}" / PREDICTIONS_DIRNAME / PREDICTIONS_DATASET
    leading = lance.dataset(str(val_dataset)).take(
        list(range(lance.dataset(str(first)).count_rows())), columns=["param_array"]
    )
    stored = np.asarray(leading["param_array"].to_pylist(), dtype=np.float32)
    targets = 2 * stored.reshape(len(stored), -1) - 1
    previous: dict[str, np.ndarray] = {}
    for step in steps:
        current: dict[str, np.ndarray] = {}
        for condition in _CONDITIONS:
            probe_dir = probe_root / f"{_STEP_PREFIX}{step}" / condition
            if not (probe_dir / PREDICTIONS_DIRNAME / PREDICTIONS_DATASET).is_dir():
                continue
            check, raw = _check_condition(probe_dir, step, condition, targets, render)
            if condition in previous and np.array_equal(previous[condition], raw):
                check.failures.append("predictions are the previous probe's")
            if any(np.array_equal(other, raw) for other in current.values()):
                check.failures.append("predictions are the other condition's")
            current[condition] = raw
            checks.append(check)
        previous = current
    return checks


def compare_with_wandb(checks: list[ProbeCheck], run_path: str, probe_root: Path) -> None:
    """Compare each rendered probe with what the W&B run logged for it.

    A probe must be logged at the step of the validation that staged it, with the scored
    metric means and, for its own-sketch rows, audio clips that are the rendered files.

    :param checks: Records from :func:`check_probes`; ``logged_step`` and failures are added.
    :param run_path: ``entity/project/run_id`` of the run.
    :param probe_root: Directory of the run's ``step-<global_step>/`` probes.
    """
    # Lazy import: only this comparison talks to W&B.
    import wandb

    history = list(wandb.Api().run(run_path).scan_history())
    logged = {int(row[PROBE_STEP_KEY]): row for row in history if row.get(PROBE_STEP_KEY)}
    validated_at = sorted(
        int(row["trainer/global_step"]) for row in history if row.get("val/param_mse") is not None
    )
    staged_steps = sorted(
        int(path.name.removeprefix(_STEP_PREFIX)) for path in probe_root.glob(f"{_STEP_PREFIX}*")
    )
    if len(validated_at) != len(staged_steps):
        for check in checks:
            check.failures.append(
                f"{len(validated_at)} validations logged, {len(staged_steps)} probes staged"
            )
        return
    validation_step = dict(zip(staged_steps, validated_at, strict=True))
    for check in checks:
        if not check.rendered:
            continue
        row = logged.get(check.step)
        if row is None:
            check.failures.append("metrics were never logged")
            continue
        check.logged_step = int(row["trainer/global_step"])
        if check.logged_step != validation_step[check.step]:
            check.failures.append(
                f"logged at {check.logged_step}, its validation at {validation_step[check.step]}"
            )
        if not check.condition:
            check.logged_clips = _matching_clips(row, probe_root / f"{_STEP_PREFIX}{check.step}")
            if not check.logged_clips:
                check.failures.append("no audio was logged")
        prefix = f"val_audio/{check.condition}_" if check.condition else "val_audio/"
        for name, value in check.metrics.items():
            if not np.isclose(row[f"{prefix}{name}_mean"], value, rtol=_LOGGED_RTOL):
                check.failures.append(f"logged {name} is not the scored mean")


def main(argv: Sequence[str] | None = None) -> None:
    """Check the run directory named on the command line.

    :param argv: Explicit arguments; ``None`` reads ``sys.argv``.
    :raises SystemExit: With status 1 when a probe is broken or none rendered.
    """
    # Lazy import: only the command line reads a run's saved config.
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description="Check a run's validation audio probes.")
    parser.add_argument("run_dir", type=Path, help="Run directory holding .hydra/config.yaml.")
    parser.add_argument(
        "--wandb-run", help="entity/project/run_id: also compare with the logged metrics."
    )
    args = parser.parse_args(argv)
    cfg = OmegaConf.load(args.run_dir / ".hydra" / "config.yaml")
    checks = check_probes(
        args.run_dir / PROBE_DIRNAME,
        Path(cfg.datamodule.dataset_root) / "val.lance",
        RenderConfig.from_cfg(cfg.render),
    )
    if args.wandb_run:
        compare_with_wandb(checks, args.wandb_run, args.run_dir / PROBE_DIRNAME)
    for check in checks:
        print(  # noqa: T201 — the report is this command's output
            f"step {check.step:>7} {check.condition or 'own':<10} rows {check.rows}"
            f" rendered {check.rendered} seconds {check.seconds:6.1f}"
            f" silent pred/ref {check.silent_predictions}/{check.silent_references}"
            f" mss {check.metrics.get('mss', float('nan')):.3f} logged at {check.logged_step}"
            f" clips {check.logged_clips}"
            f" {'; '.join(check.failures) or 'ok'}"
        )
    if not any(check.rendered for check in checks) or any(check.failures for check in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
