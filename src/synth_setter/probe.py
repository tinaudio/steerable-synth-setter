"""Render a handful of validation predictions off the training loop and score how they sound.

The first validation batch's leading samples are staged as a prediction dataset under
``<probe_root>/step-<global_step>/``, rendered and scored in child processes while training
continues, and logged as ``val_audio/*`` at that step. ``<probe_root>/reference/`` keeps each
target's render for the later probes. A probe directory holds::

    step-<global_step>/
        predictions/   predictions.lance, sketch-targets-0.pt, sketch-meta.json
        audio/         sample_<i>/{pred.wav, target.wav, params.csv, sketch.npy}
        metrics/       metrics.csv, aggregated_metrics.csv, sketch_adherence.json
        mismatched/    the same three directories for rows re-sampled under another row's
                       sketch (sketch models only)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import lance
import torch
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import WandbLogger

from synth_setter.audio_metrics import AGGREGATED_METRICS_FILENAME, load_aggregated_metrics
from synth_setter.predict import SOURCE_ROW_FIELD, write_prediction_rows
from synth_setter.render import RenderConfig
from synth_setter.sketch import SKETCH_CTRL_FIELD
from synth_setter.sketch_adherence import (
    AUDIO_DIRNAME,
    METRICS_DIRNAME,
    PREDICTIONS_DIRNAME,
    SKETCH_META_FILENAME,
    SKETCH_SOURCES_FILENAME,
    SKETCH_TARGETS_FILENAME,
    load_sketch_adherence,
)
from synth_setter.synths import resolve_param_spec
from synth_setter.utils import plain_cpu_tensor

log = logging.getLogger(__name__)

RENDER_MODULE = "synth_setter.render"
AUDIO_METRICS_MODULE = "synth_setter.audio_metrics"
_SKETCH_ADHERENCE_MODULE = "synth_setter.sketch_adherence"

# Stage timeouts: a fixed overhead plus a per-sample term.
RENDER_TIMEOUT_OVERHEAD_SECONDS = 300.0
RENDER_TIMEOUT_PER_SAMPLE_SECONDS = 60.0
METRICS_TIMEOUT_OVERHEAD_SECONDS = 180.0
METRICS_TIMEOUT_PER_SAMPLE_SECONDS = 30.0

# Characters of a failed stage's stderr kept in one log record.
_STDERR_TAIL_CHARS = 2000

MISMATCHED_DIRNAME = "mismatched"
PREDICTIONS_DATASET = "predictions.lance"
REFERENCE_DIRNAME = "reference"
PROBE_STEP_KEY = "val_audio/probe_step"
# W&B key of one clip: staged row, then ``reference`` or ``prediction``.
AUDIO_CLIP_KEY = "val_audio_clips/row_{row}_{label}"
CLIP_FILES = {"reference": "target.wav", "prediction": "pred.wav"}

# Sketch-aware probes also log each metric under ``val_audio/<condition>/<measure>``.
_CONDITION_NAMESPACES = {
    "": "own_sketch",
    MISMATCHED_DIRNAME: "swapped_sketch",
}
_ADHERENCE_FLAT_PREFIX = "sketch_"
_ADHERENCE_MEASURE_PREFIX = "adherence_"


def scaled_timeout(
    num_samples: int,
    *,
    workers: int = 1,
    overhead_seconds: float,
    per_sample_seconds: float,
) -> float:
    """Wall-clock timeout for a child whose runtime grows with ``num_samples``.

    :param num_samples: Item count the child will process; must be >= 0.
    :param workers: Concurrent workers the child fans items across; must be >= 1.
    :param overhead_seconds: Fixed cost independent of ``num_samples``; must be >= 0.
    :param per_sample_seconds: Marginal cost per item, margin included; must be >= 0.
    :returns: ``overhead_seconds + per_sample_seconds * ceil(num_samples / workers)``.
    :raises ValueError: ``num_samples`` < 0, ``workers`` < 1, or either cost is negative.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if overhead_seconds < 0:
        raise ValueError(f"overhead_seconds must be >= 0, got {overhead_seconds}")
    if per_sample_seconds < 0:
        raise ValueError(f"per_sample_seconds must be >= 0, got {per_sample_seconds}")
    # Integer ceil division.
    batches = -(-num_samples // workers)
    return overhead_seconds + per_sample_seconds * batches


def render_argv(
    predictions: Path,
    audio_dir: Path,
    settings: RenderConfig,
    reference_dir: Path | None = None,
    workers: int = 1,
) -> list[str]:
    """Build the command line that renders staged predictions in a child process.

    :param predictions: Predictions ``.lance`` dataset, or a directory of prediction and
        target-parameter tensors.
    :param audio_dir: Destination for the per-sample audio directories.
    :param settings: Render settings forwarded to the child.
    :param reference_dir: Directory of kept target renders the child reuses and adds to.
    :param workers: Render processes in the child; 1 renders in the child itself.
    :returns: Argv list for :func:`subprocess.run`.
    """
    argv = [
        sys.executable,
        "-m",
        RENDER_MODULE,
        str(predictions),
        str(audio_dir),
        "--config",
        settings.model_dump_json(),
        "--workers",
        str(workers),
    ]
    if reference_dir is not None:
        argv += ["--reference-dir", str(reference_dir)]
    return argv


def single_thread_env() -> dict[str, str]:
    """Return this process's environment with one OpenMP and BLAS thread per process.

    For the metrics child, whose workers otherwise each start numpy's, scipy's and torch's
    thread pools at one thread per core; set in the child's environment, so before they load.

    :returns: Environment for :func:`subprocess.run`.
    """
    return {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def audio_metrics_argv(
    audio_dir: Path,
    metrics_dir: Path,
    num_workers: int,
    pitch_zero_threshold: float | None = None,
) -> list[str]:
    """Build the command line that scores rendered audio in a child process.

    :param audio_dir: Directory of per-sample ``pred.wav`` / ``target.wav`` pairs.
    :param metrics_dir: Destination for the metric CSVs.
    :param num_workers: Process-pool width of the metrics pass.
    :param pitch_zero_threshold: Sketch voicing threshold; given, the pass also scores
        sketch adherence.
    :returns: Argv list for :func:`subprocess.run`.
    """
    argv = [
        sys.executable,
        "-m",
        AUDIO_METRICS_MODULE,
        str(audio_dir),
        str(metrics_dir),
        "-w",
        str(num_workers),
    ]
    if pitch_zero_threshold is not None:
        argv += ["--pitch-zero-threshold", str(pitch_zero_threshold)]
    return argv


def probe_metric_keys(condition: str, name: str, *, sketch_aware: bool) -> tuple[str, ...]:
    """Return the logger keys one probe metric is logged under.

    :param condition: Sub-probe directory name (``mismatched``), or ``""`` for the rows' own
        sketch.
    :param name: Aggregated metric name, e.g. ``mss_mean`` or ``sketch_loudness_l1``.
    :param sketch_aware: Whether the probe staged a sketch; sketchless probes keep only the
        flat key.
    :returns: The flat key, followed by the condition/measure key when sketch-aware.
    """
    flat = f"val_audio/{condition}_{name}" if condition else f"val_audio/{name}"
    if not sketch_aware:
        return (flat,)
    measure = name.replace(_ADHERENCE_FLAT_PREFIX, _ADHERENCE_MEASURE_PREFIX, 1)
    return (flat, f"val_audio/{_CONDITION_NAMESPACES[condition]}/{measure}")


def _run_captured(  # noqa: DOC502
    argv: list[str], stage: str, timeout: float, env: dict[str, str] | None = None
) -> None:
    """Run one probe stage; a failure carries the child's stderr.

    :param argv: Stage command line.
    :param stage: Label naming the stage (``render`` / ``metrics`` / ``sketch``).
    :param timeout: Stage budget in seconds.
    :param env: Child environment; ``None`` inherits this process's.
    :raises subprocess.CalledProcessError: on a non-zero stage exit.
    :raises subprocess.TimeoutExpired: when the stage exceeds ``timeout``.
    """
    result = subprocess.run(  # noqa: S603
        argv,
        check=True,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=timeout,
        env=env,
    )
    if result.stderr:
        log.debug(
            "val audio probe: %s stderr tail\n%s", stage, result.stderr[-_STDERR_TAIL_CHARS:]
        )


def _staged_sample_count(probe_dir: Path) -> int:
    """Return the number of prediction rows staged in ``probe_dir``.

    :param probe_dir: Probe directory holding ``predictions/predictions.lance``.
    :returns: Row count of the staged prediction dataset.
    """
    return lance.dataset(str(probe_dir / PREDICTIONS_DIRNAME / PREDICTIONS_DATASET)).count_rows()


def _stage_rows(
    predictions_dir: Path, preds: torch.Tensor, params: torch.Tensor, param_spec: str
) -> None:
    """Stage sampled rows and their targets as the prediction dataset the renderer reads.

    :param predictions_dir: ``predictions/`` directory of the probe being staged.
    :param preds: Model-space predictions, one row per sample.
    :param params: Model-space target parameters of the same rows.
    :param param_spec: Registered name of the spec the rows are quantized with.
    """
    predictions_dir.mkdir(parents=True, exist_ok=True)
    write_prediction_rows(
        predictions_dir / PREDICTIONS_DATASET,
        plain_cpu_tensor(preds).float().numpy(),
        plain_cpu_tensor(params).float().numpy(),
        resolve_param_spec(param_spec),
    )


def _score_sketch(probe_dir: Path, n_samples: int) -> dict[str, float]:  # noqa: DOC502
    """Score a rendered probe's sketch adherence in a child process.

    A child process: the pitch model draws from torch's global generator, which the
    training loop seeds its data loaders from.

    :param probe_dir: Rendered probe directory with staged sketch targets.
    :param n_samples: Staged row count, for the stage budget.
    :returns: ``sketch_*`` adherence metrics.
    :raises subprocess.CalledProcessError: on a non-zero stage exit.
    :raises subprocess.TimeoutExpired: when the stage exceeds its budget.
    """
    _run_captured(
        [sys.executable, "-m", _SKETCH_ADHERENCE_MODULE, str(probe_dir)],
        "sketch",
        timeout=scaled_timeout(
            n_samples,
            overhead_seconds=METRICS_TIMEOUT_OVERHEAD_SECONDS,
            per_sample_seconds=METRICS_TIMEOUT_PER_SAMPLE_SECONDS,
        ),
    )
    return load_sketch_adherence(probe_dir)


def _render_and_score(  # noqa: DOC502 — raised by the subprocess.run calls
    probe_dir: Path,
    step: int,
    settings: RenderConfig,
    num_workers: int,
    reference_dir: Path | None = None,
) -> dict[str, float]:
    """Render one staged probe directory and score its audio and sketch adherence.

    :param probe_dir: Directory holding ``predictions/``; ``audio/`` and ``metrics/`` are
        written beside it.
    :param step: Training step, for log lines.
    :param settings: Render settings forwarded to the render stage.
    :param num_workers: Process-pool width of the metrics pass.
    :param reference_dir: Directory of kept target renders the render stage reuses.
    :returns: Aggregated ``<metric>_<stat>`` names to values, plus ``sketch_*`` adherence
        when sketch targets were staged; not yet namespaced.
    :raises subprocess.CalledProcessError: propagated from a non-zero stage exit.
    :raises subprocess.TimeoutExpired: propagated when a stage exceeds its budget.
    :raises FileNotFoundError: when the metrics stage exits 0 without writing its CSV.
    :raises ValueError: when the metrics CSV is missing a required stat column.
    """
    n_samples = _staged_sample_count(probe_dir)
    predictions_dir = probe_dir / PREDICTIONS_DIRNAME
    audio_dir = probe_dir / AUDIO_DIRNAME
    metrics_dir = probe_dir / METRICS_DIRNAME

    log.info("val audio probe: rendering %s samples at step %s", n_samples, step)
    _run_captured(
        render_argv(predictions_dir / PREDICTIONS_DATASET, audio_dir, settings, reference_dir),
        "render",
        # Each sample renders at most twice: prediction and target.
        timeout=scaled_timeout(
            n_samples * 2,
            overhead_seconds=RENDER_TIMEOUT_OVERHEAD_SECONDS,
            per_sample_seconds=RENDER_TIMEOUT_PER_SAMPLE_SECONDS,
        ),
    )
    # The two scoring stages read the same renders and run side by side.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="val-audio-sketch") as pool:
        sketch = (
            pool.submit(_score_sketch, probe_dir, n_samples)
            if (predictions_dir / SKETCH_TARGETS_FILENAME).is_file()
            else None
        )
        _run_captured(
            audio_metrics_argv(audio_dir, metrics_dir, num_workers),
            "metrics",
            timeout=scaled_timeout(
                n_samples,
                workers=num_workers,
                overhead_seconds=METRICS_TIMEOUT_OVERHEAD_SECONDS,
                per_sample_seconds=METRICS_TIMEOUT_PER_SAMPLE_SECONDS,
            ),
            env=single_thread_env(),
        )
        scored = load_aggregated_metrics(metrics_dir / AGGREGATED_METRICS_FILENAME)
        if sketch is not None:
            scored.update(sketch.result())
    return scored


def run_audio_probe(  # noqa: DOC502 — raised by the subprocess.run calls
    probe_dir: Path,
    step: int,
    *,
    settings: RenderConfig,
    num_workers: int = 2,
) -> dict[str, float]:
    """Render the staged predictions, score them, and return the metrics.

    The staged conditions run side by side. Target renders are kept in ``reference/`` beside
    ``probe_dir`` and reused, so every probe of a run scores against the same reference audio.

    :param probe_dir: Directory holding a ``predictions/`` subdir with a staged prediction
        dataset; ``audio/`` and ``metrics/`` are written beside it.
    :param step: Training ``global_step`` the predictions were staged at.
    :param settings: Render settings forwarded to the render stage.
    :param num_workers: Process-pool width of the metrics pass.
    :returns: Values keyed by every :func:`probe_metric_keys` key of each staged condition.
    :raises subprocess.CalledProcessError: propagated from a non-zero stage exit.
    :raises subprocess.TimeoutExpired: propagated when a stage exceeds its budget.
    :raises FileNotFoundError: when the metrics stage exits 0 without writing its CSV.
    :raises ValueError: when the metrics CSV is missing a required stat column.
    """
    sketch_aware = (probe_dir / PREDICTIONS_DIRNAME / SKETCH_TARGETS_FILENAME).is_file()
    conditions = [
        condition
        for condition in _CONDITION_NAMESPACES
        if (probe_dir / condition / PREDICTIONS_DIRNAME).is_dir()
    ]
    reference_dir = probe_dir.parent / REFERENCE_DIRNAME
    metrics: dict[str, float] = {}
    with ThreadPoolExecutor(
        max_workers=max(1, len(conditions)), thread_name_prefix="val-audio-condition"
    ) as pool:
        scored_conditions = pool.map(
            lambda condition: _render_and_score(
                probe_dir / condition, step, settings, num_workers, reference_dir
            ),
            conditions,
        )
        for condition, scored in zip(conditions, scored_conditions, strict=True):
            for name, value in scored.items():
                for key in probe_metric_keys(condition, name, sketch_aware=sketch_aware):
                    metrics[key] = value
    return metrics


def _stderr_tail(exc: BaseException) -> str:
    """Return the trailing stderr a subprocess error carries.

    :param exc: Exception whose optional ``stderr`` attribute to read.
    :returns: Up to the last ``_STDERR_TAIL_CHARS`` characters, or ``""`` when absent.
    """
    stderr = getattr(exc, "stderr", None)
    if isinstance(stderr, bytes):
        # TimeoutExpired attaches undecoded bytes even when the runner asked for text.
        stderr = stderr.decode(errors="replace")
    if not isinstance(stderr, str) or not stderr:
        return ""
    return stderr[-_STDERR_TAIL_CHARS:]


class _Staged(NamedTuple):
    """One staged probe.

    .. attribute :: probe_dir
       The probe's ``step-<global_step>/`` directory.
    .. attribute :: step
       ``global_step`` of the validation that staged it.
    .. attribute :: log_step
       Step the loggers record that validation's own metrics at.
    """

    probe_dir: Path
    step: int
    log_step: int


class ValAudioProbe(Callback):
    """Render a fixed handful of validation predictions off-loop and log how they sound.

    Every validation is probed. A probe renders while training continues and is logged, with
    its audio, at the step it was staged, as soon as it finishes or when training ends. One
    probe runs at a time: a validation that finds the previous one still running waits for
    it. A probe failure is logged, never raised. ``blocking`` holds each validation until its
    own probe is logged instead.
    """

    def __init__(
        self,
        *,
        probe_root: str | Path,
        probe_fn: Callable[[Path, int], dict[str, float]],
        sample_rate: int,
        param_spec: str,
        num_samples: int = 5,
        logged_audio_rows: int = 3,
        blocking: bool = False,
    ) -> None:
        """Initialize the probe.

        :param probe_root: Directory each ``step-<global_step>/`` probe is staged under.
        :param probe_fn: Called on a worker thread with the staged probe dir and its
            ``global_step``; returns the metrics to log, keys fully namespaced.
        :param sample_rate: Render sample rate in Hz, staged for sketch-adherence scoring.
        :param param_spec: Registered name of the spec staged rows are quantized with.
        :param num_samples: Upper bound on samples taken from the first val batch.
        :param logged_audio_rows: Leading staged rows whose reference and prediction audio
            go to W&B with each probe.
        :param blocking: Hold each validation until its own probe is rendered, scored and
            logged.
        """
        super().__init__()
        self.probe_root = Path(probe_root)
        self.num_samples = num_samples
        self.logged_audio_rows = logged_audio_rows
        self.blocking = blocking
        self.sample_rate = sample_rate
        self.param_spec = param_spec
        self._probe_fn = probe_fn
        self._pool: ThreadPoolExecutor | None = None
        # The probe in flight: its result and what was staged.
        self._running: tuple[Future[dict[str, float]], _Staged] | None = None
        self._staged: _Staged | None = None

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor | None],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Stage the first val batch's leading samples as a prediction dataset.

        :param trainer: Supplies ``global_step`` and the rank/sanity gates.
        :param pl_module: Module whose sketch settings and sampler the staging reads.
        :param outputs: ``validation_step`` return value; must carry ``preds``.
        :param batch: Val batch supplying the ``params`` targets.
        :param batch_idx: Only batch 0 is probed, so the same samples recur each epoch.
        :param dataloader_idx: Only dataloader 0 is probed.
        :raises ValueError: when ``outputs`` has no ``preds`` key or ``batch`` has no
            ``params`` tensor.
        """
        if (
            batch_idx != 0
            or dataloader_idx != 0
            or trainer.sanity_checking
            or not trainer.is_global_zero
        ):
            return
        if not isinstance(outputs, dict) or "preds" not in outputs:
            got = sorted(outputs) if isinstance(outputs, dict) else type(outputs).__name__
            raise ValueError(
                f"ValAudioProbe requires validation_step to return a 'preds' key; got {got}."
            )
        params = batch.get("params")
        if params is None:
            raise ValueError(
                "ValAudioProbe requires batch['params'] to re-render the target; got None."
            )

        probe_dir = self.probe_root / f"step-{trainer.global_step}"
        predictions_dir = probe_dir / PREDICTIONS_DIRNAME
        limit = self.num_samples
        # Validation batches carry no target audio; the target is re-rendered from its params.
        _stage_rows(predictions_dir, outputs["preds"][:limit], params[:limit], self.param_spec)
        sketch = batch.get(SKETCH_CTRL_FIELD)
        if sketch is not None:
            staged = sketch[:limit]
            rows = staged.shape[0]
            self._stage_sketch(predictions_dir, pl_module, staged)
            self._stage_resampled_probe(
                probe_dir / MISMATCHED_DIRNAME,
                pl_module,
                batch,
                params[:limit],
                staged.roll(1, dims=0),
                sources=[f"row {(row - 1) % rows}" for row in range(rows)],
            )
        self._staged = _Staged(
            probe_dir,
            trainer.global_step,
            # What Lightning's logger connector stamps this validation's metrics with.
            trainer.fit_loop.epoch_loop._batches_that_stepped,
        )

    def _stage_sketch(
        self, predictions_dir: Path, pl_module: LightningModule, sketch: torch.Tensor
    ) -> None:
        """Stage the sketch the rows were conditioned on, plus what scoring needs to read it.

        :param predictions_dir: ``predictions/`` directory of the probe being staged.
        :param pl_module: Module whose sketch spec supplies the pitch zero threshold.
        :param sketch: Sketch controls of the staged rows.
        """
        spec = getattr(pl_module, "_sketch_controls", None)
        threshold = float(getattr(spec, "pitch_zero_threshold", 0.0) or 0.0)
        torch.save(plain_cpu_tensor(sketch), predictions_dir / SKETCH_TARGETS_FILENAME)
        (predictions_dir / SKETCH_META_FILENAME).write_text(
            json.dumps({"pitch_zero_threshold": threshold, "sample_rate": self.sample_rate})
        )

    def _stage_resampled_probe(
        self,
        sub_dir: Path,
        pl_module: LightningModule,
        batch: dict[str, torch.Tensor | None],
        params: torch.Tensor,
        sketch: torch.Tensor,
        *,
        sources: list[str],
    ) -> None:
        """Re-sample the staged rows under foreign sketches and stage them as a sub-probe.

        Each row keeps its own audio conditioning but is sampled under ``sketch``. Skipped
        with fewer than two rows; a sampling failure is logged and leaves the main probe intact.

        :param sub_dir: Directory of the sub-probe, under the step's probe directory.
        :param pl_module: Module providing ``sample_batch`` and its validation settings.
        :param batch: Full validation batch the rows came from.
        :param params: Target parameters of the staged rows.
        :param sketch: Sketch controls to condition each staged row on.
        :param sources: Where each row's sketch came from, one string per row.
        """
        if sketch.shape[0] < 2:
            return
        hparams = pl_module.hparams
        rows = sketch.shape[0]
        resampled_batch: dict[str, torch.Tensor | None] = {
            key: (value[:rows] if isinstance(value, torch.Tensor) else value)
            for key, value in batch.items()
        }
        resampled_batch[SKETCH_CTRL_FIELD] = sketch
        # A local generator: the global one is part of the training seed.
        generator = torch.Generator(device="cpu").manual_seed(int(params.sum().item()) % (2**31))
        noise = torch.randn(params.shape, generator=generator).to(params.device)
        try:
            with torch.inference_mode():
                preds = pl_module.sample_batch(
                    resampled_batch,
                    noise=noise,
                    content_cfg_strength=float(hparams.validation_cfg_strength),
                    sketch_cfg_strength=float(hparams.validation_sketch_cfg_strength),
                    sample_steps=int(hparams.validation_sample_steps),
                )
        except Exception:  # noqa: BLE001 — a probe must never take training down
            log.warning(
                "val audio probe: %s sampling failed; skipping it", sub_dir.name, exc_info=True
            )
            return
        predictions_dir = sub_dir / PREDICTIONS_DIRNAME
        _stage_rows(predictions_dir, preds, params, self.param_spec)
        self._stage_sketch(predictions_dir, pl_module, sketch)
        (predictions_dir / SKETCH_SOURCES_FILENAME).write_text(json.dumps(sources))

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Launch the probe just staged, after the previous one is logged.

        :param trainer: Supplies the loggers.
        :param pl_module: Unused; present for the Lightning hook signature.
        """
        if self._staged is None:
            return
        staged, self._staged = self._staged, None
        if self._running is not None and not self._running[0].done():
            log.info(
                "val audio probe from step %s still running; the step-%s validation waits for it.",
                self._running[1].step,
                staged.step,
            )
        self._harvest(trainer, wait=True)
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="val-audio-probe")
        self._running = (self._pool.submit(self._probe_fn, staged.probe_dir, staged.step), staged)
        if self.blocking:
            self._harvest(trainer, wait=True)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Log the probe in flight once it has finished.

        :param trainer: Supplies the loggers.
        :param pl_module: Unused; present for the Lightning hook signature.
        :param outputs: Unused; present for the Lightning hook signature.
        :param batch: Unused; present for the Lightning hook signature.
        :param batch_idx: Unused; present for the Lightning hook signature.
        """
        self._harvest(trainer, wait=False)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Wait for the last probe and log it before the loggers close.

        :param trainer: Supplies the loggers.
        :param pl_module: Unused; present for the Lightning hook signature.
        """
        self._harvest(trainer, wait=True)

    def teardown(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Stop accepting new probes; one still in flight is left to finish, unlogged.

        A fit that completes has logged its last probe in ``on_train_end``; one that is
        interrupted has not. No ``cancel_futures``: the renders and metrics are still written.

        :param trainer: Unused; present for the Lightning hook signature.
        :param pl_module: Unused; present for the Lightning hook signature.
        :param stage: Unused; present for the Lightning hook signature.
        """
        if self._running is not None:
            log.warning(
                "val audio probe from step %s was still running when the run stopped; its "
                "metrics and audio are not logged.",
                self._running[1].step,
            )
        if self._pool is not None:
            self._pool.shutdown(wait=False)

    def _harvest(self, trainer: Trainer, *, wait: bool) -> None:
        """Log the probe in flight if it has finished, or once it has when ``wait`` is set.

        :param trainer: Supplies the loggers.
        :param wait: Block until the probe finishes; its stages carry their own timeouts.
        """
        if self._running is None:
            return
        future, staged = self._running
        step = staged.step
        if not wait and not future.done():
            return
        self._running = None
        waited_from = time.monotonic()
        try:
            metrics = future.result()
            waited = time.monotonic() - waited_from
            if waited >= 1.0:
                log.info("val audio probe: training waited %.1f s for step %s", waited, step)
            if metrics:
                self._log(trainer, staged, metrics)
        except Exception as exc:
            tail = _stderr_tail(exc)
            log.warning(
                "val audio probe at step %s failed: %s; skipping its metrics.%s",
                step,
                exc,
                f"\nstderr tail:\n{tail}" if tail else "",
            )

    def _log(self, trainer: Trainer, staged: _Staged, metrics: dict[str, float]) -> None:
        """Send one probe's metrics, and its audio where the logger takes audio.

        Sent to the loggers directly, at the step of the validation that staged the probe:
        ``LightningModule.log`` would record them at the step training has reached by now.

        :param trainer: Supplies the loggers.
        :param staged: The probe that was rendered.
        :param metrics: Fully namespaced metric values.
        """
        if not trainer.is_global_zero:
            return
        scalars = {**metrics, PROBE_STEP_KEY: float(staged.step)}
        for logger in trainer.loggers:
            if isinstance(logger, WandbLogger):
                # One history row, so the clips sit on the step of the metrics they explain.
                logger.experiment.log(
                    {
                        **scalars,
                        **self._wandb_clips(staged.probe_dir, staged.step),
                        "trainer/global_step": staged.log_step,
                    }
                )
            else:
                logger.log_metrics(scalars, step=staged.log_step)
            logger.save()

    def _wandb_clips(self, probe_dir: Path, step: int) -> dict[str, object]:
        """Wrap the leading rows' reference and prediction renders as W&B audio.

        :param probe_dir: Rendered probe directory.
        :param step: Training step, for the captions.
        :returns: W&B audio objects keyed by :data:`AUDIO_CLIP_KEY`.
        """
        # Lazy import: only a W&B run needs it.
        import wandb

        staged = lance.dataset(str(probe_dir / PREDICTIONS_DIRNAME / PREDICTIONS_DATASET))
        rows = staged.to_table(columns=[SOURCE_ROW_FIELD])[SOURCE_ROW_FIELD].to_pylist()
        clips: dict[str, object] = {}
        for row in rows[: self.logged_audio_rows]:
            for label, filename in CLIP_FILES.items():
                clips[AUDIO_CLIP_KEY.format(row=row, label=label)] = wandb.Audio(
                    str(probe_dir / AUDIO_DIRNAME / f"sample_{row}" / filename),
                    caption=f"step {step} row {row} {label}",
                )
        return clips


def build_val_audio_probe(
    *,
    probe_root: Path,
    settings: RenderConfig,
    num_samples: int,
    logged_audio_rows: int = 3,
    blocking: bool = False,
) -> ValAudioProbe:
    """Build the probe callback that renders and scores with ``settings``.

    :param probe_root: Directory each ``step-<global_step>/`` probe is written under.
    :param settings: Render settings of the probe's renders.
    :param num_samples: Upper bound on samples taken from the first val batch.
    :param logged_audio_rows: Leading staged rows whose audio goes to W&B with each probe.
    :param blocking: Hold each validation until its own probe is logged.
    :returns: The callback to hand to the trainer.
    """
    return ValAudioProbe(
        probe_root=probe_root,
        probe_fn=partial(run_audio_probe, settings=settings),
        sample_rate=settings.sample_rate,
        param_spec=settings.param_spec,
        num_samples=num_samples,
        logged_audio_rows=logged_audio_rows,
        blocking=blocking,
    )
