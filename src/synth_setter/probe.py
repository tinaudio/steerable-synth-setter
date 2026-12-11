"""Render a handful of validation predictions off the training loop and score how they sound.

``val/param_mse`` says nothing about how a prediction *sounds*, and rendering the whole
split through Surge is far too slow to sit in the validation loop. The probe stages the
first validation batch's leading samples under ``<probe_root>/step-<global_step>/``,
renders and scores them on a worker thread, and logs the result as ``val_audio/*`` at the
next validation. Every stage on that thread waits on a child process, so the training
step never contends for the GIL, shares no random state with a stage, and survives a
native crash in one.

A probe directory holds::

    step-<global_step>/
        predictions/   pred-0.pt, target-params-0.pt, sketch-targets-0.pt, sketch-meta.json
        audio/         sample_<i>/{pred.wav, target.wav, params.csv, sketch.npy}
        metrics/       metrics.csv, aggregated_metrics.csv, sketch_adherence.json
        mismatched/    the same three directories for rows re-sampled under another row's
                       sketch (sketch models only)

Typical usage::

    probe = build_val_audio_probe(probe_root=run_dir / "val_audio_probe", settings=render,
                                  num_samples=5)
    trainer = Trainer(callbacks=[probe])
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import torch
from lightning import Callback, LightningModule, Trainer

from synth_setter.audio_metrics import AGGREGATED_METRICS_FILENAME, load_aggregated_metrics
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
from synth_setter.utils import plain_cpu_tensor

log = logging.getLogger(__name__)

RENDER_MODULE = "synth_setter.render"
AUDIO_METRICS_MODULE = "synth_setter.audio_metrics"
_SKETCH_ADHERENCE_MODULE = "synth_setter.sketch_adherence"

# Stage budgets scale with sample count so a slow render host cannot spuriously trip them.
RENDER_TIMEOUT_OVERHEAD_SECONDS = 300.0
RENDER_TIMEOUT_PER_SAMPLE_SECONDS = 60.0
METRICS_TIMEOUT_OVERHEAD_SECONDS = 180.0
METRICS_TIMEOUT_PER_SAMPLE_SECONDS = 30.0

# Cap on the captured-stderr tail a failed stage surfaces in one log record.
_STDERR_TAIL_CHARS = 2000

MISMATCHED_DIRNAME = "mismatched"

# Sketch-aware probes log every metric twice: under the flat key, and under
# ``val_audio/<condition>/<measure>``, which separates which sketch the model was given
# from what is measured.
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

    Cost is modelled as a fixed ``overhead_seconds`` (import, model load) plus
    ``per_sample_seconds`` per item, the per-item term divided across ``workers`` that
    process items concurrently. Scaling the per-item term rather than fixing a flat ceiling
    keeps a larger set from tripping a spurious ``TimeoutExpired``; the constant term still
    fails a true startup hang fast at small ``num_samples``.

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
    # Integer ceil-division: exact for any size, unlike float math.ceil(a / b).
    batches = -(-num_samples // workers)
    return overhead_seconds + per_sample_seconds * batches


def render_argv(predictions_dir: Path, audio_dir: Path, settings: RenderConfig) -> list[str]:
    """Build the command line that renders a prediction directory in a child process.

    :param predictions_dir: Directory of staged prediction and target-parameter tensors.
    :param audio_dir: Destination for the per-sample audio directories.
    :param settings: Render settings forwarded to the child.
    :returns: Argv list for :func:`subprocess.run`.
    """
    return [
        sys.executable,
        "-m",
        RENDER_MODULE,
        str(predictions_dir),
        str(audio_dir),
        "--config",
        settings.model_dump_json(),
    ]


def audio_metrics_argv(audio_dir: Path, metrics_dir: Path, num_workers: int) -> list[str]:
    """Build the command line that scores rendered audio in a child process.

    :param audio_dir: Directory of per-sample ``pred.wav`` / ``target.wav`` pairs.
    :param metrics_dir: Destination for the metric CSVs.
    :param num_workers: Process-pool width of the metrics pass.
    :returns: Argv list for :func:`subprocess.run`.
    """
    return [
        sys.executable,
        "-m",
        AUDIO_METRICS_MODULE,
        str(audio_dir),
        str(metrics_dir),
        "-w",
        str(num_workers),
    ]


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


def _run_captured(argv: list[str], stage: str, timeout: float) -> None:  # noqa: DOC502
    """Run one probe stage with stderr captured for failure diagnosis.

    A failure's ``CalledProcessError``/``TimeoutExpired`` carries the child's stderr for the
    caller's warning; ``errors="replace"`` keeps invalid bytes from masking that diagnostic
    with a ``UnicodeDecodeError``. A successful stage's chatter goes to the debug log,
    tail-capped, so it is not silently discarded.

    :param argv: Stage command line.
    :param stage: Label naming the stage (``render`` / ``metrics`` / ``sketch``).
    :param timeout: Stage budget in seconds.
    :raises subprocess.CalledProcessError: on a non-zero stage exit.
    :raises subprocess.TimeoutExpired: when the stage exceeds ``timeout``.
    """
    result = subprocess.run(  # noqa: S603
        argv, check=True, stderr=subprocess.PIPE, text=True, errors="replace", timeout=timeout
    )
    if result.stderr:
        log.debug(
            "val audio probe: %s stderr tail\n%s", stage, result.stderr[-_STDERR_TAIL_CHARS:]
        )


def _staged_sample_count(probe_dir: Path) -> int:
    """Return the number of prediction rows staged in ``probe_dir``.

    :param probe_dir: Probe directory holding ``predictions/pred-0.pt``.
    :returns: Row count of the staged prediction tensor.
    """
    pred = torch.load(probe_dir / PREDICTIONS_DIRNAME / "pred-0.pt", weights_only=True)
    return int(pred.shape[0])


def _render_and_score(  # noqa: DOC502 — raised by the subprocess.run calls
    probe_dir: Path, step: int, settings: RenderConfig, num_workers: int
) -> dict[str, float]:
    """Render one staged probe directory and score its audio and sketch adherence.

    :param probe_dir: Directory holding ``predictions/``; ``audio/`` and ``metrics/`` are
        written beside it.
    :param step: Training step, for log lines.
    :param settings: Render settings forwarded to the render stage.
    :param num_workers: Process-pool width of the metrics pass.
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
        render_argv(predictions_dir, audio_dir, settings),
        "render",
        # The target is rendered too, which doubles the renderer work per sample.
        timeout=scaled_timeout(
            n_samples * 2,
            overhead_seconds=RENDER_TIMEOUT_OVERHEAD_SECONDS,
            per_sample_seconds=RENDER_TIMEOUT_PER_SAMPLE_SECONDS,
        ),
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
    )
    scored = load_aggregated_metrics(metrics_dir / AGGREGATED_METRICS_FILENAME)
    if (predictions_dir / SKETCH_TARGETS_FILENAME).is_file():
        # A child process, not this thread: loading and running the pitch model draws from
        # torch's global generator, which the training loop seeds its data loaders from.
        _run_captured(
            [sys.executable, "-m", _SKETCH_ADHERENCE_MODULE, str(probe_dir)],
            "sketch",
            timeout=scaled_timeout(
                n_samples,
                overhead_seconds=METRICS_TIMEOUT_OVERHEAD_SECONDS,
                per_sample_seconds=METRICS_TIMEOUT_PER_SAMPLE_SECONDS,
            ),
        )
        scored.update(load_sketch_adherence(probe_dir))
    return scored


def run_audio_probe(  # noqa: DOC502 — raised by the subprocess.run calls
    probe_dir: Path,
    step: int,
    *,
    settings: RenderConfig,
    num_workers: int = 2,
) -> dict[str, float]:
    """Render the staged predictions, score them, and return the metrics.

    :param probe_dir: Directory holding a ``predictions/`` subdir in ``PredictionWriter``
        layout; ``audio/`` and ``metrics/`` are written beside it.
    :param step: Training ``global_step`` the predictions were staged at.
    :param settings: Render settings forwarded to the render stage.
    :param num_workers: Process-pool width of the metrics pass.
    :returns: ``{"val_audio/<metric>_<stat>": value}`` for the rendered samples, plus
        ``val_audio/sketch_*`` adherence when sketch targets were staged and
        ``val_audio/mismatched_*`` for a staged mismatched-sketch probe; sketch-aware probes
        repeat every value under the ``val_audio/<condition>/<measure>`` keys of
        :func:`probe_metric_keys`.
    :raises subprocess.CalledProcessError: propagated from a non-zero stage exit.
    :raises subprocess.TimeoutExpired: propagated when a stage exceeds its budget.
    :raises FileNotFoundError: when the metrics stage exits 0 without writing its CSV.
    :raises ValueError: when the metrics CSV is missing a required stat column.
    """
    sketch_aware = (probe_dir / PREDICTIONS_DIRNAME / SKETCH_TARGETS_FILENAME).is_file()
    metrics: dict[str, float] = {}
    for condition in _CONDITION_NAMESPACES:
        condition_dir = probe_dir / condition
        if not (condition_dir / PREDICTIONS_DIRNAME).is_dir():
            continue
        scored = _render_and_score(condition_dir, step, settings, num_workers)
        for name, value in scored.items():
            for key in probe_metric_keys(condition, name, sketch_aware=sketch_aware):
                metrics[key] = value
    return metrics


def _stderr_tail(exc: BaseException) -> str:
    """Return the trailing stderr a subprocess error carries.

    That tail is the child traceback that makes a probe failure diagnosable from the run
    log.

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


class ValAudioProbe(Callback):
    """Render a fixed handful of validation predictions off-loop and log audio metrics.

    Stages the first val batch's leading ``num_samples`` samples, hands them to ``probe_fn``
    on a single worker thread, and logs the resulting metrics at the *next* validation, so
    the training step never waits on a render.

    At most one probe is in flight: when rendering is slower than the validation cadence,
    epochs are skipped rather than queued, which bounds the backlog to zero. A probe
    failure is logged and swallowed: a qualitative signal must never take a training run
    down with it.
    """

    def __init__(
        self,
        *,
        probe_root: str | Path,
        probe_fn: Callable[[Path, int], dict[str, float]],
        sample_rate: int,
        num_samples: int = 5,
    ) -> None:
        """Initialize the probe.

        :param probe_root: Directory each ``step-<global_step>/`` probe is staged under.
        :param probe_fn: Called on a worker thread with the staged probe dir and the
            originating ``global_step``; returns the fully-namespaced metrics to log
            verbatim (e.g. ``{"val_audio/mss_mean": ...}``). Exceptions it raises are
            logged as warnings at the next harvest and never crash the fit loop.
        :param sample_rate: Render sample rate, staged so sketch adherence can be scored on
            the rendered predictions.
        :param num_samples: Upper bound on samples taken from the first val batch.
        """
        super().__init__()
        self.probe_root = Path(probe_root)
        self.num_samples = num_samples
        self.sample_rate = sample_rate
        self._probe_fn = probe_fn
        self._pool: ThreadPoolExecutor | None = None
        self._future: Future[dict[str, float]] | None = None
        self._future_step: int | None = None
        self._staged: tuple[Path, int] | None = None

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor | None],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Stage the first val batch's leading samples in ``PredictionWriter`` layout.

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
        predictions_dir.mkdir(parents=True, exist_ok=True)
        limit = self.num_samples
        # No target-audio tensor: validation batches carry none, so the probe re-renders
        # the target from its params.
        for name, tensor in (
            ("pred", outputs["preds"]),
            ("target-params", params),
        ):
            torch.save(plain_cpu_tensor(tensor[:limit]), predictions_dir / f"{name}-0.pt")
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
        self._staged = (probe_dir, trainer.global_step)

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

        Each row keeps its own audio conditioning but receives ``sketch`` in place of its
        stored one (the next row's), so the rendered result shows whether the sketch steers
        the parameters against the audio. Skipped with fewer than two rows; a sampling failure
        is logged and leaves the main probe intact.

        :param sub_dir: Directory of the sub-probe, under the step's probe directory.
        :param pl_module: Module providing ``sample_batch`` and its validation settings.
        :param batch: Full validation batch the rows came from.
        :param params: Target parameters of the staged rows.
        :param sketch: Sketch controls to condition each staged row on.
        :param sources: Where each row's sketch came from, one string per row, staged so
            the probe directory can name it beside the render.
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
        # A local generator: a draw from the global one would shift every later draw of
        # the training run.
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
        predictions_dir.mkdir(parents=True, exist_ok=True)
        torch.save(plain_cpu_tensor(preds), predictions_dir / "pred-0.pt")
        torch.save(plain_cpu_tensor(params), predictions_dir / "target-params-0.pt")
        self._stage_sketch(predictions_dir, pl_module, sketch)
        (predictions_dir / SKETCH_SOURCES_FILENAME).write_text(json.dumps(sources))

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Log a finished probe's metrics, then launch one for the samples just staged.

        :param trainer: Unused; present for the Lightning hook signature.
        :param pl_module: Receives the harvested metrics via ``log_dict``.
        """
        self._harvest(pl_module)
        self._launch()

    def teardown(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Stop accepting new probes; the in-flight one is left to finish.

        Deliberately no ``cancel_futures``: at most one probe exists, and its child
        processes block interpreter exit until they complete (bounded by their scaled
        timeouts), so the final probe's renders and metrics are still written.

        :param trainer: Unused; present for the Lightning hook signature.
        :param pl_module: Unused; present for the Lightning hook signature.
        :param stage: Unused; present for the Lightning hook signature.
        """
        if self._pool is not None:
            self._pool.shutdown(wait=False)

    def _harvest(self, pl_module: LightningModule) -> None:
        """Log the in-flight probe's metrics if it has finished; no-op while it runs.

        :param pl_module: Receives the harvested metrics via ``log_dict``.
        """
        if self._future is None or not self._future.done():
            return
        future, step = self._future, self._future_step
        self._future, self._future_step = None, None
        try:
            metrics = future.result()
        except Exception as exc:
            tail = _stderr_tail(exc)
            log.warning(
                "val audio probe at step %s failed: %s; skipping its metrics.%s",
                step,
                exc,
                f"\nstderr tail:\n{tail}" if tail else "",
            )
            return
        if not metrics:
            return
        pl_module.log_dict(
            {**metrics, "val_audio/probe_step": float(step)},
            on_step=False,
            on_epoch=True,
            rank_zero_only=True,
        )

    def _launch(self) -> None:
        """Submit the staged probe, or discard it while an earlier probe is still running."""
        if self._staged is None:
            return
        probe_dir, step = self._staged
        self._staged = None
        if self._future is not None:
            log.info(
                "val audio probe from step %s still running; skipping the step-%s probe.",
                self._future_step,
                step,
            )
            shutil.rmtree(probe_dir, ignore_errors=True)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="val-audio-probe")
        self._future = self._pool.submit(self._probe_fn, probe_dir, step)
        self._future_step = step


def build_val_audio_probe(
    *, probe_root: Path, settings: RenderConfig, num_samples: int
) -> ValAudioProbe:
    """Build the probe callback that renders and scores with ``settings``.

    :param probe_root: Directory each ``step-<global_step>/`` probe is written under.
    :param settings: Render settings of the probe's renders.
    :param num_samples: Upper bound on samples taken from the first val batch.
    :returns: The callback to hand to the trainer.
    """
    return ValAudioProbe(
        probe_root=probe_root,
        probe_fn=partial(run_audio_probe, settings=settings),
        sample_rate=settings.sample_rate,
        num_samples=num_samples,
    )
