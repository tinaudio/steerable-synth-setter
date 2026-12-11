"""Hydra entrypoint: evaluate a trained checkpoint on a datamodule's held-out splits.

``mode=test`` and ``mode=validate`` log parameter-error metrics. ``mode=predict`` writes
sampled parameters and can render and score them. Every mode writes
``<output_dir>/metrics/metrics.json``.
"""

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import hydra
import lightning as L
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf

from synth_setter.audio_metrics import AGGREGATED_METRICS_FILENAME, load_aggregated_metrics
from synth_setter.probe import (
    METRICS_TIMEOUT_OVERHEAD_SECONDS,
    METRICS_TIMEOUT_PER_SAMPLE_SECONDS,
    RENDER_TIMEOUT_OVERHEAD_SECONDS,
    RENDER_TIMEOUT_PER_SAMPLE_SECONDS,
    audio_metrics_argv,
    render_argv,
    scaled_timeout,
    single_thread_env,
)
from synth_setter.render import RenderConfig
from synth_setter.sketch import resolve_sketch_controls
from synth_setter.utils import (
    close_loggers,
    instantiate_callbacks,
    instantiate_loggers,
    local_file,
    log_hyperparameters,
    register_resolvers,
)

register_resolvers()

log = logging.getLogger(__name__)

_MODES = ("test", "validate", "predict")


def _run_predict_postprocessing(  # noqa: DOC502 — raised by the subprocess.run calls
    cfg: DictConfig, loggers: list[Logger]
) -> dict[str, float]:
    """Render the written predictions, compute audio metrics, and return their aggregates.

    A sketch model's metrics include each render's adherence to the sketch it was given.

    Both stages run as child processes, away from this process's initialised accelerator.

    :param cfg: Run config; ``paths.output_dir`` holds ``predictions/``, ``audio/`` and
        ``metrics/``.
    :param loggers: Loggers that receive the aggregated audio metrics.
    :returns: ``{"audio/<name>_<stat>": value}`` when ``evaluation.compute_metrics`` ran;
        empty otherwise.
    :raises ValueError: The expected input directory for a stage is missing.
    :raises subprocess.CalledProcessError: propagated from a non-zero stage exit.
    :raises subprocess.TimeoutExpired: propagated when a stage exceeds its budget.
    """
    output_dir = Path(cfg.paths.output_dir)
    predictions_dir = output_dir / "predictions"
    audio_dir = output_dir / "audio"
    metrics_dir = output_dir / "metrics"

    if cfg.evaluation.render_vst:
        if not predictions_dir.is_dir():
            raise ValueError(
                f"evaluation.render_vst=true expects predictions at {predictions_dir}; "
                "configure callbacks.prediction_writer so trainer.predict writes them."
            )
        args = render_argv(
            predictions_dir,
            audio_dir,
            RenderConfig.from_cfg(cfg.render),
            workers=cfg.evaluation.render_workers,
        )
        # Upper bound: each pred file holds at most one batch.
        n_render_samples = (
            sum(1 for path in predictions_dir.glob("pred-*.pt") if path.is_file())
            * cfg.datamodule.batch_size
        )
        log.info(f"Rendering predicted audio: {args}")
        subprocess.run(  # noqa: S603
            args,
            check=True,
            timeout=scaled_timeout(
                n_render_samples,
                overhead_seconds=RENDER_TIMEOUT_OVERHEAD_SECONDS,
                per_sample_seconds=RENDER_TIMEOUT_PER_SAMPLE_SECONDS,
            ),
        )

    if not cfg.evaluation.compute_metrics:
        return {}
    if not audio_dir.is_dir():
        raise ValueError(
            f"evaluation.compute_metrics=true expects rendered audio at {audio_dir}; "
            "enable evaluation.render_vst or point paths.output_dir at a directory "
            "containing an `audio/` subdirectory."
        )
    sketch = resolve_sketch_controls(cfg.model.get("sketch_controls"))
    args = audio_metrics_argv(
        audio_dir,
        metrics_dir,
        cfg.evaluation.num_workers,
        sketch.pitch_zero_threshold if sketch is not None else None,
    )
    # Upper bound: the metrics pass skips subdirs lacking both wavs.
    n_metric_samples = sum(1 for path in audio_dir.glob("*") if path.is_dir())
    log.info(f"Computing audio metrics: {args}")
    subprocess.run(  # noqa: S603
        args,
        check=True,
        timeout=scaled_timeout(
            n_metric_samples,
            workers=cfg.evaluation.num_workers,
            overhead_seconds=METRICS_TIMEOUT_OVERHEAD_SECONDS,
            per_sample_seconds=METRICS_TIMEOUT_PER_SAMPLE_SECONDS,
        ),
        env=single_thread_env(),
    )
    audio_metrics = {
        f"audio/{name}": value
        for name, value in load_aggregated_metrics(
            metrics_dir / AGGREGATED_METRICS_FILENAME
        ).items()
    }
    for logger in loggers:
        logger.log_metrics(audio_metrics)
        logger.save()
    return audio_metrics


def _dump_metric_dict(metric_dict: dict[str, Any], output_dir: Path) -> Path:
    """Serialize ``metric_dict`` to ``<output_dir>/metrics/metrics.json``; return the path.

    Tensors and arrays are written as floats and lists.

    :param metric_dict: Metrics to write.
    :param output_dir: Run output dir; the ``metrics/`` subdir is created if missing.
    :returns: Path to the written ``metrics.json``.
    """
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    serializable: dict[str, Any] = {}
    for key, value in metric_dict.items():
        if hasattr(value, "item") and not hasattr(value, "__len__"):
            serializable[key] = value.item()
        elif hasattr(value, "tolist"):
            serializable[key] = value.tolist()
        else:
            serializable[key] = value
    out_path = metrics_dir / "metrics.json"
    out_path.write_text(json.dumps(serializable, indent=2, sort_keys=True))
    return out_path


def evaluate(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate the given checkpoint in the configured mode.

    Unseeded when ``cfg.seed`` is null or 0: sampling noise then differs between runs.

    :param cfg: Hydra-composed config; ``ckpt_path`` is a Lightning checkpoint, local or
        an ``hf://`` URI.
    :return: ``(metric_dict, object_dict)``; ``metric_dict`` values are tensors (callback
        metrics) or floats (audio metrics).
    :raises ValueError: ``cfg.mode`` is not ``test``, ``validate`` or ``predict``.
    """
    mode = cfg.mode
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}; got {mode!r}")
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    callbacks: list[Callback] = instantiate_callbacks(cfg.get("callbacks"))
    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger, callbacks=callbacks)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
        "callbacks": callbacks,
    }
    if logger:
        log_hyperparameters(cfg, model, trainer)

    audio_metrics: dict[str, float] = {}
    ckpt_path = local_file(cfg.ckpt_path)
    if mode == "test":
        log.info("Starting testing!")
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)
    elif mode == "validate":
        log.info("Starting validating!")
        trainer.validate(
            model=model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False
        )
    else:
        log.info("Starting predicting!")
        trainer.predict(
            model=model,
            dataloaders=datamodule,
            ckpt_path=ckpt_path,
            return_predictions=False,
            weights_only=False,
        )
        # Every rank predicts, but post-processing shares one output dir.
        if trainer.is_global_zero:
            audio_metrics = _run_predict_postprocessing(cfg, logger)

    metric_dict: dict[str, Any] = dict(trainer.callback_metrics)
    metric_dict.update(audio_metrics)
    # All ranks share one output dir; concurrent writers would corrupt metrics.json.
    if trainer.is_global_zero:
        _dump_metric_dict(metric_dict, Path(cfg.paths.output_dir))

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="pkg://synth_setter.configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    """Run the evaluation entrypoint.

    :param cfg: Hydra-composed config.
    """
    # An explicit paths.output_dir override may name a directory Hydra did not create.
    Path(cfg.paths.output_dir).mkdir(parents=True, exist_ok=True)
    log.info(f"Resolved config:\n{OmegaConf.to_yaml(cfg, resolve=True)}")
    torch.set_float32_matmul_precision(cfg.float32_matmul_precision)
    try:
        evaluate(cfg)
    finally:
        log.info(f"Output dir: {cfg.paths.output_dir}")
        close_loggers()


if __name__ == "__main__":
    main()
