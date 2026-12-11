"""Hydra entrypoint: instantiate the datamodule, model and trainer, then fit.

Typical usage::

    synth-setter-train experiment=sketch_mel datamodule.dataset_root=/data/surge-simple-2m
"""

import logging
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import hydra
import lightning as L
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf

from synth_setter.utils import (
    close_loggers,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    register_resolvers,
)

register_resolvers()

log = logging.getLogger(__name__)

_SHELL_SIGNAL_EXIT_OFFSET = 128


def _val_audio_probe(cfg: DictConfig) -> Callback | None:
    """Build the validation audio probe when it is enabled and validation runs.

    :param cfg: Train config carrying ``training.val_audio_probe`` and the ``render`` block.
    :returns: The probe callback, or ``None`` when disabled.
    :raises ValueError: The probe is enabled with validation off or a bad sample count.
    """
    if not OmegaConf.select(cfg, "training.val_audio_probe", default=False):
        return None
    # A validation-hooked probe wired into a validation-disabled run would silently
    # stage nothing forever.
    if OmegaConf.select(cfg, "trainer.limit_val_batches") == 0:
        raise ValueError(
            "training.val_audio_probe=true requires validation to run, but "
            "trainer.limit_val_batches is 0."
        )
    num_samples = OmegaConf.select(cfg, "training.val_audio_probe_samples", default=5)
    # bool is an int subclass, so `true` would otherwise pass as 1.
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError(
            f"training.val_audio_probe_samples must be a positive integer; got {num_samples!r}."
        )
    # Imported here so a probe-free run needs neither SurgePy nor the pitch model.
    from synth_setter.probe import build_val_audio_probe
    from synth_setter.render import RenderConfig

    return build_val_audio_probe(
        probe_root=Path(cfg.paths.output_dir) / "val_audio_probe",
        settings=RenderConfig.from_cfg(cfg.render),
        num_samples=num_samples,
    )


@contextmanager
def _completed_fit_survives_teardown(trainer: Trainer) -> Iterator[None]:
    """Keep a fit that reached its stopping condition from being failed by teardown.

    Tearing a persistent worker down can abort after the fit loop is already done.
    Lightning then resets the ``CombinedLoader``, and every later ``sized_len`` call
    raises ``Please call `iter(combined_loader)` first.``, which replaces the worker
    abort as the run's outcome. The training work is finished by then, so the failure is
    logged with its root cause and the run continues.

    :param trainer: Trainer whose ``fit`` the caller is about to run.
    :yields: Control to the wrapped ``fit`` call.
    :ytype: None
    :raises Exception: Re-raised unchanged when the fit loop had not finished.
    """
    try:
        yield
    except Exception as err:
        if not trainer.fit_loop.done:
            raise
        cause: BaseException = err
        while cause.__context__ is not None:
            cause = cause.__context__
        log.error(
            f"Training reached its stopping condition at step {trainer.global_step}, then "
            f"failed tearing the dataloaders down: {cause}. Keeping the completed fit."
        )


def train(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train the model; test-set evaluation belongs to the eval entrypoint.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple with metrics and dict with all instantiated objects.
    :raises SystemExit: With status 143 after Lightning handles SIGTERM during fit.
    """
    # Truthiness, not `is not None`: a seed of 0 leaves the run unseeded, as it always has.
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    callbacks: list[Callback] = instantiate_callbacks(cfg.get("callbacks"))
    probe = _val_audio_probe(cfg)
    if probe is not None:
        callbacks.append(probe)
    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }
    if logger:
        log_hyperparameters(cfg, model, trainer)

    if cfg.get("train"):
        log.info("Starting training!")
        try:
            with _completed_fit_survives_teardown(trainer):
                trainer.fit(
                    model=model,
                    datamodule=datamodule,
                    ckpt_path=cfg.get("ckpt_path"),
                    weights_only=False,
                )
        except SystemExit:
            if trainer.received_sigterm:
                raise SystemExit(_SHELL_SIGNAL_EXIT_OFFSET + signal.SIGTERM) from None
            raise

    return dict(trainer.callback_metrics), object_dict


@hydra.main(version_base="1.3", config_path="pkg://synth_setter.configs", config_name="train.yaml")
def main(cfg: DictConfig) -> None:
    """Run the training entrypoint.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    log.info(f"Resolved config:\n{OmegaConf.to_yaml(cfg, resolve=True)}")
    torch.set_float32_matmul_precision(cfg.float32_matmul_precision)
    try:
        train(cfg)
    finally:
        log.info(f"Output dir: {cfg.paths.output_dir}")
        close_loggers()


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
