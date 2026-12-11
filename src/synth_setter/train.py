"""Hydra entrypoint: instantiate the datamodule, model and trainer, then fit.

Typical usage::

    synth-setter-train experiment=sketch_mel datamodule.dataset_root=/data/dataset
"""

import hashlib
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
    local_file,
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
    # With validation off the probe would silently never run.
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
        logged_audio_rows=int(
            OmegaConf.select(cfg, "training.val_audio_probe_logged_audio_rows", default=3)
        ),
        blocking=bool(OmegaConf.select(cfg, "training.val_audio_probe_blocking", default=False)),
    )


def _warm_start(model: LightningModule, cfg: DictConfig) -> None:
    """Copy a checkpoint's tensors under ``training.init_checkpoint_include`` into ``model``.

    Every other tensor keeps its fresh value; optimizer and loop state are not read.

    :param model: Freshly instantiated model.
    :param cfg: Train config carrying the ``training.init_checkpoint*`` settings.
    :raises ValueError: The settings are incomplete or combined with ``ckpt_path``, the digest
        differs, or a prefix matches no checkpoint tensor.
    :raises RuntimeError: The checkpoint and the model disagree on the keys under a prefix.
    """
    source = OmegaConf.select(cfg, "training.init_checkpoint")
    if source is None:
        return
    include = OmegaConf.select(cfg, "training.init_checkpoint_include")
    if not include:
        raise ValueError("training.init_checkpoint needs training.init_checkpoint_include")
    if cfg.get("ckpt_path"):
        raise ValueError("training.init_checkpoint cannot be combined with ckpt_path")
    path = local_file(source)
    expected = OmegaConf.select(cfg, "training.init_checkpoint_sha256")
    if expected is not None:
        sha256 = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                sha256.update(block)
        if sha256.hexdigest() != expected:
            raise ValueError(f"{source} has SHA-256 {sha256.hexdigest()}, expected {expected}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.on_load_checkpoint(checkpoint)
    loaded = checkpoint["state_dict"]
    fresh = model.state_dict()
    state = dict(fresh)
    coverage = []
    for prefix in include:
        group = {name: tensor for name, tensor in loaded.items() if name.startswith(prefix)}
        if not group:
            raise ValueError(
                f"training.init_checkpoint_include prefix {prefix!r} matches no tensor"
            )
        mismatch = group.keys() ^ {name for name in fresh if name.startswith(prefix)}
        if mismatch:
            raise RuntimeError(
                f"checkpoint and model disagree under {prefix!r}: {sorted(mismatch)}"
            )
        state.update(group)
        parameters = sum(tensor.numel() for tensor in group.values())
        coverage.append(f"{prefix}: {len(group)} tensors, {parameters:,} parameters")
    model.load_state_dict(state, strict=True)
    log.info(f"Warm start from {path} copies {'; '.join(coverage)}; every other tensor is fresh")


@contextmanager
def _completed_fit_survives_teardown(trainer: Trainer) -> Iterator[None]:
    """Keep a fit that reached its stopping condition from being failed by teardown.

    A persistent-worker teardown abort after the fit loop is done is logged with its root
    cause instead of failing the run.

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

    :param cfg: Hydra-composed config.
    :return: ``(callback metrics, instantiated objects)``.
    :raises SystemExit: With status 143 after Lightning handles SIGTERM during fit.
    """
    # Truthiness on purpose: seed 0 leaves the run unseeded.
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)
    _warm_start(model, cfg)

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
        ckpt_path = cfg.get("ckpt_path")
        try:
            with _completed_fit_survives_teardown(trainer):
                trainer.fit(
                    model=model,
                    datamodule=datamodule,
                    ckpt_path=None if ckpt_path is None else local_file(ckpt_path),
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

    :param cfg: Hydra-composed config.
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
