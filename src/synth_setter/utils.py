"""Plumbing shared by the train and eval entrypoints: Hydra glue, loggers, callbacks."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal

import hydra
import torch
from beartype import beartype
from jaxtyping import _config as jaxtyping_config
from jaxtyping import jaxtyped
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.callbacks import BasePredictionWriter, ModelCheckpoint
from lightning.pytorch.loggers import Logger
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.types import STEP_OUTPUT
from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import DictConfig, OmegaConf

from synth_setter.data import CONTROL_PARAMS_FIELD, REFERENCE_SKETCH_FIELD
from synth_setter.sketch import SKETCH_CTRL_FIELD
from synth_setter.synths import resolve_param_spec

log = logging.getLogger(__name__)

# The full repository's scheduler class, named by its checkpoints' pickled hyperparameters.
ResumeAwareCosineAnnealingLR = torch.optim.lr_scheduler.CosineAnnealingLR

_HF_SCHEME: Final = "hf://"
_JAXTYPING_FLAG: Final = "jaxtyping_disable"
_JAXTYPING_EXPLICIT_FLAG: Final = "_synth_setter_explicit_jaxtyping_disable"
# Top-level config keys sent to the loggers as hyperparameters.
_LOGGED_CONFIG_KEYS: Final = (
    "callbacks",
    "ckpt_path",
    "datamodule",
    "model",
    "seed",
    "tags",
    "task_name",
    "trainer",
)


def local_file(path: str | os.PathLike[str]) -> str:
    """Return a local path for a file named by a local path or a Hugging Face URI.

    A URI is ``hf://<repo_id>[@<revision>]/<file>``, as ``huggingface_hub.HfFileSystem``
    reads it; the file is downloaded into the Hugging Face hub cache once.

    :param path: Local path or ``hf://`` URI.
    :returns: ``path`` itself when local, else the cached file.
    :raises ValueError: The URI names something other than a repository file.
    """
    name = os.fspath(path)
    if not name.startswith(_HF_SCHEME):
        return name
    # Imported here: local paths need no network client.
    from huggingface_hub import HfFileSystem, hf_hub_download
    from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath

    resolved = HfFileSystem().resolve_path(name)
    if not isinstance(resolved, HfFileSystemResolvedRepositoryPath):
        raise ValueError(f"{name} does not name a file in a repository")
    return hf_hub_download(
        resolved.repo_id,
        resolved.path_in_repo,
        repo_type=resolved.repo_type,
        revision=resolved.revision,
    )


def register_resolvers() -> None:
    """Register the OmegaConf resolvers the configs use; safe to call repeatedly."""
    if not OmegaConf.has_resolver("mul"):
        OmegaConf.register_new_resolver("mul", lambda x, y: x * y)
    if not OmegaConf.has_resolver("param_width"):
        OmegaConf.register_new_resolver(
            "param_width", lambda name: resolve_param_spec(name).encoded_width
        )


@jaxtyped(typechecker=beartype)
def install_dynamo_typecheck_bypass() -> None:
    """Make jaxtyping's disable switch read ``True`` while Dynamo traces.

    Dynamo re-executes a traced frame without unwinding ``jaxtyped``'s memo stack, so checks
    during tracing reject valid arguments. Eager execution keeps full type checking.
    Idempotent; an explicit ``JAXTYPING_DISABLE`` setting still applies.

    :raises RuntimeError: If jaxtyping no longer stores the switch on its config instance.
    """
    config = jaxtyping_config.config
    config_type = type(config)
    if isinstance(vars(config_type).get(_JAXTYPING_FLAG), property):
        return
    if _JAXTYPING_FLAG not in vars(config):
        raise RuntimeError(
            f"jaxtyping no longer stores {_JAXTYPING_FLAG!r} on its config instance, so the "
            "Dynamo type-check bypass cannot be installed"
        )

    setattr(config, _JAXTYPING_EXPLICIT_FLAG, vars(config).pop(_JAXTYPING_FLAG))
    setattr(
        config_type,
        _JAXTYPING_FLAG,
        property(
            lambda self: torch.compiler.is_compiling() or getattr(self, _JAXTYPING_EXPLICIT_FLAG),
            lambda self, value: setattr(self, _JAXTYPING_EXPLICIT_FLAG, value),
        ),
    )


def instantiate_callbacks(callbacks_cfg: DictConfig | None) -> list[Callback]:
    """Instantiate every entry of the ``callbacks`` config that names a ``_target_``.

    :param callbacks_cfg: Mapping of callback name to Hydra node; null entries are skipped.
    :returns: Instantiated callbacks in config order.
    """
    callbacks: list[Callback] = []
    for node in (callbacks_cfg or {}).values():
        if isinstance(node, DictConfig) and "_target_" in node:
            log.info(f"Instantiating callback <{node._target_}>")
            callbacks.append(hydra.utils.instantiate(node))
    return callbacks


def instantiate_loggers(logger_cfg: DictConfig | None) -> list[Logger]:
    """Instantiate every entry of the ``logger`` config that names a ``_target_``.

    :param logger_cfg: Mapping of logger name to Hydra node; null entries are skipped.
    :returns: Instantiated loggers in config order.
    """
    loggers: list[Logger] = []
    for node in (logger_cfg or {}).values():
        if isinstance(node, DictConfig) and "_target_" in node:
            log.info(f"Instantiating logger <{node._target_}>")
            loggers.append(hydra.utils.instantiate(node))
    return loggers


def close_loggers() -> None:
    """Finish an open W&B run so a failed job does not leave it marked running."""
    import wandb

    if wandb.run:
        log.info("Closing wandb!")
        wandb.finish()


@rank_zero_only
def log_hyperparameters(cfg: DictConfig, model: LightningModule, trainer: Trainer) -> None:
    """Send the resolved config and model parameter counts to every logger.

    :param cfg: Composed run config.
    :param model: Model whose parameters are counted.
    :param trainer: Trainer holding the loggers.
    """
    if not trainer.logger:
        log.warning("Logger not found! Skipping hyperparameter logging...")
        return
    hparams: dict[str, Any] = {}
    for key in _LOGGED_CONFIG_KEYS:
        value = cfg.get(key)
        hparams[key] = (
            OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
        )
    hparams["model/params/total"] = sum(p.numel() for p in model.parameters())
    hparams["model/params/trainable"] = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    hparams["model/params/non_trainable"] = sum(
        p.numel() for p in model.parameters() if not p.requires_grad
    )
    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)


class ValidationAlignedModelCheckpoint(ModelCheckpoint):
    """Align monitored weights with validation while preserving recovery cadence.

    Stock ``ModelCheckpoint`` at a step cadence ranks top-k with the PREVIOUS validation's
    metric. This writes ``last.ckpt`` at the step cadence and defers top-k to the next
    validation. Requires a ``monitor``, a positive ``every_n_train_steps`` and
    ``save_last: true``.
    """

    # Lightning has no public split-save API; lockfile upgrades must re-check these hooks.

    @property
    def state_key(self) -> str:
        """Preserve compatibility with checkpoints written by ModelCheckpoint.

        :returns: Lightning callback-state key used by the base checkpoint class.
        """
        fields = {
            "monitor": self.monitor,
            "mode": self.mode,
            "every_n_train_steps": self._every_n_train_steps,
            "every_n_epochs": self._every_n_epochs,
            "train_time_interval": self._train_time_interval,
        }
        return f"{ModelCheckpoint.__qualname__}{fields!r}"

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Separate recovery saves from monitored top-k selection at step cadence.

        :param trainer: Supplies checkpoint cadence and loop state.
        :param pl_module: Ignored Lightning hook module.
        :param outputs: Ignored Lightning hook payload.
        :param batch: Ignored Lightning hook payload.
        :param batch_idx: Ignored Lightning hook payload.
        """
        if self._should_skip_saving_checkpoint(trainer):
            return
        if trainer.global_step % self._every_n_train_steps != 0:
            return
        self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))
        self._defer_save_until_validation = True

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Rank monitored weights using the metric from this validation event.

        :param trainer: Supplies fresh validation metrics and loop state.
        :param pl_module: Unused Lightning hook module.
        """
        if (
            getattr(trainer, "fast_dev_run", False)
            or trainer.state.fn != TrainerFn.FITTING
            or trainer.sanity_checking
        ):
            return
        if not self._defer_save_until_validation:
            return
        self._save_topk_checkpoint(trainer, self._monitor_candidates(trainer))
        self._defer_save_until_validation = False


def plain_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Detach an artifact tensor, move it to CPU, and erase tensor subclasses.

    :param tensor: Callback output to make safe for weights-only serialization.
    :returns: Exact base :class:`torch.Tensor` value on CPU.
    """
    return tensor.detach().to(device="cpu", copy=True).as_subclass(torch.Tensor)


class PredictionWriter(BasePredictionWriter):
    """Save each prediction batch with its target audio and parameters."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        write_interval: Literal["batch", "epoch", "batch_and_epoch"],
    ) -> None:
        """Create the output directory.

        :param output_dir: Directory receiving prediction tensors.
        :param write_interval: Lightning prediction-writer callback interval.
        """
        super().__init__(write_interval)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def write_on_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        prediction: tuple[torch.Tensor, Mapping[str, torch.Tensor]],
        batch_indices: Sequence[int] | None,
        batch: object,
        batch_idx: int,
        dataloader_idx: int,
    ) -> None:
        """Write ``pred-N.pt``, ``target-params-N.pt`` and, given audio, ``target-audio-N.pt``.

        A batch with a sketch also gets ``sketch-N.pt``, the sketch it was conditioned on; one
        whose sketch came from control rows also gets ``reference-sketch-N.pt`` and
        ``control-params-N.pt``.

        :param trainer: Ignored Lightning hook argument.
        :param pl_module: Ignored Lightning hook argument.
        :param prediction: ``predict_step`` output: sampled parameters and the batch.
        :param batch_indices: Ignored Lightning hook argument.
        :param batch: Ignored; the batch travels inside ``prediction``.
        :param batch_idx: Zero-based batch index naming the files.
        :param dataloader_idx: Ignored Lightning hook argument.
        """
        prediction_tensor, persisted_batch = prediction
        for name, tensor in (
            ("pred", prediction_tensor),
            ("target-audio", persisted_batch.get("audio")),
            ("target-params", persisted_batch["params"]),
            ("sketch", persisted_batch.get(SKETCH_CTRL_FIELD)),
            ("reference-sketch", persisted_batch.get(REFERENCE_SKETCH_FIELD)),
            ("control-params", persisted_batch.get(CONTROL_PARAMS_FIELD)),
        ):
            if tensor is None:
                continue
            torch.save(
                plain_cpu_tensor(tensor), os.path.join(self.output_dir, f"{name}-{batch_idx}.pt")
            )
