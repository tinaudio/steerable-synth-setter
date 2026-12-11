"""A short training run per path converges on the tiny dataset and writes a usable checkpoint."""

import math
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.utilities import grad_norm

from synth_setter import model as model_module
from synth_setter.model import VSTFlowMatchingModule
from synth_setter.networks import SketchControlTokens
from tests.conftest import PATHS, read_metrics

# Control channels each path's sketch tokenizer consumes; None means no sketch tokens at all.
SKETCH_CHANNELS = {"baseline": None, "sketch": 386, "sketch_mel": 514}


# Parameter error of a sample that ignores the target entirely: unit-variance noise against
# parameters uniform on [-1, 1] gives 1 + 1/3.
UNTRAINED_PARAM_MSE = 4 / 3


def _mean(series: list[tuple[int, float]]) -> float:
    return sum(value for _, value in series) / len(series)


@pytest.mark.parametrize("path", PATHS)
def test_training_reduces_loss_and_parameter_error(
    path: str, trained_runs: dict[str, Path]
) -> None:
    metrics = read_metrics(trained_runs[path])

    loss = metrics["train/loss_step"]
    assert len(loss) == 400
    assert _mean(loss[-20:]) < 0.8 * _mean(loss[:20])

    val = [value for _, value in metrics["val/param_mse"]]
    assert len(val) == 2
    assert all(math.isfinite(value) for value in val)
    assert val[-1] < 0.6 * UNTRAINED_PARAM_MSE


@pytest.mark.parametrize("path", PATHS)
def test_checkpoint_reloads_with_the_path_specific_sketch_tokenizer(
    path: str, trained_runs: dict[str, Path]
) -> None:
    checkpoints = trained_runs[path] / "checkpoints"
    assert (checkpoints / "last.ckpt").is_file()
    best = [p for p in checkpoints.glob("epoch_*.ckpt")]
    assert len(best) == 1

    module = VSTFlowMatchingModule.load_from_checkpoint(
        checkpoints / "last.ckpt", map_location="cpu", weights_only=False
    )

    channels = SKETCH_CHANNELS[path]
    tokens = module.sketch_tokens
    if channels is None:
        assert tokens is None
    else:
        assert isinstance(tokens, SketchControlTokens)
        assert tokens.layout.num_controls == channels
        # The sketch projections start at zero; training must have moved them.
        weights = [p for name, p in tokens.named_parameters() if name.startswith("projections.")]
        assert len(weights) == len(tokens.layout.group_names)
        assert all(bool(weight.abs().sum() > 0) for weight in weights)


def test_gradient_norms_are_computed_only_on_logging_steps(
    run_training: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def counting_grad_norm(module: torch.nn.Module, norm_type: float) -> dict[str, float]:
        nonlocal calls
        calls += 1
        return grad_norm(module, norm_type)

    monkeypatch.setattr(model_module, "grad_norm", counting_grad_norm)
    run_dir = run_training(
        "baseline",
        "trainer.log_every_n_steps=7",
        "trainer.min_steps=24",
        "trainer.max_steps=24",
        "trainer.val_check_interval=12",
    )

    logged = read_metrics(run_dir)["encoder/grad_2.0_norm_total"]
    assert [step for step, _ in logged] == [6, 13, 20]
    # One call each for the vector field and the encoder, on the three logging steps only.
    assert calls == 2 * len(logged)


def test_epoch_parameter_error_matches_the_epoch_loss(run_training: Callable[..., Path]) -> None:
    run_dir = run_training(
        "baseline", "trainer.min_steps=8", "trainer.max_steps=8", "trainer.val_check_interval=4"
    )
    metrics = read_metrics(run_dir)

    # The loss is the mean of the per-parameter velocity errors, so their epoch means agree.
    per_param = [value for _, value in metrics["train/weighted_velocity_mse"]]
    assert len(per_param) == 2
    assert per_param == pytest.approx([value for _, value in metrics["train/loss_epoch"]])


class PoisonOneGradient(Callback):
    """Write a NaN into one gradient entry after the third backward pass."""

    def on_after_backward(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Corrupt a single entry of the first gradient.

        :param trainer: Running trainer.
        :param pl_module: Module whose gradient is corrupted.
        """
        if trainer.global_step == 2:
            gradient = next(p.grad for p in pl_module.parameters() if p.grad is not None)
            gradient.view(-1)[0] = float("nan")


def test_training_with_one_non_finite_gradient_entry_rejects_the_step(
    run_training: Callable[..., Path],
) -> None:
    with pytest.raises(ValueError, match="non-finite gradients"):
        run_training(
            "baseline",
            "trainer.min_steps=6",
            "trainer.max_steps=6",
            "trainer.val_check_interval=6",
            f"+callbacks.poison._target_={__name__}.PoisonOneGradient",
        )
