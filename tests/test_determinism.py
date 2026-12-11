"""The same seed gives the same run; a different seed does not."""

from collections.abc import Callable
from pathlib import Path

import torch

from tests.conftest import read_metrics

_SHORT = ("trainer.max_steps=12", "trainer.min_steps=12", "trainer.val_check_interval=6")


def _weights(run_dir: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(
        run_dir / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False
    )
    return checkpoint["state_dict"]


def test_same_seed_reproduces_every_logged_value_and_weight(
    run_training: Callable[..., Path],
) -> None:
    first = run_training("sketch_mel", *_SHORT)
    second = run_training("sketch_mel", *_SHORT)

    assert read_metrics(first) == read_metrics(second)
    first_weights, second_weights = _weights(first), _weights(second)
    assert list(first_weights) == list(second_weights)
    assert all(torch.equal(first_weights[key], second_weights[key]) for key in first_weights)


def test_different_seed_changes_the_run(run_training: Callable[..., Path]) -> None:
    first = run_training("sketch_mel", *_SHORT)
    other = run_training("sketch_mel", *_SHORT, "seed=1")

    assert read_metrics(first)["train/loss_step"] != read_metrics(other)["train/loss_step"]
