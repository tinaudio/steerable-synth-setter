"""What the joint-sketch model logs is outside its objective and reads in stated units."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from synth_setter.model import (
    VALIDATION_SKETCH_TIMES,
    TrainStepOutputs,
)
from synth_setter.sketch import SKETCH_PITCH_BINS_PER_SEMITONE, SKETCH_PITCH_SLICE
from tests.conftest import read_metrics
from tests.test_joint_objective import _fixture_script, _native_joint_module

_BANDS = "train/sketch_pitch_transport_semitones"


def _recorded_batch() -> dict[str, torch.Tensor]:
    script = _fixture_script()
    batch = script.joint_batch(script.ROWS, script.BATCH_SEED)
    return {name: torch.from_numpy(value) for name, value in batch.items()}


def _train_step(
    monkeypatch: pytest.MonkeyPatch, *, logging: bool
) -> tuple[TrainStepOutputs, dict[str, torch.Tensor], torch.Tensor]:
    """Run the recorded training step and its backward pass from the recorded seed.

    :param monkeypatch: Pytest patcher.
    :param logging: Whether the step falls on the logging cadence.
    :returns: The step's outputs, every gradient, and the global generator's state after.
    """
    script = _fixture_script()
    model = _native_joint_module(script.CFG_DROPOUT_RATE)
    monkeypatch.setattr(model, "log_dict", lambda *_, **__: None)
    monkeypatch.setattr(model, "_is_trainer_logging_step", lambda: logging)
    torch.manual_seed(script.TORCH_SEED)
    outputs = model._train_step(_recorded_batch())
    (outputs.loss + outputs.penalty).backward()
    gradients = {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    return outputs, gradients, torch.get_rng_state()


def test_joint_train_step_on_a_logging_step_keeps_loss_gradients_and_generator_bit_identical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged, logged_gradients, logged_generator = _train_step(monkeypatch, logging=True)
    silent, silent_gradients, silent_generator = _train_step(monkeypatch, logging=False)

    assert logged.step_logs and not silent.step_logs
    assert torch.equal(logged.loss, silent.loss)
    assert logged_gradients.keys() == silent_gradients.keys() and logged_gradients
    assert all(
        torch.equal(logged_gradients[name], silent_gradients[name]) for name in logged_gradients
    )
    assert torch.equal(logged_generator, silent_generator)


def _shifted_pitch(sketch: torch.Tensor, semitones: int) -> torch.Tensor:
    shifted = sketch.clone()
    shifted[:, SKETCH_PITCH_SLICE] = sketch[:, SKETCH_PITCH_SLICE].roll(
        semitones * SKETCH_PITCH_BINS_PER_SEMITONE, dims=1
    )
    return shifted


def test_banded_pitch_transport_scores_each_row_in_its_time_band_in_semitones() -> None:
    model = _native_joint_module(0.0)
    assert model.sketch_tokens is not None
    target = torch.zeros(4, model.sketch_tokens.layout.num_controls, 32)
    target[:, SKETCH_PITCH_SLICE.start + 150] = 0.9
    # Rows: clean, dropped, early noised, late noised. Each is off by its own interval.
    times = torch.tensor([[1.0], [0.0], [0.3], [0.8]])
    estimate = torch.cat(
        [_shifted_pitch(target[row : row + 1], shift) for row, shift in enumerate((7, 4, 2, 1))]
    )

    logs = {
        name.removeprefix(f"{_BANDS}/"): float(value)
        for name, value in model._banded_pitch_transport(estimate, target, times).items()
    }

    # The uniform mass floor shortens each distance by a thousandth.
    assert logs == pytest.approx(
        {"t_00": 4.0, "t_00_50": 2.0, "t_50_100": 1.0, "t_below_100": 7 / 3}, rel=2e-3
    )


def test_validation_sketch_terms_are_seeded_and_leave_the_global_generator_alone() -> None:
    model = _native_joint_module(0.0).eval()
    batch = _recorded_batch()
    torch.manual_seed(0)
    before = torch.get_rng_state()

    first = model._validation_sketch_terms(batch, 3)
    second = model._validation_sketch_terms(batch, 3)

    assert torch.equal(torch.get_rng_state(), before)
    for one, other in zip(first[:2], second[:2], strict=True):
        assert one.keys() == other.keys()
        assert all(torch.equal(one[name], other[name]) for name in one)


def test_joint_experiment_smoke_training_logs_banded_and_fixed_time_pitch_measures(
    run_training: Callable[..., Path],
) -> None:
    metrics = read_metrics(run_training("joint_mel"))

    noised = [value for _, value in metrics[f"{_BANDS}/t_below_100"]]
    assert len(noised) > 100 and np.isfinite(noised).all() and min(noised) > 0
    assert {f"{_BANDS}/t_00", f"{_BANDS}/t_00_50", f"{_BANDS}/t_50_100"} <= metrics.keys()
    for time in VALIDATION_SKETCH_TIMES:
        at = f"t_{round(100 * time):02d}"
        for term in ("flow", "loudness", "centroid", "pitch", "mel"):
            assert np.isfinite(
                [value for _, value in metrics[f"val/sketch_{term}_loss/{at}"]]
            ).all()
        transport = [value for _, value in metrics[f"val/sketch_pitch_transport_semitones/{at}"]]
        accuracy = [value for _, value in metrics[f"val/sketch_pitch_rpa_50c/{at}"]]
        assert transport and min(transport) > 0
        assert accuracy and 0.0 <= min(accuracy) <= max(accuracy) <= 1.0
