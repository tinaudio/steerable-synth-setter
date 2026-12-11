"""TorchMetrics-based audio and parameter-space distance metrics."""

import re
from collections import defaultdict
from typing import TYPE_CHECKING

import torch
from scipy.optimize import linear_sum_assignment
from torchmetrics import Metric

if TYPE_CHECKING:
    from synth_setter.params import (
        DiscreteLiteralParameter,
        ParamSpec,
    )


_NUMBER_GROUP_PATTERN = re.compile(r"[\s_.-]*\d+[\s_.-]*")


_DIGIT_RUN_PATTERN = re.compile(r"\d+")


def _scalar_midi_pitch_field(
    param_spec: "ParamSpec",
) -> tuple["DiscreteLiteralParameter", slice] | None:
    from synth_setter.params import DiscreteLiteralParameter

    pitch_fields = [
        (parameter, span)
        for parameter, span in param_spec.encoded_slices()
        if parameter.name == "pitch" and isinstance(parameter, DiscreteLiteralParameter)
    ]
    return pitch_fields[0] if len(pitch_fields) == 1 else None


def midi_pitch_residuals(
    predicted: torch.Tensor,
    target: torch.Tensor,
    param_spec: "ParamSpec",
) -> dict[str, torch.Tensor]:
    """Return signed continuous and quantized MIDI residuals in semitones.

    :param predicted: Model-space parameter vectors shaped ``(batch, num_params)``.
    :param target: Ground-truth model-space vectors with the same shape.
    :param param_spec: Spec containing one scalar discrete parameter named ``pitch``.
    :returns: Per-row predicted-minus-target residuals for each decoding policy.
    :raises ValueError: Tensor shapes mismatch or the spec lacks one scalar discrete pitch.
    """
    if predicted.ndim != 2 or predicted.shape != target.shape:
        raise ValueError(
            f"expected matching 2-D shapes, got {tuple(predicted.shape)} and {tuple(target.shape)}"
        )
    if predicted.shape[1] != param_spec.encoded_width:
        raise ValueError(
            f"expected ParamSpec width {param_spec.encoded_width}, got {predicted.shape[1]}"
        )

    pitch_field = _scalar_midi_pitch_field(param_spec)
    if pitch_field is None:
        raise ValueError("expected a unique scalar discrete pitch parameter")

    pitch, span = pitch_field
    calculation_device = (
        torch.device("cpu") if predicted.device.type == "mps" else predicted.device
    )
    predicted_model = predicted[:, span].squeeze(1).to(calculation_device).to(torch.float64)
    target_model = target[:, span].squeeze(1).to(calculation_device).to(torch.float64)
    predicted_encoded = ((predicted_model + 1) / 2).clamp(0, 1)
    target_encoded = (target_model + 1) / 2
    pitch_span = pitch.max - pitch.min
    predicted_midi = pitch.min + predicted_encoded * pitch_span
    target_midi = torch.floor(pitch.min + target_encoded * pitch_span + 0.5)
    return {
        "continuous": (predicted_midi - target_midi).to(predicted),
        "floor": (torch.floor(predicted_midi) - target_midi).to(predicted),
        "nearest": (torch.floor(predicted_midi + 0.5) - target_midi).to(predicted),
    }


def _number_groups(
    param_spec: "ParamSpec",
) -> tuple[tuple[str, tuple[tuple[int, ...], ...]], ...]:
    groups: defaultdict[tuple[str, int], list[tuple[str, tuple[int, ...]]]] = defaultdict(list)
    for param, span in param_spec.encoded_slices():
        group_key = (_NUMBER_GROUP_PATTERN.sub("#", param.name), len(param))
        groups[group_key].append((param.name, tuple(range(span.start, span.stop))))

    labelled_groups = [
        (
            names_and_spans[0][0]
            if len(names_and_spans) == 1
            else _DIGIT_RUN_PATTERN.sub("N", names_and_spans[0][0]),
            tuple(name for name, _ in names_and_spans),
            tuple(span for _, span in names_and_spans),
        )
        for names_and_spans in groups.values()
    ]
    label_counts = defaultdict(int)
    for label, _, _ in labelled_groups:
        label_counts[label] += 1
    return tuple(
        (
            label if label_counts[label] == 1 else f"{label}__members_{'-'.join(names)}",
            spans,
        )
        for label, names, spans in labelled_groups
    )


def number_group_optimal_assignment_per_param_mse(
    predicted: torch.Tensor,
    target: torch.Tensor,
    param_spec: "ParamSpec",
) -> torch.Tensor:
    """Return per-coordinate MSE after optimal assignment within numbered families.

    :param predicted: Parameter vectors, shape ``(batch, num_params)``.
    :param target: Ground-truth vectors, same shape as ``predicted``.
    :param param_spec: Parameter names and encoded spans defining eligible assignments.
    :returns: Per-coordinate mean squared error, shape ``(num_params,)``.
    :raises ValueError: If tensor shapes or the ParamSpec width do not match.
    """
    if predicted.ndim != 2 or predicted.shape != target.shape:
        raise ValueError(
            f"expected matching 2-D shapes, got {tuple(predicted.shape)} and {tuple(target.shape)}"
        )
    if predicted.shape[1] != param_spec.encoded_width:
        raise ValueError(
            f"expected ParamSpec width {param_spec.encoded_width}, got {predicted.shape[1]}"
        )

    per_target_errors = torch.empty_like(predicted, dtype=torch.float32)
    for _, group in _number_groups(param_spec):
        block_indices = [torch.tensor(block, device=predicted.device) for block in group]
        predicted_blocks = torch.stack([predicted[:, block] for block in block_indices], dim=1)
        target_blocks = torch.stack([target[:, block] for block in block_indices], dim=1)
        if predicted_blocks.shape[-1] == 1:
            sorted_predicted = predicted_blocks.squeeze(-1).sort(dim=1, stable=True).values.float()
            sorted_target, target_indices = target_blocks.squeeze(-1).sort(dim=1, stable=True)
            sorted_errors = (sorted_predicted - sorted_target.float()).square()
            target_errors = torch.empty_like(sorted_errors).scatter(
                1, target_indices, sorted_errors
            )
            per_target_errors[:, torch.cat(block_indices)] = target_errors
            continue

        costs = (
            (predicted_blocks.unsqueeze(2) - target_blocks.unsqueeze(1))
            .float()
            .square()
            .sum(dim=-1)
        )
        for sample_index, sample_costs in enumerate(costs.detach().cpu()):
            predicted_indices, target_indices = linear_sum_assignment(sample_costs)
            for predicted_index, target_index in zip(
                predicted_indices, target_indices, strict=True
            ):
                errors = (
                    predicted_blocks[sample_index, predicted_index].float()
                    - target_blocks[sample_index, target_index].float()
                ).square()
                per_target_errors[sample_index, block_indices[target_index]] = errors
    return per_target_errors.mean(dim=0)


def best_swap_per_param_mse(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return best-swap MSE attributed to each target parameter dimension.

    :param predicted: Parameter vectors, shape ``(batch, num_params)``.
    :param target: Ground-truth vectors, same shape as ``predicted``.
    :returns: Per-target-dimension mean squared error, shape ``(num_params,)``.
    :raises ValueError: If shapes differ or inputs are not 2-D.
    """
    if predicted.ndim != 2 or predicted.shape != target.shape:
        raise ValueError(
            f"expected matching 2-D shapes, got {tuple(predicted.shape)} and {tuple(target.shape)}"
        )

    sorted_predicted = predicted.sort(dim=1, stable=True).values.float()
    sorted_target, target_indices = target.sort(dim=1, stable=True)
    sorted_errors = (sorted_predicted - sorted_target.float()).square()
    per_target_errors = torch.empty_like(sorted_errors).scatter(1, target_indices, sorted_errors)
    return per_target_errors.mean(dim=0)


class NumberGroupOptimalAssignmentParamMSE(Metric):
    """MSE after optimal assignment within number-collapsed parameter-name groups."""

    def __init__(self, param_spec: "ParamSpec") -> None:
        """Register accumulators and the ParamSpec defining eligible assignments.

        :param param_spec: Parameter names and encoded spans defining eligible assignments.
        """
        super().__init__()
        self.param_spec = param_spec
        self.add_state("sum_squared_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("element_count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, predicted: torch.Tensor, target: torch.Tensor) -> None:
        """Accumulate number-group optimal-assignment squared errors.

        :param predicted: Parameter vectors, shape ``(batch, num_params)``.
        :param target: Ground-truth vectors, same shape as ``predicted``.
        """
        per_param_mse = number_group_optimal_assignment_per_param_mse(
            predicted, target, self.param_spec
        )
        self.sum_squared_error = self.sum_squared_error + per_param_mse.sum() * predicted.shape[0]
        self.element_count = self.element_count + predicted.numel()

    def compute(self) -> torch.Tensor:
        """Return the accumulated mean constrained-assignment squared error.

        :returns: Scalar mean over every accumulated element.
        """
        return self.sum_squared_error / self.element_count


class BestSwapParamMSE(Metric):
    """MSE after the error-minimizing one-to-one swap of predicted and target scalars.

    The optimistic bracket to plain ``param_mse``: invariant to every permutation
    of parameter values — including sound-changing ones — so it is a floor, never
    a quality verdict. Read the pair as bounds: ``param_mse`` is pessimistic
    (penalizes sound-equivalent reorderings), this metric is optimistic (credits
    non-equivalent ones); a widening gap over training tracks the model producing
    right values in different arrangements. For squared error the optimal scalar
    matching is sort-both-and-compare (rearrangement inequality), so no explicit
    assignment is solved.
    """

    def __init__(self) -> None:
        """Register the squared-error accumulator states."""
        super().__init__()
        self.add_state("sum_squared_error", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("element_count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, predicted: torch.Tensor, target: torch.Tensor) -> None:
        """Accumulate per-sample sorted-match squared errors.

        :param predicted: Parameter vectors, shape ``(batch, num_params)``.
        :param target: Ground-truth vectors, same shape as ``predicted``.
        """
        per_param_mse = best_swap_per_param_mse(predicted, target)
        self.sum_squared_error = self.sum_squared_error + per_param_mse.sum() * predicted.shape[0]
        self.element_count = self.element_count + predicted.numel()

    def compute(self) -> torch.Tensor:
        """Return the accumulated mean squared error under optimal swapping.

        :returns: Scalar mean over every accumulated element.
        """
        return self.sum_squared_error / self.element_count
