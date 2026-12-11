"""Grouped transport loss over sketch controls on the stored ``(channels, frames)`` grid.

Each control group gets one term and the groups are averaged: loudness as transport along time
of its linear amplitude plus an L1 level term in stored units, centroid as a per-frame L1, pitch
as transport along the pitch axis of activations pooled inside non-overlapping tiles at weighted
scales, and every group after those three (the pooled mel) as an MSE. Every transport is a
one-dimensional Wasserstein-1 distance via cumulative sums. Inside the grouped loss each transport
is a fraction of its axis so the terms share the parameter loss's order of magnitude.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped

from synth_setter.sketch import (
    SKETCH_CENTROID_ROW,
    SKETCH_LOUDNESS_ROW,
    SKETCH_PITCH_BINS,
    SKETCH_PITCH_SLICE,
    SketchControlLayout,
)

_ROLL_SHAPE = "batch channels frames"
_CONTROLS_SHAPE = "batch controls frames"
_SCALAR = ""
# Stored loudness is ``(db - (-100)) / 180 * 2 - 1`` over the fixed ``[-100, 80]`` dB range.
_LOUDNESS_DB_SPAN: Final = 90.0
_LOUDNESS_DB_OFFSET: Final = -10.0
# Uniform floor as a fraction of the target row's mass: caps the gradient a near-empty
# prediction sends into the head.
_MASS_FLOOR_FRACTION: Final = 1e-3
# Lower bound for rows whose target carries no mass; masked out, but 0 / 0 would leak NaN.
_MASS_FLOOR: Final = 1e-12


@dataclass(frozen=True)
class SketchLossTerms:
    """Per-group sketch losses and their mean.

    .. attribute :: loudness
       Time transport of linear amplitude, as a fraction of the clip, plus the per-frame L1
       of the stored loudness.
    .. attribute :: centroid
       Per-frame L1 in stored units.
    .. attribute :: pitch
       Weighted pitch-axis transports as a fraction of the pitch range, plus the weighted time
       transport of the pitch mass as a fraction of the clip.
    .. attribute :: pitch_scales
       Pitch-axis transport per pooling window, as a fraction of the pitch range.
    .. attribute :: groups
       MSE in stored units over each group after the music three, keyed by group name.
    .. attribute :: total
       Mean of the three music terms and the extra group terms.
    """

    loudness: torch.Tensor
    centroid: torch.Tensor
    pitch: torch.Tensor
    pitch_scales: Mapping[int, torch.Tensor]
    groups: Mapping[str, torch.Tensor]
    total: torch.Tensor


@jaxtyped(typechecker=beartype)
def _loudness_amplitude(stored: Float[torch.Tensor, "*shape"]) -> Float[torch.Tensor, "*shape"]:
    """Undo the stored loudness affine, clamped to the storage range, as linear amplitude.

    :param stored: Loudness in the ``[-1, 1]`` storage convention.
    :returns: ``10 ** (dB / 20)``.
    """
    db = stored.clamp(-1.0, 1.0) * _LOUDNESS_DB_SPAN + _LOUDNESS_DB_OFFSET
    return torch.pow(10.0, db / 20.0)


@jaxtyped(typechecker=beartype)
def _distribution(
    mass: Float[torch.Tensor, "*lead axis"], floor: Float[torch.Tensor, "*lead 1"]
) -> Float[torch.Tensor, "*lead axis"]:
    """Normalise non-negative mass along the last axis with a uniform floor.

    :param mass: Mass whose last axis is the transport axis; negatives are clamped away.
    :param floor: Per-row mass added to every position before normalising.
    :returns: Rows summing to one.
    """
    floored = mass.clamp_min(0.0) + floor
    return floored / floored.sum(dim=-1, keepdim=True)


@jaxtyped(typechecker=beartype)
def _w1_last_axis(
    pred: Float[torch.Tensor, "*lead axis"],
    target: Float[torch.Tensor, "*lead axis"],
    spacing: float,
) -> Float[torch.Tensor, "*lead"]:
    """Wasserstein-1 between distributions on an evenly spaced last axis.

    :param pred: Predicted mass.
    :param target: Target mass, same shape.
    :param spacing: Ground distance between neighbouring positions.
    :returns: Distance per leading index.
    """
    floor = (target.sum(dim=-1, keepdim=True) * _MASS_FLOOR_FRACTION / target.shape[-1]).clamp_min(
        _MASS_FLOOR
    )
    cdf_gap = _distribution(pred, floor).cumsum(dim=-1) - _distribution(target, floor).cumsum(
        dim=-1
    )
    return cdf_gap.abs().sum(dim=-1) * spacing


@jaxtyped(typechecker=beartype)
def _windows(
    roll: Float[torch.Tensor, _ROLL_SHAPE], window: int
) -> Float[torch.Tensor, "batch tiles channels window"]:
    """Cut the roll into non-overlapping tiles of ``window`` frames, zero-padding the tail.

    :param roll: ``(batch, channels, frames)`` controls.
    :param window: Frames per tile, within ``[1, frames]``.
    :returns: ``(batch, tiles, channels, window)`` views.
    """
    frames = roll.shape[-1]
    padded = F.pad(roll, (0, -frames % window))
    return padded.unfold(-1, window, window).transpose(1, 2)


@jaxtyped(typechecker=beartype)
def _masked_mean(
    values: Float[torch.Tensor, "*lead"], mask: Bool[torch.Tensor, "*lead"]
) -> Float[torch.Tensor, _SCALAR]:
    """Average ``values`` where ``mask`` holds, or zero when nothing is selected.

    :param values: Loss values.
    :param mask: Same-shape selection.
    :returns: Scalar mean over the selected values.
    """
    if not bool(mask.any()):
        return values.new_zeros(())
    return values[mask].mean()


@jaxtyped(typechecker=beartype)
def _pitch_axis_w1(
    pred: Float[torch.Tensor, _ROLL_SHAPE],
    target: Float[torch.Tensor, _ROLL_SHAPE],
    *,
    bins_per_semitone: int,
    window: int,
) -> Float[torch.Tensor, _SCALAR]:
    """Transport along the pitch axis, in semitones, of window-pooled activations.

    :param pred: Predicted pitch roll ``(batch, bins, frames)``.
    :param target: Target pitch roll, same shape.
    :param bins_per_semitone: Pitch bins per semitone, the inverse of the ground distance.
    :param window: Frames pooled per tile.
    :returns: Mean distance over tiles whose target carries pitch mass.
    """
    pooled_pred = _windows(pred, window).sum(dim=-1)
    pooled_target = _windows(target, window).sum(dim=-1)
    distance = _w1_last_axis(pooled_pred, pooled_target, 1.0 / bins_per_semitone)
    return _masked_mean(distance, pooled_target.sum(dim=-1) > 0)


@jaxtyped(typechecker=beartype)
def _time_axis_w1(
    pred: Float[torch.Tensor, _ROLL_SHAPE], target: Float[torch.Tensor, _ROLL_SHAPE]
) -> Float[torch.Tensor, _SCALAR]:
    """Transport along time, in frames, of per-frame mass pooled over channels.

    :param pred: Predicted roll ``(batch, channels, frames)``; negatives are clamped away.
    :param target: Target roll, same shape.
    :returns: Mean distance over clips whose target carries mass.
    """
    pred_mass = pred.clamp_min(0.0).sum(dim=1)
    target_mass = target.sum(dim=1)
    distance = _w1_last_axis(pred_mass, target_mass, 1.0)
    return _masked_mean(distance, target_mass.sum(dim=-1) > 0)


@jaxtyped(typechecker=beartype)
def validate_pitch_windows(pitch_windows: Mapping[int, float], frames: int) -> None:
    """Reject empty, out-of-range, negative, or all-zero pitch window weights.

    :param pitch_windows: Pooling window in frames mapped to its weight.
    :param frames: Frames in the sketch.
    :raises ValueError: The map is unusable.
    """
    if not pitch_windows:
        raise ValueError("pitch_windows must name at least one pooling window")
    for window, weight in pitch_windows.items():
        if not 1 <= window <= frames:
            raise ValueError(f"pitch window must be within [1, {frames}], got {window}")
        if weight < 0:
            raise ValueError(f"pitch window weights must be non-negative, got {weight}")
    if sum(pitch_windows.values()) <= 0:
        raise ValueError("pitch_windows must carry positive total weight")


@jaxtyped(typechecker=beartype)
def grouped_transport_sketch_loss(
    pred: Float[torch.Tensor, _CONTROLS_SHAPE],
    target: Float[torch.Tensor, _CONTROLS_SHAPE],
    *,
    pitch_windows: Mapping[int, float],
    bins_per_semitone: int,
    pitch_time_weight: float,
    layout: SketchControlLayout,
) -> SketchLossTerms:
    """Score a sketch endpoint estimate group by group and average the groups.

    :param pred: Estimated clean sketch ``(batch, controls, frames)`` in stored units.
    :param target: Clean target sketch, same shape.
    :param pitch_windows: Pooling window in frames mapped to its weight; weights are
        normalised to sum to one.
    :param bins_per_semitone: Pitch bins per semitone.
    :param pitch_time_weight: Weight on the pitch mass's time transport; zero disables it.
    :param layout: Sketch layout; groups after the music three are scored by MSE.
    :returns: The group terms, the per-scale pitch terms, and their mean.
    :raises ValueError: The control count differs from the layout's.
    """
    if pred.shape[1] != layout.num_controls:
        raise ValueError(
            f"grouped sketch loss expects {layout.num_controls} controls for "
            f"{layout.profile!r}, got {pred.shape[1]}"
        )
    frames = pred.shape[-1]
    validate_pitch_windows(pitch_windows, frames)
    # Cumulative sums and the 1e-3 floor need float32 even when autocast hands over bf16.
    pred = pred.float()
    target = target.float()
    pred_amplitude = _loudness_amplitude(pred[:, SKETCH_LOUDNESS_ROW]).unsqueeze(1)
    target_amplitude = _loudness_amplitude(target[:, SKETCH_LOUDNESS_ROW]).unsqueeze(1)
    # Level in stored (dB-affine) units: amplitude spans nine decades and would dwarf the rest.
    loudness = _time_axis_w1(pred_amplitude, target_amplitude) / frames + (
        (pred[:, SKETCH_LOUDNESS_ROW] - target[:, SKETCH_LOUDNESS_ROW]).abs().mean()
    )
    centroid = (pred[:, SKETCH_CENTROID_ROW] - target[:, SKETCH_CENTROID_ROW]).abs().mean()
    pred_pitch = pred[:, SKETCH_PITCH_SLICE].clamp_min(0.0)
    target_pitch = target[:, SKETCH_PITCH_SLICE]
    pitch_range_semitones = SKETCH_PITCH_BINS / bins_per_semitone
    pitch_scales = {
        window: _pitch_axis_w1(
            pred_pitch, target_pitch, bins_per_semitone=bins_per_semitone, window=window
        )
        / pitch_range_semitones
        for window in pitch_windows
    }
    total_weight = sum(pitch_windows.values())
    pitch = torch.stack(
        [(pitch_windows[window] / total_weight) * value for window, value in pitch_scales.items()]
    ).sum()
    if pitch_time_weight > 0:
        pitch = pitch + pitch_time_weight * _time_axis_w1(pred_pitch, target_pitch) / frames
    groups = {
        name: (pred[:, channels] - target[:, channels]).square().mean()
        for name, channels in zip(layout.group_names[3:], layout.group_slices[3:], strict=True)
    }
    total = torch.stack([loudness, centroid, pitch, *groups.values()]).mean()
    return SketchLossTerms(
        loudness=loudness,
        centroid=centroid,
        pitch=pitch,
        pitch_scales=pitch_scales,
        groups=groups,
        total=total,
    )


@jaxtyped(typechecker=beartype)
def pitch_transport_semitones(
    pred: Float[torch.Tensor, _CONTROLS_SHAPE],
    target: Float[torch.Tensor, _CONTROLS_SHAPE],
    *,
    pitch_windows: Mapping[int, float],
    bins_per_semitone: int,
) -> Float[torch.Tensor, _SCALAR]:
    """Report the pitch-axis transport of :func:`grouped_transport_sketch_loss` in semitones.

    The same weighted transports as the pitch term, without the division by the pitch range
    and without the time transport, which is in frames.

    :param pred: Estimated clean sketch ``(batch, controls, frames)`` in stored units.
    :param target: Clean target sketch, same shape.
    :param pitch_windows: Pooling window in frames mapped to its weight.
    :param bins_per_semitone: Pitch bins per semitone.
    :returns: Weighted mean distance over tiles whose target carries pitch mass.
    """
    pred_pitch = pred[:, SKETCH_PITCH_SLICE].float().clamp_min(0.0)
    target_pitch = target[:, SKETCH_PITCH_SLICE].float()
    total_weight = sum(pitch_windows.values())
    return torch.stack(
        [
            (weight / total_weight)
            * _pitch_axis_w1(
                pred_pitch, target_pitch, bins_per_semitone=bins_per_semitone, window=window
            )
            for window, weight in pitch_windows.items()
        ]
    ).sum()
