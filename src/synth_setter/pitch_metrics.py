"""Frame-level pitch scores of one pitch-activation roll against another.

The measures are the melody-extraction ones of ``mir_eval.melody`` as CREPE and PESTO report
them: a frame's pitch is its strongest activation bin, compared in cents, and every frame of
every row is pooled before a ratio is taken. :func:`melody_scores` calls ``mir_eval``;
:func:`raw_pitch_and_chroma_accuracy` is the torch form of two of them, for training.
"""

from __future__ import annotations

import mir_eval.melody
import torch
from beartype import beartype
from jaxtyping import Bool, Float, Int, jaxtyped

from synth_setter.sketch import SKETCH_PITCH_BINS_PER_SEMITONE

# Tolerance CREPE and PESTO report at, and ``mir_eval``'s default.
PITCH_TOLERANCE_CENTS: int = 50
_CENTS_PER_SEMITONE = 100
_CENTS_PER_BIN = _CENTS_PER_SEMITONE / SKETCH_PITCH_BINS_PER_SEMITONE
# mir_eval reads a pitch of exactly 0 as "no pitch"; shifting every bin by one keeps bin 0
# off that value and changes no difference between two pitches.
_BIN_OFFSET = 1

_ROLL_SHAPE = "batch bins frames"
_FRAMES_SHAPE = "batch frames"


@jaxtyped(typechecker=beartype)
def strongest_pitch_bins(
    roll: Float[torch.Tensor, _ROLL_SHAPE], voicing_threshold: float
) -> tuple[Int[torch.Tensor, _FRAMES_SHAPE], Bool[torch.Tensor, _FRAMES_SHAPE]]:
    """Reduce a pitch-activation roll to one pitch and one voicing flag per frame.

    :param roll: Pitch activations ``(batch, bins, frames)``.
    :param voicing_threshold: A frame is voiced when its strongest activation reaches this.
    :returns: The strongest bin of every frame, voiced or not, and the voicing flags.
    """
    peak, bins = roll.max(dim=1)
    return bins, peak >= voicing_threshold


@jaxtyped(typechecker=beartype)
def melody_scores(
    reference_bins: Int[torch.Tensor, _FRAMES_SHAPE],
    reference_voiced: Bool[torch.Tensor, _FRAMES_SHAPE],
    estimate_bins: Int[torch.Tensor, _FRAMES_SHAPE],
    estimate_voiced: Bool[torch.Tensor, _FRAMES_SHAPE],
) -> dict[str, float]:
    """Score an estimated pitch track with ``mir_eval.melody``, all frames pooled.

    The estimate carries a pitch on every frame, as PESTO's evaluation does; its voicing
    enters only the voicing measures and the overall accuracy.

    :param reference_bins: Strongest reference bin per frame.
    :param reference_voiced: Frames on which the reference carries a pitch.
    :param estimate_bins: Strongest estimated bin per frame.
    :param estimate_voiced: Frames the estimate calls voiced.
    :returns: ``overall_accuracy`` always; ``raw_pitch_accuracy``, ``raw_chroma_accuracy``
        and ``voicing_recall`` when a reference frame is voiced; ``voicing_false_alarm``
        when a reference frame is unvoiced.
    """
    reference_cents = (reference_bins.flatten().double() + _BIN_OFFSET) * _CENTS_PER_BIN
    estimate_cents = (estimate_bins.flatten().double() + _BIN_OFFSET) * _CENTS_PER_BIN
    voiced = reference_voiced.flatten()
    # A reference pitch of 0 is how mir_eval is told a frame is unvoiced.
    ref_cent, ref_voicing = mir_eval.melody.freq_to_voicing(
        reference_cents.where(voiced, 0.0).numpy(force=True)
    )
    est_cent, est_voicing = mir_eval.melody.freq_to_voicing(
        estimate_cents.numpy(force=True), estimate_voiced.flatten().double().numpy(force=True)
    )
    tracks = (ref_voicing, ref_cent, est_voicing, est_cent)
    scores = {
        "overall_accuracy": float(
            mir_eval.melody.overall_accuracy(*tracks, cent_tolerance=PITCH_TOLERANCE_CENTS)
        )
    }
    if bool(voiced.any()):
        scores["raw_pitch_accuracy"] = float(
            mir_eval.melody.raw_pitch_accuracy(*tracks, cent_tolerance=PITCH_TOLERANCE_CENTS)
        )
        scores["raw_chroma_accuracy"] = float(
            mir_eval.melody.raw_chroma_accuracy(*tracks, cent_tolerance=PITCH_TOLERANCE_CENTS)
        )
        scores["voicing_recall"] = float(mir_eval.melody.voicing_recall(ref_voicing, est_voicing))
    if not bool(voiced.all()):
        scores["voicing_false_alarm"] = float(
            mir_eval.melody.voicing_false_alarm(ref_voicing, est_voicing)
        )
    return scores


@jaxtyped(typechecker=beartype)
def raw_pitch_and_chroma_accuracy(
    reference_bins: Int[torch.Tensor, _FRAMES_SHAPE],
    reference_voiced: Bool[torch.Tensor, _FRAMES_SHAPE],
    estimate_bins: Int[torch.Tensor, _FRAMES_SHAPE],
) -> tuple[Float[torch.Tensor, ""], Float[torch.Tensor, ""]]:
    """Raw Pitch and Raw Chroma Accuracy at 50 cents on the inputs' device.

    Equal to ``mir_eval.melody.raw_pitch_accuracy`` and ``raw_chroma_accuracy`` as
    :func:`melody_scores` calls them. Compared in whole bins, so no rounding is involved.

    :param reference_bins: Strongest reference bin per frame.
    :param reference_voiced: Frames on which the reference carries a pitch.
    :param estimate_bins: Strongest estimated bin per frame.
    :returns: The share of reference-voiced frames whose estimate is strictly within the
        tolerance, and the same with whole octaves removed; both 0 without a voiced frame.
    """
    gap = (estimate_bins - reference_bins).abs()
    octave = 12 * SKETCH_PITCH_BINS_PER_SEMITONE
    chroma_gap = torch.minimum(gap % octave, octave - gap % octave)
    tolerance_bins = PITCH_TOLERANCE_CENTS / _CENTS_PER_BIN
    voiced_frames = reference_voiced.sum().clamp_min(1)
    pitch = ((gap < tolerance_bins) & reference_voiced).sum() / voiced_frames
    chroma = ((chroma_gap < tolerance_bins) & reference_voiced).sum() / voiced_frames
    return pitch, chroma
