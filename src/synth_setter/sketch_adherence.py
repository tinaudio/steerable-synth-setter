"""Score how well re-rendered predictions follow the sketch they were conditioned on.

The sketch controls are features of audio (Sketch2Sound, arXiv:2412.08550 / FlashFoley):
A-weighted loudness and spectral centroid on fixed affine ``[-1, 1]`` scales, and PESTO's
raw pitch activation matrix in ``[0, 1]``, all on the 100 fps mel frame grid. Adherence is
measured by running that extractor on a probe's ``pred.wav`` renders and comparing with the
sketch the model was given: mean absolute contour error for loudness and centroid, pitch
error in semitones over frames voiced in both, and loudness and pitch transport terms
(one-dimensional Wasserstein-1 distances via cumulative sums) on the same pair.

Typical usage::

    python -m synth_setter.sketch_adherence val_audio_probe/step-10000

which reads ``predictions/`` and ``audio/`` under the probe directory and writes
``metrics/sketch_adherence.json``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped

from synth_setter.sketch import (
    NUM_SKETCH_CONTROLS,
    SKETCH_CENTROID_ROW,
    SKETCH_LOUDNESS_ROW,
    SKETCH_PITCH_BINS,
    SKETCH_PITCH_BINS_PER_SEMITONE,
    SKETCH_PITCH_SLICE,
    pool_sketch_controls,
)

PREDICTIONS_DIRNAME = "predictions"
AUDIO_DIRNAME = "audio"
METRICS_DIRNAME = "metrics"
SKETCH_TARGETS_FILENAME = "sketch-targets-0.pt"
SKETCH_META_FILENAME = "sketch-meta.json"
# One human-readable provenance string per staged row.
SKETCH_SOURCES_FILENAME = "sketch-sources.json"
SKETCH_ADHERENCE_FILENAME = "sketch_adherence.json"

DEFAULT_PESTO_CHECKPOINT: str = "mir-1k_g7"
MEL_FRAMES_PER_SECOND = 100
MEL_N_FFT_FRACTION_OF_SAMPLE_RATE = 0.025

_ROLL_SHAPE = "batch channels frames"
_CONTROLS_SHAPE = "batch controls frames"
_WINDOWED_SHAPE = "batch tiles channels window"
_SCALAR = ""

_MIDI_A4 = 69.0
_MIDI_MAX = 127.0
_A4_HZ = 440.0
# Guards log2(0) -> -inf and negative inputs -> NaN ahead of the MIDI clamp.
_MIN_HZ = _A4_HZ * 2.0 ** (-_MIDI_A4 / 12.0)
# PESTO step in ms matching the 100 fps mel grid for every sample rate.
_PESTO_STEP_MS = 1000.0 / MEL_FRAMES_PER_SECOND

# Match FlashFoley's A-weighted loudness front end; constants below define it.
_LOUDNESS_SAMPLE_RATE = 16000
_LOUDNESS_N_FFT = 1024
_LOUDNESS_REF_DB = 20.0
_LOUDNESS_MIN_DB = -100.0
_LOUDNESS_MAX_DB = 80.0
# Treat frames outside the clip-relative peak range as that clip's floor.
_LOUDNESS_PEAK_RANGE_DB = 80.0

# A render within a semitone of the sketch is on pitch; a bin is a third of one, and
# re-rendering the target's own parameters jitters the pooled argmax by a bin.
_PITCH_TOLERANCE_SEMITONES = 1.0
# Short scale for glides, long scale for note content; sized from the val-split dwell times.
DEFAULT_SKETCH_PITCH_WINDOWS: Final[Mapping[int, float]] = {4: 0.5, 16: 0.5}
# Stored loudness is ``(db - (-100)) / 180 * 2 - 1`` over the fixed ``[-100, 80]`` dB range.
_LOUDNESS_DB_SPAN = 90.0
_LOUDNESS_DB_OFFSET = -10.0
# Uniform floor so an empty row normalises to the uniform distribution instead of NaN,
# sized as a fraction of the target row's mass at a 0.1 percent smear.
_MASS_FLOOR_FRACTION = 1e-3
# Absolute lower bound for rows whose target carries no mass; those rows are masked out of
# the mean, but a 0 / 0 in them would still surface as NaN.
_MASS_FLOOR = 1e-12

_pesto_model: torch.nn.Module | None = None
_a_weights: torch.Tensor | None = None


def mel_hop_length(sample_rate: float) -> int:
    """Return the mel-grid hop length, ``sample_rate / MEL_FRAMES_PER_SECOND``.

    :param sample_rate: Audio sample rate in Hz.
    :returns: Hop length in samples, rounded down to an integer.
    :raises ValueError: ``sample_rate`` would produce a hop length of 0.
    """
    hop = int(sample_rate / MEL_FRAMES_PER_SECOND)
    if hop <= 0:
        raise ValueError(
            f"sample_rate={sample_rate} produces hop length {hop}; "
            f"sample_rate must be at least MEL_FRAMES_PER_SECOND={MEL_FRAMES_PER_SECOND}."
        )
    return hop


def mel_n_fft(sample_rate: float) -> int:
    """Return the mel-grid FFT length, ``MEL_N_FFT_FRACTION_OF_SAMPLE_RATE * sample_rate``.

    :param sample_rate: Audio sample rate in Hz.
    :returns: FFT window length in samples, rounded down to an integer.
    :raises ValueError: ``sample_rate`` would produce an FFT length of 0.
    """
    n_fft = int(MEL_N_FFT_FRACTION_OF_SAMPLE_RATE * sample_rate)
    if n_fft <= 0:
        raise ValueError(
            f"sample_rate={sample_rate} produces n_fft {n_fft}; sample_rate must be at least "
            f"1/MEL_N_FFT_FRACTION_OF_SAMPLE_RATE={1 / MEL_N_FFT_FRACTION_OF_SAMPLE_RATE}."
        )
    return n_fft


def sketch_num_frames(num_samples: int, sample_rate: int) -> int:
    """Frame count of every sketch track on the centered mel grid.

    :param num_samples: Waveform length in samples.
    :param sample_rate: Audio sample rate in Hz.
    :returns: ``num_samples // hop + 1`` frames.
    :raises ValueError: ``num_samples`` is negative.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    return 1 + num_samples // mel_hop_length(sample_rate)


def load_pesto_model(device: str | torch.device | None = None) -> torch.nn.Module:
    """Load and cache the PESTO model on the 10 ms sketch frame grid.

    :param device: Torch device to hold the weights; ``None`` keeps the weights where they
        are, which is CPU for a freshly loaded model.
    :returns: The cached process-wide model.
    """
    global _pesto_model
    if _pesto_model is None:
        # Lazy import: only pitch extraction needs the pitch model.
        import pesto

        _pesto_model = pesto.load_model(DEFAULT_PESTO_CHECKPOINT, step_size=_PESTO_STEP_MS)
    # The weights are the only record of their device: a tracking global would
    # desync whenever a caller moves this shared module.
    current = next(_pesto_model.parameters()).device
    if device is not None and torch.device(device) != current:
        _pesto_model = _pesto_model.to(device)
    return _pesto_model


@jaxtyped(typechecker=beartype)
def _to_mono_batch(audio: torch.Tensor) -> Float[torch.Tensor, "batch time"]:
    """Downmix ``(C, T)`` or ``(B, C, T)`` audio to a ``(B, T)`` float32 batch.

    :param audio: Multichannel waveform(s).
    :returns: Mono batch.
    """
    batched = audio if audio.ndim == 3 else audio[None]
    return batched.to(torch.float32).mean(dim=1)


@jaxtyped(typechecker=beartype)
def _signed_unit(zero_one: Float[torch.Tensor, "*shape"]) -> Float[torch.Tensor, "*shape"]:
    """Map a ``[0, 1]`` track to the model's ``[-1, 1]`` convention.

    :param zero_one: Track normalized to the unit interval.
    :returns: Signed-unit track.
    """
    return zero_one * 2.0 - 1.0


@jaxtyped(typechecker=beartype)
def _midi_from_hz(hz: Float[torch.Tensor, "*shape"]) -> Float[torch.Tensor, "*shape"]:
    """Convert Hz to the MIDI-like ``[-1, 1]`` scale.

    :param hz: Frequencies; non-positive values clamp to the MIDI floor.
    :returns: Signed-unit MIDI-scale values.
    """
    midi = _MIDI_A4 + 12.0 * torch.log2(hz.clamp_min(_MIN_HZ) / _A4_HZ)
    return _signed_unit(midi.clamp(0.0, _MIDI_MAX) / _MIDI_MAX)


@jaxtyped(typechecker=beartype)
def _fit_frames(
    track: Float[torch.Tensor, "batch channel time"], num_frames: int
) -> Float[torch.Tensor, "batch channel frames_out"]:
    """Trim or edge-pad the last axis to the shared frame grid.

    :param track: Per-frame track.
    :param num_frames: Target frame count.
    :returns: Track on the target grid.
    """
    if track.shape[-1] >= num_frames:
        return track[..., :num_frames]
    pad = track[..., -1:].expand(*track.shape[:-1], num_frames - track.shape[-1])
    return torch.cat((track, pad), dim=-1)


def _a_weighting_db(device: torch.device) -> torch.Tensor:
    """A-weighting curve in dB for the loudness STFT bins, cached per process.

    :param device: Device the weights are moved to.
    :returns: ``(bins, 1)`` weights relative to ``_LOUDNESS_REF_DB``.
    """
    global _a_weights
    if _a_weights is None:
        freqs = librosa.fft_frequencies(sr=_LOUDNESS_SAMPLE_RATE, n_fft=_LOUDNESS_N_FFT)
        # A-weighting is -inf at DC and librosa reaches it through log10(0); the value is
        # exact, the warning is not, so only the audible bins go through the library.
        curve = np.full(freqs.shape, -np.inf)
        curve[1:] = librosa.A_weighting(freqs[1:], min_db=None) - _LOUDNESS_REF_DB
        _a_weights = torch.tensor(curve, dtype=torch.float32)[:, None]
    return _a_weights.to(device)


@jaxtyped(typechecker=beartype)
def _loudness_batch(
    mono: Float[torch.Tensor, "batch time"], sample_rate: int
) -> Float[torch.Tensor, "batch 1 frames"]:
    """A-weighted per-frame loudness in signed-unit dB scale for a mono batch.

    Follows the FlashFoley recipe: 16 kHz STFT power in dB with a per-clip
    ``peak - 80`` floor, A-weighting added, mean across bins, then the fixed
    ``[-100, 80]`` dB affine to ``[-1, 1]``.

    :param mono: Waveforms at ``sample_rate``.
    :param sample_rate: Audio sample rate in Hz.
    :returns: Loudness tracks on the 10 ms grid.
    """
    hop = mel_hop_length(sample_rate)
    resampled = torchaudio.functional.resample(mono, sample_rate, _LOUDNESS_SAMPLE_RATE)
    hop = int(hop * _LOUDNESS_SAMPLE_RATE / sample_rate)
    window = torch.hann_window(_LOUDNESS_N_FFT, device=mono.device)
    stft = torch.stft(
        resampled,
        n_fft=_LOUDNESS_N_FFT,
        hop_length=hop,
        win_length=_LOUDNESS_N_FFT,
        window=window,
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    power = stft.abs().pow(2)
    db = 10.0 * torch.log10(power.clamp_min(1e-10))
    peak_floor = db.amax(dim=(-2, -1), keepdim=True) - _LOUDNESS_PEAK_RANGE_DB
    db = torch.maximum(db, peak_floor)
    weighted = (db + _a_weighting_db(mono.device)).clamp_min(_LOUDNESS_MIN_DB)
    loudness_db = weighted.mean(dim=1, keepdim=True)
    unit = (loudness_db - _LOUDNESS_MIN_DB) / (_LOUDNESS_MAX_DB - _LOUDNESS_MIN_DB)
    return _signed_unit(unit.clamp(0.0, 1.0))


@jaxtyped(typechecker=beartype)
def _centroid_batch(
    mono: Float[torch.Tensor, "batch time"], sample_rate: int
) -> Float[torch.Tensor, "batch 1 frames"]:
    """Per-frame spectral-centroid track on the MIDI-like scale for a mono batch.

    :param mono: Waveforms at ``sample_rate``.
    :param sample_rate: Audio sample rate in Hz.
    :returns: Centroid tracks on the mel frame grid.
    """
    win = mel_n_fft(sample_rate)
    centroid_hz = torchaudio.functional.spectral_centroid(
        mono,
        sample_rate,
        pad=0,
        # Hamming, as the stored mel uses, so the centroid and mel front ends agree.
        window=torch.hamming_window(win, device=mono.device),
        n_fft=win,
        hop_length=mel_hop_length(sample_rate),
        win_length=win,
    )
    # Silent frames divide 0/0; treat them as the MIDI floor.
    centroid_hz = torch.nan_to_num(centroid_hz, nan=0.0)
    return _midi_from_hz(centroid_hz)[:, None, :]


@torch.no_grad()
@jaxtyped(typechecker=beartype)
def _pitch_batch(
    mono: Float[torch.Tensor, "batch time"], sample_rate: int
) -> Float[torch.Tensor, f"batch {SKETCH_PITCH_BINS} frames"]:
    """Raw PESTO pitch-activation matrices for a mono batch.

    Rows are pitch-bin probabilities in ``[0, 1]`` (three bins per semitone; a frame's
    bins sum to ~1 when voiced and stay near zero on silence), left unthresholded.

    :param mono: Waveforms at ``sample_rate``.
    :param sample_rate: Audio sample rate in Hz.
    :returns: Activation tracks at the PESTO step size (10 ms).
    """
    _preds, _confidence, _, activations = load_pesto_model(device=mono.device)(mono, sample_rate)
    return activations.detach().to(torch.float32).transpose(1, 2)


@jaxtyped(typechecker=beartype)
def extract_sketch_controls_batch(
    audio: torch.Tensor, sample_rate: int, device: str | torch.device | None = None
) -> Float[torch.Tensor, f"batch {NUM_SKETCH_CONTROLS} frames"]:
    """Extract all sketch controls for an audio batch.

    Every track follows the batch, so moving it here puts the whole extractor, PESTO
    included, on one device.

    :param audio: ``(B, C, T)`` waveforms.
    :param sample_rate: Audio sample rate in Hz.
    :param device: Torch device to extract on; ``None`` keeps ``audio``'s.
    :returns: Float32 controls; rows are ``SKETCH_LOUDNESS_ROW``,
        ``SKETCH_CENTROID_ROW``, then ``SKETCH_PITCH_SLICE``.
    """
    mono = _to_mono_batch(audio)
    if device is not None:
        mono = mono.to(device)
    num_frames = sketch_num_frames(mono.shape[-1], sample_rate)
    tracks = (
        _loudness_batch(mono, sample_rate),
        _centroid_batch(mono, sample_rate),
        _pitch_batch(mono, sample_rate),
    )
    return torch.cat([_fit_frames(track, num_frames) for track in tracks], dim=1).to(torch.float32)


@jaxtyped(typechecker=beartype)
def stored_grid_controls(
    audio: Float[torch.Tensor, "batch channels samples"],
    *,
    sample_rate: int,
    num_frames: int,
    pitch_zero_threshold: float,
    device: str | torch.device,
) -> Float[torch.Tensor, _CONTROLS_SHAPE]:
    """Extract controls and prepare them exactly as the datamodule prepares stored sketches.

    :param audio: Waveforms at ``sample_rate``.
    :param sample_rate: Sample rate in Hz.
    :param num_frames: Frame grid of the stored sketch.
    :param pitch_zero_threshold: Pitch activations below this are zeroed.
    :param device: Torch device the extractor runs on.
    :returns: Pooled, zero-binned controls on the CPU.
    """
    controls = extract_sketch_controls_batch(audio, sample_rate, device=device).cpu()
    controls = pool_sketch_controls(controls, num_frames)
    pitch = controls[:, SKETCH_PITCH_SLICE]
    controls[:, SKETCH_PITCH_SLICE] = pitch.where(pitch >= pitch_zero_threshold, 0.0)
    return controls


@jaxtyped(typechecker=beartype)
def loudness_amplitude(
    stored: Float[torch.Tensor, "*shape"],
) -> Float[torch.Tensor, "*shape"]:
    """Undo the stored loudness affine and return linear amplitude.

    The stored row is an A-weighted mean spectrum level, so ratios within a clip are
    meaningful while absolute levels across clips are only loosely comparable. Inputs are
    clamped to the storage range so an overshooting estimate cannot explode the scale.

    :param stored: Loudness in the ``[-1, 1]`` storage convention.
    :returns: ``10 ** (dB / 20)`` with ``dB`` the unmapped A-weighted level.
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

    :param pred: Predicted mass, any leading shape.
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
) -> Float[torch.Tensor, _WINDOWED_SHAPE]:
    """Cut the roll into non-overlapping tiles of ``window`` frames, zero-padding the tail.

    Tiles rather than sliding windows: a lag inside a tile is then free and every frame sits
    in exactly one tile, so the onset weighs the same as a middle frame. Overlapping windows
    would charge a lag in every window that contains the target but not the prediction.

    :param roll: ``(batch, channels, frames)`` controls.
    :param window: Frames per tile.
    :returns: ``(batch, tiles, channels, window)`` views.
    :raises ValueError: ``window`` is not within ``[1, frames]``.
    """
    frames = roll.shape[-1]
    if not 1 <= window <= frames:
        raise ValueError(f"window must be within [1, {frames}], got {window}")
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
def pitch_axis_w1(
    pred: Float[torch.Tensor, _ROLL_SHAPE],
    target: Float[torch.Tensor, _ROLL_SHAPE],
    *,
    bins_per_semitone: int,
    window: int,
) -> Float[torch.Tensor, _SCALAR]:
    """Transport along the pitch axis, in semitones, of window-pooled activations.

    Tiles whose target carries no pitch mass are excluded; an empty prediction is scored as
    a uniform distribution rather than skipped.

    :param pred: Predicted pitch roll ``(batch, bins, frames)``.
    :param target: Target pitch roll, same shape.
    :param bins_per_semitone: PESTO bin resolution, the inverse of the ground distance.
    :param window: Frames pooled per tile before transporting.
    :returns: Mean distance over tiles with target mass.
    """
    pooled_pred = _windows(pred, window).sum(dim=-1)
    pooled_target = _windows(target, window).sum(dim=-1)
    distance = _w1_last_axis(pooled_pred, pooled_target, 1.0 / bins_per_semitone)
    return _masked_mean(distance, pooled_target.sum(dim=-1) > 0)


@jaxtyped(typechecker=beartype)
def time_axis_w1(
    pred: Float[torch.Tensor, _ROLL_SHAPE],
    target: Float[torch.Tensor, _ROLL_SHAPE],
) -> Float[torch.Tensor, _SCALAR]:
    """Transport along time, in frames, of per-frame mass pooled over channels.

    Each clip is normalised once, so the cost of a shift does not depend on where in the
    clip it happens and a quiet region keeps its share of the clip's mass. Clips whose
    target carries no mass are excluded.

    :param pred: Predicted non-negative roll ``(batch, channels, frames)``.
    :param target: Target roll, same shape.
    :returns: Mean distance over clips with target mass.
    """
    pred_mass = pred.clamp_min(0.0).sum(dim=1)
    target_mass = target.sum(dim=1)
    distance = _w1_last_axis(pred_mass, target_mass, 1.0)
    return _masked_mean(distance, target_mass.sum(dim=-1) > 0)


@jaxtyped(typechecker=beartype)
def sketch_transport_terms(
    pred: Float[torch.Tensor, _CONTROLS_SHAPE],
    target: Float[torch.Tensor, _CONTROLS_SHAPE],
) -> tuple[Float[torch.Tensor, _SCALAR], Float[torch.Tensor, _SCALAR]]:
    """Score the loudness and pitch groups of a sketch as transport distances.

    Loudness is the transport along time of its linear amplitude, as a fraction of the
    clip, plus the per-frame L1 of the stored level: amplitude spans nine decades over the
    storage range, so the level is scored in stored (dB-affine) units. Pitch is the
    transport along the pitch axis of activations pooled inside the tiles of
    :data:`DEFAULT_SKETCH_PITCH_WINDOWS`, each as a fraction of the pitch range, weighted.

    :param pred: Music controls ``(batch, controls, frames)`` in stored units.
    :param target: Target music controls, same shape.
    :returns: The loudness term and the pitch term.
    :raises ValueError: The inputs are not music controls, or a pitch window exceeds the
        frame count.
    """
    if pred.shape[1] != NUM_SKETCH_CONTROLS:
        raise ValueError(
            f"sketch transport expects {NUM_SKETCH_CONTROLS} controls, got {pred.shape[1]}"
        )
    frames = pred.shape[-1]
    for window in DEFAULT_SKETCH_PITCH_WINDOWS:
        if not 1 <= window <= frames:
            raise ValueError(f"pitch window must be within [1, {frames}], got {window}")
    # Cumulative sums and the 1e-3 floor need float32.
    pred = pred.float()
    target = target.float()
    pred_amplitude = loudness_amplitude(pred[:, SKETCH_LOUDNESS_ROW]).unsqueeze(1)
    target_amplitude = loudness_amplitude(target[:, SKETCH_LOUDNESS_ROW]).unsqueeze(1)
    loudness = time_axis_w1(pred_amplitude, target_amplitude) / frames + (
        (pred[:, SKETCH_LOUDNESS_ROW] - target[:, SKETCH_LOUDNESS_ROW]).abs().mean()
    )
    pred_pitch = pred[:, SKETCH_PITCH_SLICE].clamp_min(0.0)
    target_pitch = target[:, SKETCH_PITCH_SLICE]
    pitch_range_semitones = SKETCH_PITCH_BINS / SKETCH_PITCH_BINS_PER_SEMITONE
    total_weight = sum(DEFAULT_SKETCH_PITCH_WINDOWS.values())
    pitch = torch.stack(
        [
            (weight / total_weight)
            * (
                pitch_axis_w1(
                    pred_pitch,
                    target_pitch,
                    bins_per_semitone=SKETCH_PITCH_BINS_PER_SEMITONE,
                    window=window,
                )
                / pitch_range_semitones
            )
            for window, weight in DEFAULT_SKETCH_PITCH_WINDOWS.items()
        ]
    ).sum()
    return loudness, pitch


@jaxtyped(typechecker=beartype)
def sketch_adherence_metrics(
    pred: Float[torch.Tensor, "batch music frames"],
    target: Float[torch.Tensor, _CONTROLS_SHAPE],
    *,
    pitch_zero_threshold: float,
) -> dict[str, float]:
    """Compare predicted-render sketch controls with the music rows of the target sketch.

    A frame is voiced when its strongest pitch activation reaches ``pitch_zero_threshold``;
    its pitch is the argmax bin. Pitch error and accuracy pool the jointly voiced frames of
    every row, so an octave slip on one frame cannot swamp the median.

    :param pred: Music controls extracted from the re-rendered predictions.
    :param target: Controls the model was conditioned on, on the same grid; a four-group
        profile's rows below the music block are not scored, as no extractor produces them.
    :param pitch_zero_threshold: Activation deciding whether a frame is voiced.
    :returns: ``sketch_loudness_l1`` and ``sketch_centroid_l1`` (stored units),
        ``sketch_loudness_loss``, and the pitch measures that are defined:
        ``sketch_pitch_error_semitones`` (median absolute) and ``sketch_pitch_accuracy``
        (share within one semitone) over jointly voiced frames,
        ``sketch_pitch_voicing_recall`` and ``sketch_pitch_loss`` when the target is voiced
        anywhere, and ``sketch_pitch_voicing_precision`` when the render is.
    :raises ValueError: ``target`` has fewer controls than the music rows ``pred`` carries.
    """
    if target.shape[1] < pred.shape[1]:
        raise ValueError(
            f"target has {target.shape[1]} controls, fewer than the {pred.shape[1]} music "
            "controls scored"
        )
    target = target[:, :NUM_SKETCH_CONTROLS]
    loudness_loss, pitch_loss = sketch_transport_terms(pred, target)
    metrics = {
        "sketch_loudness_l1": float(
            (pred[:, SKETCH_LOUDNESS_ROW] - target[:, SKETCH_LOUDNESS_ROW]).abs().mean()
        ),
        "sketch_centroid_l1": float(
            (pred[:, SKETCH_CENTROID_ROW] - target[:, SKETCH_CENTROID_ROW]).abs().mean()
        ),
        "sketch_loudness_loss": float(loudness_loss),
    }
    metrics.update(
        _pitch_metrics(
            pred[:, SKETCH_PITCH_SLICE],
            target[:, SKETCH_PITCH_SLICE],
            pitch_zero_threshold=pitch_zero_threshold,
        )
    )
    # Recall is defined exactly when the target is voiced somewhere, as the pitch transport is.
    if "sketch_pitch_voicing_recall" in metrics:
        metrics["sketch_pitch_loss"] = float(pitch_loss)
    return metrics


@jaxtyped(typechecker=beartype)
def _pitch_metrics(
    pred: Float[torch.Tensor, "batch bins frames"],
    target: Float[torch.Tensor, "batch bins frames"],
    *,
    pitch_zero_threshold: float,
) -> dict[str, float]:
    """Score pitch and voicing agreement frame by frame, pooled across rows.

    :param pred: Pitch activations extracted from the renders.
    :param target: Pitch activations of the given sketch.
    :param pitch_zero_threshold: Activation deciding whether a frame is voiced.
    :returns: The measures of :func:`sketch_adherence_metrics` that are defined for this pair.
    """
    pred_voiced = pred.amax(dim=1) >= pitch_zero_threshold
    target_voiced = target.amax(dim=1) >= pitch_zero_threshold
    jointly_voiced = pred_voiced & target_voiced
    metrics = {}
    if bool(target_voiced.any()):
        metrics["sketch_pitch_voicing_recall"] = float(jointly_voiced.sum() / target_voiced.sum())
    if bool(pred_voiced.any()):
        metrics["sketch_pitch_voicing_precision"] = float(jointly_voiced.sum() / pred_voiced.sum())
    if bool(jointly_voiced.any()):
        bin_gap = pred.argmax(dim=1) - target.argmax(dim=1)
        error = bin_gap[jointly_voiced].abs().float() / SKETCH_PITCH_BINS_PER_SEMITONE
        # torch.median takes the lower middle value; quantile interpolates an even count.
        metrics["sketch_pitch_error_semitones"] = float(error.quantile(0.5))
        metrics["sketch_pitch_accuracy"] = float(
            (error <= _PITCH_TOLERANCE_SEMITONES).float().mean()
        )
    return metrics


def _sample_dirs(audio_dir: Path) -> list[Path]:
    """List ``sample_<i>`` directories in index order.

    :param audio_dir: Probe ``audio/`` directory.
    :returns: Sample directories sorted by their integer suffix.
    """
    return sorted(
        (
            path
            for path in audio_dir.iterdir()
            if path.is_dir() and path.name.startswith("sample_")
        ),
        key=lambda path: int(path.name.split("_", 1)[1]),
    )


@jaxtyped(typechecker=beartype)
def extract_probe_sketch_controls(
    audio_dir: Path,
    *,
    sample_rate: int,
    num_frames: int,
    pitch_zero_threshold: float,
    device: str = "cpu",
) -> Float[torch.Tensor, _CONTROLS_SHAPE]:
    """Extract sketch controls from every ``pred.wav`` under ``audio_dir``.

    The renders are pooled to ``num_frames`` and zero-binned exactly as the datamodule
    prepares stored sketches, so the result is comparable with a staged target.

    :param audio_dir: Probe ``audio/`` directory in ``sample_<i>`` layout.
    :param sample_rate: Sample rate the renders were written at.
    :param num_frames: Frame grid of the staged target sketch.
    :param pitch_zero_threshold: Pitch activations below this are zeroed.
    :param device: Torch device the extractor runs on.
    :returns: Controls shaped like the staged target, one row per sample.
    :raises ValueError: A render was written at a different sample rate.
    """
    clips = []
    for sample_dir in _sample_dirs(audio_dir):
        audio, read_rate = sf.read(sample_dir / "pred.wav", dtype="float32", always_2d=True)
        if read_rate != sample_rate:
            raise ValueError(
                f"{sample_dir / 'pred.wav'} is {read_rate} Hz, expected {sample_rate}"
            )
        clips.append(torch.from_numpy(audio.T))
    return stored_grid_controls(
        torch.stack(clips),
        sample_rate=sample_rate,
        num_frames=num_frames,
        pitch_zero_threshold=pitch_zero_threshold,
        device=device,
    )


def write_probe_sketch_artifacts(probe_dir: Path) -> None:
    """Put the sketch each render was asked to follow beside it.

    Every ``audio/sample_<i>/`` gets ``sketch.npy`` (the staged control row, float32); rows
    with staged provenance also get ``sketch_source.txt``. A probe without staged sketch
    targets is left untouched.

    :param probe_dir: Probe directory with ``predictions/`` and rendered ``audio/``.
    """
    predictions = probe_dir / PREDICTIONS_DIRNAME
    targets_file = predictions / SKETCH_TARGETS_FILENAME
    if not targets_file.is_file():
        return
    targets = torch.load(targets_file, weights_only=True)
    sources_file = predictions / SKETCH_SOURCES_FILENAME
    sources = json.loads(sources_file.read_text()) if sources_file.is_file() else None
    for row, sample_dir in enumerate(_sample_dirs(probe_dir / AUDIO_DIRNAME)):
        np.save(sample_dir / "sketch.npy", targets[row].float().numpy())
        if sources is not None:
            (sample_dir / "sketch_source.txt").write_text(sources[row])


def score_probe_sketch_adherence(probe_dir: Path, *, device: str = "cpu") -> dict[str, float]:
    """Score a rendered probe against the sketch targets staged beside its predictions.

    :param probe_dir: Probe directory with ``predictions/`` and rendered ``audio/``.
    :param device: Torch device the extractor runs on.
    :returns: Sketch adherence metrics, or an empty mapping when no targets were staged.
    """
    predictions = probe_dir / PREDICTIONS_DIRNAME
    targets_file = predictions / SKETCH_TARGETS_FILENAME
    if not targets_file.is_file():
        return {}
    meta = json.loads((predictions / SKETCH_META_FILENAME).read_text())
    targets = torch.load(targets_file, weights_only=True)
    controls = extract_probe_sketch_controls(
        probe_dir / AUDIO_DIRNAME,
        sample_rate=int(meta["sample_rate"]),
        num_frames=targets.shape[-1],
        pitch_zero_threshold=float(meta["pitch_zero_threshold"]),
        device=device,
    )
    return sketch_adherence_metrics(
        controls, targets, pitch_zero_threshold=float(meta["pitch_zero_threshold"])
    )


def load_sketch_adherence(probe_dir: Path) -> dict[str, float]:
    """Read the adherence metrics :func:`main` wrote for a probe directory.

    :param probe_dir: Probe directory holding ``metrics/sketch_adherence.json``.
    :returns: Sketch adherence metrics; empty when no targets were staged.
    """
    return json.loads((probe_dir / METRICS_DIRNAME / SKETCH_ADHERENCE_FILENAME).read_text())


def main(argv: Sequence[str] | None = None) -> None:
    """Score the rendered probe directory named on the command line.

    Writes ``metrics/sketch_adherence.json`` and the per-sample sketch files.

    :param argv: Explicit arguments; ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("probe_dir", type=Path)
    args = parser.parse_args(argv)
    metrics = score_probe_sketch_adherence(args.probe_dir)
    write_probe_sketch_artifacts(args.probe_dir)
    metrics_dir = args.probe_dir / METRICS_DIRNAME
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / SKETCH_ADHERENCE_FILENAME).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
