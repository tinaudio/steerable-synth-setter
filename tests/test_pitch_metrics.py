"""Pitch scores: the torch form equals ``mir_eval``, and adherence pools as datasets do."""

import numpy as np
import torch
import torch.nn.functional as F

from synth_setter.pitch_metrics import (
    melody_scores,
    raw_pitch_and_chroma_accuracy,
    strongest_pitch_bins,
)
from synth_setter.sketch import (
    SKETCH_PITCH_BINS,
    SKETCH_PITCH_BINS_PER_SEMITONE,
    SKETCH_PITCH_SLICE,
    SKETCH_STORAGE_FRAMES,
)
from synth_setter.sketch_adherence import (
    extract_sketch_controls_batch,
    sketch_adherence_metrics,
    stored_grid_controls,
)

_OCTAVE_BINS = 12 * SKETCH_PITCH_BINS_PER_SEMITONE
_SAMPLE_RATE = 44100


def _random_tracks(
    generator: torch.Generator, rows: int, frames: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw a reference and an estimate that is near it, octaves off, or anywhere.

    :param generator: Source of every draw.
    :param rows: Clips.
    :param frames: Frames per clip.
    :returns: Reference bins and voicing, estimate bins and voicing.
    """
    shape = (rows, frames)
    reference = torch.randint(0, SKETCH_PITCH_BINS, shape, generator=generator)
    near = reference + torch.randint(-3, 4, shape, generator=generator)
    octaves = near + _OCTAVE_BINS * torch.randint(-2, 3, shape, generator=generator)
    anywhere = torch.randint(0, SKETCH_PITCH_BINS, shape, generator=generator)
    kind = torch.randint(0, 3, shape, generator=generator)
    estimate = torch.where(kind == 0, near, torch.where(kind == 1, octaves, anywhere))
    estimate = estimate.clamp(0, SKETCH_PITCH_BINS - 1)
    reference_voiced = torch.rand(shape, generator=generator) < 0.6
    estimate_voiced = torch.rand(shape, generator=generator) < 0.6
    return reference, reference_voiced, estimate, estimate_voiced


def test_torch_pitch_and_chroma_accuracy_on_random_tracks_equal_mir_eval() -> None:
    generator = torch.Generator().manual_seed(0)
    gaps = []
    for _ in range(200):
        reference, reference_voiced, estimate, estimate_voiced = _random_tracks(generator, 4, 32)
        library = melody_scores(reference, reference_voiced, estimate, estimate_voiced)
        pitch, chroma = raw_pitch_and_chroma_accuracy(reference, reference_voiced, estimate)
        gaps.append(abs(float(pitch) - library["raw_pitch_accuracy"]))
        gaps.append(abs(float(chroma) - library["raw_chroma_accuracy"]))

    assert max(gaps) < 1e-6


def test_melody_scores_with_matching_voiced_frames_at_bin_zero_scores_them_correct() -> None:
    bins = torch.zeros(1, 8, dtype=torch.long)
    voiced = torch.ones(1, 8, dtype=torch.bool)

    scores = melody_scores(bins, voiced, bins, voiced)

    assert scores["raw_pitch_accuracy"] == 1.0
    assert scores["overall_accuracy"] == 1.0


def test_melody_scores_with_unvoiced_estimate_at_the_right_pitch_still_counts_the_pitch() -> None:
    bins = torch.full((1, 8), 200)
    voiced = torch.ones(1, 8, dtype=torch.bool)

    scores = melody_scores(bins, voiced, bins, ~voiced)

    assert scores["raw_pitch_accuracy"] == 1.0
    assert scores["voicing_recall"] == 0.0
    assert scores["overall_accuracy"] == 0.0


def _two_note_clip() -> torch.Tensor:
    """One second of A3 then A4, so pitch activations move within a pooled frame.

    :returns: ``(1, 2, samples)`` stereo clip.
    """
    seconds = np.arange(_SAMPLE_RATE) / _SAMPLE_RATE
    notes = [0.5 * np.sin(2 * np.pi * hz * seconds) for hz in (220.0, 440.0)]
    mono = torch.from_numpy(np.concatenate(notes)).float()
    return mono.expand(1, 2, -1).contiguous()


def test_stored_grid_controls_pitch_is_the_maximum_over_each_pooled_frame() -> None:
    audio = _two_note_clip()
    extracted = extract_sketch_controls_batch(audio, _SAMPLE_RATE)[:, SKETCH_PITCH_SLICE]
    maximum = F.adaptive_max_pool1d(extracted, SKETCH_STORAGE_FRAMES)
    mean = F.adaptive_avg_pool1d(extracted, SKETCH_STORAGE_FRAMES)
    # The clip must tell the two poolings apart, or the next assertion could not fail.
    assert float((maximum - mean).abs().max()) > 0.05

    controls = stored_grid_controls(
        audio, sample_rate=_SAMPLE_RATE, num_frames=SKETCH_STORAGE_FRAMES, device="cpu"
    )

    torch.testing.assert_close(controls[:, SKETCH_PITCH_SLICE], maximum)


def test_adherence_of_a_sketch_against_itself_is_perfect_in_named_units() -> None:
    generator = torch.Generator().manual_seed(1)
    bins = torch.randint(0, SKETCH_PITCH_BINS, (3, 1, SKETCH_STORAGE_FRAMES), generator=generator)
    pitch = torch.zeros(3, SKETCH_PITCH_BINS, SKETCH_STORAGE_FRAMES).scatter_(1, bins, 0.9)
    # The last quarter of every clip is silent: unvoiced reference frames.
    pitch[:, :, 24:] = 0.0
    tracks = torch.rand(3, 2, SKETCH_STORAGE_FRAMES, generator=generator) * 2 - 1
    sketch = torch.cat((tracks, pitch), dim=1)
    # A whole tone up on every frame: a transport of two semitones and no correct pitch.
    shifted = torch.cat((tracks, pitch.roll(2 * SKETCH_PITCH_BINS_PER_SEMITONE, dims=1)), dim=1)
    assert bool((strongest_pitch_bins(pitch, 0.1)[0][:, :24] < SKETCH_PITCH_BINS - 6).all())

    same = sketch_adherence_metrics(sketch, sketch, pitch_zero_threshold=0.1)
    moved = sketch_adherence_metrics(shifted, sketch, pitch_zero_threshold=0.1)

    assert same["sketch_pitch_rpa_50c"] == 1.0
    assert same["sketch_pitch_voicing_false_alarm"] == 0.0
    assert same["sketch_pitch_transport_semitones"] == 0.0
    assert moved["sketch_pitch_rpa_50c"] == 0.0
    assert moved["sketch_pitch_voicing_recall"] == 1.0
    assert abs(moved["sketch_pitch_transport_semitones"] - 2.0) < 0.01
