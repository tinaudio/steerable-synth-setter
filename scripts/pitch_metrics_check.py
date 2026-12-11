"""Check the pitch measures against ``mir_eval``, a reference measurement and the old ones.

Three checks, each against a limit declared below, with a joint-sketch checkpoint:

1. the torch Raw Pitch / Raw Chroma Accuracy against ``mir_eval`` on random tracks;
2. the validation terms the joint model logs at each fixed sketch time, on the first rows
   of the validation split, against :data:`REFERENCE_VALIDATION`;
3. the adherence measures on rendered predictions of the first validation rows, beside the
   three measures they replaced.

The renders of check 3 come from::

    synth-setter-predict dataset_root=<root> split=val limit=256 \\
        ckpt_path=<checkpoint> output_path=<dir>/pred.lance
    python -m synth_setter.render <dir>/pred.lance <dir>/audio --config '<render config>'

Typical usage::

    python scripts/pitch_metrics_check.py --dataset-root <root> --audio-dir <dir>/audio \\
        --out <dir>/pitch_metrics_check.json
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import mir_eval.melody
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from synth_setter.data import LanceMapDataset, PrepareBatchCollate, load_dataset_statistics
from synth_setter.model import (
    VALIDATION_SKETCH_TIMES,
    JointSketchFlowMatchingModule,
    VSTFlowMatchingModule,
)
from synth_setter.networks import JointSketchDiT
from synth_setter.pitch_metrics import (
    melody_scores,
    raw_pitch_and_chroma_accuracy,
    strongest_pitch_bins,
)
from synth_setter.sketch import (
    SKETCH_CTRL_FIELD,
    SKETCH_PITCH_BINS,
    SKETCH_PITCH_BINS_PER_SEMITONE,
    SKETCH_PITCH_SLICE,
    SKETCH_STORAGE_FRAMES,
    pool_sketch_controls,
)
from synth_setter.sketch_adherence import (
    extract_sketch_controls_batch,
    sketch_adherence_metrics,
)
from synth_setter.utils import local_file

DEFAULT_CHECKPOINT = (
    "hf://khaledtin/surge-browser-comparison/checkpoints/simple-joint-mel/model.ckpt"
)
SAMPLE_RATE = 44100
_JOINT_HPARAMS = (
    "sketch_time_weights",
    "sketch_loss_weight",
    "param_loss_weight",
    "sketch_pitch_windows",
    "sketch_pitch_time_weight",
)

# Between three bins (100 cents) and four (133).
_ONE_SEMITONE_TOLERANCE_CENTS = 116

# Limits, fixed before the first run.
TORCH_VS_MIR_EVAL_LIMIT = 1e-6
# The reference drew different noise and ran under bf16 autocast.
VALIDATION_RPA_LIMIT = 0.03
VALIDATION_TRANSPORT_RELATIVE_LIMIT = 0.10
IDENTITY_LIMIT = 1e-9
# Measured on the default checkpoint with the full synth-setter repository's code, first
# 2,560 validation rows: share of target-voiced frames whose peak is within one bin, and
# the mean of the 4-frame and 16-frame pitch transports in semitones.
REFERENCE_VALIDATION = {
    0.25: {"rpa": 0.2519, "transport_semitones": 3.988},
    0.5: {"rpa": 0.3985, "transport_semitones": 3.369},
    0.75: {"rpa": 0.6511, "transport_semitones": 1.880},
}


def torch_against_mir_eval(trials: int) -> dict[str, float]:
    """Compare the torch accuracies with ``mir_eval`` on random tracks.

    :param trials: Random track pairs to score.
    :returns: The largest absolute difference and the trial count.
    """
    generator = torch.Generator().manual_seed(0)
    octave = 12 * SKETCH_PITCH_BINS_PER_SEMITONE
    worst = 0.0
    for _ in range(trials):
        shape = (8, SKETCH_STORAGE_FRAMES)
        reference = torch.randint(0, SKETCH_PITCH_BINS, shape, generator=generator)
        near = reference + torch.randint(-3, 4, shape, generator=generator)
        octaves = near + octave * torch.randint(-2, 3, shape, generator=generator)
        anywhere = torch.randint(0, SKETCH_PITCH_BINS, shape, generator=generator)
        kind = torch.randint(0, 3, shape, generator=generator)
        estimate = torch.where(kind == 0, near, torch.where(kind == 1, octaves, anywhere))
        estimate = estimate.clamp(0, SKETCH_PITCH_BINS - 1)
        voiced = torch.rand(shape, generator=generator) < torch.rand(1, generator=generator)
        library = melody_scores(reference, voiced, estimate, torch.ones_like(voiced))
        pitch, chroma = raw_pitch_and_chroma_accuracy(reference, voiced, estimate)
        worst = max(
            worst,
            abs(float(pitch) - library.get("raw_pitch_accuracy", 0.0)),
            abs(float(chroma) - library.get("raw_chroma_accuracy", 0.0)),
        )
    return {"trials": trials, "largest_difference": worst}


def load_joint_module(checkpoint: str, device: str) -> JointSketchFlowMatchingModule:
    """Build the joint training module around a joint-sketch checkpoint's weights.

    :param checkpoint: Local path or ``hf://`` URI.
    :param device: Torch device.
    :returns: The module in evaluation mode.
    """
    stored = torch.load(local_file(checkpoint), map_location="cpu", weights_only=False)[
        "hyper_parameters"
    ]
    loaded = VSTFlowMatchingModule.load_from_checkpoint(
        checkpoint, map_location="cpu", weights_only=False
    )
    field = loaded.vector_field
    assert isinstance(field, JointSketchDiT)
    model = JointSketchFlowMatchingModule(
        loaded.encoder,
        field,
        partial(torch.optim.Adam, lr=1e-4),
        partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=10),
        num_params=stored["num_params"],
        sketch_controls=stored["sketch_controls"],
        sketch_dropout_rate=stored["sketch_dropout_rate"],
        all_conditioning_dropout_rate=stored["all_conditioning_dropout_rate"],
        cfg_dropout_rate=stored["cfg_dropout_rate"],
        validation_sketch_cfg_strength=stored["validation_sketch_cfg_strength"],
        test_sketch_cfg_strength=stored["test_sketch_cfg_strength"],
        **{name: stored[name] for name in _JOINT_HPARAMS},
    )
    model.load_state_dict(loaded.state_dict())
    return model.eval().to(device)


def validation_batches(
    model: JointSketchFlowMatchingModule, dataset_root: Path, rows: int, batch_size: int
) -> list[dict[str, torch.Tensor]]:
    """Read the first validation rows as the datamodule prepares them.

    :param model: Module whose sketch spec selects the stored columns.
    :param dataset_root: Directory with ``val.lance`` and ``stats.npz``.
    :param rows: Rows to read.
    :param batch_size: Rows per batch.
    :returns: Model batches on the CPU.
    """
    spec = model._sketch_controls
    assert spec is not None
    mean, std = load_dataset_statistics(dataset_root)
    dataset = LanceMapDataset(
        dataset_root / "val.lance", columns=["param_array", "mel_spec", spec.column]
    )
    collate = PrepareBatchCollate(mean=mean, std=std, ot=False, sketch=spec)
    return [
        {
            name: value
            for name, value in collate(
                dataset.__getitems__(list(range(start, min(start + batch_size, rows))))
            ).items()
            if value is not None
        }
        for start in range(0, rows, batch_size)
    ]


def validation_terms(
    model: JointSketchFlowMatchingModule,
    batches: list[dict[str, torch.Tensor]],
    device: str,
    bf16: bool,
) -> dict[str, float]:
    """Pool the model's fixed-time validation terms over batches as Lightning's epoch mean.

    :param model: Joint module.
    :param batches: Held-out batches.
    :param device: Torch device.
    :param bf16: Whether to run under bf16 autocast.
    :returns: Each logged term, row-weighted or voiced-frame-weighted as the model logs it.
    """
    sums: dict[str, float] = {}
    weights: dict[str, float] = {}
    for index, batch in enumerate(batches):
        on_device = {name: value.to(device) for name, value in batch.items()}
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
            per_row, per_frame, frames = model._validation_sketch_terms(on_device, index)
        for terms, weight in ((per_row, batch["params"].shape[0]), (per_frame, frames)):
            for name, value in terms.items():
                sums[name] = sums.get(name, 0.0) + float(value) * weight
                weights[name] = weights.get(name, 0.0) + weight
    return {name: sums[name] / weights[name] for name in sums} | {
        "target_voiced_frames": weights[f"sketch_pitch_rpa_50c/t_{25:02d}"]
    }


def _replaced_measures(
    pred_pitch: torch.Tensor, target_pitch: torch.Tensor, threshold: float
) -> dict[str, float]:
    """Compute the three measures the ``mir_eval`` set replaced, and voicing recall.

    :param pred_pitch: Render pitch activations, zero-binned as the old scoring read them.
    :param target_pitch: Target pitch activations.
    :param threshold: Voicing threshold.
    :returns: The old ``sketch_pitch_*`` values.
    """
    pred_voiced = pred_pitch.amax(dim=1) >= threshold
    target_voiced = target_pitch.amax(dim=1) >= threshold
    both = pred_voiced & target_voiced
    gap = (pred_pitch.argmax(dim=1) - target_pitch.argmax(dim=1))[both].abs().double()
    error = gap / SKETCH_PITCH_BINS_PER_SEMITONE
    # float64 ratios: the identities below are checked to 1e-9.
    return {
        "voicing_recall": float(both.sum().double() / target_voiced.sum()),
        "voicing_precision": float(both.sum().double() / pred_voiced.sum()),
        "error_semitones_median": float(error.quantile(0.5)),
        "accuracy_within_1_semitone": float((error <= 1.0).double().mean()),
    }


def _rpa_one_semitone(
    target_bins: torch.Tensor,
    target_voiced: torch.Tensor,
    estimate_bins: torch.Tensor,
    estimate_has_pitch: torch.Tensor,
) -> float:
    """Raw Pitch Accuracy from ``mir_eval`` at a one-semitone tolerance.

    The tolerance sits between three and four bins: the old accuracy counted a gap of exactly
    three bins as correct, and ``mir_eval`` compares strictly.

    :param target_bins: Strongest target bin per frame.
    :param target_voiced: Target voicing.
    :param estimate_bins: Strongest render bin per frame.
    :param estimate_has_pitch: Frames on which the estimate offers a pitch at all.
    :returns: The accuracy.
    """
    cents_per_bin = 100.0 / SKETCH_PITCH_BINS_PER_SEMITONE

    def cents(bins: torch.Tensor, has_pitch: torch.Tensor) -> np.ndarray:
        return (
            ((bins.flatten().double() + 1) * cents_per_bin).where(has_pitch.flatten(), 0.0).numpy()
        )

    ref_cent, ref_voicing = mir_eval.melody.freq_to_voicing(cents(target_bins, target_voiced))
    est_cent, est_voicing = mir_eval.melody.freq_to_voicing(
        cents(estimate_bins, estimate_has_pitch)
    )
    return float(
        mir_eval.melody.raw_pitch_accuracy(
            ref_voicing,
            ref_cent,
            est_voicing,
            est_cent,
            cent_tolerance=_ONE_SEMITONE_TOLERANCE_CENTS,
        )
    )


def adherence(
    audio_dir: Path, targets: torch.Tensor, threshold: float, device: str
) -> dict[str, object]:
    """Score rendered predictions against their sketches with the new and the old measures.

    :param audio_dir: ``sample_<row>`` directories with ``pred.wav`` and ``target.wav``.
    :param targets: Prepared sketches of the same rows, in row order.
    :param threshold: Pitch zero threshold.
    :param device: Torch device the extractor runs on.
    :returns: Both metric sets, their relations, and how each pooling reproduces the stored
        sketch from the rendered targets.
    """

    def extract(name: str) -> torch.Tensor:
        clips = []
        for row in range(targets.shape[0]):
            audio, rate = sf.read(
                audio_dir / f"sample_{row}" / name, dtype="float32", always_2d=True
            )
            assert rate == SAMPLE_RATE
            clips.append(torch.from_numpy(audio.T))
        chunks = [
            extract_sketch_controls_batch(
                torch.stack(clips[start : start + 32]), rate, device
            ).cpu()
            for start in range(0, len(clips), 32)
        ]
        return torch.cat(chunks)

    def zero_binned(pitch: torch.Tensor) -> torch.Tensor:
        return pitch.where(pitch >= threshold, 0.0)

    music = targets[:, : SKETCH_PITCH_SLICE.stop]
    target_pitch = music[:, SKETCH_PITCH_SLICE]
    full = extract("pred.wav")
    pitch_max = F.adaptive_max_pool1d(full[:, SKETCH_PITCH_SLICE], SKETCH_STORAGE_FRAMES)
    pooled_max = torch.cat(
        (
            F.adaptive_avg_pool1d(full[:, : SKETCH_PITCH_SLICE.start], SKETCH_STORAGE_FRAMES),
            pitch_max,
        ),
        dim=1,
    )
    pitch_mean = pool_sketch_controls(full, SKETCH_STORAGE_FRAMES)[:, SKETCH_PITCH_SLICE]
    new = sketch_adherence_metrics(pooled_max, music, pitch_zero_threshold=threshold)
    old_mean_pooled = _replaced_measures(zero_binned(pitch_mean), target_pitch, threshold)
    old_max_pooled = _replaced_measures(zero_binned(pitch_max), target_pitch, threshold)

    target_bins, target_voiced = strongest_pitch_bins(target_pitch, threshold)
    estimate_bins, estimate_voiced = strongest_pitch_bins(pitch_max, threshold)
    rpa_voiced_only = _rpa_one_semitone(target_bins, target_voiced, estimate_bins, estimate_voiced)
    rpa_every_frame = _rpa_one_semitone(
        target_bins, target_voiced, estimate_bins, torch.ones_like(estimate_voiced)
    )
    product = old_max_pooled["accuracy_within_1_semitone"] * old_max_pooled["voicing_recall"]

    rendered_target = extract("target.wav")
    reference = rendered_target[:, SKETCH_PITCH_SLICE]
    target_pooled = torch.cat(
        (
            F.adaptive_avg_pool1d(
                rendered_target[:, : SKETCH_PITCH_SLICE.start], SKETCH_STORAGE_FRAMES
            ),
            F.adaptive_max_pool1d(reference, SKETCH_STORAGE_FRAMES),
        ),
        dim=1,
    )
    # Strongest activation per stored frame: the mean over time sits well under the maximum.
    target_peak = target_pitch.amax(dim=1)
    stored_gap = {
        name: float(
            (zero_binned(pool(reference, SKETCH_STORAGE_FRAMES)).amax(dim=1) - target_peak)
            .abs()
            .mean()
        )
        for name, pool in (("max", F.adaptive_max_pool1d), ("mean", F.adaptive_avg_pool1d))
    }
    return {
        "rows": targets.shape[0],
        "new": new,
        "new_for_renders_of_the_true_parameters": sketch_adherence_metrics(
            target_pooled, music, pitch_zero_threshold=threshold
        ),
        "old_as_it_was_mean_pooled": old_mean_pooled,
        "old_on_max_pooled": old_max_pooled,
        "old_accuracy_times_old_recall": product,
        "rpa_one_semitone_estimate_pitch_on_voiced_frames_only": rpa_voiced_only,
        "rpa_one_semitone_estimate_pitch_on_every_frame": rpa_every_frame,
        "recall_difference": abs(
            new["sketch_pitch_voicing_recall"] - old_max_pooled["voicing_recall"]
        ),
        "product_difference": abs(product - rpa_voiced_only),
        "stored_frame_peak_mean_abs_gap_from_rendered_target_by_pooling": stored_gap,
    }


def main() -> None:
    """Run the checks and write their numbers.

    :raises SystemExit: A limit is exceeded.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--validation-rows", type=int, default=2560)
    parser.add_argument("--adherence-rows", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    failures: list[str] = []
    results: dict[str, object] = {"torch_against_mir_eval": torch_against_mir_eval(1000)}
    if results["torch_against_mir_eval"]["largest_difference"] > TORCH_VS_MIR_EVAL_LIMIT:  # pyright: ignore[reportIndexIssue]
        failures.append("torch accuracy differs from mir_eval")

    model = load_joint_module(args.checkpoint, args.device)
    batches = validation_batches(model, args.dataset_root, args.validation_rows, args.batch_size)
    validation = {
        precision: validation_terms(model, batches, args.device, precision == "bf16")
        for precision in ("fp32", "bf16")
    }
    results["validation"] = validation
    results["validation_reference"] = {
        str(time): value for time, value in REFERENCE_VALIDATION.items()
    }
    for time in VALIDATION_SKETCH_TIMES:
        at = f"t_{round(100 * time):02d}"
        reference = REFERENCE_VALIDATION[time]
        for terms in validation.values():
            if abs(terms[f"sketch_pitch_rpa_50c/{at}"] - reference["rpa"]) > VALIDATION_RPA_LIMIT:
                failures.append(f"validation RPA at {time}")
            transport = terms[f"sketch_pitch_transport_semitones/{at}"]
            relative = abs(transport / reference["transport_semitones"] - 1)
            if relative > VALIDATION_TRANSPORT_RELATIVE_LIMIT:
                failures.append(f"validation transport at {time}")

    spec = model._sketch_controls
    assert spec is not None
    targets = torch.cat([batch[SKETCH_CTRL_FIELD] for batch in batches])[: args.adherence_rows]
    scored = adherence(args.audio_dir, targets, spec.pitch_zero_threshold, args.device)
    results["adherence"] = scored
    if scored["recall_difference"] > IDENTITY_LIMIT:  # pyright: ignore[reportOperatorIssue]
        failures.append("voicing recall differs from the old one")
    if scored["product_difference"] > IDENTITY_LIMIT:  # pyright: ignore[reportOperatorIssue]
        failures.append("old accuracy x old recall differs from RPA at one semitone")

    results["failures"] = failures
    args.out.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))  # noqa: T201
    if failures:
        raise SystemExit(f"limits exceeded: {failures}")


if __name__ == "__main__":
    main()
