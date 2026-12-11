"""Sample a checkpoint with the full synth-setter repository's own code.

Run with the full repository's interpreter, not this one's: it imports that repository's
``synth_setter``. ``scripts/demo_checkpoint_e2e.py`` starts it, and it recorded
``tests/data/demo_native_rk4.npz``.

Typical usage::

    /path/to/full-repo/.venv/bin/python scripts/sample_native.py model.ckpt out.npz \
        --features features.npz --steps 50 --device cuda

The record, on Linux x86-64::

    /path/to/full-repo/.venv/bin/python scripts/sample_native.py model.ckpt \
        tests/data/demo_native_rk4.npz --seeded 2 --steps 5 --device cpu

A joint-sketch checkpoint stores no encoder module; ``--encoder`` gives its run's encoder
config as JSON. The output then also holds ``sketch_noise``, that repository's noise sketch.
The records of the two mel models, at their training commits (``scripts/models/parity.py``
names them and the encoder)::

    PYTHONPATH=/full-at-8b804202/src /path/to/full-repo/.venv/bin/python \
        scripts/sample_native.py cond_mel.ckpt tests/data/cond_mel_native_rk4.npz \
        --seeded 2 --sketch-channels 514 --steps 5 --device cpu
    PYTHONPATH=/full-at-f612c003/src /path/to/full-repo/.venv/bin/python \
        scripts/sample_native.py joint_mel.ckpt tests/data/joint_mel_native_rk4.npz \
        --seeded 2 --sketch-channels 514 --steps 5 --device cpu --encoder '<JSON>'
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from synth_setter.models.vst_flow_matching_module import VSTFlowMatchingModule


def load(checkpoint: str, encoder: str | None, device: str) -> VSTFlowMatchingModule:
    """Load a checkpoint with the class that trained it.

    :param checkpoint: Checkpoint path.
    :param encoder: JSON arguments of the run's encoder; given for a joint-sketch checkpoint.
    :param device: Torch device.
    :returns: The module in evaluation mode.
    """
    if encoder is None:
        return VSTFlowMatchingModule.load_from_checkpoint(
            checkpoint, map_location=device, weights_only=False
        ).eval()
    # Imported here: the demo's commit of that repository has no joint-sketch module.
    from synth_setter.models.components.transformer import AudioSpectrogramTransformer
    from synth_setter.models.joint_sketch_flow_matching_module import (
        JointSketchFlowMatchingModule,
    )

    return JointSketchFlowMatchingModule.load_from_checkpoint(
        checkpoint,
        map_location=device,
        weights_only=False,
        encoder=AudioSpectrogramTransformer(**json.loads(encoder)),
        compile=False,
    ).eval()


def seeded_features(rows: int, width: int, channels: int = 386) -> dict[str, np.ndarray]:
    """Draw standard-normal features from a fixed seed; the checkpoint tests repeat it.

    :param rows: Batch size.
    :param width: Parameter-vector width.
    :param channels: Sketch channels: 386, or 514 with the mel group.
    :returns: ``mel``, ``sketch_ctrl`` and ``noise`` of the sketch experiment's shapes.
    """
    rng = np.random.default_rng(0)
    return {
        "mel": rng.standard_normal((rows, 2, 128, 401), dtype=np.float32),
        "sketch_ctrl": rng.standard_normal((rows, channels, 32), dtype=np.float32),
        "noise": rng.standard_normal((rows, width), dtype=np.float32),
    }


def main() -> None:
    """Write the RK4 sample of every feature row to an ``.npz`` keyed ``pred``.

    :raises SystemExit: The model's code is not under ``--source-root``.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", help=".npz of mel, sketch_ctrl and noise.")
    source.add_argument("--seeded", type=int, help="Rows of seeded random features instead.")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--cfg", type=float, default=2.0)
    parser.add_argument("--sketch-cfg", type=float, default=2.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--encoder", help="JSON encoder arguments of a joint-sketch run.")
    parser.add_argument("--sketch-channels", type=int, default=386, help="With --seeded.")
    parser.add_argument("--source-root", help="Fail unless the model's code is under this.")
    args = parser.parse_args()

    model = load(args.checkpoint, args.encoder, args.device)
    source = Path(sys.modules[type(model).__module__].__file__ or "")
    if args.source_root is not None and not source.is_relative_to(args.source_root):
        raise SystemExit(f"the model's code is {source}, not under {args.source_root}")
    if args.seeded is None:
        with np.load(args.features) as stored:
            features = {name: stored[name] for name in ("mel", "sketch_ctrl", "noise")}
    else:
        features = seeded_features(args.seeded, model.hparams.num_params, args.sketch_channels)
    batch = {
        name: torch.from_numpy(features[name]).to(args.device) for name in ("mel", "sketch_ctrl")
    }
    noise = torch.from_numpy(features["noise"]).to(args.device)
    with torch.inference_mode():
        pred = model.sample_batch(
            batch,
            noise=noise,
            content_cfg_strength=args.cfg,
            sketch_cfg_strength=args.sketch_cfg,
            sample_steps=args.steps,
        )
    record = {"pred": pred.float().cpu().numpy(), "steps": args.steps}
    if args.encoder is not None:
        record["sketch_noise"] = model.sketch_noise(batch["sketch_ctrl"]).cpu().numpy()
    np.savez(args.output, **record)


if __name__ == "__main__":
    main()
