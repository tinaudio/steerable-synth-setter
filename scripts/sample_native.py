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
"""

import argparse

import numpy as np
import torch
from synth_setter.models.vst_flow_matching_module import VSTFlowMatchingModule


def seeded_features(rows: int, width: int) -> dict[str, np.ndarray]:
    """Draw standard-normal features from a fixed seed; ``tests/test_demo_checkpoint.py`` repeats it.

    :param rows: Batch size.
    :param width: Parameter-vector width.
    :returns: ``mel``, ``sketch_ctrl`` and ``noise`` of the sketch experiment's shapes.
    """
    rng = np.random.default_rng(0)
    return {
        "mel": rng.standard_normal((rows, 2, 128, 401), dtype=np.float32),
        "sketch_ctrl": rng.standard_normal((rows, 386, 32), dtype=np.float32),
        "noise": rng.standard_normal((rows, width), dtype=np.float32),
    }


def main() -> None:
    """Write the RK4 sample of every feature row to an ``.npz`` keyed ``pred``."""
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
    args = parser.parse_args()

    model = VSTFlowMatchingModule.load_from_checkpoint(
        args.checkpoint, map_location=args.device, weights_only=False
    ).eval()
    if args.seeded is None:
        with np.load(args.features) as stored:
            features = {name: stored[name] for name in ("mel", "sketch_ctrl", "noise")}
    else:
        features = seeded_features(args.seeded, model.hparams.num_params)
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
    np.savez(args.output, pred=pred.float().cpu().numpy(), steps=args.steps)


if __name__ == "__main__":
    main()
