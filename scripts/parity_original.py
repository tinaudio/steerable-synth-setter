"""Sample the original demo checkpoint with the full repository's own code, for the parity matrix.

Run with the full repository's interpreter, not this one's; it imports that repository's
``synth_setter``. ``scripts/parity_matrix.py`` starts it.

Typical usage::

    /path/to/full-repo/.venv/bin/python scripts/parity_original.py model.ckpt features.npz out.npz cpu 20
"""

import sys

import numpy as np
import torch
from synth_setter.models.vst_flow_matching_module import VSTFlowMatchingModule


def main(argv: list[str]) -> None:
    """Write one RK4 sample per step count to an ``.npz`` keyed ``rk4_<steps>``.

    :param argv: Checkpoint, features ``.npz`` (``mel``, ``sketch_ctrl``, ``noise``), output
        ``.npz``, torch device, then step counts.
    """
    checkpoint, features_path, output, device, *steps = argv
    model = VSTFlowMatchingModule.load_from_checkpoint(
        checkpoint, map_location=device, weights_only=False
    ).eval()
    with np.load(features_path) as features:
        batch = {
            "mel": torch.from_numpy(features["mel"]).to(device),
            "sketch_ctrl": torch.from_numpy(features["sketch_ctrl"]).to(device),
        }
        noise = torch.from_numpy(features["noise"]).to(device)
    samples = {
        f"rk4_{count}": model.sample_batch(
            batch,
            noise=noise,
            content_cfg_strength=2.0,
            sketch_cfg_strength=2.0,
            sample_steps=int(count),
        )
        .cpu()
        .numpy()
        for count in steps
    }
    np.savez(output, **samples)


if __name__ == "__main__":
    main(sys.argv[1:])
