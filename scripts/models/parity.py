"""Compare this repository's samples of a checkpoint with its training commit's own code.

Real validation rows are prepared once by this repository's data code; both sides sample them
on CPU with RK4 from the same noise. ``scripts/sample_native.py`` runs under the full
repository's interpreter with the training commit's ``src`` on the path.

Typical usage::

    .venv/bin/python scripts/models/parity.py --model joint_mel --ckpt last.ckpt \\
        --stored /data/surge-simple-derived --native-python /full/.venv/bin/python \\
        --native-src /full-at-f612c003/src --out local/models/joint_mel/parity.json
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from synth_setter.data import LanceMapDataset, PrepareBatchCollate, load_dataset_statistics
from synth_setter.model import VSTFlowMatchingModule
from synth_setter.utils import local_file

log = logging.getLogger(__name__)

# Fixed before the first run: the largest allowed difference in model space, on CPU.
LIMIT = 1e-5
ROWS = 8
STEPS = 4
# Encoder of both runs, from their W&B configs (group
# abl2m). A joint-sketch checkpoint does not store its encoder module.
RUN_ENCODER = {
    "d_model": 512,
    "n_heads": 8,
    "n_layers": 8,
    "n_conditioning_outputs": 8,
    "patch_size": 16,
    "patch_stride": 10,
    "input_channels": 2,
    "spec_shape": [128, 401],
    "use_fixed_ast_padding": False,
}
# Model name -> training commit in the full synth-setter repository, and whether it is joint.
MODELS = {
    "cond_mel": ("8b804202289da4df04728b788b28d59de9cb78c3", False),
    "joint_mel": ("f612c003a2c7c2db850952ebda48d334887e281e", True),
}


def main() -> None:
    """Sample both ways and write the differences as JSON.

    :raises SystemExit: The difference is over the limit, or the wrong commit is checked out.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--stored", type=Path, required=True, help="Root with val.lance, stats.")
    parser.add_argument("--native-python", required=True)
    parser.add_argument("--native-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    commit, joint = MODELS[args.model]
    head = subprocess.run(  # noqa: S603 — fixed arguments, no shell
        [shutil.which("git") or "git", "-C", str(args.native_src), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != commit:
        raise SystemExit(f"{args.native_src} is at {head}, the training commit is {commit}")

    torch.set_num_threads(4)
    model = VSTFlowMatchingModule.load_from_checkpoint(
        args.ckpt, map_location="cpu", weights_only=False
    ).eval()
    sketch = model._sketch_controls
    assert sketch is not None
    mean, std = load_dataset_statistics(args.stored)
    dataset = LanceMapDataset(
        args.stored / "val.lance", columns=["param_array", "mel_spec", sketch.column]
    )
    batch = PrepareBatchCollate(mean=mean, std=std, ot=False, sketch=sketch)(
        dataset.__getitems__(list(range(ROWS)))
    )
    mel, controls = batch["mel"], batch["sketch_ctrl"]
    assert mel is not None and controls is not None
    noise = torch.randn(
        ROWS, model.hparams["num_params"], generator=torch.Generator().manual_seed(0)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    features = args.out.with_name("parity-features.npz")
    native = args.out.with_name("parity-native.npz")
    np.savez(features, mel=mel.numpy(), sketch_ctrl=controls.numpy(), noise=noise.numpy())
    command = [args.native_python, str(Path(__file__).parents[1] / "sample_native.py")]
    command += [
        local_file(args.ckpt),
        str(native),
        "--features",
        str(features),
        "--steps",
        str(STEPS),
    ]
    command += ["--source-root", str(args.native_src)]
    if joint:
        command += ["--encoder", json.dumps(RUN_ENCODER)]
    environment = {**os.environ, "PYTHONPATH": str(args.native_src), "OMP_NUM_THREADS": "4"}
    subprocess.run(command, check=True, env=environment)  # noqa: S603 — no shell
    with np.load(native) as record:
        want = record["pred"]
        sketch_noise = torch.from_numpy(record["sketch_noise"]) if joint else None

    model.hparams["sample_method"] = "rk4"
    sampled = model.sample_batch(
        {"mel": mel, "sketch_ctrl": controls},
        noise=noise,
        content_cfg_strength=2.0,
        sketch_cfg_strength=2.0,
        sample_steps=STEPS,
        sketch_noise=sketch_noise,
    ).numpy()
    worst = float(np.abs(sampled - want).max())
    result = {
        "model": args.model,
        "training_commit": commit,
        "rows": ROWS,
        "steps": STEPS,
        "device": "cpu",
        "max_abs_vs_training_code": worst,
        "limit": LIMIT,
        "pass": worst <= LIMIT,
    }
    if joint:
        # The size of the one deliberate difference: this repository's default noise sketch.
        fixed = model.sample_batch(
            {"mel": mel, "sketch_ctrl": controls},
            noise=noise,
            content_cfg_strength=2.0,
            sketch_cfg_strength=2.0,
            sample_steps=STEPS,
        ).numpy()
        result["max_abs_fixed_noise_sketch_vs_training_code"] = float(np.abs(fixed - want).max())
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    log.info("%s", json.dumps(result))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
