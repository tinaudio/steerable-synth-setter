"""Checkpoints of the full synth-setter repository's mel models sample as its code does.

``tests/data/native_*_mel.ckpt`` are tiny checkpoints written by that repository at the two
training commits (``scripts/models/native_fixture.py``), with its sample of seeded features.
The pinned tests run on the two published checkpoints, compared with that repository's
record of its own samples (``scripts/sample_native.py``). ``SYNTH_SETTER_COND_MEL_CKPT`` and
``SYNTH_SETTER_JOINT_MEL_CKPT`` name another copy, a path or a URI; the digest still holds.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime
import pytest
import torch

from synth_setter.export import SOLVE_INPUTS, Solve, export_bundle
from synth_setter.model import VSTFlowMatchingModule
from synth_setter.networks import JointSketchDiT
from synth_setter.utils import local_file

_DATA = Path(__file__).parent / "data"
# CPU on both sides; a wrong sketch branch moves the tiny fixtures by 3e-3 or more.
_ATOL = 1e-5
_GRAPH_ATOL = 1e-4
_REVISION = "hf://khaledtin/surge-browser-comparison@ebdd0d30729b29fc2d3b2e7e3b9a4c80316d7d23"
# Model -> checkpoint URI, its SHA-256, and the variable that names another copy.
PINNED = {
    "cond_mel": (
        f"{_REVISION}/checkpoints/simple-cond-mel/model.ckpt",
        "98ed31c3bc42fc273202ecf95b6d71001f43c9e00992dc29931ef2da1fc557b5",
        "SYNTH_SETTER_COND_MEL_CKPT",
    ),
    "joint_mel": (
        f"{_REVISION}/checkpoints/simple-joint-mel/model.ckpt",
        "71cfb09bd2112543e37f2796c29b5df5fb1a9f1b3b899600003802a6fb42d3ca",
        "SYNTH_SETTER_JOINT_MEL_CKPT",
    ),
}
# The mel statistics of both runs' training dataset.
STATS = f"{_REVISION}/checkpoints/simple-cond-mel/stats.npz"
STATS_SHA256 = "c0c45d75a8b77004b3802c761bc77b5b34e7709a08343b2cf70fee04b7f52a19"


def _digest(path: str) -> str:
    sha256 = hashlib.sha256()
    with Path(local_file(path)).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha256.update(block)
    return sha256.hexdigest()


def _sample(checkpoint: str | Path, record: Path) -> tuple[np.ndarray, np.ndarray]:
    """Sample the record's seeded features on CPU, as the full repository did.

    :param checkpoint: Checkpoint path or URI.
    :param record: The full repository's ``.npz`` record for it.
    :returns: This repository's sample and the recorded one.
    """
    with np.load(record) as stored:
        recorded, steps = stored["pred"], int(stored["steps"])
        sketch_noise = stored["sketch_noise"] if "sketch_noise" in stored else None
    model = VSTFlowMatchingModule.load_from_checkpoint(
        checkpoint, map_location="cpu", weights_only=False
    ).eval()
    assert (sketch_noise is not None) == isinstance(model.vector_field, JointSketchDiT)
    # The draw order of seeded_features in scripts/sample_native.py.
    rng = np.random.default_rng(0)
    rows = recorded.shape[0]
    mel = rng.standard_normal((rows, 2, 128, 401), dtype=np.float32)
    controls = rng.standard_normal((rows, 514, 32), dtype=np.float32)
    noise = rng.standard_normal(recorded.shape, dtype=np.float32)
    sampled = model.sample_batch(
        {"mel": torch.from_numpy(mel), "sketch_ctrl": torch.from_numpy(controls)},
        noise=torch.from_numpy(noise),
        content_cfg_strength=2.0,
        sketch_cfg_strength=2.0,
        sample_steps=steps,
        sketch_noise=None if sketch_noise is None else torch.from_numpy(sketch_noise),
    )
    return sampled.numpy(), recorded


@pytest.mark.parametrize("model", ["cond_mel", "joint_mel"])
def test_tiny_full_repository_checkpoint_samples_what_its_code_recorded(model: str) -> None:
    sampled, recorded = _sample(_DATA / f"native_{model}.ckpt", _DATA / f"native_{model}.npz")

    np.testing.assert_allclose(sampled, recorded, atol=_ATOL, rtol=0)


def test_joint_sketch_checkpoint_refuses_the_conditional_training_step() -> None:
    model = VSTFlowMatchingModule.load_from_checkpoint(
        _DATA / "native_joint_mel.ckpt", map_location="cpu", weights_only=False
    )

    with pytest.raises(ValueError, match="JointSketchFlowMatchingModule"):
        model.training_step({}, 0)


@pytest.mark.parametrize("model", sorted(PINNED))
def test_pinned_checkpoint_has_its_digest_and_samples_what_its_code_recorded(model: str) -> None:
    uri, digest, variable = PINNED[model]
    named = os.environ.get(variable, uri)
    assert _digest(named) == digest

    sampled, recorded = _sample(named, _DATA / f"{model}_native_rk4.npz")

    np.testing.assert_allclose(sampled, recorded, atol=_ATOL, rtol=0)


@pytest.mark.parametrize("model", sorted(PINNED))
def test_pinned_checkpoint_exports_a_v3_bundle_that_runs_as_torch_does(
    model: str, tmp_path: Path
) -> None:
    uri, _, variable = PINNED[model]
    named = os.environ.get(variable, uri)
    assert _digest(STATS) == STATS_SHA256

    manifest = export_bundle(named, STATS, tmp_path / "bundle", "euler", "cpu")

    v3_inputs = json.loads((_DATA / "sound_match_model_v3_inputs.json").read_text())
    assert manifest["inputs"] == v3_inputs
    rng = np.random.default_rng(3)
    clip = 0.1 * rng.standard_normal((1, 2, 176_400), dtype=np.float32)
    feeds = {}
    for row in SOLVE_INPUTS:
        if row.kind == "audio":
            feeds[row.name] = clip
        elif row.kind == "noise":
            feeds[row.name] = rng.standard_normal((1, 92), dtype=np.float32)
        else:
            dtype = np.int64 if row.dtype == "int64" else np.float32
            feeds[row.name] = np.array([4 if row.name == "steps" else row.default], dtype=dtype)
    session = onnxruntime.InferenceSession(
        tmp_path / "bundle" / "solve.onnx", providers=["CPUExecutionProvider"]
    )
    state = np.asarray(session.run(None, feeds)[0])
    loaded = VSTFlowMatchingModule.load_from_checkpoint(
        named, map_location="cpu", weights_only=False
    ).eval()
    with np.load(local_file(STATS)) as stats:
        solve = Solve(loaded, stats["mean"], stats["std"], "euler")
    with torch.no_grad():
        want = solve(*(torch.from_numpy(feeds[row.name]) for row in solve.inputs)).numpy()

    np.testing.assert_allclose(state, want, atol=_GRAPH_ATOL, rtol=0)
