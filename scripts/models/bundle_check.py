"""Check an exported bundle of one model against the released v3 manifest and the torch path.

Limits are the module constants below, fixed before the first run. Four checks, real
validation clips, CPU unless named:

  inputs     the manifest's ``inputs`` equal the released sound-match-model-v3 manifest's
  graph      onnxruntime runs ``solve.onnx`` as torch runs ``export.Solve``, several settings
  features   the graph from raw audio against ``sample_batch`` on the stored dataset columns
  devices    torch on CUDA against torch on CPU, split into front ends and solver

Typical usage::

    .venv/bin/python scripts/models/bundle_check.py --ckpt last.ckpt --stats stats.npz \\
        --bundle bundle --v3-manifest manifest.json --source /data/audio --stored /data/derived \\
        --out local/models/joint_mel/bundle-check.json
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import lance
import numpy as np
import onnxruntime
import torch

from synth_setter.data import LanceMapDataset, PrepareBatchCollate, load_dataset_statistics
from synth_setter.export import SOLVE_INPUTS, Solve
from synth_setter.model import VSTFlowMatchingModule
from synth_setter.params import ParamSpec, decode_model_output, require_note_params

log = logging.getLogger(__name__)

V3_MANIFEST_SHA256 = "687febb36148a9cf5f521b486d982d292dda7d13f17be69de199446ddb24c361"
# onnxruntime against torch, both on CPU, max abs in model space.
GRAPH_LIMIT = 1e-4
# The graph from raw audio against sampling from the stored columns, max abs in model space:
# the bound tests/test_export_e2e.py holds its own front ends to.
FEATURES_LIMIT = 2e-3
STEPS = 4
GRAPH_CLIPS = 2
FEATURE_CLIPS = 8
SETTINGS: tuple[dict[str, float], ...] = (
    {},
    {"draw_note": 1},
    {"keep_pitch": 0, "keep_loudness": 0},
    {"use_sketch": 0},
    {"use_content": 0},
    {"content_cfg": 0.5, "sketch_cfg": 4.0, "steps": 7},
)


def feeds(
    clip: np.ndarray, noise: np.ndarray, settings: dict[str, float]
) -> dict[str, np.ndarray]:
    """Build one feed per v3 input: the clip as content and sketch, noise, then values.

    :param clip: ``(1, 2, samples)`` waveform.
    :param noise: ``(1, params)`` initial state.
    :param settings: Value inputs that differ from their default; ``steps`` defaults to STEPS.
    :returns: Feeds by input name.
    """
    values = {"steps": STEPS, **settings}
    built = {}
    for row in SOLVE_INPUTS:
        if row.kind == "audio":
            built[row.name] = clip
        elif row.kind == "noise":
            built[row.name] = noise
        else:
            dtype = np.int64 if row.dtype == "int64" else np.float32
            built[row.name] = np.array([values.get(row.name, row.default)], dtype=dtype)
    return built


def run_torch(solve: Solve, fed: dict[str, np.ndarray], device: str) -> np.ndarray:
    """Run the torch form of the graph.

    :param solve: The module ``solve.onnx`` was exported from.
    :param fed: Feeds by input name.
    :param device: Torch device ``solve`` is on.
    :returns: ``(1, params)`` state.
    """
    with torch.no_grad():
        return (
            solve(*(torch.from_numpy(fed[row.name]).to(device) for row in solve.inputs))
            .cpu()
            .numpy()
        )


def key(row: np.ndarray, spec: ParamSpec) -> int:
    """Decode the note key of one model-space row.

    :param row: Model-space parameters.
    :param spec: Spec the row is encoded with.
    :returns: MIDI pitch.
    """
    _, note = decode_model_output(np.asarray(row, dtype=np.float32), spec)
    return require_note_params(note)["pitch"]


def main() -> None:
    """Run the four checks and write them as JSON.

    :raises SystemExit: A limit is exceeded, or the v3 manifest is not the released one.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--v3-manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Root with val.lance audio.")
    parser.add_argument("--stored", type=Path, required=True, help="Root with stored columns.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--joint-keep", choices=("ignore", "noise"), default="ignore")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    torch.set_num_threads(4)
    result: dict[str, object] = {"limits": {"graph": GRAPH_LIMIT, "features": FEATURES_LIMIT}}

    v3_bytes = args.v3_manifest.read_bytes()
    if hashlib.sha256(v3_bytes).hexdigest() != V3_MANIFEST_SHA256:
        raise SystemExit(f"{args.v3_manifest} is not the released v3 manifest")
    manifest_bytes = (args.bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    session = onnxruntime.InferenceSession(
        args.bundle / "solve.onnx", options, providers=["CPUExecutionProvider"]
    )
    result["inputs"] = {
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_inputs_equal_v3": manifest["inputs"] == json.loads(v3_bytes)["inputs"],
        "graph_inputs_equal_manifest": [i.name for i in session.get_inputs()]
        == [row["name"] for row in manifest["inputs"]],
        "graph_outputs": [o.name for o in session.get_outputs()],
    }

    model = VSTFlowMatchingModule.load_from_checkpoint(
        args.ckpt, map_location="cpu", weights_only=False
    ).eval()
    model.hparams["sample_method"] = "euler"
    sketch = model._sketch_controls
    assert sketch is not None
    mean, std = load_dataset_statistics(args.stored)
    with np.load(args.stats) as stats:
        solve = Solve(model, stats["mean"], stats["std"], "euler", args.joint_keep).eval()
    stored = lance.dataset(str(args.stored / "val.lance"))
    rows = list(range(FEATURE_CLIPS))
    source_rows = stored.take(rows, columns=["source_row"]).to_pydict()["source_row"]
    audio = lance.dataset(str(args.source / "val.lance")).take(source_rows, columns=["audio"])
    clips = [
        np.asarray(clip, dtype=np.float32).reshape(1, 2, -1) for clip in audio.to_pydict()["audio"]
    ]
    spec = model._param_spec
    width = spec.encoded_width
    noise = np.random.default_rng(0).standard_normal((FEATURE_CLIPS, 1, width)).astype(np.float32)

    graph = []
    for index in range(GRAPH_CLIPS):
        for settings in SETTINGS:
            fed = feeds(clips[index], noise[index], settings)
            got = np.asarray(session.run(None, fed)[0])
            worst = float(np.abs(got - run_torch(solve, fed, "cpu")).max())
            graph.append({"clip": index, "settings": settings, "max_abs": worst})
            log.info("graph %s", json.dumps(graph[-1]))
    result["graph"] = {
        "cases": graph,
        "max_abs": max(case["max_abs"] for case in graph),
        "pass": all(case["max_abs"] <= GRAPH_LIMIT for case in graph),
    }

    dataset = LanceMapDataset(
        args.stored / "val.lance", columns=["param_array", "mel_spec", sketch.column]
    )
    batch = PrepareBatchCollate(mean=mean, std=std, ot=False, sketch=sketch)(
        dataset.__getitems__(rows)
    )
    mel, controls = batch["mel"], batch["sketch_ctrl"]
    assert mel is not None and controls is not None
    from_columns = model.sample_batch(
        {"mel": mel, "sketch_ctrl": controls},
        noise=torch.from_numpy(noise[:, 0]),
        content_cfg_strength=2.0,
        sketch_cfg_strength=2.0,
        sample_steps=STEPS,
    ).numpy()
    from_audio = np.concatenate(
        [
            np.asarray(session.run(None, feeds(clip, noise[i], {}))[0])
            for i, clip in enumerate(clips)
        ]
    )
    settings = {
        row.name: torch.tensor(
            [row.default], dtype=torch.int64 if row.dtype == "int64" else torch.float32
        )
        for row in solve.inputs
        if row.kind == "value"
    }
    with torch.no_grad():
        front_mel = torch.cat([solve.mel(torch.from_numpy(clip)) for clip in clips])
        front_controls = torch.cat(
            [solve._controls(torch.from_numpy(clip), settings) for clip in clips]
        )
    difference = np.abs(from_audio - from_columns)
    pitch = slice(2, 386)
    result["features"] = {
        "rows": FEATURE_CLIPS,
        "max_abs": float(difference.max()),
        "mean_abs": float(difference.mean()),
        "max_abs_per_row": [float(row.max()) for row in difference],
        "same_note_key": int(
            sum(
                key(a, spec) == key(b, spec) for a, b in zip(from_audio, from_columns, strict=True)
            )
        ),
        "mel_max_abs_standardised": float((front_mel - mel).abs().max()),
        "mel_mean_abs_standardised": float((front_mel - mel).abs().mean()),
        "sketch_tracks_max_abs": float((front_controls[:, :2] - controls[:, :2]).abs().max()),
        "sketch_pitch_max_abs": float((front_controls[:, pitch] - controls[:, pitch]).abs().max()),
        "sketch_pitch_cells_differing_over_0.05": int(
            ((front_controls[:, pitch] - controls[:, pitch]).abs() > 0.05).sum()
        ),
        "sketch_pitch_cells": int(controls[:, pitch].numel()),
        "sketch_mel_group_max_abs": float(
            (front_controls[:, 386:] - controls[:, 386:]).abs().max()
        ),
        "pass": bool(difference.max() <= FEATURES_LIMIT),
    }
    log.info("features %s", json.dumps(result["features"]))

    if torch.cuda.is_available():
        fed = feeds(clips[0], noise[0], {})
        on_cpu = run_torch(solve, fed, "cpu")
        with torch.no_grad():
            cpu_mel = solve.mel(torch.from_numpy(clips[0]))
            cpu_controls = solve._controls(torch.from_numpy(clips[0]), settings)
        solve.to("cuda")
        on_cuda = run_torch(solve, fed, "cuda")
        cuda_settings = {name: value.cuda() for name, value in settings.items()}
        with torch.no_grad():
            cuda_clip = torch.from_numpy(clips[0]).cuda()
            cuda_mel = solve.mel(cuda_clip).cpu()
            cuda_controls = solve._controls(cuda_clip, cuda_settings).cpu()
        model.to("cuda")
        # The CPU's features on both devices: what the solver alone differs by.
        same_features = {"mel": cpu_mel.cuda(), "sketch_ctrl": cpu_controls.cuda()}
        solver_cuda = (
            model.sample_batch(
                same_features,
                noise=torch.from_numpy(noise[0]).cuda(),
                content_cfg_strength=2.0,
                sketch_cfg_strength=2.0,
                sample_steps=STEPS,
            )
            .cpu()
            .numpy()
        )
        # TF32 is the CUDA default for convolutions; without it the device computes in float32.
        tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        solver_cuda_float32 = (
            model.sample_batch(
                same_features,
                noise=torch.from_numpy(noise[0]).cuda(),
                content_cfg_strength=2.0,
                sketch_cfg_strength=2.0,
                sample_steps=STEPS,
            )
            .cpu()
            .numpy()
        )
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
        model.to("cpu")
        solve.to("cpu")
        solver_cpu = model.sample_batch(
            {"mel": cpu_mel, "sketch_ctrl": cpu_controls},
            noise=torch.from_numpy(noise[0]),
            content_cfg_strength=2.0,
            sketch_cfg_strength=2.0,
            sample_steps=STEPS,
        ).numpy()
        result["devices"] = {
            "torch_cuda_vs_torch_cpu_max_abs": float(np.abs(on_cuda - on_cpu).max()),
            "solver_alone_same_features_max_abs": float(np.abs(solver_cuda - solver_cpu).max()),
            "solver_alone_tf32_off_max_abs": float(np.abs(solver_cuda_float32 - solver_cpu).max()),
            "tf32_was_on": {"cudnn": tf32[0], "matmul": tf32[1]},
            "mel_max_abs_standardised": float((cuda_mel - cpu_mel).abs().max()),
            "sketch_tracks_max_abs": float(
                (cuda_controls[:, :2] - cpu_controls[:, :2]).abs().max()
            ),
            "sketch_pitch_max_abs": float(
                (cuda_controls[:, pitch] - cpu_controls[:, pitch]).abs().max()
            ),
            "sketch_pitch_cells_zeroed_on_one_device_only": int(
                ((cuda_controls[:, pitch] == 0) != (cpu_controls[:, pitch] == 0)).sum()
            ),
            "sketch_mel_group_max_abs": float(
                (cuda_controls[:, 386:] - cpu_controls[:, 386:]).abs().max()
            ),
        }
        log.info("devices %s", json.dumps(result["devices"]))

    inputs = result["inputs"]
    assert isinstance(inputs, dict)
    result["pass"] = bool(
        inputs["manifest_inputs_equal_v3"]
        and inputs["graph_inputs_equal_manifest"]
        and result["graph"]["pass"]  # type: ignore[index]
        and result["features"]["pass"]  # type: ignore[index]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    log.info("pass %s", result["pass"])
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
