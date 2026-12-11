"""A checkpoint exports as a v2 bundle whose solve graph reproduces ``sample_batch``."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pytest
import torch

from synth_setter.data import _mel_sketch_group
from synth_setter.export import (
    SAMPLE_RATE,
    SAMPLES,
    SOLVE_INPUTS,
    Solve,
    export_bundle,
)
from synth_setter.fill import make_spectrogram, pool_stored_sketch
from synth_setter.model import SampleMethod, VSTFlowMatchingModule
from synth_setter.params import EventTensors
from synth_setter.sketch import NUM_SKETCH_TRACK_ROWS, SKETCH_PITCH_SLICE
from synth_setter.sketch_adherence import extract_sketch_controls_batch
from tests.conftest import PATHS, REPO_ROOT

# Sampler steps of every export test; CPU-only CI runs these.
_STEPS = 5
# The graph's float32 mel differs from the float64 dataset mel by up to 7e-3 dB.
_FEATURE_ATOL = 2e-3
_GRAPH_ATOL = 2e-5
_DATA = Path(__file__).parent / "data"
# Tiny checkpoints written by the full repository: a conditional and a joint-sketch mel model.
NATIVE = ("native_cond_mel", "native_joint_mel")


def _clip() -> np.ndarray:
    """Return a decaying two-partial tone, different per channel: every sketch track is live.

    :returns: ``(1, 2, SAMPLES)`` float32 waveform.
    """
    t = np.arange(SAMPLES) / SAMPLE_RATE
    left = 0.4 * np.sin(2 * np.pi * 220 * t) * np.exp(-t) + 0.1 * np.sin(2 * np.pi * 440 * t)
    right = 0.3 * np.sin(2 * np.pi * 220 * t + 0.3) * np.exp(-1.5 * t)
    return np.stack([left, right])[None].astype(np.float32)


def _noise(width: int = 92) -> np.ndarray:
    return np.random.default_rng(17).standard_normal((1, width)).astype(np.float32)


@pytest.fixture(scope="module")
def bundles(
    trained_runs: dict[str, Path], dataset_root: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Path]:
    """Export each tiny checkpoint once: Euler everywhere, plus RK4 for the sketch path.

    :param trained_runs: Run directory per path.
    :param dataset_root: Tiny dataset holding ``stats.npz``.
    :param tmp_path_factory: Pytest session temp factory.
    :returns: Bundle directory per ``path`` and for ``sketch-rk4``.
    """
    root = tmp_path_factory.mktemp("bundles")
    wanted: list[tuple[str, str, SampleMethod]] = [(path, path, "euler") for path in PATHS]
    wanted.append(("sketch-rk4", "sketch", "rk4"))
    wanted.extend((name, name, "euler") for name in NATIVE)
    stats = str(dataset_root / "stats.npz")
    for name, path, method in wanted:
        export_bundle(str(_checkpoint(trained_runs, path)), stats, root / name, method)
    joint = str(_checkpoint(trained_runs, "native_joint_mel"))
    export_bundle(joint, stats, root / "native_joint_mel-noise", "euler", joint_drop="noise")
    return {path.name: path for path in root.iterdir()}


def _checkpoint(trained_runs: dict[str, Path], path: str) -> Path:
    """Return the checkpoint of a trained path or of a full-repository fixture.

    :param trained_runs: Run directory per path.
    :param path: One of ``PATHS`` or ``NATIVE``.
    :returns: Checkpoint file.
    """
    if path in NATIVE:
        return _DATA / f"{path}.ckpt"
    return trained_runs[path] / "checkpoints" / "last.ckpt"


def _model(checkpoint: Path, method: str) -> VSTFlowMatchingModule:
    model = VSTFlowMatchingModule.load_from_checkpoint(
        checkpoint, map_location="cpu", weights_only=False
    ).eval()
    model.hparams["sample_method"] = method
    return model


def _session(bundle: Path) -> onnxruntime.InferenceSession:
    return onnxruntime.InferenceSession(bundle / "solve.onnx", providers=["CPUExecutionProvider"])


def _state(session: onnxruntime.InferenceSession, feeds: dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(session.run(None, feeds)[0])


def _feeds(session: onnxruntime.InferenceSession, **overrides: object) -> dict[str, np.ndarray]:
    """Build one feed per graph input: the clip, the fixed noise, declared defaults.

    :param session: Loaded ``solve.onnx``.
    :param **overrides: Value inputs that differ from their default.
    :returns: Feeds by input name.
    """
    rows = {row.name: row for row in SOLVE_INPUTS}
    feeds = {}
    for graph_input in session.get_inputs():
        row = rows[graph_input.name]
        if row.kind == "audio":
            feeds[row.name] = _clip()
        elif row.kind == "noise":
            feeds[row.name] = _noise()
        else:
            dtype = np.int64 if row.dtype == "int64" else np.float32
            feeds[row.name] = np.array([overrides.get(row.name, row.default)], dtype=dtype)
    feeds["steps"] = np.array([overrides.get("steps", _STEPS)], dtype=np.int64)
    return feeds


def _stored_controls(model: VSTFlowMatchingModule, mel: np.ndarray, stats: Path) -> torch.Tensor:
    """Extract the clip's sketch as fill stores it and the datamodule prepares it.

    :param model: Sketch checkpoint.
    :param mel: Unstandardised ``(1, 2, 128, 401)`` mel of the clip.
    :param stats: The dataset's ``stats.npz``.
    :returns: ``(1, controls, 32)`` sketch.
    """
    spec = model._sketch_controls
    assert spec is not None
    audio = torch.from_numpy(_clip())
    controls = pool_stored_sketch(extract_sketch_controls_batch(audio, SAMPLE_RATE))
    pitch = controls[:, SKETCH_PITCH_SLICE]
    assert pitch.max() > spec.pitch_zero_threshold
    controls[:, SKETCH_PITCH_SLICE] = pitch.where(pitch >= spec.pitch_zero_threshold, 0.0)
    if not spec.has_mel_group:
        return controls
    with np.load(stats) as loaded:
        group = _mel_sketch_group(mel, loaded["mean"], loaded["std"], spec.num_frames)
    return torch.cat((controls, torch.from_numpy(group)), dim=1)


def _reference(run: Path, stats: Path, method: str, controls: torch.Tensor | None = None):
    """Sample with ``sample_batch`` from features made by the repository's own front ends.

    :param run: Checkpoint file.
    :param stats: The dataset's ``stats.npz``.
    :param method: Solver.
    :param controls: Sketch replacing the extracted one.
    :returns: ``(1, 92)`` model-space parameters.
    """
    model = _model(run, method)
    mel = make_spectrogram(torch.from_numpy(_clip()), SAMPLE_RATE).numpy()
    with np.load(stats) as loaded:
        standardised = ((mel - loaded["mean"]) / loaded["std"]).astype(np.float32)
    batch: dict[str, torch.Tensor | None] = {"mel": torch.from_numpy(standardised)}
    if model._sketch_controls is not None:
        batch["sketch_ctrl"] = (
            _stored_controls(model, mel, stats) if controls is None else controls
        )
    return model.sample_batch(
        batch,
        noise=torch.from_numpy(_noise()),
        content_cfg_strength=2.0,
        sketch_cfg_strength=2.0,
        sample_steps=_STEPS,
    ).numpy()


@pytest.mark.parametrize(
    ("bundle", "path", "method"),
    [(path, path, "euler") for path in (*PATHS, *NATIVE)] + [("sketch-rk4", "sketch", "rk4")],
)
def test_solve_graph_reproduces_sample_batch_from_raw_audio(
    bundles: dict[str, Path],
    trained_runs: dict[str, Path],
    dataset_root: Path,
    bundle: str,
    path: str,
    method: str,
) -> None:
    session = _session(bundles[bundle])
    state = _state(session, _feeds(session))
    want = _reference(_checkpoint(trained_runs, path), dataset_root / "stats.npz", method)
    assert state.dtype == np.float32 and state.shape == (1, 92)
    np.testing.assert_allclose(state, want, rtol=0, atol=_FEATURE_ATOL)


@pytest.mark.parametrize(("path", "channels"), [("sketch", 386), ("sketch_mel", 514)])
def test_a_drawn_note_replaces_the_extracted_sketch_and_keeps_the_mel_group(
    bundles: dict[str, Path],
    trained_runs: dict[str, Path],
    dataset_root: Path,
    path: str,
    channels: int,
) -> None:
    session = _session(bundles[path])
    note = {"note_pitch": 64, "note_start": 0.5, "note_end": 3.0}
    state = _state(
        session, _feeds(session, draw_note=1, note_loudness=0.25, note_centroid=-0.2, **note)
    )
    frames = np.arange(32) / 8
    active = (frames >= note["note_start"]) & (frames < note["note_end"])
    drawn = np.zeros((1, channels, 32), dtype=np.float32)
    drawn[0, 0] = np.where(active, 0.25, -1.0)
    drawn[0, 1] = np.where(active, -0.2, -1.0)
    drawn[0, NUM_SKETCH_TRACK_ROWS + 3 * note["note_pitch"]] = active
    if channels > 386:
        # The mel group has no input: it stays the sketch clip's.
        stats = dataset_root / "stats.npz"
        mel = make_spectrogram(torch.from_numpy(_clip()), SAMPLE_RATE).numpy()
        model = _model(_checkpoint(trained_runs, path), "euler")
        drawn[:, 386:] = _stored_controls(model, mel, stats)[:, 386:].numpy()
    want = _reference(
        _checkpoint(trained_runs, path),
        dataset_root / "stats.npz",
        "euler",
        torch.from_numpy(drawn),
    )
    np.testing.assert_allclose(state, want, rtol=0, atol=_FEATURE_ATOL)


@pytest.mark.parametrize(
    ("path", "bundle", "settings"),
    [
        *(
            ("sketch", "sketch", settings)
            for settings in (
                {"use_content": 0},
                {"use_sketch": 0},
                {"use_content": 0, "use_sketch": 0},
                {"keep_pitch": 0, "keep_loudness": 0},
                {"content_cfg": 0.5, "sketch_cfg": 4.0, "steps": 7},
            )
        ),
        ("native_joint_mel", "native_joint_mel", {"use_sketch": 0}),
        ("native_joint_mel", "native_joint_mel", {"use_content": 0}),
    ],
)
def test_solve_graph_equals_the_torch_module_for_every_setting(
    bundles: dict[str, Path],
    trained_runs: dict[str, Path],
    dataset_root: Path,
    settings: dict[str, float],
    path: str,
    bundle: str,
) -> None:
    session = _session(bundles[bundle])
    feeds = _feeds(session, **settings)
    model = _model(_checkpoint(trained_runs, path), "euler")
    with np.load(dataset_root / "stats.npz") as stats:
        solve = Solve(
            model,
            stats["mean"],
            stats["std"],
            "euler",
            "noise" if bundle.endswith("-noise") else "ignore",
        )
    with torch.no_grad():
        want = solve(*(torch.from_numpy(feeds[row.name]) for row in solve.inputs)).numpy()
    state = _state(session, feeds)
    default = _state(session, _feeds(session, steps=feeds["steps"][0]))
    np.testing.assert_allclose(state, want, rtol=0, atol=_GRAPH_ATOL)
    # The setting moved the state by far more than the tolerance it is compared at.
    assert np.abs(state - default).max() > 10 * _GRAPH_ATOL


def test_float32_step_size_equals_the_double_one_for_every_allowed_step_count() -> None:
    row = next(row for row in SOLVE_INPUTS if row.name == "steps")
    steps = np.arange(int(row.low), int(row.high) + 1)
    in_graph = np.float32(1.0) / steps.astype(np.float32)
    in_integrate_flow = (1.0 / steps.astype(np.float64)).astype(np.float32)
    assert np.array_equal(in_graph, in_integrate_flow)


def test_value_inputs_are_clamped_to_their_declared_range(bundles: dict[str, Path]) -> None:
    session = _session(bundles["baseline"])
    low = _state(session, _feeds(session, steps=0, content_cfg=-5.0, use_content=7))
    edge = _state(session, _feeds(session, steps=1, content_cfg=0.0, use_content=1))
    assert low.tobytes() == edge.tobytes()


@pytest.mark.parametrize("path", (*PATHS, *NATIVE))
def test_manifest_declares_the_files_and_inputs_the_contract_requires(
    bundles: dict[str, Path], path: str
) -> None:
    bundle = bundles[path]
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert list(manifest) == ["schemaVersion", "graphs", "state", "plugin", "inputs"]
    assert manifest["schemaVersion"] == "2.0"
    assert [(g["file"], g["device"]) for g in manifest["graphs"]] == [
        ("solve.onnx", "any"),
        ("events.onnx", "cpu"),
    ]
    for entry in (*manifest["graphs"], manifest["state"]):
        data = (bundle / entry["file"]).read_bytes()
        assert entry["bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    # A .fxp is a 60-byte header, then the CLAP state.
    preset = (REPO_ROOT / "presets" / "surge-simple.fxp").read_bytes()
    assert (bundle / "state.bin").read_bytes() == preset[60:]
    assert manifest["plugin"] == {"id": "com.tinaudio.surge-xt-134", "versions": ["1.3.4"]}

    solve = _session(bundle)
    declared = {row["name"]: row for row in manifest["inputs"]}
    assert [i.name for i in solve.get_inputs()] == list(declared)
    for graph_input in solve.get_inputs():
        row = declared[graph_input.name]
        if row["kind"] == "audio":
            assert (graph_input.type, graph_input.shape) == ("tensor(float)", [1, 2, SAMPLES])
            assert row == {"name": row["name"], "kind": "audio", "sampleRate": SAMPLE_RATE}
        elif row["kind"] == "noise":
            assert (graph_input.type, graph_input.shape) == ("tensor(float)", [1, 92])
            assert row == {"name": "noise", "kind": "noise"}
        else:
            assert graph_input.shape == [1]
            integer = graph_input.type == "tensor(int64)"
            assert integer or graph_input.type == "tensor(float)"
            assert isinstance(row["default"], int if integer else float)
    # Every sketch checkpoint, with a mel group or not, declares the released v3 bundle's inputs.
    v3_inputs = json.loads((_DATA / "sound_match_model_v3_inputs.json").read_text())
    assert ("sketch" in declared) == (path != "baseline")
    assert (manifest["inputs"] == v3_inputs) == (path != "baseline")

    events = onnxruntime.InferenceSession(
        bundle / "events.onnx", providers=["CPUExecutionProvider"]
    )
    (state_in,) = events.get_inputs()
    (state_out,) = solve.get_outputs()
    assert (
        (state_in.name, state_in.type)
        == (state_out.name, state_out.type)
        == (
            "state",
            "tensor(float)",
        )
    )
    assert [o.name for o in events.get_outputs()] == list(EventTensors._fields)


def test_solve_graph_carries_no_per_node_exporter_metadata(bundles: dict[str, Path]) -> None:
    model = onnx.load(bundles["sketch"] / "solve.onnx")
    graphs, nodes = [model.graph], 0
    while graphs:
        for node in graphs.pop().node:
            nodes += 1
            assert not node.metadata_props
            graphs.extend(a.g for a in node.attribute if a.type == onnx.AttributeProto.GRAPH)
    assert nodes > len(model.graph.node)


def test_keep_inputs_of_a_joint_sketch_bundle_do_nothing_by_default(
    bundles: dict[str, Path],
) -> None:
    session = _session(bundles["native_joint_mel"])
    kept = _state(session, _feeds(session))
    dropped = _state(session, _feeds(session, keep_pitch=0, keep_loudness=0, keep_centroid=0))
    assert dropped.tobytes() == kept.tobytes()


def test_keep_inputs_of_a_joint_sketch_bundle_noise_the_group_when_exported_so(
    bundles: dict[str, Path], dataset_root: Path
) -> None:
    session = _session(bundles["native_joint_mel-noise"])
    feeds = _feeds(session, keep_pitch=0, keep_loudness=0)
    model = _model(_DATA / "native_joint_mel.ckpt", "euler")
    with np.load(dataset_root / "stats.npz") as stats:
        solve = Solve(model, stats["mean"], stats["std"], "euler", "noise")
    with torch.no_grad():
        want = solve(*(torch.from_numpy(feeds[row.name]) for row in solve.inputs)).numpy()
    state = _state(session, feeds)
    # The random fixture follows its sketch weakly: a tenth of the usual tolerance and floor.
    np.testing.assert_allclose(state, want, rtol=0, atol=_GRAPH_ATOL / 10)
    assert np.abs(state - _state(session, _feeds(session))).max() > _GRAPH_ATOL
