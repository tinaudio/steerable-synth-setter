"""A registry entry that is not ``surge_simple`` trains, exports and renders under its own names.

It stops where a dataset starts: no fill, no datamodule, no train or eval entrypoint.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime
import pytest
import torch
from hydra.utils import instantiate
from lightning import Trainer
from torch.utils.data import DataLoader

from synth_setter.data import PrepareBatchCollate
from synth_setter.export import export_bundle
from synth_setter.model import VSTFlowMatchingModule
from synth_setter.params import (
    ContinuousParameter,
    EventTensors,
    NoteDurationParameter,
    ParamSpec,
    decode_model_output,
    require_note_params,
)
from synth_setter.render import RenderConfig, make_renderer
from synth_setter.render_wclap import WclapRenderer
from synth_setter.synths import SURGE_SIMPLE_PARAM_SPEC, SYNTHS, Synth
from tests.conftest import NODE, WCLAP_MODULE, compose_cfg
from tests.fixture import MEL_SHAPE
from tests.toy_spec import TOY, TOY_CLAP_IDS, TOY_PARAM_SPEC, TOY_SYNTH, TOY_VELOCITY

_ROWS = 4


@pytest.fixture(scope="module")
def registered(request: pytest.FixtureRequest) -> None:
    """Register the toy spec for this module's tests: an entry, and no other change.

    :param request: Fixture request; the entry is removed at module teardown.
    """
    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    patch.setitem(SYNTHS, TOY, TOY_SYNTH)


def _batches(spec: ParamSpec, count: int) -> DataLoader[dict[str, torch.Tensor]]:
    """Return in-memory batches of stored columns behind the training collate.

    :param spec: Spec the parameter rows are drawn from.
    :param count: Number of batches.
    :returns: Loader of model batches.
    """
    rng = np.random.default_rng(0)
    stored = [
        {
            "param_array": torch.from_numpy(
                np.stack([spec.encode(*spec.sample(rng)) for _ in range(_ROWS)])
            ),
            "mel_spec": torch.from_numpy(
                rng.standard_normal((_ROWS, *MEL_SHAPE), dtype=np.float32)
            ),
        }
        for _ in range(count)
    ]
    collate = PrepareBatchCollate(
        mean=np.zeros(MEL_SHAPE, np.float32),
        std=np.ones(MEL_SHAPE, np.float32),
        ot=True,
        sketch=None,
    )
    return DataLoader(stored, batch_size=None, collate_fn=collate)  # pyright: ignore[reportArgumentType]


def _model(name: str, tmp_path: Path) -> VSTFlowMatchingModule:
    cfg = compose_cfg(
        "train", tmp_path, ["experiment=baseline", "debug=smoke", f"param_spec={name}"]
    )
    return instantiate(cfg.model)


def _trainer(tmp_path: Path) -> Trainer:
    return Trainer(
        accelerator="cpu",
        max_steps=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )


@pytest.fixture(scope="module")
def toy_run(registered: None, tmp_path_factory: pytest.TempPathFactory) -> tuple[Trainer, Path]:
    """Train and validate the toy spec for two steps and save its checkpoint.

    :param registered: The toy registry entry.
    :param tmp_path_factory: Pytest session temp factory.
    :returns: The trainer and the checkpoint path.
    """
    tmp_path = tmp_path_factory.mktemp("toy")
    trainer = _trainer(tmp_path)
    trainer.fit(_model(TOY, tmp_path), _batches(TOY_PARAM_SPEC, 2), _batches(TOY_PARAM_SPEC, 1))
    trainer.save_checkpoint(tmp_path / "toy.ckpt")
    return trainer, tmp_path / "toy.ckpt"


def test_second_spec_trains_and_logs_metrics_under_its_own_parameter_names(
    toy_run: tuple[Trainer, Path],
) -> None:
    logged = set(toy_run[0].callback_metrics)

    per_param = {
        name for name in logged if name.startswith("train/per_param_velocity_endpoint_mse/")
    }
    assert per_param == {
        f"train/per_param_velocity_endpoint_mse/{name}"
        for name in ("brightness", "bite", "tail", "note_start_and_end", "pitch")
    }
    assert "val/pitch_residual_nearest_mean_semitones" in logged


def test_second_spec_checkpoint_reloads_as_that_spec_and_samples_rows_it_decodes(
    toy_run: tuple[Trainer, Path],
) -> None:
    model = VSTFlowMatchingModule.load_from_checkpoint(toy_run[1], weights_only=False).eval()
    batch = next(iter(_batches(TOY_PARAM_SPEC, 1)))

    with torch.no_grad():
        rows = model.sample_batch(
            batch, noise=batch["noise"], content_cfg_strength=1.0, sketch_cfg_strength=0.0
        )

    assert model.hparams["param_spec"] == TOY
    assert (
        rows.shape
        == (_ROWS, TOY_PARAM_SPEC.encoded_width)
        != (
            _ROWS,
            SURGE_SIMPLE_PARAM_SPEC.encoded_width,
        )
    )
    encoded = TOY_PARAM_SPEC.model_to_encoded(rows.numpy())
    synth, note = decode_model_output(rows[0].numpy(), TOY_PARAM_SPEC)
    assert synth["brightness"] == pytest.approx(0.2 + 0.7 * float(encoded[0, 0]))
    assert note["pitch"] in range(36, 48)


def test_spec_without_a_pitch_validates_without_the_pitch_residuals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    unpitched = ParamSpec(
        [ContinuousParameter(name="level")], [NoteDurationParameter("note_start_and_end", 1.0)]
    )
    monkeypatch.setitem(SYNTHS, "unpitched", Synth(unpitched))
    trainer = _trainer(tmp_path)

    trainer.validate(_model("unpitched", tmp_path), _batches(unpitched, 1), verbose=False)

    assert "val/param_mse" in trainer.callback_metrics
    assert not [name for name in trainer.callback_metrics if "pitch_residual" in name]


def test_model_of_one_spec_refuses_a_checkpoint_of_another(
    registered: None, tmp_path: Path
) -> None:
    model = _model(TOY, tmp_path)

    with pytest.raises(ValueError, match="'surge_simple' is not this model's 'toy'"):
        model.on_load_checkpoint({"hyper_parameters": {"param_spec": "surge_simple"}})


def test_checkpoint_without_a_recorded_spec_loads_as_surge_simple(
    toy_run: tuple[Trainer, Path], tmp_path: Path
) -> None:
    checkpoint = torch.load(toy_run[1], weights_only=False)
    del checkpoint["hyper_parameters"]["param_spec"]
    torch.save(checkpoint, tmp_path / "unrecorded.ckpt")

    # The toy weights are 6 wide, so the load fails on the width surge_simple gives it.
    with pytest.raises(ValueError, match="surge_simple encoded width 92"):
        VSTFlowMatchingModule.load_from_checkpoint(
            tmp_path / "unrecorded.ckpt", weights_only=False
        )


def _render_config(backend: str) -> RenderConfig:
    return RenderConfig.model_validate(
        {
            "param_spec": TOY,
            "sample_rate": 44100,
            "channels": 2,
            "velocity": TOY_VELOCITY,
            "signal_duration_seconds": 2.5,
            "backend": backend,
            "wclap": {"module_path": WCLAP_MODULE, "node_path": NODE, "seed": 0},
        }
    )


_DULL = {"brightness": 0.2, "bite": 0.3, "tail": 0.2}
_BRIGHT = {**_DULL, "brightness": 0.9}
_NOTE = (40, TOY_VELOCITY, (0.0, 1.5))


@pytest.mark.requires_wclap
def test_second_spec_renders_through_the_wclap_and_its_parameter_changes_the_audio(
    registered: None,
) -> None:
    renderer = make_renderer(_render_config("wclap"))
    assert isinstance(renderer, WclapRenderer)
    try:
        dull, again, bright = (renderer.render(p, *_NOTE) for p in (_DULL, _DULL, _BRIGHT))
    finally:
        renderer.close()

    assert dull.shape == (2, 110_250) and np.abs(dull).max() > 1e-3
    # Seeded renders repeat, so the difference is the parameter's.
    assert np.array_equal(dull, again) and not np.array_equal(dull, bright)


@pytest.mark.requires_surgepy
def test_second_spec_renders_through_surgepy_by_its_own_map(registered: None) -> None:
    audio = make_renderer(_render_config("surgepy")).render(_BRIGHT, *_NOTE)

    assert audio.shape == (2, 110_250) and np.abs(audio).max() > 1e-3


def test_render_config_refuses_a_velocity_other_than_the_spec_fixes(registered: None) -> None:
    values = _render_config("surgepy").model_dump() | {"velocity": 100}

    with pytest.raises(ValueError, match="velocity 100 is not the 80 that param_spec 'toy'"):
        RenderConfig.model_validate(values)


def test_spec_without_a_plugin_is_refused_by_the_renderer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(SYNTHS, TOY, Synth(TOY_PARAM_SPEC))

    with pytest.raises(ValueError, match="param_spec 'toy' declares no plugin"):
        make_renderer(_render_config("surgepy"))


@pytest.fixture(scope="module")
def toy_bundle(toy_run: tuple[Trainer, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export the toy checkpoint under an entry with its own plugin id and state layout.

    :param toy_run: The trainer and the toy checkpoint.
    :param tmp_path_factory: Pytest session temp factory.
    :returns: Bundle directory.
    """
    root = tmp_path_factory.mktemp("toy-bundle")
    (root / "toy.state").write_bytes(b"HEAD" + b"toy state")
    np.savez(root / "stats.npz", mean=np.zeros(MEL_SHAPE), std=np.ones(MEL_SHAPE))
    assert TOY_SYNTH.plugin is not None
    plugin = replace(
        TOY_SYNTH.plugin,
        clap_id="com.example.toy",
        versions=("0.1", "0.2"),
        state_path=root / "toy.state",
        state_header_bytes=4,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(SYNTHS, TOY, replace(TOY_SYNTH, plugin=plugin))
        export_bundle(
            str(toy_run[1]), str(root / "stats.npz"), root / "bundle", "euler", device="cpu"
        )
    return root / "bundle"


def test_second_spec_bundle_carries_its_own_plugin_and_state(toy_bundle: Path) -> None:
    manifest = json.loads((toy_bundle / "manifest.json").read_text())

    assert manifest["plugin"] == {"id": "com.example.toy", "versions": ["0.1", "0.2"]}
    assert (toy_bundle / "state.bin").read_bytes() == b"toy state"


def _bundle_events(bundle: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run the bundle's two graphs on silence and fixed noise.

    :param bundle: Bundle directory.
    :returns: The solved state row and the event columns by name.
    """
    solve = onnxruntime.InferenceSession(bundle / "solve.onnx", providers=["CPUExecutionProvider"])
    defaults = {
        row["name"]: row.get("default")
        for row in json.loads((bundle / "manifest.json").read_text())["inputs"]
    }
    feeds = {}
    for graph_input in solve.get_inputs():
        dtype = np.int64 if graph_input.type == "tensor(int64)" else np.float32
        feeds[graph_input.name] = np.full(
            graph_input.shape, defaults[graph_input.name] or 0, dtype
        )
    feeds["noise"] = (
        np.random.default_rng(3).standard_normal(feeds["noise"].shape).astype(np.float32)
    )
    feeds["steps"] = np.array([5], dtype=np.int64)
    (state,) = solve.run(None, feeds)
    events = onnxruntime.InferenceSession(
        bundle / "events.onnx", providers=["CPUExecutionProvider"]
    )
    names = [output.name for output in events.get_outputs()]
    columns = [np.asarray(column) for column in events.run(None, {"state": state})]
    return np.asarray(state), dict(zip(names, columns, strict=True))


def test_second_spec_bundle_solves_a_row_and_emits_the_events_the_spec_decodes(
    toy_bundle: Path,
) -> None:
    state, events = _bundle_events(toy_bundle)

    synth, note = decode_model_output(state[0], TOY_PARAM_SPEC)
    assert state.shape == (1, TOY_PARAM_SPEC.encoded_width)
    assert events["param_id"].tolist() == list(TOY_CLAP_IDS.values())
    assert events["param_value"].tolist() == pytest.approx([synth[name] for name in TOY_CLAP_IDS])
    assert events["note_key"].tolist() == [note["pitch"]] * 2
    window = require_note_params(note)["note_start_and_end"]
    assert events["note_time"].tolist() == pytest.approx(sorted(window))
    assert events["note_velocity"].tolist() == pytest.approx([TOY_VELOCITY / 127, 0.0])


@pytest.mark.requires_wclap
def test_second_spec_bundle_events_play_on_the_wclap(registered: None, toy_bundle: Path) -> None:
    _, events = _bundle_events(toy_bundle)
    renderer = make_renderer(_render_config("wclap"))
    assert isinstance(renderer, WclapRenderer)
    try:
        audio = renderer.render_event_tensors(
            EventTensors(**{name: torch.from_numpy(column) for name, column in events.items()}),
            110_250,
        )
    finally:
        renderer.close()

    assert audio.shape == (2, 110_250) and np.isfinite(audio).all()
    assert np.abs(audio).max() > 1e-3
