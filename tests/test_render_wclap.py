"""The wclap backend renders the surge_simple patch, repeatably, and close to SurgePy."""

import hashlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from synth_setter.params import SURGE_SIMPLE_PARAM_SPEC
from synth_setter.render import (
    _SURGE_SIMPLE_PARAMETERS,
    RENDER_PROVENANCE_FILENAME,
    RenderConfig,
    make_renderer,
    render_prediction_dir,
)
from synth_setter.render_wclap import (
    OPENDAW_FORK_COMMIT,
    WCLAP_MODULE_SHA256,
    WclapRenderer,
    encode_frame,
    read_frame,
    resolve_clap_ids,
)
from tests.conftest import NODE, REPO_ROOT, WCLAP_MODULE

_SAMPLE_RATE = 44100
_NOTE = (60, 100, (0.0, 3.0))
_PRESET = REPO_ROOT / "presets" / "surge-simple.fxp"
# What the golden module reports after the baseline patch: its 775 `[id, name]` pairs.
_RECORDED_HELLO = REPO_ROOT / "tests" / "data" / "wclap_hello_params.json"
# The baseline patch, note 60 for 3 s of 4 s, seed 0: float32 bytes, left channel then right.
_GOLDEN_RENDER_SHA256 = "1ae0009949380717f3b844adcfbfa8035af199e0a560077796fe1f9fe3b17f86"
# Fixed patches both engines render: the base patch and the parameter moves a filter sweep makes.
_PARITY_PATCHES: dict[str, dict[str, float]] = {
    "base": {},
    "cutoff-closed": {"a_filter_1_cutoff": 0.35},
    "cutoff-open": {"a_filter_1_cutoff": 0.8},
}
# Both engines start their oscillators at random phases, so renders of one patch spread
# over 7-14 dB. One render of either is no reference: the WCLAP's median over these seeds
# must fall inside the spread of this many SurgePy renders, widened by the margins below.
_WCLAP_SEEDS = range(8)
_SURGEPY_ENSEMBLE_RENDERS = 12
_PITCH_RELATIVE_TOLERANCE = 0.01
_ENVELOPE_CORRELATION_FLOOR = 0.9
_LOUDNESS_MARGIN_DB = 3.0
_CENTROID_MARGIN_RATIO = 1.15


def _config(
    backend: Literal["surgepy", "wclap"] = "wclap",
    *,
    seed: int | None = 0,
    module_path: str = WCLAP_MODULE,
    node_path: str = NODE,
) -> RenderConfig:
    return RenderConfig.model_validate(
        {
            "sample_rate": _SAMPLE_RATE,
            "channels": 2,
            "velocity": 100,
            "signal_duration_seconds": 4.0,
            "plugin_state_path": str(_PRESET),
            "synth_version": "1.3.master.f7b97c68",
            "backend": backend,
            "wclap": {"module_path": module_path, "node_path": node_path, "seed": seed},
        }
    )


def _wclap(**settings: int | str | None) -> WclapRenderer:
    renderer = make_renderer(_config(**settings))  # pyright: ignore[reportArgumentType]
    assert isinstance(renderer, WclapRenderer)
    return renderer


def _recorded_hello() -> list[dict[str, int | str]]:
    pairs = json.loads(_RECORDED_HELLO.read_text())
    return [{"id": clap_id, "name": name} for clap_id, name in pairs]


def _fundamental_hz(audio: np.ndarray) -> float:
    # Autocorrelation peak of a steady stretch: the loudest partial is not always the fundamental.
    segment = audio.mean(axis=0)[_SAMPLE_RATE // 2 :][:16384]
    segment = segment - segment.mean()
    power = np.abs(np.fft.rfft(segment, 2 * segment.size)) ** 2
    autocorrelation = np.fft.irfft(power)[: segment.size]
    shortest, longest = _SAMPLE_RATE // 2000, _SAMPLE_RATE // 50
    return _SAMPLE_RATE / (shortest + int(np.argmax(autocorrelation[shortest:longest])))


def _centroid_hz(audio: np.ndarray) -> float:
    mono = audio.mean(axis=0)
    magnitude = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
    frequencies = np.fft.rfftfreq(mono.size, 1 / _SAMPLE_RATE)
    return float((frequencies * magnitude).sum() / magnitude.sum())


def _envelope(audio: np.ndarray, window: int = 2048) -> np.ndarray:
    mono = audio.mean(axis=0)
    frames = mono[: mono.size // window * window].reshape(-1, window)
    return np.sqrt((frames**2).mean(axis=1))


def _loudness_db(audio: np.ndarray) -> float:
    return float(10 * np.log10((audio.mean(axis=0) ** 2).mean()))


def test_render_config_with_wclap_settings_survives_the_json_handed_to_the_render_child() -> None:
    config = _config(seed=None, module_path="/somewhere/module.wasm", node_path="/opt/node")

    assert RenderConfig.model_validate_json(config.model_dump_json()) == config


def test_frame_round_trips_its_header_and_payload() -> None:
    payload = np.arange(6, dtype="<f4").tobytes()
    stream = io.BytesIO(encode_frame({"ok": True, "id": 3}, payload) + b"next frame")

    header, received = read_frame(stream)

    assert (header["id"], received) == (3, payload)
    assert stream.read() == b"next frame"


def test_frame_cut_short_inside_its_payload_is_an_eof_error() -> None:
    frame = encode_frame({"id": 0}, b"12345678")

    with pytest.raises(EOFError, match="3 bytes short"):
        read_frame(io.BytesIO(frame[:-3]))


def test_stream_not_starting_with_the_magic_is_rejected() -> None:
    with pytest.raises(ValueError, match="WCL1"):
        read_frame(io.BytesIO(b"[wclap] plugin output on stdout"))


def test_every_spec_parameter_resolves_to_its_own_clap_id_in_the_recorded_hello() -> None:
    clap_ids = resolve_clap_ids(_recorded_hello())

    assert clap_ids.keys() == _SURGE_SIMPLE_PARAMETERS.keys()
    assert len(set(clap_ids.values())) == len(clap_ids)


@pytest.mark.parametrize("copies", [0, 2])
def test_spec_parameter_reported_zero_or_two_times_is_a_drifted_module(copies: int) -> None:
    reported = _recorded_hello()
    cutoff = [entry for entry in reported if entry["name"] == "A Filter 1 Cutoff"]
    others = [entry for entry in reported if entry["name"] != "A Filter 1 Cutoff"]

    with pytest.raises(ValueError, match=f"reports {copies} parameters named 'A Filter 1 Cutoff'"):
        resolve_clap_ids(others + cutoff * copies)


def test_module_other_than_the_golden_one_is_refused_before_any_render(tmp_path: Path) -> None:
    module = tmp_path / "module.wasm"
    module.write_bytes(b"\0asm another build")

    # Any executable stands in for Node: the digest is checked before a host starts.
    with pytest.raises(ValueError, match=WCLAP_MODULE_SHA256):
        make_renderer(_config(module_path=str(module), node_path=sys.executable))


def test_missing_module_names_the_command_that_fetches_it(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make wclap-module"):
        make_renderer(_config(module_path=str(tmp_path / "absent.wasm"), node_path=sys.executable))


@pytest.mark.requires_wclap
def test_wclap_render_has_dataset_shape_and_is_audible() -> None:
    audio = _wclap().render({}, *_NOTE)

    assert audio.shape == (2, 176_400)
    assert audio.dtype == np.float32
    assert 1e-3 < np.abs(audio).max() <= 1.0


@pytest.mark.requires_wclap
def test_wclap_base_patch_renders_to_the_golden_samples() -> None:
    audio = _wclap().render({}, *_NOTE)

    assert hashlib.sha256(audio.tobytes()).hexdigest() == _GOLDEN_RENDER_SHA256


@pytest.mark.requires_wclap
def test_wclap_render_does_not_depend_on_process_or_on_what_was_rendered_before() -> None:
    patch, _ = SURGE_SIMPLE_PARAM_SPEC.sample(np.random.default_rng(0))
    other_patch, _ = SURGE_SIMPLE_PARAM_SPEC.sample(np.random.default_rng(1))
    renderer = _wclap()

    first = renderer.render(patch, *_NOTE)
    renderer.render(other_patch, 48, 64, (0.5, 1.0))
    after_other_render = renderer.render(patch, *_NOTE)
    in_another_process = _wclap().render(patch, *_NOTE)

    assert np.array_equal(first, after_other_render)
    assert np.array_equal(first, in_another_process)


@pytest.mark.requires_wclap
def test_wclap_seed_changes_the_samples_of_one_patch() -> None:
    assert not np.array_equal(_wclap(seed=0).render({}, *_NOTE), _wclap(seed=1).render({}, *_NOTE))


@pytest.mark.requires_wclap
def test_more_notes_on_one_frame_than_the_bridge_delivers_are_refused_and_the_host_survives() -> (
    None
):
    renderer = _wclap()
    note = {"type": 0, "time": 0, "key": 60, "velocity": 0.5} | {
        "channel": 0,
        "port_index": 0,
        "note_id": -1,
    }

    with pytest.raises(ValueError, match="129 note events fall on frame 0"):
        renderer.render_events([], [note] * 129, 256)

    assert renderer.render({}, *_NOTE).shape == (2, 176_400)
    assert renderer._host is not None and renderer._host.renders == 1


@pytest.mark.requires_wclap
def test_render_after_the_host_was_killed_restarts_it_and_returns_the_same_samples() -> None:
    renderer = _wclap()
    before = renderer.render({}, *_NOTE)
    assert renderer._host is not None
    killed = renderer._host.process
    killed.kill()
    killed.wait()

    after = renderer.render({}, *_NOTE)

    assert np.array_equal(before, after)
    assert renderer._host.process is not killed


@pytest.mark.requires_wclap
@pytest.mark.requires_surgepy
@pytest.mark.parametrize("patch_name", list(_PARITY_PATCHES))
def test_wclap_renders_fall_inside_the_spread_of_surgepy_renders(
    tmp_path: Path, patch_name: str
) -> None:
    patch = _PARITY_PATCHES[patch_name]
    wclap = [_wclap(seed=seed).render(patch, *_NOTE) for seed in _WCLAP_SEEDS]
    surgepy_renderer = make_renderer(_config("surgepy"))
    surgepy = [surgepy_renderer.render(patch, *_NOTE) for _ in range(_SURGEPY_ENSEMBLE_RENDERS)]

    wclap_loudness = [_loudness_db(audio) for audio in wclap]
    surgepy_loudness = [_loudness_db(audio) for audio in surgepy]
    wclap_centroid = [_centroid_hz(audio) for audio in wclap]
    surgepy_centroid = [_centroid_hz(audio) for audio in surgepy]
    wclap_pitch = [_fundamental_hz(audio) for audio in wclap]
    metrics = {
        "patch": patch_name,
        "wclap_seeds": len(wclap),
        "surgepy_renders": len(surgepy),
        "fundamental_hz": {
            "wclap_min": min(wclap_pitch),
            "wclap_max": max(wclap_pitch),
            "surgepy_median": float(np.median([_fundamental_hz(audio) for audio in surgepy])),
        },
        "loudness_db": {
            "wclap_min": min(wclap_loudness),
            "wclap_median": float(np.median(wclap_loudness)),
            "wclap_max": max(wclap_loudness),
            "surgepy_min": min(surgepy_loudness),
            "surgepy_max": max(surgepy_loudness),
        },
        "centroid_hz": {
            "wclap_min": min(wclap_centroid),
            "wclap_median": float(np.median(wclap_centroid)),
            "wclap_max": max(wclap_centroid),
            "surgepy_min": min(surgepy_centroid),
            "surgepy_max": max(surgepy_centroid),
        },
        # Each WCLAP seed against the SurgePy render whose envelope it follows best.
        "envelope_correlation_min": min(
            max(float(np.corrcoef(_envelope(ours), _envelope(theirs))[0, 1]) for theirs in surgepy)
            for ours in wclap
        ),
    }
    # Kept for the record when WCLAP_PARITY_OUTPUT_DIR is set; the bounds below are the test.
    output_dir = Path(os.environ.get("WCLAP_PARITY_OUTPUT_DIR", str(tmp_path)))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{patch_name}.json").write_text(json.dumps(metrics, indent=2) + "\n")

    pitch, loudness, centroid = (
        metrics["fundamental_hz"],
        metrics["loudness_db"],
        metrics["centroid_hz"],
    )
    for bound in ("wclap_min", "wclap_max"):
        assert pitch[bound] == pytest.approx(
            pitch["surgepy_median"], rel=_PITCH_RELATIVE_TOLERANCE
        )
    assert metrics["envelope_correlation_min"] > _ENVELOPE_CORRELATION_FLOOR
    assert (
        loudness["surgepy_min"] - _LOUDNESS_MARGIN_DB
        < loudness["wclap_median"]
        < loudness["surgepy_max"] + _LOUDNESS_MARGIN_DB
    )
    assert (
        centroid["surgepy_min"] / _CENTROID_MARGIN_RATIO
        < centroid["wclap_median"]
        < centroid["surgepy_max"] * _CENTROID_MARGIN_RATIO
    )


@pytest.mark.requires_wclap
def test_prediction_directory_renders_through_the_wclap_backend_and_records_what_rendered(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(0)
    rows = np.stack(
        [
            SURGE_SIMPLE_PARAM_SPEC.encoded_to_model(
                SURGE_SIMPLE_PARAM_SPEC.encode(*SURGE_SIMPLE_PARAM_SPEC.sample(rng))
            )
            for _ in range(2)
        ]
    )
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    torch.save(torch.from_numpy(rows[:1]), predictions / "pred-0.pt")
    torch.save(torch.from_numpy(rows[1:]), predictions / "target-params-0.pt")

    render_prediction_dir(predictions, tmp_path / "audio", _config(seed=5))

    sample = tmp_path / "audio" / "sample_0"
    assert all((sample / name).is_file() for name in ("pred.wav", "target.wav", "params.csv"))
    provenance = json.loads((tmp_path / "audio" / RENDER_PROVENANCE_FILENAME).read_text())
    assert provenance["seed"] == 5
    assert provenance["moduleSha256"] == WCLAP_MODULE_SHA256
    assert provenance["bridgeCommit"] == OPENDAW_FORK_COMMIT
