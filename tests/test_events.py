"""The spec's CLAP event table, the module generated from it, and its ONNX export."""

import json
import math
import re
from pathlib import Path

import numpy as np
import onnxruntime
import pytest
import torch

from synth_setter.params import (
    EVENT_FIELDS,
    EventModule,
    EventTensors,
    decode_model_output,
    export_events_onnx,
    require_note_params,
    require_scalar_synth_params,
)
from synth_setter.render import _canonical_note_window
from synth_setter.render_wclap import (
    bridge_events,
    resolve_clap_ids,
    spec_event_tensors,
    verify_clap_ids,
)
from synth_setter.synths import SURGE_SIMPLE_CLAP_IDS, SURGE_SIMPLE_PARAM_SPEC, SYNTHS
from tests.conftest import REPO_ROOT

_CLAP_ABI = REPO_ROOT / "third_party/opendaw/src/packages/studio/core-wasm/src/wclap/clap-abi.ts"
_ABI_NAMESPACES = {"header": "EventHeader", "param_value": "ParamValueEvent", "note": "NoteEvent"}
_SAMPLE_RATE, _FRAMES = 44100, 176_400
_WIDTH = SURGE_SIMPLE_PARAM_SPEC.encoded_width
_PLUGIN = SYNTHS["surge_simple"].require_plugin("surge_simple")


def _module() -> EventModule:
    module = SURGE_SIMPLE_PARAM_SPEC.event_module
    assert module is not None
    return module


def _reported() -> list[dict[str, int | float | str]]:
    # The plugin reports [0, 1] for every parameter.
    pairs = json.loads((REPO_ROOT / "tests/data/wclap_hello_params.json").read_text())
    return [{"id": clap_id, "name": name, "min": 0.0, "max": 1.0} for clap_id, name in pairs]


def _rows() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    rows = [rng.uniform(-1, 1, (1, _WIDTH)) for _ in range(256)]
    # Saturated and overshooting rows.
    rows += [np.full((1, _WIDTH), value) for value in (-1.0, 1.0, -3.0, 3.0, 0.0)]
    for tie in range(24):
        # Pitch (column 89) exactly halfway between two keys.
        row = np.zeros((1, _WIDTH))
        row[0, 89] = (2 * tie + 1) / 24 - 1
        rows.append(row)
    backwards = np.zeros((1, _WIDTH))
    backwards[0, 90], backwards[0, 91] = 0.5, -0.5  # end before start
    return [row.astype(np.float32) for row in [*rows, backwards]]


def test_event_field_table_matches_the_vendored_clap_abi() -> None:
    source = _CLAP_ABI.read_text()
    for struct, namespace in _ABI_NAMESPACES.items():
        body = re.search(rf"export namespace {namespace} \{{(.*?)\}}", source, re.S)
        assert body is not None
        abi = {
            name: int(offset)
            for name, offset in re.findall(r"export const (\w+) = (\d+)", body.group(1))
            if name != "SIZE"
        }
        # The ABI file lists no offset for "size", the header's first field.
        rows = [f for f in EVENT_FIELDS if f.struct == struct and f.abi_name != "size"]

        assert {f.abi_name.upper(): f.wasm32_offset for f in rows} == abi
        assert [f.wasm32_offset for f in rows] == sorted(f.wasm32_offset for f in rows)

    outputs = {f.output for f in EVENT_FIELDS if f.output is not None}
    assert outputs | {"param_time", "note_time", "note_type"} == set(EventTensors._fields)


def test_clap_ids_in_the_spec_are_the_ones_the_recorded_plugin_reports() -> None:
    assert resolve_clap_ids(_reported(), _PLUGIN.display_names) == SURGE_SIMPLE_CLAP_IDS
    verify_clap_ids(_reported(), SURGE_SIMPLE_PARAM_SPEC, _PLUGIN.display_names)


@pytest.mark.parametrize("copies", [0, 2])
def test_an_id_the_plugin_reports_zero_or_two_times_fails_verification(copies: int) -> None:
    cutoff_id = SURGE_SIMPLE_CLAP_IDS["a_filter_1_cutoff"]
    cutoff = [entry for entry in _reported() if entry["id"] == cutoff_id]
    others = [entry for entry in _reported() if entry["id"] != cutoff_id]

    with pytest.raises(ValueError, match="drifted apart"):
        verify_clap_ids(others + cutoff * copies, SURGE_SIMPLE_PARAM_SPEC, _PLUGIN.display_names)


def test_event_module_decodes_a_row_exactly_as_the_numpy_decode_does() -> None:
    for row in _rows():
        events = _module()(torch.from_numpy(row))
        synth, note_values = decode_model_output(row[0], SURGE_SIMPLE_PARAM_SPEC)
        note = require_note_params(note_values)

        want = [synth[parameter.name] for parameter in SURGE_SIMPLE_PARAM_SPEC.synth_params]
        assert events.param_value.tolist() == want
        assert events.note_key.tolist() == [note["pitch"]] * 2
        assert events.note_time.tolist() == sorted(note["note_start_and_end"])


def test_events_from_the_module_equal_the_events_the_renderer_used_to_build_by_hand() -> None:
    rng = np.random.default_rng(1)
    for _ in range(32):
        row = SURGE_SIMPLE_PARAM_SPEC.encoded_to_model(
            SURGE_SIMPLE_PARAM_SPEC.encode(*SURGE_SIMPLE_PARAM_SPEC.sample(rng))
        )
        synth, note_values = decode_model_output(row, SURGE_SIMPLE_PARAM_SPEC)
        note = require_note_params(note_values)
        params = require_scalar_synth_params(synth)
        start, end = _canonical_note_window(
            note["note_start_and_end"], signal_duration_seconds=4.0, sample_rate=_SAMPLE_RATE
        )
        # The same events, built by hand.
        last = _FRAMES - 1
        constants = {"key": note["pitch"], "channel": 0, "port_index": 0, "note_id": -1}
        by_hand = (
            [
                {"param_id": SURGE_SIMPLE_CLAP_IDS[name], "value": value}
                for name, value in params.items()
            ],
            [
                {
                    "type": 0,
                    "time": min(math.floor(start * _SAMPLE_RATE), last),
                    "velocity": 100 / 127,
                }
                | constants,
                {"type": 1, "time": min(math.ceil(end * _SAMPLE_RATE), last), "velocity": 0.0}
                | constants,
            ],
        )

        events = spec_event_tensors(
            SURGE_SIMPLE_PARAM_SPEC, params, note["pitch"], 100, (start, end)
        )

        assert (
            bridge_events(events, _reported(), sample_rate=_SAMPLE_RATE, frames=_FRAMES) == by_hand
        )


def test_events_onnx_outputs_equal_the_torch_module_byte_for_byte(tmp_path: Path) -> None:
    export_events_onnx(SURGE_SIMPLE_PARAM_SPEC, tmp_path / "events.onnx")
    session = onnxruntime.InferenceSession(
        str(tmp_path / "events.onnx"), providers=["CPUExecutionProvider"]
    )

    inputs = [(node.name, node.type, node.shape) for node in session.get_inputs()]
    assert inputs == [("state", "tensor(float)", [1, _WIDTH])]
    assert [node.name for node in session.get_outputs()] == list(EventTensors._fields)
    for row in _rows():
        want = _module()(torch.from_numpy(row))
        got = session.run(None, {"state": row})
        for name, wanted, raw_output in zip(EventTensors._fields, want, got, strict=True):
            expected, output = wanted.numpy(), np.asarray(raw_output)
            assert (output.dtype, output.shape, output.ndim) == (expected.dtype, expected.shape, 1)
            assert output.tobytes() == expected.tobytes(), name
