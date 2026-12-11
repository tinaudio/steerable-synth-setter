"""Render one parameterized MIDI note through a synth's WCLAP hosted by openDAW's bridge.

Usage::

    renderer = WclapRenderer(RenderConfig.from_cfg(cfg.render))  # render.backend=wclap
    audio = renderer.render(synth_params, 60, 100, (0.0, 0.5))

The plugin has no file access: a state that needs factory content renders wrong.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import queue
import shutil
import struct
import subprocess
import threading
import weakref
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any, Final

import numpy as np
import torch

from synth_setter.params import (
    ContinuousParameter,
    EventTensors,
    ParameterValue,
    ParamSpec,
    require_scalar_synth_params,
)
from synth_setter.render import RenderConfig, _validate_rendered_audio
from synth_setter.synths import resolve_synth

log = logging.getLogger(__name__)

# Git tree id of sound-match/surge-xt-webclap in the openDAW fork: the module's build inputs.
WCLAP_BUILD_INPUTS_TREE: Final = "457c6da2ec97e653d338f27269da4035c71adf69"

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
BRIDGE_BUNDLE: Final = _REPO_ROOT / "third_party" / "opendaw" / "opendaw-bridge.mjs"
_HOST_SCRIPT: Final = Path(__file__).parent / "wclap_host" / "host.mjs"

_MAGIC: Final = b"WCL1"
_HEADER_LENGTH: Final = struct.Struct("<I")
_NATIVE_CHANNELS: Final = 2
_MIDI_VELOCITY_MAX: Final = 127
# clap/events.h note event types.
_CLAP_NOTE_ON, _CLAP_NOTE_OFF = 0, 1
# A host's first reply includes Node start-up and the module compile.
_FIRST_REPLY_TIMEOUT_SECONDS: Final = 30.0
_REPLY_TIMEOUT_SECONDS: Final = 10.0
_MAX_RENDERS_PER_HOST: Final = 500
_MAX_HOST_RSS_BYTES: Final = 1 << 30
_STDERR_TAIL_CHARACTERS: Final = 2000


class WclapRenderError(RuntimeError):
    """The WCLAP host or the plugin failed; the message carries the host's last output."""


class _HostLost(Exception):
    """The host died, stopped answering, or broke the frame format."""


def encode_frame(header: Mapping[str, Any], payload: bytes = b"") -> bytes:
    """Serialize one protocol frame.

    :param header: JSON-serializable header; ``payloadBytes`` is set from ``payload``.
    :param payload: Raw bytes following the header.
    :returns: ``WCL1``, the little-endian u32 header length, the header JSON, the payload.
    """
    body = json.dumps({**header, "payloadBytes": len(payload)}).encode()
    return _MAGIC + _HEADER_LENGTH.pack(len(body)) + body + payload


def _read_exactly(stream: IO[bytes], count: int) -> bytes:
    """Read a fixed number of bytes.

    :param stream: Binary stream.
    :param count: Bytes to read.
    :returns: Exactly ``count`` bytes.
    :raises EOFError: The stream ended first.
    """
    data = stream.read(count)
    if len(data) != count:
        raise EOFError(f"WCLAP host stream ended {count - len(data)} bytes short")
    return data


def read_frame(stream: IO[bytes]) -> tuple[dict[str, Any], bytes]:
    """Read one protocol frame; a stream that ends before or inside it is an ``EOFError``.

    :param stream: Binary stream positioned at a frame boundary.
    :returns: The header and its payload.
    :raises ValueError: The frame does not start with ``WCL1``.
    """
    magic = _read_exactly(stream, len(_MAGIC))
    if magic != _MAGIC:
        raise ValueError(f"WCLAP host frame starts with {magic!r}, not {_MAGIC!r}")
    (length,) = _HEADER_LENGTH.unpack(_read_exactly(stream, _HEADER_LENGTH.size))
    header = json.loads(_read_exactly(stream, length))
    return header, _read_exactly(stream, int(header["payloadBytes"]))


def resolve_clap_ids(
    reported: Sequence[Mapping[str, Any]], display_names: Mapping[str, str]
) -> dict[str, int]:
    """Map every spec parameter to the CLAP id the live plugin reports for it.

    :param reported: The plugin's parameters after the baseline state: ``id`` and ``name``.
    :param display_names: The plugin's name of each spec parameter.
    :returns: Spec parameter name to CLAP parameter id.
    :raises ValueError: A spec parameter's display name is reported zero or several times.
    """
    ids_by_name: dict[str, list[int]] = {}
    for parameter in reported:
        ids_by_name.setdefault(parameter["name"], []).append(int(parameter["id"]))
    resolved = {}
    for name, display_name in display_names.items():
        ids = ids_by_name.get(display_name, [])
        if len(ids) != 1:
            raise ValueError(
                f"the WCLAP reports {len(ids)} parameters named {display_name!r} for {name!r}; "
                "the module and the parameter map have drifted apart"
            )
        resolved[name] = ids[0]
    return resolved


def verify_clap_ids(
    reported: Sequence[Mapping[str, Any]], spec: ParamSpec, display_names: Mapping[str, str]
) -> None:
    """Check the CLAP ids and ranges baked into a spec against what the live plugin reports.

    :param reported: The plugin's parameters after the baseline state: ``id``, ``name``,
        ``min`` and ``max``.
    :param spec: Spec whose event module carries the ids.
    :param display_names: The plugin's name of each spec parameter.
    :raises ValueError: A parameter has no display name, an id is reported zero or several
        times or names another parameter, or the plugin's range does not cover every value
        the module can emit.
    """
    assert spec.event_module is not None
    by_id: dict[int, list[Mapping[str, Any]]] = {}
    for parameter in reported:
        by_id.setdefault(int(parameter["id"]), []).append(parameter)
    for parameter, clap_id in zip(
        spec.synth_params, spec.event_module.get_buffer("param_id").tolist(), strict=True
    ):
        assert isinstance(parameter, ContinuousParameter)
        if parameter.name not in display_names:
            raise ValueError(f"the synth gives {parameter.name!r} no display name")
        display_name = display_names[parameter.name]
        hits = by_id.get(clap_id, [])
        if len(hits) != 1 or hits[0]["name"] != display_name:
            raise ValueError(
                f"the WCLAP reports {[hit['name'] for hit in hits]} for id {clap_id}, which the "
                f"spec gives {display_name!r}; the module and the spec have drifted apart"
            )
        if not hits[0]["min"] <= parameter.min <= parameter.max <= hits[0]["max"]:
            raise ValueError(
                f"{display_name!r} spans [{parameter.min}, {parameter.max}] in the spec, outside "
                f"the plugin's [{hits[0]['min']}, {hits[0]['max']}]"
            )


def frame(seconds: float, *, up: bool, sample_rate: int, frames: int) -> int:
    """Return the frame an event at ``seconds`` lands on, kept inside the clip.

    :param seconds: Event time in seconds.
    :param up: Round up; true only for a note off.
    :param sample_rate: Render sample rate in Hz.
    :param frames: Clip length in frames.
    :returns: ``min(ceil or floor(seconds * sample_rate), frames - 1)``.
    """
    return min((math.ceil if up else math.floor)(seconds * sample_rate), frames - 1)


def check_events(
    events: EventTensors,
    reported: Sequence[Mapping[str, Any]],
    *,
    sample_rate: int,
    frames: int,
) -> tuple[list[int], list[int]]:
    """Check every event row before any is sent, and return each row's frame.

    :param events: One tensor per CLAP event field.
    :param reported: The plugin's parameters: ``id``, ``min`` and ``max``.
    :param sample_rate: Render sample rate in Hz.
    :param frames: Clip length in frames.
    :returns: Frames of the parameter rows and of the note rows.
    :raises ValueError: A column has the wrong shape, an id is not the plugin's, a value,
        time or note field is out of range, frames go backwards, or a note off has no
        note on.
    """
    parameter_rows, note_rows = len(events.param_id), len(events.note_type)
    for name, column in events._asdict().items():
        rows = note_rows if name.startswith("note_") else parameter_rows
        if column.ndim != 1 or len(column) != rows:
            raise ValueError(f"event column {name} has shape {tuple(column.shape)}")
    ranges = {int(parameter["id"]): parameter for parameter in reported}
    for clap_id, value, seconds in zip(
        events.param_id.tolist(),
        events.param_value.tolist(),
        events.param_time.tolist(),
        strict=True,
    ):
        if clap_id not in ranges:
            raise ValueError(f"the plugin reports no parameter with id {clap_id}")
        if not ranges[clap_id]["min"] <= value <= ranges[clap_id]["max"]:
            raise ValueError(f"parameter {clap_id} value {value} is outside the plugin's range")
        if not (math.isfinite(seconds) and seconds >= 0):
            raise ValueError(f"parameter {clap_id} time {seconds} is not a time")
    notes = list(
        zip(
            events.note_type.tolist(),
            events.note_port_index.tolist(),
            events.note_channel.tolist(),
            events.note_key.tolist(),
            events.note_id.tolist(),
            events.note_velocity.tolist(),
            events.note_time.tolist(),
            strict=True,
        )
    )
    still_open: Counter[tuple[int, int, int, int]] = Counter()
    for kind, port, channel, key, note_id, velocity, seconds in notes:
        if kind not in (_CLAP_NOTE_ON, _CLAP_NOTE_OFF):
            raise ValueError(f"note type {kind} is neither note on nor note off")
        # The bridge has one note port.
        in_range = 0 <= key <= 127 and 0 <= channel <= 15 and -1 <= note_id < 2**31 and port == 0
        if not (in_range and 0 <= velocity <= 1 and math.isfinite(seconds) and seconds >= 0):
            raise ValueError(f"note event {(kind, port, channel, key, note_id)} is out of range")
        if kind == _CLAP_NOTE_ON:
            still_open[port, channel, key, note_id] += 1
        elif still_open[port, channel, key, note_id] == 0:
            raise ValueError(f"note off {(port, channel, key, note_id)} has no note on")
        else:
            still_open[port, channel, key, note_id] -= 1
    parameter_frames = [
        frame(seconds, up=False, sample_rate=sample_rate, frames=frames)
        for seconds in events.param_time.tolist()
    ]
    note_frames = [
        frame(seconds, up=kind == _CLAP_NOTE_OFF, sample_rate=sample_rate, frames=frames)
        for kind, *_, seconds in notes
    ]
    if parameter_frames != sorted(parameter_frames) or note_frames != sorted(note_frames):
        raise ValueError("event frames go backwards")
    return parameter_frames, note_frames


def spec_event_tensors(
    spec: ParamSpec,
    params: Mapping[str, float],
    midi_note: int,
    velocity: int,
    note_start_and_end: tuple[float, float],
) -> EventTensors:
    """Build the events of one note from the spec's event module.

    Only the parameters given get a row; the others keep the baseline patch's value.

    :param spec: Spec whose event module builds the events.
    :param params: Parameter values keyed by spec parameter name.
    :param midi_note: MIDI pitch of the note.
    :param velocity: MIDI velocity; must be the one the spec's event module was built with.
    :param note_start_and_end: Note start and end in seconds.
    :returns: One tensor per CLAP event field.
    :raises ValueError: The spec has no event module, or ``velocity`` is not the spec's.
    """
    module = spec.event_module
    if module is None:
        raise ValueError("the spec was built without CLAP ids, so it has no event module")
    if velocity / _MIDI_VELOCITY_MAX != float(module.get_buffer("note_velocity")[0]):
        raise ValueError(f"velocity {velocity} is not the one the parameter spec fixes")
    names = [parameter.name for parameter in spec.synth_params]
    given = torch.tensor([name in params for name in names])
    values = torch.tensor([params.get(name, 0.0) for name in names], dtype=torch.float64)
    events = module.events(
        values, torch.tensor(midi_note), torch.tensor(note_start_and_end, dtype=torch.float64)
    )
    return events._replace(
        **{
            name: column[given]
            for name, column in events._asdict().items()
            if name.startswith("param_")
        }
    )


def bridge_events(
    events: EventTensors,
    reported: Sequence[Mapping[str, Any]],
    *,
    sample_rate: int,
    frames: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Check events and turn them into openDAW ``BridgeRender.Events``.

    :param events: One tensor per CLAP event field; times in seconds.
    :param reported: The plugin's parameters: ``id``, ``min`` and ``max``.
    :param sample_rate: Render sample rate in Hz.
    :param frames: Clip length in frames.
    :returns: Parameter events and note events, note times in frames.
    :raises ValueError: A row is invalid, or a parameter event is not at frame 0.
    """
    parameter_frames, note_frames = check_events(
        events, reported, sample_rate=sample_rate, frames=frames
    )
    if any(parameter_frames):
        # BridgeRender.ParameterEvent carries no time.
        raise ValueError("the bridge delivers parameter events at frame 0 only")
    parameters = [
        {"param_id": clap_id, "value": value}
        for clap_id, value in zip(
            events.param_id.tolist(), events.param_value.tolist(), strict=True
        )
    ]
    notes = [
        {
            "type": kind,
            "time": at,
            "key": key,
            "velocity": velocity,
            "channel": channel,
            "port_index": port,
            "note_id": note_id,
        }
        for kind, at, key, velocity, channel, port, note_id in zip(
            events.note_type.tolist(),
            note_frames,
            events.note_key.tolist(),
            events.note_velocity.tolist(),
            events.note_channel.tolist(),
            events.note_port_index.tolist(),
            events.note_id.tolist(),
            strict=True,
        )
    ]
    return parameters, notes


def _pump_frames(stream: IO[bytes], frames: queue.Queue[Any]) -> None:
    """Move frames from the host's stdout to a queue; the stream's end is queued as an error.

    :param stream: The host's stdout.
    :param frames: Receives ``(header, payload)`` tuples, then one exception.
    """
    while True:
        try:
            frames.put(read_frame(stream))
        except (EOFError, ValueError) as error:
            frames.put(error)
            return


def _pump_log(stream: IO[bytes], tail: deque[str]) -> None:
    """Drain the host's stderr so the plugin's output cannot fill the pipe.

    :param stream: The host's stderr.
    :param tail: Receives each line, for error messages.
    """
    for line in stream:
        text = line.decode(errors="replace").rstrip()
        tail.append(text)
        log.debug("wclap host: %s", text)


def _stop(process: subprocess.Popen[bytes]) -> None:
    """End a host process.

    :param process: Host to kill and reap.
    """
    process.kill()
    process.wait()
    for stream in (process.stdin, process.stdout, process.stderr):
        # Closing stdin flushes a request the dead host never read.
        with contextlib.suppress(OSError):
            if stream is not None:
                stream.close()


class _Host:
    """One running Node host: the process, its reply queue, and its stderr tail."""

    def __init__(self, node: str) -> None:
        """Start the host.

        :param node: Node.js executable.
        """
        self.process = subprocess.Popen(  # noqa: S603 — fixed arguments, no shell
            [node, str(_HOST_SCRIPT), str(BRIDGE_BUNDLE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.renders = 0
        self.rss_bytes = 0
        self.stderr_tail: deque[str] = deque(maxlen=50)
        self._frames: queue.Queue[Any] = queue.Queue()
        # The threads hold the streams, not this object, so a dropped host is collected.
        for target, arguments in (
            (_pump_frames, (self.process.stdout, self._frames)),
            (_pump_log, (self.process.stderr, self.stderr_tail)),
        ):
            threading.Thread(target=target, args=arguments, daemon=True).start()
        self._finalizer = weakref.finalize(self, _stop, self.process)

    def stop(self) -> None:
        """Kill the process."""
        self._finalizer()

    def last_output(self) -> str:
        """Return the end of what the host wrote to stderr.

        :returns: At most the last ``_STDERR_TAIL_CHARACTERS`` characters.
        """
        return "\n".join(self.stderr_tail)[-_STDERR_TAIL_CHARACTERS:]

    def request(self, header: Mapping[str, Any], timeout: float) -> tuple[dict[str, Any], bytes]:
        """Send one request and wait for its reply.

        :param header: Request header.
        :param timeout: Seconds to wait for the reply.
        :returns: Reply header and payload.
        :raises _HostLost: The host died, timed out, or sent a malformed frame.
        """
        stdin = self.process.stdin
        if stdin is None:
            raise _HostLost("the host has no stdin")
        try:
            stdin.write(encode_frame(header))
            stdin.flush()
            reply = self._frames.get(timeout=timeout)
        except (BrokenPipeError, OSError) as error:
            raise _HostLost(f"the host pipe closed: {error}") from error
        except queue.Empty:
            raise _HostLost(f"no reply within {timeout:g} s") from None
        if isinstance(reply, Exception):
            raise _HostLost(str(reply)) from reply
        return reply


class WclapRenderer:
    """Render a synth's patches through its WCLAP module hosted by openDAW's bridge in Node.

    Renders start from the baseline patch and are deterministic per ``render.wclap.seed``.

    .. attribute :: sample_rate
       Render sample rate in Hz.
    .. attribute :: channels
       Requested output channel count.
    .. attribute :: signal_duration_seconds
       Duration of each rendered sample.
    .. attribute :: plugin_state_path
       Absolute path of the base state file.
    """

    sample_rate: int
    channels: int
    signal_duration_seconds: float
    plugin_state_path: str

    def __init__(self, config: RenderConfig) -> None:
        """Check everything a render needs that can be checked without starting the host.

        :param config: Audio format, synth, and the ``wclap`` settings.
        :raises FileNotFoundError: Node, the bridge bundle or ``module.wasm`` is missing.
        :raises ValueError: The synth declares no plugin, or the module is not its pinned one.
        """
        synth = resolve_synth(config.param_spec)
        self._plugin = synth.require_plugin(config.param_spec)
        self.sample_rate = config.sample_rate
        self.channels = config.channels
        self.signal_duration_seconds = config.signal_duration_seconds
        self.plugin_state_path = config.state_path()
        node = shutil.which(str(Path(config.wclap.node_path).expanduser()))
        if node is None:
            raise FileNotFoundError(
                f"Node.js executable {config.wclap.node_path!r} not found: install Node 22 or "
                "later, or set render.wclap.node_path"
            )
        self._node = node
        if not BRIDGE_BUNDLE.is_file():
            raise FileNotFoundError(
                f"{BRIDGE_BUNDLE} is missing: run `make wclap-bridge` in a repository checkout"
            )
        self._module = Path(config.wclap.module_path).expanduser().resolve()
        if not self._module.is_file():
            raise FileNotFoundError(
                f"{self._module} does not exist: run `make wclap-module`, or set "
                "render.wclap.module_path"
            )
        module_digest = hashlib.sha256(self._module.read_bytes()).hexdigest()
        if module_digest != self._plugin.module_sha256:
            raise ValueError(
                f"{self._module} has SHA-256 {module_digest}, not the golden bundle's "
                f"{self._plugin.module_sha256}"
            )
        self._seed = config.wclap.seed
        self._spec = synth.spec
        self._host: _Host | None = None
        self._reported: list[dict[str, Any]] = []
        self._next_id = 0

    def close(self) -> None:
        """Stop the host; the next render starts a new one."""
        if self._host is not None:
            self._host.stop()
            self._host = None

    def _started_host(self) -> _Host:
        """Return the running host, starting one and verifying the spec's ids if there is none.

        A new host that dies or does not answer is a ``_HostLost``; a spec id the plugin
        does not report for the same parameter is a ``ValueError``.

        :returns: A host that answered ``hello``.
        :raises WclapRenderError: The plugin did not load.
        """
        if self._host is not None:
            return self._host
        host = _Host(self._node)
        hello = {
            "op": "hello",
            "module": str(self._module),
            "state": self.plugin_state_path,
            "stateOffset": self._plugin.state_header_bytes,
            "clapId": self._plugin.clap_id,
            "sampleRate": self.sample_rate,
            "seed": self._seed,
        }
        with contextlib.ExitStack() as unless_started:
            unless_started.callback(host.stop)
            reply, _ = host.request(hello, _FIRST_REPLY_TIMEOUT_SECONDS)
            if not reply["ok"]:
                raise WclapRenderError(
                    f"the WCLAP did not load: {reply['message']}\n{host.last_output()}"
                )
            verify_clap_ids(reply["params"], self._spec, self._plugin.display_names)
            self._reported = reply["params"]
            unless_started.pop_all()
        self._host = host
        return host

    def _render_once(self, request: Mapping[str, Any], samples: int) -> np.ndarray:
        """Run one render request on the current host.

        :param request: ``render`` request header.
        :param samples: Frames the reply must carry per channel.
        :returns: Stereo float32 audio shaped ``(2, samples)``.
        :raises _HostLost: The host died, timed out, or sent a malformed or short reply.
        :raises ValueError: openDAW's ``BridgeRender`` refused the request.
        :raises WclapRenderError: The plugin failed.
        """
        host = self._started_host()
        reply, payload = host.request(request, _REPLY_TIMEOUT_SECONDS)
        if reply.get("id") != request["id"]:
            raise _HostLost(f"reply {reply.get('id')!r} answers request {request['id']!r}")
        if not reply["ok"]:
            if reply["kind"] == "refused":
                raise ValueError(f"the WCLAP host refused the render: {reply['message']}")
            message = f"the WCLAP {reply['kind']} failed: {reply['message']}\n{host.last_output()}"
            # A plugin that failed once is not trusted with the next render.
            self.close()
            raise WclapRenderError(message)
        if len(payload) != _NATIVE_CHANNELS * samples * np.dtype("<f4").itemsize:
            raise _HostLost(f"reply carries {len(payload)} bytes for {samples} frames")
        host.renders += 1
        host.rss_bytes = int(reply["rssBytes"])
        if host.renders >= _MAX_RENDERS_PER_HOST or host.rss_bytes > _MAX_HOST_RSS_BYTES:
            self.close()
        return np.frombuffer(payload, dtype="<f4").reshape(_NATIVE_CHANNELS, samples).copy()

    def render_events(
        self,
        parameters: Sequence[Mapping[str, float]],
        notes: Sequence[Mapping[str, float]],
        samples: int,
    ) -> np.ndarray:
        """Render openDAW ``BridgeRender.Events`` as they are, over the baseline patch.

        A request openDAW's ``BridgeRender`` refuses is a ``ValueError``.

        :param parameters: ``{"param_id", "value"}`` CLAP parameter events.
        :param notes: ``BridgeRender.NoteEvent`` mappings, times in frames.
        :param samples: Frames to render.
        :returns: Stereo float32 audio shaped ``(2, samples)``.
        :raises WclapRenderError: The plugin failed, or the host was lost twice in a row.
        """
        request = {
            "op": "render",
            "id": self._next_id,
            "frames": samples,
            "parameters": list(parameters),
            "notes": list(notes),
        }
        self._next_id += 1
        try:
            return self._render_once(request, samples)
        except _HostLost as error:
            # A render depends on nothing but its request, so one retry on a new host is safe.
            output = self._host.last_output() if self._host is not None else ""
            log.warning("wclap host lost (%s); restarting it and retrying once\n%s", error, output)
            self.close()
        try:
            return self._render_once(request, samples)
        except _HostLost as error:
            output = self._host.last_output() if self._host is not None else ""
            self.close()
            raise WclapRenderError(f"the WCLAP host was lost twice: {error}\n{output}") from error

    def render_event_tensors(self, events: EventTensors, samples: int) -> np.ndarray:
        """Render events given as one tensor per CLAP field, over the baseline patch.

        Every row is checked before anything is sent. Times are seconds; a note on lands
        on the frame holding it, a note off on the first frame at or after it.

        :param events: Output of a spec's event module, or a selection of its rows.
        :param samples: Frames to render.
        :returns: Stereo float32 audio shaped ``(2, samples)``.
        :raises WclapRenderError: The host did not start, or the plugin failed.
        """
        # The ranges the rows are checked against come from the live plugin.
        try:
            self._started_host()
        except _HostLost as error:
            raise WclapRenderError(f"the WCLAP host did not start: {error}") from error
        parameters, notes = bridge_events(
            events, self._reported, sample_rate=self.sample_rate, frames=samples
        )
        return self.render_events(parameters, notes, samples)

    def render(
        self,
        params: Mapping[str, ParameterValue],
        midi_note: int,
        velocity: int,
        note_start_and_end: tuple[float, float],
    ) -> np.ndarray:
        """Render one isolated note through a fresh plugin instance.

        Only the parameters given are sent.

        :param params: Normalized values keyed by spec parameter name.
        :param midi_note: MIDI pitch of the note.
        :param velocity: MIDI velocity; must be the one the spec's event module was built with.
        :param note_start_and_end: Note start and end in seconds, inside the clip; the
            plugin's onset is not realigned.
        :returns: Rendered float32 audio shaped ``(channels, samples)``.
        :raises KeyError: A parameter is not one of the spec's synth parameters.
        :raises ValueError: Note timing or velocity is invalid, or the host refused the request.
        """
        scalar_params = require_scalar_synth_params(params)
        unknown = sorted(scalar_params.keys() - {p.name for p in self._spec.synth_params})
        if unknown:
            raise KeyError(f"unknown synth parameter key(s): {', '.join(unknown)}")
        start, end = note_start_and_end
        if not 0.0 <= start < end <= self.signal_duration_seconds:
            raise ValueError("note times must satisfy 0 <= start < end <= signal duration")
        samples = int(self.sample_rate * self.signal_duration_seconds)
        events = spec_event_tensors(
            self._spec, scalar_params, midi_note, velocity, note_start_and_end
        )
        stereo = self.render_event_tensors(events, samples)
        matched = (
            stereo if self.channels == _NATIVE_CHANNELS else stereo.mean(axis=0, keepdims=True)
        )
        return _validate_rendered_audio(matched, channels=self.channels, samples=samples)
