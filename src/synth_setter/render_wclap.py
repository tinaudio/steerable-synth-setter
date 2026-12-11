"""Render one parameterized MIDI note through the Surge XT WCLAP hosted by openDAW's bridge.

Usage::

    renderer = WclapRenderer(RenderConfig.from_cfg(cfg.render))  # render.backend=wclap
    audio = renderer.render(synth_params, 60, 100, (0.0, 0.5))

One warm Node process (``wclap_host/host.mjs``) runs openDAW's ``BridgeRender.render``
from ``third_party/opendaw``; every render gets a fresh plugin instance. The plugin has no
file access, so only the pinned baseline patch, which needs no factory content, renders.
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
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any, Final

import numpy as np

from synth_setter.params import ParameterValue, require_scalar_synth_params
from synth_setter.render import (
    _SURGE_SIMPLE_PARAMETERS,
    SURGE_SIMPLE_PATCH_SHA256,
    RenderConfig,
    _validate_rendered_audio,
)

log = logging.getLogger(__name__)

# module.wasm of the golden bundle (surge-xt-1.3.4.wclap.tgz) and the CLAP id it registers.
WCLAP_MODULE_SHA256: Final = "1478715fcd43cf741652b795a7309534e08c9d7c37cae782b544a5c513d9dca0"
SURGE_XT_CLAP_ID: Final = "com.tinaudio.surge-xt-134"
# Commit of the openDAW fork that third_party/opendaw/src is an exact copy of.
OPENDAW_FORK_COMMIT: Final = "717e58604dbf9ce38eccb0bf22adb15173ae0934"

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
BRIDGE_BUNDLE: Final = _REPO_ROOT / "third_party" / "opendaw" / "opendaw-bridge.mjs"
_HOST_SCRIPT: Final = Path(__file__).parent / "wclap_host" / "host.mjs"

_MAGIC: Final = b"WCL1"
_HEADER_LENGTH: Final = struct.Struct("<I")
_NATIVE_CHANNELS: Final = 2
_MIDI_VELOCITY_MAX: Final = 127
# clap/events.h note event types, and the channel, port and note id the bridge delivers.
_CLAP_NOTE_ON, _CLAP_NOTE_OFF = 0, 1
_NOTE_CONSTANTS: Final = {"channel": 0, "port_index": 0, "note_id": -1}
# The first reply of a host carries Node's start and the module compile.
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


def resolve_clap_ids(reported: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Map every spec parameter to the CLAP id the live plugin reports for it.

    :param reported: The plugin's parameters after the baseline state: ``id`` and ``name``.
    :returns: Spec parameter name to CLAP parameter id.
    :raises ValueError: A spec parameter's Surge display name is reported zero or several times.
    """
    ids_by_name: dict[str, list[int]] = {}
    for parameter in reported:
        ids_by_name.setdefault(parameter["name"], []).append(int(parameter["id"]))
    resolved = {}
    for name, (_, display_name) in _SURGE_SIMPLE_PARAMETERS.items():
        ids = ids_by_name.get(display_name, [])
        if len(ids) != 1:
            raise ValueError(
                f"the WCLAP reports {len(ids)} parameters named {display_name!r} for {name!r}; "
                "the module and the parameter map have drifted apart"
            )
        resolved[name] = ids[0]
    return resolved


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
    """Render Surge patches through the Surge XT WCLAP hosted by openDAW's bridge in Node.

    Every render is a fresh plugin instance laid over the baseline patch, with the random
    bytes and clock the plugin reads reset from ``seed``: one request always renders to the
    same samples, whatever was rendered before it.

    .. attribute :: sample_rate
       Render sample rate in Hz.
    .. attribute :: channels
       Requested output channel count.
    .. attribute :: signal_duration_seconds
       Duration of each rendered sample.
    .. attribute :: plugin_state_path
       Absolute path of the baseline ``.fxp`` patch.
    .. attribute :: provenance
       What rendered: backend, seed, openDAW fork commit, and once a host has started the
       module digest and the Node version.
    """

    sample_rate: int
    channels: int
    signal_duration_seconds: float
    plugin_state_path: str
    provenance: dict[str, Any]

    def __init__(self, config: RenderConfig) -> None:
        """Check everything a render needs that can be checked without starting the host.

        :param config: Audio format, Surge patch identity, and the ``wclap`` settings.
        :raises FileNotFoundError: Node, the bridge bundle or ``module.wasm`` is missing.
        :raises ValueError: The patch or the module is not the pinned one.
        """
        self.sample_rate = config.sample_rate
        self.channels = config.channels
        self.signal_duration_seconds = config.signal_duration_seconds
        self.plugin_state_path = str(Path(config.plugin_state_path).expanduser().resolve())
        patch_digest = hashlib.sha256(Path(self.plugin_state_path).read_bytes()).hexdigest()
        if patch_digest != SURGE_SIMPLE_PATCH_SHA256:
            # The plugin cannot read factory content, and only this patch is known not to need any.
            raise ValueError("WCLAP patch SHA-256 does not match the parameter map")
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
        if module_digest != WCLAP_MODULE_SHA256:
            raise ValueError(
                f"{self._module} has SHA-256 {module_digest}, not the golden bundle's "
                f"{WCLAP_MODULE_SHA256}"
            )
        self._seed = config.wclap.seed
        self._host: _Host | None = None
        self._clap_ids: dict[str, int] = {}
        self._next_id = 0
        self.provenance = {
            "backend": "wclap",
            "seed": self._seed,
            "bridgeCommit": OPENDAW_FORK_COMMIT,
        }

    def close(self) -> None:
        """Stop the host; the next render starts a new one."""
        if self._host is not None:
            self._host.stop()
            self._host = None

    def _started_host(self) -> _Host:
        """Return the running host, starting one and resolving parameter ids if there is none.

        A new host that dies or does not answer is a ``_HostLost``; a spec parameter the
        plugin does not report exactly once is a ``ValueError``.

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
            "clapId": SURGE_XT_CLAP_ID,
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
            self._clap_ids = resolve_clap_ids(reply["params"])
            unless_started.pop_all()
        self.provenance.update(moduleSha256=reply["moduleSha256"], node=reply["node"])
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

    def render(
        self,
        params: Mapping[str, ParameterValue],
        midi_note: int,
        velocity: int,
        note_start_and_end: tuple[float, float],
    ) -> np.ndarray:
        """Render one isolated note through a fresh plugin instance.

        :param params: Normalized values keyed by spec parameter name.
        :param midi_note: MIDI pitch of the note.
        :param velocity: MIDI velocity in the inclusive range ``[0, 127]``.
        :param note_start_and_end: Note start and end times in seconds: on at the frame
            holding the start, off at the first frame at or after the end, both inside the
            clip; the plugin's onset is not realigned.
        :returns: Rendered float32 audio shaped ``(channels, samples)``.
        :raises KeyError: A parameter has no mapped Surge identity.
        :raises ValueError: Note timing is invalid, or the host refused the request.
        :raises WclapRenderError: The host did not start, or the plugin failed.
        """
        scalar_params = require_scalar_synth_params(params)
        unknown = sorted(scalar_params.keys() - _SURGE_SIMPLE_PARAMETERS.keys())
        if unknown:
            raise KeyError(f"unknown Surge parameter key(s): {', '.join(unknown)}")
        start, end = note_start_and_end
        if not 0.0 <= start < end <= self.signal_duration_seconds:
            raise ValueError("note times must satisfy 0 <= start < end <= signal duration")
        samples = int(self.sample_rate * self.signal_duration_seconds)
        # Frames and velocities as openDAW's Sound Match builds them (events.mjs, modelEvents):
        # on at the floor, off at the ceiling, both inside the clip, release velocity 0.
        last_sample = samples - 1
        start_sample = min(math.floor(start * self.sample_rate), last_sample)
        end_sample = min(math.ceil(end * self.sample_rate), last_sample)
        note = {"key": midi_note, **_NOTE_CONSTANTS}
        on_velocity = velocity / _MIDI_VELOCITY_MAX
        # The ids come from the live plugin, so the host must be up before they are read.
        try:
            self._started_host()
        except _HostLost as error:
            raise WclapRenderError(f"the WCLAP host did not start: {error}") from error
        stereo = self.render_events(
            [
                {"param_id": self._clap_ids[name], "value": value}
                for name, value in scalar_params.items()
            ],
            [
                {"type": _CLAP_NOTE_ON, "time": start_sample, "velocity": on_velocity, **note},
                {"type": _CLAP_NOTE_OFF, "time": end_sample, "velocity": 0.0, **note},
            ],
            samples,
        )
        matched = (
            stereo if self.channels == _NATIVE_CHANNELS else stereo.mean(axis=0, keepdims=True)
        )
        return _validate_rendered_audio(matched, channels=self.channels, samples=samples)
