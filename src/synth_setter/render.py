"""Render predictions and their targets as single MIDI notes through a registered synth."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from collections.abc import Generator, Mapping, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from synth_setter.params import (
    ParameterValue,
    ParamSpec,
    decode_model_output,
    require_note_params,
    require_scalar_synth_params,
    spec_quantize_model_output,
)
from synth_setter.synths import resolve_param_spec, resolve_synth

# Surge's legacy automation scale for integer parameters.
_SURGE_INT_NORMALIZED_OFFSET = 0.005
_SURGE_INT_NORMALIZED_SCALE = 0.99
_SURGEPY_NATIVE_CHANNELS = 2

# git never abbreviates below seven digits, so a shorter stamp cannot name a commit.
_MIN_ABBREVIATED_COMMIT = 7
_HEX_DIGITS = frozenset("0123456789abcdef")


class SurgePyParameterId(Protocol):
    """SurgePy parameter identifier."""

    def getSynthSideId(self) -> int: ...  # noqa: D102


class SurgePyNamedParam(Protocol):
    """SurgePy parameter handle."""

    def getId(self) -> SurgePyParameterId: ...  # noqa: D102

    def getName(self) -> str: ...  # noqa: D102


class SurgePySynth(Protocol):
    """The SurgePy synthesizer methods the renderer calls."""

    def getBlockSize(self) -> int: ...  # noqa: D102

    def getPatch(self) -> dict[str, object]: ...  # noqa: D102

    def loadPatch(self, path: str) -> bool: ...  # noqa: D102

    def getParamMax(self, parameter: SurgePyNamedParam) -> float: ...  # noqa: D102

    def getParamMin(self, parameter: SurgePyNamedParam) -> float: ...  # noqa: D102

    def getParamValType(self, parameter: SurgePyNamedParam) -> str: ...  # noqa: D102

    def setParamVal(self, parameter: SurgePyNamedParam, value: float) -> None: ...  # noqa: D102

    def playNote(  # noqa: D102
        self,
        channel: int,
        midiNote: int,
        velocity: int,
        detune: int = 0,
    ) -> None: ...

    def releaseNote(  # noqa: D102
        self,
        channel: int,
        midiNote: int,
        releaseVelocity: int = 0,
    ) -> None: ...

    def allNotesOff(self) -> None: ...  # noqa: D102

    def createMultiBlock(self, blockCapacity: int) -> np.ndarray: ...  # noqa: D102

    def processMultiBlock(  # noqa: D102
        self,
        val: np.ndarray,
        startBlock: int = 0,
        nBlocks: int = -1,
    ) -> None: ...


class SurgePyModule(Protocol):
    """The SurgePy module functions the renderer calls."""

    def createSurge(self, sampleRate: float) -> SurgePySynth: ...  # noqa: D102

    def getVersion(self) -> str: ...  # noqa: D102


class NonFiniteAudioError(ValueError):
    """Rendered audio contained NaN or infinity."""


class WclapConfig(BaseModel):  # noqa: DOC601, DOC603 — field descriptions live on Fields.
    """WCLAP module path, Node executable and seed."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    module_path: str = Field(
        default="wclap/module.wasm",
        description=(
            "The golden bundle's ``module.wasm`` (``make wclap-module``); a relative path "
            "resolves against the working directory of the rendering process."
        ),
    )
    node_path: str = Field(
        default="node", description="Node.js executable to spawn: a path or a PATH name."
    )
    seed: int | None = Field(
        default=0,
        ge=0,
        lt=2**31,
        description=(
            "Seed of the wall-clock instant and random bytes the plugin reads, both reset "
            "before every render; ``None`` gives it the real clock and entropy, as openDAW does."
        ),
    )


class RenderConfig(BaseModel):  # noqa: DOC601, DOC603 — field descriptions live on Fields.
    """Audio format, note velocity, patch, parameter spec and backend of a render."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    sample_rate: int = Field(description="Audio sample rate in Hz.")
    channels: int = Field(description="Audio channel count.")
    velocity: int = Field(description="MIDI velocity used for every render in this run (0-127).")
    signal_duration_seconds: float = Field(
        description="Duration of each rendered audio sample, in seconds."
    )
    param_spec: str = Field(
        description="Registered name of the synth: the spec rows decode with and its plugin."
    )
    plugin_state_path: str | None = Field(
        default=None,
        description=(
            "Base state applied before parameter override, instead of the synth's own; a "
            "relative path resolves against the working directory of the rendering process."
        ),
    )
    synth_version: str = Field(
        default="",
        description=(
            "SurgePy build the installed extension must report, checked besides the build "
            "the synth's map names; empty skips this check."
        ),
    )
    backend: Literal["surgepy", "wclap"] = Field(
        default="surgepy",
        description=(
            "Engine that renders: native SurgePy, or the synth's WCLAP module hosted by "
            "openDAW's bridge in a Node process. The WCLAP has no file access, so a state "
            "that needs wavetables or other factory content renders wrong there."
        ),
    )
    wclap: WclapConfig = Field(
        default_factory=lambda: WclapConfig(),
        description="Settings only ``backend='wclap'`` reads.",
    )

    @classmethod
    def from_cfg(cls, render: Any) -> RenderConfig:
        """Build from the composed ``render`` node.

        :param render: Composed ``render`` node.
        :returns: Validated render config.
        :raises TypeError: The node did not resolve to a mapping.
        """
        # Lazy import: rendering itself needs no config framework.
        from omegaconf import OmegaConf

        values = OmegaConf.to_container(render, resolve=True)
        if not isinstance(values, dict):
            raise TypeError("cfg.render must resolve to a mapping")
        return cls.model_validate(values)

    @model_validator(mode="after")
    def _ranges_must_be_sane(self) -> RenderConfig:
        """Reject out-of-range numbers, an unregistered synth and a velocity that is not its spec's.

        :returns: ``self`` unchanged.
        :raises ValueError: A numeric field is out of range, ``param_spec`` is not registered,
            the velocity differs from the spec's, or the channel count is not one or two.
        """
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.channels < 1:
            raise ValueError("channels must be >= 1")
        if not (0 <= self.velocity <= 127):
            raise ValueError("velocity must be in [0, 127]")
        if self.signal_duration_seconds <= 0:
            raise ValueError("signal_duration_seconds must be positive")
        if self.channels not in (1, _SURGEPY_NATIVE_CHANNELS):
            raise ValueError("a render has one or two channels")
        spec_velocity = resolve_param_spec(self.param_spec).velocity
        if self.velocity != spec_velocity:
            raise ValueError(
                f"velocity {self.velocity} is not the {spec_velocity} that param_spec "
                f"{self.param_spec!r} fixes"
            )
        return self

    def state_path(self) -> str:
        """Return the absolute base state path: the configured one, else the synth's.

        :returns: Absolute path.
        """
        configured = (
            self.plugin_state_path
            or resolve_synth(self.param_spec).require_plugin(self.param_spec).state_path
        )
        return str(Path(configured).expanduser().resolve())


def import_surgepy() -> SurgePyModule:
    """Import the SurgePy native extension.

    :returns: SurgePy module.
    :raises RuntimeError: If the extension cannot be imported.
    """
    try:
        return cast(SurgePyModule, import_module("surgepy"))
    except (ImportError, OSError) as exc:
        raise RuntimeError("SurgePy backend requires the pinned surgepy native extension") from exc


def _is_abbreviated_commit(component: str) -> bool:
    """Return whether a version component is an abbreviated commit.

    :param component: Last dot-separated component of a version stamp.
    :returns: Whether it is lowercase hex of at least seven digits.
    """
    return len(component) >= _MIN_ABBREVIATED_COMMIT and all(
        character in _HEX_DIGITS for character in component
    )


def surgepy_version_matches(actual: str, configured: str) -> bool:
    """Return whether two SurgePy version stamps name the same build.

    The stamp ends in ``git rev-parse --short``, whose length varies by clone, so commit
    abbreviations match when one prefixes the other.

    :param actual: Stamp reported by the installed extension.
    :param configured: Stamp pinned by the render configuration.
    :returns: Whether both stamps name the same build.
    """
    if actual == configured:
        return True
    actual_release, _, actual_commit = actual.rpartition(".")
    configured_release, _, configured_commit = configured.rpartition(".")
    if not actual_release or actual_release != configured_release:
        return False
    if not (_is_abbreviated_commit(actual_commit) and _is_abbreviated_commit(configured_commit)):
        return False
    shorter, longer = sorted((actual_commit, configured_commit), key=len)
    return longer.startswith(shorter)


def _iter_surgepy_named_params(
    value: object,
) -> Generator[SurgePyNamedParam, None, None]:
    """Yield every parameter handle in SurgePy's nested patch tree.

    :param value: Patch node returned by ``SurgeSynthesizer.getPatch()``.
    :yields: Parameter handles in patch order.
    :ytype: SurgePyNamedParam
    """
    if hasattr(value, "getId") and hasattr(value, "getName"):
        yield cast(SurgePyNamedParam, value)
        return
    if isinstance(value, dict):
        for child in value.values():
            yield from _iter_surgepy_named_params(child)
        return
    if isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_surgepy_named_params(child)


def _sample_index_at_or_after(time_seconds: float, sample_rate: float) -> int:
    """Return the first sample at or after an event time.

    :param time_seconds: Event time in seconds.
    :param sample_rate: Samples per second.
    :returns: Sample index.
    """
    sample_position = time_seconds * sample_rate
    sample_before = math.floor(sample_position)
    if time_seconds <= sample_before / sample_rate:
        return sample_before
    return sample_before + 1


def _align_native_attack(
    audio: np.ndarray,
    *,
    samples: int,
    start_sample: int,
    source_start: int,
) -> np.ndarray:
    """Shift the native buffer so the attack lands on ``start_sample``.

    :param audio: Native buffer shaped ``(2, N)``.
    :param samples: Output sample count.
    :param start_sample: Output sample of the attack.
    :param source_start: Native buffer index of the attack.
    :returns: Float32 audio shaped ``(2, samples)``, silent before ``start_sample``.
    :raises ValueError: If the buffer shape or sample interval is invalid.
    """
    source_end = source_start + samples - start_sample
    if (
        audio.ndim != 2
        or audio.shape[0] != _SURGEPY_NATIVE_CHANNELS
        or not 0 <= start_sample <= samples
        or source_start < 0
        or audio.shape[1] < source_end
    ):
        raise ValueError("invalid SurgePy attack buffer or sample interval")
    rendered = np.asarray(audio, dtype=np.float32)
    aligned = np.zeros((_SURGEPY_NATIVE_CHANNELS, samples), dtype=np.float32)
    aligned[:, start_sample:] = rendered[:, source_start:source_end]
    return aligned


def _validate_rendered_audio(
    audio: np.ndarray,
    *,
    channels: int,
    samples: int,
) -> np.ndarray:
    """Check rendered audio is finite and shaped ``(channels, samples)``.

    :param audio: Rendered audio.
    :param channels: Required channel count.
    :param samples: Required sample count.
    :returns: ``audio``, unchanged.
    :raises ValueError: If the shape is wrong.
    :raises NonFiniteAudioError: If any sample is non-finite.
    """
    if audio.shape != (channels, samples):
        raise ValueError(f"rendered audio shape {audio.shape} != expected {(channels, samples)}")
    if not np.isfinite(audio).all():
        raise NonFiniteAudioError("rendered audio must contain only finite samples")
    return audio


class Renderer(Protocol):
    """What every render backend offers."""

    def render(  # noqa: D102
        self,
        params: Mapping[str, ParameterValue],
        midi_note: int,
        velocity: int,
        note_start_and_end: tuple[float, float],
    ) -> np.ndarray: ...


class SurgePyRenderer:
    """Render a synth's patches through SurgePy, by the synth's SurgePy map.

    Every render builds a fresh engine from the baseline patch.

    .. attribute :: sample_rate
       Render sample rate in Hz.
    .. attribute :: channels
       Requested output channel count.
    .. attribute :: signal_duration_seconds
       Duration of each rendered sample.
    .. attribute :: plugin_state_path
       Absolute path of the baseline ``.fxp`` patch.
    .. attribute :: synth
       Engine of the current render.
    """

    sample_rate: int
    channels: int
    signal_duration_seconds: float
    plugin_state_path: str
    synth: SurgePySynth

    def __init__(self, config: RenderConfig) -> None:
        """Check the engine build and bind the render settings.

        :param config: Audio format, synth and pinned SurgePy version.
        :raises RuntimeError: If SurgePy is unavailable or its version differs from
            ``config.synth_version``.
        :raises ValueError: The synth declares no SurgePy map, or the state is not ``.fxp``.
        """
        plugin = resolve_synth(config.param_spec).require_plugin(config.param_spec)
        if plugin.surgepy is None:
            raise ValueError(f"param_spec {config.param_spec!r} declares no SurgePy map")
        self._map = plugin.surgepy
        self._display_names = plugin.display_names
        self.plugin_state_path = config.state_path()
        if not self.plugin_state_path.casefold().endswith(".fxp"):
            raise ValueError("SurgePy loads only an .fxp state")
        self._surgepy = import_surgepy()
        actual = self._surgepy.getVersion()
        if config.synth_version and not surgepy_version_matches(actual, config.synth_version):
            raise RuntimeError(
                f"SurgePy version {actual!r} does not match configured {config.synth_version!r}"
            )
        self.sample_rate = config.sample_rate
        self.channels = config.channels
        self.signal_duration_seconds = config.signal_duration_seconds
        self._parameter_ids: dict[str, SurgePyNamedParam] = {}

    def _initialize_synth(self) -> None:
        """Create an engine, load the baseline patch and check the mapped parameter IDs.

        :raises RuntimeError: If the patch cannot be loaded.
        :raises ValueError: If the engine version, parameter count or a mapped ID differs.
        """
        self.synth = self._surgepy.createSurge(self.sample_rate)
        if not self.synth.loadPatch(self.plugin_state_path):
            raise RuntimeError(f"SurgePy could not load patch {self.plugin_state_path!r}")
        version = self._surgepy.getVersion()
        if not surgepy_version_matches(version, self._map.version):
            raise ValueError(f"SurgePy version {version!r} != map {self._map.version!r}")
        by_id: dict[int, SurgePyNamedParam] = {}
        for parameter in _iter_surgepy_named_params(self.synth.getPatch()):
            synth_side_id = parameter.getId().getSynthSideId()
            if synth_side_id not in by_id:
                by_id[synth_side_id] = parameter
        if len(by_id) != self._map.parameter_count:
            raise ValueError(
                f"SurgePy parameter count {len(by_id)} != map {self._map.parameter_count}"
            )
        self._parameter_ids = {}
        for name, synth_side_id in self._map.synth_side_ids.items():
            parameter = by_id.get(synth_side_id)
            if parameter is None or parameter.getName() != self._display_names[name]:
                raise ValueError(f"stale SurgePy identity for {name!r} at ID {synth_side_id}")
            self._parameter_ids[name] = parameter

    def _native_parameter_value(
        self,
        parameter: SurgePyNamedParam,
        normalized_value: float,
    ) -> float:
        """Convert one normalized value to the parameter's native range.

        :param parameter: Parameter handle.
        :param normalized_value: Value in ``[0, 1]``.
        :returns: Native value, rounded for integer and Boolean parameters.
        :raises ValueError: If the value or the parameter type is invalid.
        """
        if not math.isfinite(normalized_value) or not 0.0 <= normalized_value <= 1.0:
            raise ValueError("SurgePy parameter values must be finite and in [0, 1]")
        minimum = self.synth.getParamMin(parameter)
        maximum = self.synth.getParamMax(parameter)
        native_value = minimum + normalized_value * (maximum - minimum)
        value_type = self.synth.getParamValType(parameter)
        if value_type == "float":
            return native_value
        if value_type == "bool":
            return float(normalized_value > 0.5)
        if value_type == "int":
            span = maximum - minimum
            surge_scaled = int(
                (normalized_value - _SURGE_INT_NORMALIZED_OFFSET)
                * span
                / _SURGE_INT_NORMALIZED_SCALE
                + 0.5
            ) + int(minimum)
            return float(min(max(surge_scaled, int(minimum)), int(maximum)))
        raise ValueError(f"unsupported SurgePy parameter type {value_type!r}")

    def _apply_parameters(self, params: dict[str, float]) -> None:
        """Write normalized values to the engine.

        :param params: Normalized values keyed by spec parameter name.
        :raises KeyError: If a name is unmapped; raised before any write.
        """
        unknown = sorted(params.keys() - self._parameter_ids.keys())
        if unknown:
            raise KeyError(f"unknown SurgePy parameter key(s): {', '.join(unknown)}")
        for name, value in params.items():
            parameter = self._parameter_ids[name]
            self.synth.setParamVal(parameter, self._native_parameter_value(parameter, value))

    def _render_note_blocks(
        self,
        *,
        midi_note: int,
        velocity: int,
        samples: int,
        start: float,
        end: float,
    ) -> np.ndarray:
        """Render one note in whole engine blocks.

        :param midi_note: MIDI pitch.
        :param velocity: MIDI velocity in ``[0, 127]``.
        :param samples: Output sample count.
        :param start: Note start in seconds.
        :param end: Note end in seconds.
        :returns: Stereo audio with the attack at the requested start.
        """
        start_sample = _sample_index_at_or_after(start, self.sample_rate)
        if start_sample >= samples:
            return np.zeros((_SURGEPY_NATIVE_CHANNELS, samples), dtype=np.float32)
        block_size = self.synth.getBlockSize()
        num_blocks = math.ceil(samples / block_size)
        start_block = start_sample // block_size
        end_sample = _sample_index_at_or_after(end, self.sample_rate)
        note_samples = max(1, end_sample - start_sample)
        note_blocks = math.ceil(note_samples / block_size)
        end_block = min(num_blocks, start_block + note_blocks)
        audio = self.synth.createMultiBlock(num_blocks)
        try:
            self._process_blocks(audio, start_block=0, num_blocks=start_block)
            self.synth.playNote(0, midi_note, velocity)
            self._process_blocks(
                audio,
                start_block=start_block,
                num_blocks=end_block - start_block,
            )
            self.synth.releaseNote(0, midi_note)
            self._process_blocks(
                audio,
                start_block=end_block,
                num_blocks=num_blocks - end_block,
            )
        finally:
            self.synth.allNotesOff()
        return _align_native_attack(
            audio,
            samples=samples,
            start_sample=start_sample,
            source_start=start_block * block_size,
        )

    def render(
        self,
        params: Mapping[str, ParameterValue],
        midi_note: int,
        velocity: int,
        note_start_and_end: tuple[float, float],
    ) -> np.ndarray:
        """Render one note on a fresh engine.

        :param params: Normalized values keyed by spec parameter name.
        :param midi_note: MIDI pitch.
        :param velocity: MIDI velocity in ``[0, 127]``.
        :param note_start_and_end: Note start and end in seconds; the note is held for whole
            engine blocks.
        :returns: Float32 audio shaped ``(channels, samples)``.
        :raises ValueError: If the note times are invalid.
        """
        scalar_params = require_scalar_synth_params(params)
        self._initialize_synth()
        self._apply_parameters(scalar_params)
        start, end = note_start_and_end
        if not 0.0 <= start < end <= self.signal_duration_seconds:
            raise ValueError("note times must satisfy 0 <= start < end <= signal duration")
        samples = int(self.sample_rate * self.signal_duration_seconds)
        trimmed = self._render_note_blocks(
            midi_note=midi_note,
            velocity=velocity,
            samples=samples,
            start=start,
            end=end,
        )
        matched = (
            trimmed
            if self.channels == _SURGEPY_NATIVE_CHANNELS
            else trimmed.mean(axis=0, keepdims=True)
        )
        return _validate_rendered_audio(matched, channels=self.channels, samples=samples)

    def _process_blocks(
        self,
        audio: np.ndarray,
        *,
        start_block: int,
        num_blocks: int,
    ) -> None:
        """Process a block interval into the output buffer.

        :param audio: SurgePy buffer shaped ``(2, N)`` covering the interval.
        :param start_block: First block to fill.
        :param num_blocks: Number of blocks to process.
        :raises ValueError: If the buffer cannot hold the interval.
        """
        block_size = self.synth.getBlockSize()
        required_samples = (start_block + num_blocks) * block_size
        if (
            audio.ndim != 2
            or audio.shape[0] != _SURGEPY_NATIVE_CHANNELS
            or start_block < 0
            or num_blocks < 0
            or audio.shape[1] < required_samples
        ):
            raise ValueError("invalid SurgePy output buffer or block interval")
        if num_blocks > 0:
            self.synth.processMultiBlock(audio, start_block, num_blocks)


# 16-bit PCM keeps the top 16 bits of the rounded 32-bit value, which floors the 16-bit
# value; the audio metrics are defined on files quantised this way.
_INT32_FULL_SCALE = 0x7FFFFFFF
_INT32_TO_INT16_SHIFT = 16


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write channel-first float audio as a 16-bit PCM WAV file.

    :param path: Destination file.
    :param audio: Audio shaped ``(channels, samples)``; values beyond ``[-1, 1]`` clip.
    :param sample_rate: Sample rate in Hz.
    """
    # Lazy import: rendering itself needs no audio file library.
    import soundfile as sf

    samples = np.asarray(audio, dtype=np.float64)
    full_scale = np.where(
        samples <= -1.0,
        -_INT32_FULL_SCALE - 1,
        np.where(samples >= 1.0, _INT32_FULL_SCALE, np.rint(samples * _INT32_FULL_SCALE)),
    ).astype(np.int64)
    pcm = (full_scale >> _INT32_TO_INT16_SHIFT).astype(np.int16)
    sf.write(path, pcm.T, sample_rate, subtype="PCM_16")


def _canonical_note_window(
    note_window: tuple[float, float],
    *,
    signal_duration_seconds: float,
    sample_rate: int,
) -> tuple[float, float]:
    """Order and clip a predicted note window to one the renderer accepts.

    :param note_window: Predicted note endpoints in seconds.
    :param signal_duration_seconds: Latest allowed endpoint in seconds.
    :param sample_rate: Sample rate in Hz.
    :returns: Ordered endpoints within the signal, at least one sample apart.
    :raises ValueError: Either predicted endpoint is non-finite.
    """
    start, end = sorted(float(value) for value in note_window)
    if not np.isfinite([start, end]).all():
        raise ValueError(f"predicted note window must be finite, got {note_window!r}")

    start = min(max(start, 0.0), signal_duration_seconds)
    end = min(max(end, 0.0), signal_duration_seconds)
    minimum_duration = min(1.0 / sample_rate, signal_duration_seconds)
    if end - start >= minimum_duration:
        return start, end
    if start + minimum_duration <= signal_duration_seconds:
        return start, start + minimum_duration
    return signal_duration_seconds - minimum_duration, signal_duration_seconds


def _write_params_csv(
    path: Path,
    *,
    pred: tuple[Mapping[str, ParameterValue], Mapping[str, object]],
    target: tuple[Mapping[str, ParameterValue], Mapping[str, object]],
    pred_effective: tuple[Mapping[str, ParameterValue], Mapping[str, object]],
    pred_effective_note_window: tuple[float, float],
    spec: ParamSpec,
) -> None:
    """Write predicted, target and rendered parameters side by side.

    :param path: Destination CSV.
    :param pred: Decoded prediction ``(synth values, note values)``.
    :param target: Decoded target ``(synth values, note values)``.
    :param pred_effective: Quantized ``(synth values, note values)`` rendered as ``pred.wav``.
    :param pred_effective_note_window: Note window rendered as ``pred.wav``.
    :param spec: Spec whose synth parameters name the rows.
    """
    # Lazy import: rendering itself does not need it.
    import pandas as pd

    def flatten(params: Mapping[str, ParameterValue]) -> dict[str, float]:
        flattened: dict[str, float] = {}
        for parameter in spec.synth_params:
            value = params[parameter.name]
            if not isinstance(value, np.ndarray):
                flattened[parameter.name] = float(cast(float, value))
                continue
            flattened.update(
                zip(
                    parameter.native_names(),
                    (float(item) for item in value.reshape(-1)),
                    strict=True,
                )
            )
        return flattened

    columns = {"pred": pred, "target": target, "pred_effective": pred_effective}
    synth_df = pd.DataFrame({name: flatten(synth) for name, (synth, _note) in columns.items()})
    note_df = pd.DataFrame({name: note for name, (_synth, note) in columns.items()})
    df = pd.concat([synth_df, note_df])
    df.at["note_start_and_end", "pred_effective"] = pred_effective_note_window

    df.to_csv(path)


def make_renderer(config: RenderConfig) -> Renderer:
    """Build the renderer ``config.backend`` names.

    :param config: Render settings.
    :returns: Renderer for that backend.
    """
    if config.backend == "wclap":
        # Lazy import: the default backend needs no part of the Node host.
        from synth_setter.render_wclap import WclapRenderer

        return WclapRenderer(config)
    return SurgePyRenderer(config)


def _write_reference(
    renderer: Renderer,
    target_row: np.ndarray,
    target_wav: Path,
    config: RenderConfig,
    reference_dir: Path | None,
) -> None:
    """Write a target's render to ``target_wav``, from ``reference_dir`` when it holds one.

    A reference is keyed by the target row and the render settings. The first render of a
    key is kept; concurrent writers all end up with that one.

    :param renderer: Renderer for a reference not rendered yet.
    :param target_row: Model-space target row.
    :param target_wav: Destination file.
    :param config: Render settings.
    :param reference_dir: Directory of kept references; ``None`` renders every time.
    """
    spec = resolve_param_spec(config.param_spec)

    def render(path: Path) -> None:
        synth_params, note_values = decode_model_output(target_row, spec)
        note_params = require_note_params(note_values)
        audio = renderer.render(
            synth_params,
            int(note_params["pitch"]),
            config.velocity,
            note_params["note_start_and_end"],
        )
        write_wav(path, audio, config.sample_rate)

    if reference_dir is None:
        render(target_wav)
        return
    key = hashlib.sha256(
        np.ascontiguousarray(target_row, dtype=np.float32).tobytes()
        + config.model_dump_json().encode()
    ).hexdigest()
    kept = reference_dir / f"{key}.wav"
    if not kept.is_file():
        reference_dir.mkdir(parents=True, exist_ok=True)
        fresh = reference_dir / f"{key}.{os.getpid()}.partial.wav"
        render(fresh)
        try:
            # A link fails when another writer published first; a rename would replace it.
            os.link(fresh, kept)
        except FileExistsError:
            pass
        fresh.unlink()
    shutil.copyfile(kept, target_wav)


def _render_pair(
    renderer: Renderer,
    row_params: np.ndarray,
    target_row: np.ndarray,
    sample_dir: Path,
    config: RenderConfig,
    reference_dir: Path | None = None,
) -> None:
    """Render one prediction and its target into ``sample_dir``.

    Writes ``pred.wav`` (the quantized prediction), ``target.wav`` (re-rendered, so both
    come from the same engine) and ``params.csv``.

    :param renderer: Renderer for both.
    :param row_params: Model-space prediction row.
    :param target_row: Model-space target row.
    :param sample_dir: Destination directory; created if absent.
    :param config: Render settings.
    :param reference_dir: Directory of kept target renders to reuse and add to; ``None``
        renders the target every time.
    """
    spec = resolve_param_spec(config.param_spec)
    sample_dir.mkdir(parents=True, exist_ok=True)
    synth_params, note_values = decode_model_output(row_params, spec)
    note_params = require_note_params(note_values)
    effective_row_params = spec_quantize_model_output(row_params, spec)
    effective_synth_params, effective_note_values = decode_model_output(effective_row_params, spec)
    effective_note_params = require_note_params(effective_note_values)
    render_note_window = _canonical_note_window(
        effective_note_params["note_start_and_end"],
        signal_duration_seconds=config.signal_duration_seconds,
        sample_rate=config.sample_rate,
    )
    pred_audio = renderer.render(
        effective_synth_params,
        int(effective_note_params["pitch"]),
        config.velocity,
        render_note_window,
    )

    target_synth_params, target_note_values = decode_model_output(target_row, spec)
    target_note_params = require_note_params(target_note_values)
    _write_reference(renderer, target_row, sample_dir / "target.wav", config, reference_dir)
    write_wav(sample_dir / "pred.wav", pred_audio, config.sample_rate)
    _write_params_csv(
        sample_dir / "params.csv",
        pred=(synth_params, note_params),
        target=(target_synth_params, target_note_params),
        pred_effective=(effective_synth_params, effective_note_params),
        pred_effective_note_window=render_note_window,
        spec=spec,
    )


_RenderRow = tuple[np.ndarray, np.ndarray, Path]
# Staged sketch batch prefix and the per-sample file the metrics pass scores adherence to.
_STAGED_SKETCHES = (("sketch", "sketch.npy"), ("reference-sketch", "reference_sketch.npy"))


def _render_rows(
    rows: Sequence[_RenderRow], config: RenderConfig, reference_dir: Path | None = None
) -> None:
    """Render each ``(prediction, target, sample_dir)`` row with one renderer.

    A row is written to ``<sample_dir>.partial`` and then renamed over ``sample_dir``, so an
    interrupted row never leaves a ``sample_dir`` behind.

    :param rows: Raw predicted parameters, target parameters and destination per row.
    :param config: Render settings.
    :param reference_dir: Directory of kept target renders to reuse and add to; ``None``
        renders every target.
    """
    renderer = make_renderer(config)
    for raw, target, sample_dir in rows:
        partial = sample_dir.with_name(f"{sample_dir.name}.partial")
        shutil.rmtree(partial, ignore_errors=True)
        _render_pair(renderer, raw, target, partial, config, reference_dir)
        shutil.rmtree(sample_dir, ignore_errors=True)
        partial.rename(sample_dir)


def _render_rows_in_pool(
    rows: Sequence[_RenderRow],
    config: RenderConfig,
    workers: int,
    reference_dir: Path | None = None,
) -> None:
    """Render ``rows`` in up to ``workers`` processes, each with its own renderer.

    ``workers <= 1`` renders in this process.

    :param rows: Raw predicted parameters, target parameters and destination per row.
    :param config: Render settings.
    :param workers: Process-pool width, capped at ``len(rows)``.
    :param reference_dir: Directory of kept target renders to reuse and add to; ``None``
        renders every target.
    """
    if not rows:
        return
    if workers <= 1:
        _render_rows(rows, config, reference_dir)
        return
    # Lazy imports: the serial path needs neither.
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    width = min(workers, len(rows))
    # spawn: the caller may hold torch or CUDA state a forked child must not inherit.
    with ProcessPoolExecutor(
        max_workers=width, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(_render_rows, rows[i::width], config, reference_dir) for i in range(width)
        ]
        for future in futures:
            future.result()


def render_prediction_dir(
    pred_dir: Path, output_dir: Path, config: RenderConfig, workers: int = 1
) -> None:
    """Render every staged prediction row and its target to ``sample_<i>`` directories.

    Staged sketches are copied beside each render as ``sketch.npy`` and
    ``reference_sketch.npy``.

    :param pred_dir: Directory of ``pred-<n>.pt`` and ``target-params-<n>.pt`` batches.
    :param output_dir: Destination for the per-sample directories.
    :param config: Render settings.
    :param workers: Render processes; 1 renders in this process.
    """
    # Lazy import: rendering itself does not need it.
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)

    # Batch order defines the sample numbering, so sample_<i> is prediction row i.
    pred_files = sorted(
        (path for path in pred_dir.glob("pred-*.pt") if path.is_file()),
        key=lambda path: int(path.stem.split("-")[1]),
    )
    rows: list[_RenderRow] = []
    sketches: list[tuple[Path, np.ndarray]] = []
    for pred_file in pred_files:
        batch_index = int(pred_file.stem.split("-")[1])
        pred_params = torch.load(pred_file, map_location="cpu")
        target_params = torch.load(
            pred_dir / f"target-params-{batch_index}.pt", map_location="cpu"
        )
        offset = len(rows)
        for staged, name in _STAGED_SKETCHES:
            path = pred_dir / f"{staged}-{batch_index}.pt"
            if path.is_file():
                sketches.extend(
                    (output_dir / f"sample_{offset + row}" / name, sketch.float().numpy())
                    for row, sketch in enumerate(torch.load(path, map_location="cpu"))
                )
        rows.extend(
            (
                pred_params[row].float().numpy(),
                target_params[row].float().numpy(),
                output_dir / f"sample_{offset + row}",
            )
            for row in range(pred_params.shape[0])
        )
    _render_rows_in_pool(rows, config, workers)
    # After rendering, which replaces each sample directory whole.
    for path, sketch in sketches:
        np.save(path, sketch)


def render_prediction_table(
    table: Path,
    output_dir: Path,
    config: RenderConfig,
    reference_dir: Path | None = None,
    workers: int = 1,
) -> int:
    """Render a prediction dataset to ``sample_<source_row>`` directories, resumably.

    Rows whose directory exists are skipped; nothing checks that it came from the same
    predictions or render settings.

    :param table: Dataset written by :func:`synth_setter.predict.predict`.
    :param output_dir: Destination for the per-sample directories.
    :param config: Render settings.
    :param reference_dir: Directory of kept target renders to reuse and add to; ``None``
        renders every target.
    :param workers: Render processes; 1 renders in this process.
    :returns: Number of rows rendered by this call.
    """
    # Lazy import: rendering from tensor files does not need it.
    import lance

    from synth_setter.predict import (
        PRED_PARAMS_RAW_FIELD,
        SOURCE_ROW_FIELD,
        TARGET_PARAMS_FIELD,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    columns = (
        lance.dataset(str(table))
        .to_table(columns=[SOURCE_ROW_FIELD, PRED_PARAMS_RAW_FIELD, TARGET_PARAMS_FIELD])
        .to_pydict()
    )
    rows: list[_RenderRow] = [
        (
            np.asarray(raw, dtype=np.float32),
            np.asarray(target, dtype=np.float32),
            output_dir / f"sample_{source_row}",
        )
        for source_row, raw, target in zip(*columns.values(), strict=True)
        if not (output_dir / f"sample_{source_row}").is_dir()
    ]
    _render_rows_in_pool(rows, config, workers, reference_dir)
    return len(rows)


def main(argv: list[str] | None = None) -> None:
    """Render the prediction directory or dataset named on the command line.

    :param argv: Explicit arguments; ``None`` reads ``sys.argv``.
    """
    # Lazy import: only the command line needs it.
    import argparse

    parser = argparse.ArgumentParser(description="Render staged predictions and their targets.")
    parser.add_argument(
        "pred_dir",
        type=Path,
        help="Directory of pred-N.pt files, or a predictions .lance dataset.",
    )
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--config", required=True, help="RenderConfig as JSON (RenderConfig.model_dump_json())."
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        help="Keep each target's render here and reuse it; datasets only.",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Render processes; 1 renders in this process."
    )
    args = parser.parse_args(argv)
    config = RenderConfig.model_validate_json(args.config)
    if args.pred_dir.suffix == ".lance":
        render_prediction_table(
            args.pred_dir, args.output_dir, config, args.reference_dir, args.workers
        )
    else:
        render_prediction_dir(args.pred_dir, args.output_dir, config, args.workers)


if __name__ == "__main__":
    main()
