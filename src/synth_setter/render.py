"""Render one parameterized MIDI note through the in-process Surge engine.

Usage::

    renderer = SurgePyRenderer(RenderConfig.from_cfg(cfg.render))
    audio = renderer.render(synth_params, 60, 100, (0.0, 0.5))
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Generator, Mapping
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from synth_setter.params import ParameterValue, require_scalar_synth_params

if TYPE_CHECKING:
    from synth_setter.render_wclap import WclapRenderer

# Surge's legacy automation scale is load-bearing for saved host parameter values.
_SURGE_INT_NORMALIZED_OFFSET = 0.005
_SURGE_INT_NORMALIZED_SCALE = 0.99
_SURGEPY_NATIVE_CHANNELS = 2

# git never abbreviates below seven digits, so a shorter stamp cannot name a commit.
_MIN_ABBREVIATED_COMMIT = 7
_HEX_DIGITS = frozenset("0123456789abcdef")

# Written into a rendered audio directory by a backend that records what rendered it.
RENDER_PROVENANCE_FILENAME = "render_provenance.json"

# Engine build, baseline patch bytes, and patch parameter count the identities below
# were enumerated against; a render refuses to run when any of them drifts.
SURGEPY_VERSION = "1.3.master.f7b97c68"
SURGE_SIMPLE_PATCH_SHA256 = "a711ad32d8bded0afad53f46477d09c8a284c9708cfebca099751048253be31b"
_SURGE_SIMPLE_PATCH_PARAMETER_COUNT = 762

# Spec parameter name -> (Surge synth-side ID, Surge display name) in the baseline patch.
_SURGE_SIMPLE_PARAMETERS: dict[str, tuple[int, str]] = {
    "a_amp_eg_attack": (320, "A Amp EG Attack"),
    "a_amp_eg_decay": (322, "A Amp EG Decay"),
    "a_amp_eg_release": (325, "A Amp EG Release"),
    "a_amp_eg_sustain": (324, "A Amp EG Sustain"),
    "a_filter_1_cutoff": (308, "A Filter 1 Cutoff"),
    "a_filter_1_feg_mod_amount": (310, "A Filter 1 FEG Mod Amount"),
    "a_filter_1_resonance": (309, "A Filter 1 Resonance"),
    "a_filter_2_cutoff": (314, "A Filter 2 Cutoff"),
    "a_filter_2_feg_mod_amount": (318, "A Filter 2 FEG Mod Amount"),
    "a_filter_2_resonance": (316, "A Filter 2 Resonance"),
    "a_filter_eg_attack": (328, "A Filter EG Attack"),
    "a_filter_eg_decay": (330, "A Filter EG Decay"),
    "a_filter_eg_release": (333, "A Filter EG Release"),
    "a_filter_eg_sustain": (332, "A Filter EG Sustain"),
    "a_highpass": (303, "A Highpass"),
    "a_noise_volume": (291, "A Noise Volume"),
    "a_osc_1_pitch": (224, "A Osc 1 Pitch"),
    "a_osc_1_sawtooth": (225, "A Osc 1 Sawtooth"),
    "a_osc_1_width": (228, "A Osc 1 Width"),
    "a_osc_1_sync": (229, "A Osc 1 Sync"),
    "a_osc_1_volume": (271, "A Osc 1 Volume"),
    "a_osc_1_pulse": (226, "A Osc 1 Pulse"),
    "a_osc_1_triangle": (227, "A Osc 1 Triangle"),
    "a_osc_2_pitch": (236, "A Osc 2 Pitch"),
    "a_osc_2_sawtooth": (237, "A Osc 2 Sawtooth"),
    "a_osc_2_width": (240, "A Osc 2 Width"),
    "a_osc_2_sync": (241, "A Osc 2 Sync"),
    "a_osc_2_volume": (275, "A Osc 2 Volume"),
    "a_osc_2_pulse": (238, "A Osc 2 Pulse"),
    "a_osc_2_triangle": (239, "A Osc 2 Triangle"),
    "a_osc_3_pitch": (248, "A Osc 3 Pitch"),
    "a_osc_3_sawtooth": (249, "A Osc 3 Sawtooth"),
    "a_osc_3_width": (252, "A Osc 3 Width"),
    "a_osc_3_sync": (253, "A Osc 3 Sync"),
    "a_osc_3_volume": (279, "A Osc 3 Volume"),
    "a_osc_3_pulse": (250, "A Osc 3 Pulse"),
    "a_osc_3_triangle": (251, "A Osc 3 Triangle"),
    "a_lfo_1_amplitude": (339, "A LFO 1 Amplitude"),
    "a_lfo_1_attack": (344, "A LFO 1 Attack"),
    "a_lfo_1_decay": (346, "A LFO 1 Decay"),
    "a_lfo_1_deform": (340, "A LFO 1 Deform"),
    "a_lfo_1_hold": (345, "A LFO 1 Hold"),
    "a_lfo_1_phase": (338, "A LFO 1 Phase"),
    "a_lfo_1_rate": (337, "A LFO 1 Rate"),
    "a_lfo_1_release": (348, "A LFO 1 Release"),
    "a_lfo_1_sustain": (347, "A LFO 1 Sustain"),
    "a_lfo_2_amplitude": (352, "A LFO 2 Amplitude"),
    "a_lfo_2_attack": (357, "A LFO 2 Attack"),
    "a_lfo_2_decay": (359, "A LFO 2 Decay"),
    "a_lfo_2_deform": (353, "A LFO 2 Deform"),
    "a_lfo_2_hold": (358, "A LFO 2 Hold"),
    "a_lfo_2_phase": (351, "A LFO 2 Phase"),
    "a_lfo_2_rate": (350, "A LFO 2 Rate"),
    "a_lfo_2_release": (361, "A LFO 2 Release"),
    "a_lfo_2_sustain": (360, "A LFO 2 Sustain"),
    "a_lfo_3_amplitude": (365, "A LFO 3 Amplitude"),
    "a_lfo_3_attack": (370, "A LFO 3 Attack"),
    "a_lfo_3_decay": (372, "A LFO 3 Decay"),
    "a_lfo_3_deform": (366, "A LFO 3 Deform"),
    "a_lfo_3_hold": (371, "A LFO 3 Hold"),
    "a_lfo_3_phase": (364, "A LFO 3 Phase"),
    "a_lfo_3_rate": (363, "A LFO 3 Rate"),
    "a_lfo_3_release": (374, "A LFO 3 Release"),
    "a_lfo_3_sustain": (373, "A LFO 3 Sustain"),
    "a_lfo_4_amplitude": (378, "A LFO 4 Amplitude"),
    "a_lfo_4_attack": (383, "A LFO 4 Attack"),
    "a_lfo_4_decay": (385, "A LFO 4 Decay"),
    "a_lfo_4_deform": (379, "A LFO 4 Deform"),
    "a_lfo_4_hold": (384, "A LFO 4 Hold"),
    "a_lfo_4_phase": (377, "A LFO 4 Phase"),
    "a_lfo_4_rate": (376, "A LFO 4 Rate"),
    "a_lfo_4_release": (387, "A LFO 4 Release"),
    "a_lfo_4_sustain": (386, "A LFO 4 Sustain"),
    "a_lfo_5_amplitude": (391, "A LFO 5 Amplitude"),
    "a_lfo_5_attack": (396, "A LFO 5 Attack"),
    "a_lfo_5_decay": (398, "A LFO 5 Decay"),
    "a_lfo_5_deform": (392, "A LFO 5 Deform"),
    "a_lfo_5_hold": (397, "A LFO 5 Hold"),
    "a_lfo_5_phase": (390, "A LFO 5 Phase"),
    "a_lfo_5_rate": (389, "A LFO 5 Rate"),
    "a_lfo_5_release": (400, "A LFO 5 Release"),
    "a_lfo_5_sustain": (399, "A LFO 5 Sustain"),
    "a_lfo_6_amplitude": (404, "A LFO 6 Amplitude"),
    "a_lfo_6_attack": (409, "A LFO 6 Attack"),
    "a_lfo_6_decay": (411, "A LFO 6 Decay"),
    "a_lfo_6_deform": (405, "A LFO 6 Deform"),
    "a_lfo_6_hold": (410, "A LFO 6 Hold"),
    "a_lfo_6_release": (413, "A LFO 6 Release"),
    "a_lfo_6_sustain": (412, "A LFO 6 Sustain"),
}


class SurgePyParameterId(Protocol):
    """Stable synth-side parameter identifier exposed by SurgePy."""

    def getSynthSideId(self) -> int: ...  # noqa: D102


class SurgePyNamedParam(Protocol):
    """Named Surge parameter handle accepted by the native engine."""

    def getId(self) -> SurgePyParameterId: ...  # noqa: D102

    def getName(self) -> str: ...  # noqa: D102


class SurgePySynth(Protocol):
    """SurgePy synthesizer surface used by the renderer."""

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
    """Module-level SurgePy constructors used by the renderer."""

    def createSurge(self, sampleRate: float) -> SurgePySynth: ...  # noqa: D102

    def getVersion(self) -> str: ...  # noqa: D102


class NonFiniteAudioError(ValueError):
    """Rendered audio contained NaN or infinity."""


class WclapConfig(BaseModel):  # noqa: DOC601, DOC603 — field descriptions live on Fields.
    """Where the WCLAP backend finds its module and Node, and how it pins randomness."""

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
    """Audio format, note velocity, and Surge patch identity shared by every render."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    sample_rate: int = Field(description="Audio sample rate in Hz.")
    channels: int = Field(description="Audio channel count.")
    velocity: int = Field(description="MIDI velocity used for every render in this run (0-127).")
    signal_duration_seconds: float = Field(
        description="Duration of each rendered audio sample, in seconds."
    )
    plugin_state_path: str = Field(
        description=(
            "Baseline ``.fxp`` patch applied before parameter override; a relative path "
            "resolves against the working directory of the rendering process."
        )
    )
    synth_version: str = Field(
        description="SurgePy build the installed extension must report before any render."
    )
    backend: Literal["surgepy", "wclap"] = Field(
        default="surgepy",
        description=(
            "Engine that renders: native SurgePy, or the Surge XT WCLAP hosted by openDAW's "
            "bridge in a Node process. The WCLAP has no file access, so a patch that needs "
            "wavetables or other Surge factory content renders wrong there."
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
        """Reject out-of-range numeric inputs and patches SurgePy cannot load.

        :returns: ``self`` unchanged.
        :raises ValueError: A numeric field is out of range, the patch is not ``.fxp``, or
            the channel count is not one or two.
        """
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.channels < 1:
            raise ValueError("channels must be >= 1")
        if not (0 <= self.velocity <= 127):
            raise ValueError("velocity must be in [0, 127]")
        if self.signal_duration_seconds <= 0:
            raise ValueError("signal_duration_seconds must be positive")
        if not self.plugin_state_path.casefold().endswith(".fxp"):
            raise ValueError("surgepy requires an .fxp plugin_state_path")
        if self.channels not in (1, _SURGEPY_NATIVE_CHANNELS):
            raise ValueError("surgepy supports one or two channels")
        return self


def import_surgepy() -> SurgePyModule:
    """Import the native extension only when a renderer is constructed.

    :returns: Typed SurgePy module.
    :raises RuntimeError: If the native extension cannot be imported.
    """
    try:
        return cast(SurgePyModule, import_module("surgepy"))
    except (ImportError, OSError) as exc:
        raise RuntimeError("SurgePy backend requires the pinned surgepy native extension") from exc


def _is_abbreviated_commit(component: str) -> bool:
    """Judge whether a version component identifies a commit.

    :param component: Trailing dot-separated component of a version stamp.
    :returns: Whether the component is a lowercase hex abbreviation git would emit.
    """
    return len(component) >= _MIN_ABBREVIATED_COMMIT and all(
        character in _HEX_DIGITS for character in component
    )


def surgepy_version_matches(actual: str, configured: str) -> bool:
    """Judge whether two SurgePy stamps name the same build.

    Surge bakes ``git rev-parse --short`` into the extension at build time, and that
    abbreviation widens with the object count of whichever clone produced the wheel,
    so one pinned commit reaches us as both ``f7b97c68`` and ``f7b97c682``.

    :param actual: Stamp reported by the installed extension.
    :param configured: Stamp pinned by the render configuration.
    :returns: Whether both stamps identify the same Surge build.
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
    """Yield every native parameter handle from SurgePy's nested patch tree.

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

    :param time_seconds: Requested event time in seconds.
    :param sample_rate: Samples per second.
    :returns: First sample at or after the event.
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
    """Place the first native attack sample at the requested output sample.

    :param audio: Native buffer shaped ``(2, N)`` with channels first.
    :param samples: Retained output sample count.
    :param start_sample: Requested first output sample.
    :param source_start: Native buffer index where the attack begins.
    :returns: Stereo float32 output with a silent pre-event prefix.
    :raises ValueError: If the buffer shape or sample interval cannot satisfy the output.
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
    """Validate the output contract without changing samples.

    :param audio: Channel-leading rendered audio.
    :param channels: Required output channel count.
    :param samples: Required output sample count.
    :returns: The validated audio without replacement.
    :raises ValueError: If the shape is invalid.
    :raises NonFiniteAudioError: If any sample is non-finite.
    """
    if audio.shape != (channels, samples):
        raise ValueError(f"rendered audio shape {audio.shape} != expected {(channels, samples)}")
    if not np.isfinite(audio).all():
        raise NonFiniteAudioError("rendered audio must contain only finite samples")
    return audio


class SurgePyRenderer:
    """Render Surge patches directly through the in-process Surge engine.

    Every render builds a fresh engine from the baseline patch, so renders are
    independent of one another.

    .. attribute :: sample_rate
       Render sample rate in Hz.
    .. attribute :: channels
       Requested output channel count.
    .. attribute :: signal_duration_seconds
       Duration of each rendered sample.
    .. attribute :: plugin_state_path
       Absolute path of the baseline ``.fxp`` patch.
    .. attribute :: synth
       Fresh native engine used by the current render.
    """

    sample_rate: int
    channels: int
    signal_duration_seconds: float
    plugin_state_path: str
    synth: SurgePySynth

    def __init__(self, config: RenderConfig) -> None:
        """Validate the engine build and the baseline patch before the first render.

        :param config: Audio format and Surge patch identity.
        :raises RuntimeError: If SurgePy is unavailable or its version differs from
            ``config.synth_version``.
        """
        self._surgepy = import_surgepy()
        actual = self._surgepy.getVersion()
        if config.synth_version and not surgepy_version_matches(actual, config.synth_version):
            raise RuntimeError(
                f"SurgePy version {actual!r} does not match configured {config.synth_version!r}"
            )
        self.sample_rate = config.sample_rate
        self.channels = config.channels
        self.signal_duration_seconds = config.signal_duration_seconds
        self.plugin_state_path = str(Path(config.plugin_state_path).expanduser().resolve())
        self._parameter_ids: dict[str, SurgePyNamedParam] = {}
        self._verify_patch_digest()

    def _verify_patch_digest(self) -> None:
        """Reject patch bytes that differ from the baseline the identities were mapped on.

        :raises ValueError: If the patch differs from the mapped baseline.
        """
        actual_digest = hashlib.sha256(Path(self.plugin_state_path).read_bytes()).hexdigest()
        if actual_digest != SURGE_SIMPLE_PATCH_SHA256:
            raise ValueError("SurgePy patch SHA-256 does not match the parameter map")

    def _initialize_synth(self) -> None:
        """Create a fresh preset-loaded synth and validate mapped native identities.

        :raises RuntimeError: If the patch cannot be loaded.
        :raises ValueError: If the live engine, patch, or parameter identities drifted.
        """
        self._verify_patch_digest()
        self.synth = self._surgepy.createSurge(self.sample_rate)
        if not self.synth.loadPatch(self.plugin_state_path):
            raise RuntimeError(f"SurgePy could not load patch {self.plugin_state_path!r}")
        version = self._surgepy.getVersion()
        if not surgepy_version_matches(version, SURGEPY_VERSION):
            raise ValueError(f"SurgePy version {version!r} != map {SURGEPY_VERSION!r}")
        by_id: dict[int, SurgePyNamedParam] = {}
        for parameter in _iter_surgepy_named_params(self.synth.getPatch()):
            synth_side_id = parameter.getId().getSynthSideId()
            if synth_side_id not in by_id:
                by_id[synth_side_id] = parameter
        if len(by_id) != _SURGE_SIMPLE_PATCH_PARAMETER_COUNT:
            raise ValueError(
                f"SurgePy parameter count {len(by_id)} != map "
                f"{_SURGE_SIMPLE_PATCH_PARAMETER_COUNT}"
            )
        self._parameter_ids = {}
        for name, (synth_side_id, display_name) in _SURGE_SIMPLE_PARAMETERS.items():
            parameter = by_id.get(synth_side_id)
            if parameter is None or parameter.getName() != display_name:
                raise ValueError(f"stale SurgePy identity for {name!r} at ID {synth_side_id}")
            self._parameter_ids[name] = parameter

    def _native_parameter_value(
        self,
        parameter: SurgePyNamedParam,
        normalized_value: float,
    ) -> float:
        """Convert one normalized host value to the Surge-native parameter range.

        :param parameter: Live native parameter handle.
        :param normalized_value: Normalized value in the inclusive range ``[0, 1]``.
        :returns: Native float, rounded for integer and Boolean parameters.
        :raises ValueError: If the normalized value or native type is invalid.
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
        """Apply normalized values to the fresh native synth.

        :param params: Normalized values keyed by spec parameter name.
        :raises KeyError: If a requested parameter has no mapped native identity; raised before any
            native write.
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
        """Render one note over complete native processing blocks.

        :param midi_note: MIDI pitch of the note.
        :param velocity: MIDI velocity in the inclusive range ``[0, 127]``.
        :param samples: Exact output sample count after block trimming.
        :param start: Requested note start in seconds.
        :param end: Requested note end in seconds.
        :returns: Stereo output with the native attack aligned to the requested start.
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
        """Render one isolated note through a fresh SurgePy synth.

        :param params: Normalized values keyed by spec parameter name.
        :param midi_note: MIDI pitch of the note.
        :param velocity: MIDI velocity in the inclusive range ``[0, 127]``.
        :param note_start_and_end: Note start and end times in seconds, expanded to
            cover complete native processing blocks.
        :returns: Rendered float32 audio shaped ``(channels, samples)``.
        :raises ValueError: If note timing is invalid.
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
        """Process a valid block interval into the shared stereo output buffer.

        :param audio: Two-dimensional SurgePy buffer with two channels and enough samples for the
            requested block interval.
        :param start_block: Non-negative first output block to populate.
        :param num_blocks: Non-negative number of synth blocks to process.
        :raises ValueError: If the buffer cannot contain the requested interval.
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


# 16-bit PCM is written by rounding to 32-bit full scale and keeping the top 16 bits, which
# floors rather than rounds the 16-bit value. The audio metrics are defined on files
# quantised this way.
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
    """Return a finite chronological prediction window the renderer accepts.

    :param note_window: Model-predicted note endpoints in seconds.
    :param signal_duration_seconds: Maximum renderable endpoint in seconds.
    :param sample_rate: Render sample rate in Hz.
    :returns: Clipped chronological endpoints separated by at least one available sample.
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
) -> None:
    """Write raw, target, and effective rendered parameters side by side.

    :param path: Destination CSV path.
    :param pred: Raw decoded prediction ``(synth values, note values)``.
    :param target: Decoded target ``(synth values, note values)``.
    :param pred_effective: Quantized ``(synth values, note values)`` rendered as ``pred.wav``.
    :param pred_effective_note_window: Canonical note window rendered as ``pred.wav``.
    """
    # Lazy imports: rendering itself needs neither.
    import pandas as pd

    from synth_setter.params import SURGE_SIMPLE_PARAM_SPEC

    def flatten(params: Mapping[str, ParameterValue]) -> dict[str, float]:
        flattened: dict[str, float] = {}
        for parameter in SURGE_SIMPLE_PARAM_SPEC.synth_params:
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


def make_renderer(config: RenderConfig) -> SurgePyRenderer | WclapRenderer:
    """Build the renderer ``config.backend`` names.

    :param config: Audio format, Surge patch identity and backend.
    :returns: Renderer whose ``render`` takes spec parameters and one note.
    """
    if config.backend == "wclap":
        # Lazy import: the default backend needs no part of the Node host.
        from synth_setter.render_wclap import WclapRenderer

        return WclapRenderer(config)
    return SurgePyRenderer(config)


def render_prediction_dir(pred_dir: Path, output_dir: Path, config: RenderConfig) -> None:
    """Render every staged prediction row and its target to ``sample_<i>`` directories.

    Reads ``pred-<n>.pt`` and ``target-params-<n>.pt`` batches and writes, per row,
    ``pred.wav`` (the spec-quantized prediction), ``target.wav`` (the target parameters
    re-rendered, so both sides come from the same engine) and ``params.csv``.

    :param pred_dir: Directory of prediction and target-parameter tensors.
    :param output_dir: Destination for the per-sample directories.
    :param config: Audio format and Surge patch identity.
    """
    # Lazy imports: rendering itself needs neither.
    import torch

    from synth_setter.params import (
        SURGE_SIMPLE_PARAM_SPEC,
        decode_model_output,
        require_note_params,
        spec_quantize_model_output,
    )

    spec = SURGE_SIMPLE_PARAM_SPEC
    output_dir.mkdir(parents=True, exist_ok=True)
    renderer = make_renderer(config)

    # Glob order defines the sample numbering.
    pred_files = [path for path in pred_dir.glob("pred-*.pt") if path.is_file()]
    current_offset = 0
    for pred_file in pred_files:
        batch_index = int(pred_file.stem.split("-")[1])
        pred_params = torch.load(pred_file, map_location="cpu")
        target_params = torch.load(
            pred_dir / f"target-params-{batch_index}.pt", map_location="cpu"
        )

        for row in range(pred_params.shape[0]):
            sample_dir = output_dir / f"sample_{current_offset + row}"
            sample_dir.mkdir(parents=True, exist_ok=True)

            row_params = pred_params[row].float().numpy()
            synth_params, note_values = decode_model_output(row_params, spec)
            note_params = require_note_params(note_values)
            effective_row_params = spec_quantize_model_output(row_params, spec)
            effective_synth_params, effective_note_values = decode_model_output(
                effective_row_params, spec
            )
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

            target_synth_params, target_note_values = decode_model_output(
                target_params[row].float().numpy(), spec
            )
            target_note_params = require_note_params(target_note_values)
            target_audio = renderer.render(
                target_synth_params,
                int(target_note_params["pitch"]),
                config.velocity,
                target_note_params["note_start_and_end"],
            )

            write_wav(sample_dir / "target.wav", target_audio, config.sample_rate)
            write_wav(sample_dir / "pred.wav", pred_audio, config.sample_rate)
            _write_params_csv(
                sample_dir / "params.csv",
                pred=(synth_params, note_params),
                target=(target_synth_params, target_note_params),
                pred_effective=(effective_synth_params, effective_note_params),
                pred_effective_note_window=render_note_window,
            )

        current_offset += pred_params.shape[0]

    provenance = getattr(renderer, "provenance", None)
    if provenance is not None:
        # Beside the audio, so every clip names the bridge commit, module and seed it came from.
        (output_dir / RENDER_PROVENANCE_FILENAME).write_text(json.dumps(provenance, indent=2))


def main(argv: list[str] | None = None) -> None:
    """Render the prediction directory named on the command line.

    :param argv: Explicit arguments; ``None`` reads ``sys.argv``.
    """
    # Lazy import: only the command line needs it.
    import argparse

    parser = argparse.ArgumentParser(description="Render staged predictions and their targets.")
    parser.add_argument("pred_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--config", required=True, help="RenderConfig as JSON (RenderConfig.model_dump_json())."
    )
    args = parser.parse_args(argv)
    render_prediction_dir(
        args.pred_dir, args.output_dir, RenderConfig.model_validate_json(args.config)
    )


if __name__ == "__main__":
    main()
