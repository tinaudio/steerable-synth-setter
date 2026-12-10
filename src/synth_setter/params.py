"""Parameter definitions, encoding, and the Surge "simple" parameter spec.

Synth values are renderer-native, encoded values use ``[0, 1]``, model outputs ``[-1, 1]``.
"""

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from numbers import Integral, Real
from pathlib import Path
from typing import NamedTuple, TypedDict

import numpy as np
import torch

type ParameterValue = float | int | tuple[float, ...] | np.ndarray
type ParameterValues = dict[str, ParameterValue]


class Parameter:
    """One logical parameter occupying ``len(self)`` encoded columns.

    .. attribute :: name
       Logical parameter name, unique within its synth or note group.
    """

    name: str

    def __init__(self, name: str) -> None:
        """Bind the logical name.

        :param name: Logical parameter name.
        """
        self.name = name

    def __len__(self) -> int:
        """Return the number of encoded columns.

        :raises NotImplementedError: The subclass defines no encoded width.
        """
        raise NotImplementedError

    def sample(self, rng: np.random.Generator) -> ParameterValue:
        """Draw one renderer-native value.

        :param rng: Random generator.
        :raises NotImplementedError: The subclass defines no sampling rule.
        """
        raise NotImplementedError

    def encode(self, raw_value: object) -> np.ndarray:
        """Encode one renderer-native value into ``[0, 1]`` columns.

        :param raw_value: Renderer-native value.
        :raises NotImplementedError: The subclass defines no encoding.
        """
        raise NotImplementedError

    def decode(self, encoded: np.ndarray) -> ParameterValue:
        """Decode this parameter's encoded columns to a renderer-native value.

        :param encoded: Encoded columns shaped ``(len(self),)``.
        :raises NotImplementedError: The subclass defines no decoding.
        """
        raise NotImplementedError

    def native_names(self) -> tuple[str, ...]:
        """Return one stable label for each renderer-native coordinate.

        :returns: The logical parameter name for scalar native values.
        """
        return (self.name,)

    def model_to_encoded(self, model: np.ndarray) -> np.ndarray:
        """Map model-space columns to encoded ``[0, 1]``, clipping overshoot.

        :param model: Columns on the ``[-1, 1]`` scale, shaped ``(..., len(self))``.
        :returns: The same columns in ``[0, 1]``.
        """
        calculation_dtype = np.result_type(model.dtype, np.float64)
        promoted = model.astype(calculation_dtype, copy=False)
        return ((promoted + 1) / 2).clip(0, 1)


class DiscreteLiteralParameter(Parameter):
    """An inclusive integer range encoded as one scaled column.

    .. attribute :: min
       Inclusive native lower bound.
    .. attribute :: max
       Inclusive native upper bound.
    """

    min: int
    max: int

    def __init__(self, name: str, min: int, max: int) -> None:
        """Bind the inclusive integer range.

        :param name: Logical parameter name.
        :param min: Inclusive native lower bound.
        :param max: Inclusive native upper bound.
        """
        super().__init__(name)
        self.min = min
        self.max = max

    def __len__(self) -> int:
        """Return the single encoded column.

        :returns: ``1``.
        """
        return 1

    def sample(self, rng: np.random.Generator) -> int:
        """Draw one integer uniformly from the inclusive range.

        :param rng: Random generator.
        :returns: Native ``int``; note-on calls reject numpy integer scalars.
        """
        return int(rng.integers(self.min, self.max + 1))

    def encode(self, raw_value: object) -> np.ndarray:
        """Encode one integer into its scalar column.

        :param raw_value: Native integer within the inclusive range.
        :returns: Encoded column shaped ``(1,)``.
        :raises TypeError: The value is not an integer.
        """
        if not isinstance(raw_value, Integral):
            raise TypeError(f"{self.name} must be an integer")
        return (np.array([int(raw_value)]) - self.min) / (self.max - self.min)

    def decode(self, encoded: np.ndarray) -> int:
        """Decode the scalar column, rounding ties up.

        :param encoded: Encoded column shaped ``(1,)``.
        :returns: Native integer.
        """
        offset = encoded.item() * (self.max - self.min)
        lower_offset = math.floor(offset)
        return self.min + lower_offset + int(offset - lower_offset >= 0.5)


class ContinuousParameter(Parameter):
    """A bounded float encoded affinely into one ``[0, 1]`` column.

    .. attribute :: min
       Inclusive native lower bound.
    .. attribute :: max
       Inclusive native upper bound.
    .. attribute :: constant_val_p
       Probability that :meth:`sample` returns ``constant_val`` instead of a uniform draw.
    .. attribute :: constant_val
       Native value returned by the constant branch of :meth:`sample`.
    """

    def __init__(
        self,
        name: str,
        min: float = 0.0,
        max: float = 1.0,
        constant_val_p: float = 0.0,
        constant_val: float = 0.0,
    ) -> None:
        """Bind the native range and the constant sampling branch.

        :param name: Logical parameter name.
        :param min: Inclusive native lower bound.
        :param max: Inclusive native upper bound.
        :param constant_val_p: Probability of sampling ``constant_val``.
        :param constant_val: Native value of the constant sampling branch.
        :raises ValueError: The bounds or the constant branch are invalid.
        """
        super().__init__(name)

        if not np.isfinite(min) or not np.isfinite(max):
            raise ValueError("bounds must be finite")
        if max <= min:
            raise ValueError("max must be greater than min")
        # Finite bounds can still overflow when subtracted.
        if not np.isfinite(max - min):
            raise ValueError("span must be finite")
        if not 0.0 <= constant_val_p <= 1.0:
            raise ValueError("constant_val_p must be in [0, 1]")
        if constant_val_p > 0.0 and not min <= constant_val <= max:
            raise ValueError("constant_val must be within [min, max] when enabled")

        self.min = min
        self.max = max
        self.constant_val_p = constant_val_p
        self.constant_val = constant_val

    def __len__(self) -> int:
        """Return the single encoded column.

        :returns: ``1``.
        """
        return 1

    def sample(self, rng: np.random.Generator) -> float:
        """Draw the constant value with its probability, else uniformly within bounds.

        :param rng: Random generator.
        :returns: Native float within the configured bounds.
        """
        if self.constant_val_p > 0.0 and rng.random() < self.constant_val_p:
            return self.constant_val

        return float(rng.uniform(self.min, self.max))

    def encode(self, raw_value: object) -> np.ndarray:
        """Encode one native float into its affine column.

        :param raw_value: Native numeric value.
        :returns: Encoded column shaped ``(1,)``.
        :raises TypeError: The value is not numeric.
        """
        if not isinstance(raw_value, Real):
            raise TypeError(f"{self.name} must be numeric")
        return (np.array([float(raw_value)]) - self.min) / (self.max - self.min)

    def decode(self, encoded: np.ndarray) -> float:
        """Decode the affine column to a native float.

        :param encoded: Encoded column shaped ``(1,)``.
        :returns: Native float.
        """
        return self.min + encoded.item() * (self.max - self.min)


class NoteDurationParameter(Parameter):
    """A note window encoded as start and end columns scaled by the maximum duration.

    .. attribute :: max_note_duration_seconds
       Native duration that maps to an encoded value of one.
    """

    def __init__(self, name: str, max_note_duration_seconds: float) -> None:
        """Bind the duration that scales both endpoints.

        :param name: Logical parameter name.
        :param max_note_duration_seconds: Native duration that encodes to one.
        """
        super().__init__(name)
        self.max_note_duration_seconds = max_note_duration_seconds

    def __len__(self) -> int:
        """Return the start and end columns.

        :returns: ``2``.
        """
        return 2

    def sample(self, rng: np.random.Generator) -> tuple[float, float]:
        """Draw two uniform times and order them into a note window.

        :param rng: Random generator.
        :returns: Note start and end in seconds.
        """
        start, end = np.sort(rng.uniform(0.0, self.max_note_duration_seconds, size=2)).tolist()

        return start, end

    def encode(self, raw_value: object) -> np.ndarray:
        """Encode a note window as two scaled columns.

        :param raw_value: Note start and end in seconds.
        :returns: Encoded columns shaped ``(2,)``.
        :raises TypeError: The value is not a pair of numeric endpoints.
        """
        if not (
            isinstance(raw_value, tuple)
            and len(raw_value) == 2
            and all(isinstance(value, Real) for value in raw_value)
        ):
            raise TypeError(f"{self.name} must be a pair of numeric endpoints")
        return np.array(raw_value, dtype=np.float64) / self.max_note_duration_seconds

    def decode(self, encoded: np.ndarray) -> tuple[float, ...]:
        """Decode two scaled columns to a note window in seconds.

        :param encoded: Encoded columns shaped ``(2,)``.
        :returns: Note start and end in seconds, in encoded order.
        """
        return tuple(float(value) for value in encoded * self.max_note_duration_seconds)


# pydoclint has no sphinx directive for TypedDict fields, so DOC601/DOC603 cannot pass.
class NoteParams(TypedDict):  # noqa: DOC601, DOC603
    """MIDI note a renderer plays."""

    pitch: int
    note_start_and_end: tuple[float, float]


def require_scalar_synth_params(values: Mapping[str, ParameterValue]) -> dict[str, float]:
    """Validate synth values as real scalars.

    :param values: Renderer-native synth values.
    :returns: The values as floats.
    :raises TypeError: A synth value is not a real scalar.
    """
    result: dict[str, float] = {}
    for name, value in values.items():
        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError(f"{name} must be a real scalar")
        result[name] = float(value)
    return result


def require_note_params(values: Mapping[str, object]) -> NoteParams:
    """Validate note values as exactly a pitch and a note window.

    :param values: Renderer-native note values.
    :returns: Pitch as ``int`` and the window as two floats.
    :raises TypeError: The pitch or note window has the wrong type.
    :raises ValueError: The mapping has missing or extra fields.
    """
    if set(values) != {"pitch", "note_start_and_end"}:
        raise ValueError("note params must contain exactly pitch and note_start_and_end")

    pitch = values["pitch"]
    if not isinstance(pitch, Integral) or isinstance(pitch, bool):
        raise TypeError("pitch must be an integer")

    window = values["note_start_and_end"]
    if not (
        isinstance(window, tuple)
        and len(window) == 2
        and all(isinstance(endpoint, Real) for endpoint in window)
    ):
        raise TypeError("note_start_and_end must be two numeric endpoints")
    return {
        "pitch": int(pitch),
        "note_start_and_end": (float(window[0]), float(window[1])),
    }


class Source(Enum):
    """Where the value of one CLAP event field comes from.

    .. attribute :: PREDICTED
       Computed from the model row.
    .. attribute :: CONSTANT
       Fixed in the spec.
    .. attribute :: HOST
       Written by the host; not a graph output.
    """

    PREDICTED = "predicted"
    CONSTANT = "constant"
    HOST = "host"


@dataclass(frozen=True)
class EventField:
    """One field of a CLAP event struct, in struct order.

    .. attribute :: struct
       ``header``, ``param_value`` or ``note``.
    .. attribute :: abi_name
       Field name in ``clap/events.h``.
    .. attribute :: wasm32_offset
       Byte offset in the wasm32 layout; checked against the vendored ABI, never emitted.
    .. attribute :: output
       Name of the tensor that carries the field, or ``None`` when the host writes it.
    .. attribute :: dtype
       Dtype of that tensor.
    .. attribute :: source
       Whether the model predicts the field, the spec fixes it, or the host writes it.
    .. attribute :: constant
       The fixed value, or a note naming where it comes from.
    """

    struct: str
    abi_name: str
    wasm32_offset: int
    output: str | None
    dtype: torch.dtype | None
    source: Source
    constant: object = None


# The host derives header.time from the *_time columns (seconds) and header.type from
# note_type; those three columns have no ABI field of their own.
EVENT_FIELDS: tuple[EventField, ...] = (
    EventField("header", "size", 0, None, None, Source.HOST),
    EventField("header", "time", 4, None, None, Source.HOST),
    EventField("header", "space_id", 8, None, None, Source.HOST),
    EventField("header", "type", 10, None, None, Source.HOST),
    EventField("header", "flags", 12, None, None, Source.HOST),
    EventField(
        "param_value", "param_id", 16, "param_id", torch.int64, Source.CONSTANT, "clap_ids"
    ),
    EventField("param_value", "cookie", 20, "param_cookie", torch.int64, Source.CONSTANT, 0),
    EventField("param_value", "note_id", 24, "param_note_id", torch.int64, Source.CONSTANT, -1),
    EventField(
        "param_value", "port_index", 28, "param_port_index", torch.int64, Source.CONSTANT, -1
    ),
    EventField("param_value", "channel", 30, "param_channel", torch.int64, Source.CONSTANT, -1),
    EventField("param_value", "key", 32, "param_key", torch.int64, Source.CONSTANT, -1),
    EventField("param_value", "value", 40, "param_value", torch.float64, Source.PREDICTED),
    EventField("note", "note_id", 16, "note_id", torch.int64, Source.CONSTANT, -1),
    EventField("note", "port_index", 20, "note_port_index", torch.int64, Source.CONSTANT, 0),
    EventField("note", "channel", 22, "note_channel", torch.int64, Source.CONSTANT, 0),
    EventField("note", "key", 24, "note_key", torch.int64, Source.PREDICTED),
    EventField(
        "note",
        "velocity",
        32,
        "note_velocity",
        torch.float64,
        Source.CONSTANT,
        "velocity / 127, 0",
    ),
)


class EventTensors(NamedTuple):
    """CLAP events as one tensor per field; field order is the ONNX output order.

    ``param_*`` tensors have one row per parameter event, ``note_*`` one per note event.

    .. attribute :: param_id
       CLAP id of each parameter event.
    .. attribute :: param_time
       Time of each parameter event, in seconds.
    .. attribute :: param_value
       Value of each parameter event, in the plugin's range.
    .. attribute :: note_type
       0 for note on, 1 for note off.
    .. attribute :: note_key
       MIDI key.
    .. attribute :: note_channel
       Note channel.
    .. attribute :: note_port_index
       Note port.
    .. attribute :: note_id
       Note id; -1 is none.
    .. attribute :: note_time
       Time of each note event, in seconds.
    .. attribute :: note_velocity
       Velocity on ``[0, 1]``.
    .. attribute :: param_cookie
       ``cookie`` of each parameter event.
    .. attribute :: param_note_id
       ``note_id`` of each parameter event; -1 targets no note.
    .. attribute :: param_port_index
       ``port_index`` of each parameter event.
    .. attribute :: param_channel
       ``channel`` of each parameter event.
    .. attribute :: param_key
       ``key`` of each parameter event.
    """

    param_id: torch.Tensor
    param_time: torch.Tensor
    param_value: torch.Tensor
    note_type: torch.Tensor
    note_key: torch.Tensor
    note_channel: torch.Tensor
    note_port_index: torch.Tensor
    note_id: torch.Tensor
    note_time: torch.Tensor
    note_velocity: torch.Tensor
    param_cookie: torch.Tensor
    param_note_id: torch.Tensor
    param_port_index: torch.Tensor
    param_channel: torch.Tensor
    param_key: torch.Tensor


def _field_constant(struct: str, abi_name: str) -> int:
    """Read an integer constant out of :data:`EVENT_FIELDS`.

    :param struct: Struct the field belongs to.
    :param abi_name: Field name in ``clap/events.h``.
    :returns: The field's fixed value.
    """
    (field,) = (f for f in EVENT_FIELDS if (f.struct, f.abi_name) == (struct, abi_name))
    assert isinstance(field.constant, int)
    return field.constant


class EventModule(torch.nn.Module):
    """Map one model row to the CLAP events that play it; generated by :class:`ParamSpec`.

    No weights. Parameter events are at 0 s; the note on is at the earlier predicted time and the
    note off at the later.
    """

    def __init__(self, spec: "ParamSpec", clap_ids: list[int], velocity: int) -> None:
        """Bake the spec's ranges, ids and constants into buffers.

        :param spec: Spec of continuous one-column synth parameters, then ``pitch`` and
            ``note_start_and_end``.
        :param clap_ids: CLAP parameter id of each synth parameter, in spec order.
        :param velocity: MIDI velocity of the note on, 0 to 127.
        """
        super().__init__()
        spans = {parameter.name: span for parameter, span in spec.encoded_slices()}
        synth: list[ContinuousParameter] = spec.synth_params  # pyright: ignore[reportAssignmentType]
        count = len(synth)
        pitch, window = spec.note_params
        assert isinstance(pitch, DiscreteLiteralParameter)
        assert isinstance(window, NoteDurationParameter)
        self._synth_columns = count
        self._pitch_column = spans[pitch.name].start
        self._note_columns = (spans[window.name].start, spans[window.name].stop)

        def constant(struct: str, abi_name: str, rows: int) -> torch.Tensor:
            return torch.full((rows,), _field_constant(struct, abi_name), dtype=torch.int64)

        def double(value: float) -> torch.Tensor:
            return torch.tensor([value], dtype=torch.float64)

        buffers = {
            # One-element doubles: the ONNX exporter multiplies a 0-dimensional tensor by a
            # Python number in float32, which moves pitch ties.
            "key_min": double(pitch.min),
            "key_span": double(pitch.max - pitch.min),
            "tie": double(0.5),
            "seconds": double(window.max_note_duration_seconds),
            "lo": torch.tensor([p.min for p in synth], dtype=torch.float64),
            # The same double subtraction as ContinuousParameter.decode.
            "span": torch.tensor([p.max - p.min for p in synth], dtype=torch.float64),
            "param_id": torch.tensor(clap_ids, dtype=torch.int64),
            "param_time": torch.zeros(count, dtype=torch.float64),
            "param_cookie": constant("param_value", "cookie", count),
            "param_note_id": constant("param_value", "note_id", count),
            "param_port_index": constant("param_value", "port_index", count),
            "param_channel": constant("param_value", "channel", count),
            "param_key": constant("param_value", "key", count),
            # CLAP_EVENT_NOTE_ON, CLAP_EVENT_NOTE_OFF.
            "note_type": torch.tensor([0, 1], dtype=torch.int64),
            "note_channel": constant("note", "channel", 2),
            "note_port_index": constant("note", "port_index", 2),
            "note_id": constant("note", "note_id", 2),
            "note_velocity": torch.tensor([velocity / 127, 0.0], dtype=torch.float64),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value)

    def decode(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode one model row as :func:`decode_model_output` does, in double precision.

        :param state: Model-space row shaped ``(1, encoded_width)``; any finite values.
        :returns: Parameter values ``[P]``, the MIDI key ``[1]`` and the two note times in
            seconds ``[2]``, in encoded order.
        """
        encoded = ((state[0].to(torch.float64) + 1) / 2).clamp(0, 1)
        values = self.lo + encoded[: self._synth_columns] * self.span
        offset = encoded[self._pitch_column : self._pitch_column + 1] * self.key_span
        lower = offset.floor()
        # Ties round up, as DiscreteLiteralParameter.decode does.
        tie_up = (offset - lower >= self.tie).to(torch.float64)
        key = (self.key_min + lower + tie_up).to(torch.int64)
        times = encoded[self._note_columns[0] : self._note_columns[1]] * self.seconds
        return values, key, times

    def events(self, values: torch.Tensor, key: torch.Tensor, times: torch.Tensor) -> EventTensors:
        """Lay decoded values out as events; other fields come from :data:`EVENT_FIELDS`.

        :param values: Float64 parameter values ``[P]`` in spec order.
        :param key: Int64 MIDI key, one element.
        :param times: Float64 note endpoints in seconds ``[2]``, in either order.
        :returns: One tensor per CLAP event field.
        """
        return EventTensors(
            param_id=self.param_id,
            param_time=self.param_time,
            param_value=values,
            note_type=self.note_type,
            note_key=key.expand(2),
            note_channel=self.note_channel,
            note_port_index=self.note_port_index,
            note_id=self.note_id,
            # On no later than off in seconds, so their frames are ordered too.
            note_time=torch.stack([times.min(), times.max()]),
            note_velocity=self.note_velocity,
            param_cookie=self.param_cookie,
            param_note_id=self.param_note_id,
            param_port_index=self.param_port_index,
            param_channel=self.param_channel,
            param_key=self.param_key,
        )

    def forward(self, state: torch.Tensor) -> EventTensors:
        """Return the events of one model row.

        :param state: Model-space row shaped ``(1, encoded_width)``.
        :returns: One tensor per CLAP event field.
        """
        return self.events(*self.decode(state))


class ParamSpec:
    """Ordered synth and note parameters defining one encoded row layout.

    .. attribute :: synth_params
       Parameters written to the synth, in encoding order.
    .. attribute :: note_params
       Parameters describing the MIDI note, encoded after the synth parameters.
    .. attribute :: event_module
       Module mapping a model row to CLAP events; ``None`` for a spec without CLAP ids.
    """

    synth_params: list[Parameter]
    note_params: list[Parameter]
    event_module: EventModule | None

    def __init__(
        self,
        synth_params: list[Parameter],
        note_params: list[Parameter],
        clap_ids: Mapping[str, int] | None = None,
        velocity: int = 100,
    ) -> None:
        """Bind the parameter groups and, given CLAP ids, build the event module.

        :param synth_params: Parameters written to the synth.
        :param note_params: Parameters describing the MIDI note.
        :param clap_ids: CLAP parameter id of every synth parameter, by name.
        :param velocity: MIDI velocity of the note the event module emits.
        :raises ValueError: The ids are not distinct ``uint32`` values, or a synth parameter
            is not one continuous column.
        """
        self.synth_params = synth_params
        self.note_params = note_params
        self.event_module = None
        if clap_ids is not None:
            ids = [clap_ids[parameter.name] for parameter in synth_params]
            if len(set(ids)) != len(ids) or not all(0 <= clap_id < 2**32 for clap_id in ids):
                raise ValueError("CLAP ids must be distinct and fit uint32")
            if not all(isinstance(parameter, ContinuousParameter) for parameter in synth_params):
                raise ValueError(
                    "the event module needs one continuous column per synth parameter"
                )
            self.event_module = EventModule(self, ids, velocity)

    @property
    def synth_param_length(self) -> int:
        """Return the encoded width of the synth parameters."""
        return sum([len(p) for p in self.synth_params])

    @property
    def note_param_length(self) -> int:
        """Return the encoded width of the note parameters."""
        return sum([len(p) for p in self.note_params])

    @property
    def encoded_width(self) -> int:
        """Return the encoded width of a full row."""
        return self.synth_param_length + self.note_param_length

    def encoded_slices(self) -> Iterator[tuple[Parameter, slice]]:
        """Pair each parameter with the columns it occupies in an encoded row.

        Spans are contiguous from 0, synth then note parameters. A parameter may own several
        columns, so index encoded rows through these spans.

        :yields: One ``(parameter, span)`` pair per parameter, in encoding order.
        :ytype: tuple[Parameter, slice]
        """
        pointer = 0
        for param in (*self.synth_params, *self.note_params):
            width = len(param)
            yield param, slice(pointer, pointer + width)
            pointer += width

    def sample(
        self, rng: np.random.Generator | None = None
    ) -> tuple[ParameterValues, ParameterValues]:
        """Draw one synth and note value set.

        :param rng: Random generator; ``None`` uses a fresh unseeded one.
        :returns: Renderer-native synth and note value mappings.
        """
        if rng is None:
            rng = np.random.default_rng()
        synth_param_dict: ParameterValues = {p.name: p.sample(rng) for p in self.synth_params}
        note_param_dict: ParameterValues = {p.name: p.sample(rng) for p in self.note_params}
        return synth_param_dict, note_param_dict

    def encode(
        self,
        synth_param_dict: Mapping[str, object],
        note_param_dict: Mapping[str, object],
    ) -> np.ndarray:
        """Encode renderer-native synth and note values into one float32 row.

        :param synth_param_dict: Renderer-native values keyed by synth parameter name.
        :param note_param_dict: Renderer-native values keyed by note parameter name.
        :returns: Encoded row shaped ``(encoded_width,)``.
        """
        values = [
            parameter.encode(synth_param_dict[parameter.name]) for parameter in self.synth_params
        ] + [parameter.encode(note_param_dict[parameter.name]) for parameter in self.note_params]
        if not values:
            return np.empty((0,), dtype=np.float32)
        return np.concatenate(values).astype(np.float32)

    def encoded_to_model(self, encoded: np.ndarray) -> np.ndarray:
        """Rescale encoded values elementwise onto the model's ``[-1, 1]`` scale.

        :param encoded: Values in ``[0, 1]``.
        :returns: The same values on the model's ``[-1, 1]`` scale.
        """
        return encoded * 2 - 1

    def model_to_encoded(self, model: np.ndarray) -> np.ndarray:
        """Rescale model-space values onto the encoded ``[0, 1]`` domain.

        A ``(..., encoded_width)`` input is mapped per parameter; any other width is clipped
        elementwise.

        :param model: Values on the model's ``[-1, 1]`` scale.
        :returns: The same values mapped into ``[0, 1]``.
        """
        calculation_dtype = np.result_type(model.dtype, np.float64)
        promoted = model.astype(calculation_dtype, copy=False)
        if promoted.ndim == 0 or promoted.shape[-1] != self.encoded_width:
            return ((promoted + 1) / 2).clip(0, 1)
        encoded = np.empty_like(promoted)
        for parameter, span in self.encoded_slices():
            encoded[..., span] = parameter.model_to_encoded(promoted[..., span])
        return encoded

    def decode(self, params: np.ndarray) -> tuple[ParameterValues, ParameterValues]:
        """Decode one encoded row of values in ``[0, 1]``.

        Model outputs in ``[-1, 1]`` go through :func:`decode_model_output` instead. Width is
        not validated.

        :param params: Encoded row, ``encoded_width`` wide.
        :returns: Renderer-native synth and note value mappings.
        """
        # Split by position: a synth and a note parameter may share a name.
        spans = list(self.encoded_slices())
        synth_spans = spans[: len(self.synth_params)]
        note_spans = spans[len(self.synth_params) :]

        synth_params: ParameterValues = {
            param.name: param.decode(params[span]) for param, span in synth_spans
        }
        note_params: ParameterValues = {
            param.name: param.decode(params[span]) for param, span in note_spans
        }
        return synth_params, note_params


def spec_quantize_model_output(row: np.ndarray, spec: ParamSpec) -> np.ndarray:
    """Clip and snap one model-space row to the values a renderer plays.

    :param row: Model-space row shaped ``(spec.encoded_width,)``.
    :param spec: Spec defining clipping and discrete values.
    :returns: Model-space row of the same shape.
    :raises ValueError: The row shape is wrong or contains a non-finite value.
    """
    if row.shape != (spec.encoded_width,):
        raise ValueError(f"expected shape ({spec.encoded_width},), got {row.shape}")
    if not np.isfinite(row).all():
        raise ValueError("model output must contain only finite values")

    effective_encoded = spec.model_to_encoded(row).copy()
    for parameter, span in spec.encoded_slices():
        raw_value = parameter.decode(effective_encoded[span])
        effective_encoded[span] = parameter.encode(raw_value)
    return spec.encoded_to_model(effective_encoded)


def decode_model_output(
    row: np.ndarray, spec: ParamSpec
) -> tuple[ParameterValues, ParameterValues]:
    """Decode one model-space prediction row.

    :param row: Prediction row on the ``[-1, 1]`` scale; width is not validated.
    :param spec: Spec the model was trained against.
    :returns: Renderer-native synth and note value mappings.
    """
    return spec.decode(spec.model_to_encoded(row))


# CLAP id of each synth parameter, as the Surge XT WCLAP reports it for the baseline patch.
SURGE_SIMPLE_CLAP_IDS: dict[str, int] = {
    "a_amp_eg_attack": 2005836581,
    "a_amp_eg_decay": 3946337085,
    "a_amp_eg_release": 3817344714,
    "a_amp_eg_sustain": 874858726,
    "a_filter_1_cutoff": 4092842705,
    "a_filter_1_feg_mod_amount": 4143694297,
    "a_filter_1_resonance": 8095466,
    "a_filter_2_cutoff": 1540685744,
    "a_filter_2_feg_mod_amount": 1591537336,
    "a_filter_2_resonance": 2506111403,
    "a_filter_eg_attack": 3748646916,
    "a_filter_eg_decay": 538873470,
    "a_filter_eg_release": 2009890251,
    "a_filter_eg_sustain": 3362371559,
    "a_highpass": 3160484876,
    "a_noise_volume": 3102230465,
    "a_osc_1_pitch": 2791424113,
    "a_osc_1_sawtooth": 627352114,
    "a_osc_1_width": 627352117,
    "a_osc_1_sync": 627352118,
    "a_osc_1_volume": 371918427,
    "a_osc_1_pulse": 627352115,
    "a_osc_1_triangle": 627352116,
    "a_osc_2_pitch": 3678927794,
    "a_osc_2_sawtooth": 2370162449,
    "a_osc_2_width": 2370162452,
    "a_osc_2_sync": 2370162453,
    "a_osc_2_volume": 371918428,
    "a_osc_2_pulse": 2370162450,
    "a_osc_2_triangle": 2370162451,
    "a_osc_3_pitch": 271464179,
    "a_osc_3_sawtooth": 4112972784,
    "a_osc_3_width": 4112972787,
    "a_osc_3_sync": 4112972788,
    "a_osc_3_volume": 371918429,
    "a_osc_3_pulse": 4112972785,
    "a_osc_3_triangle": 4112972786,
    "a_lfo_1_amplitude": 2456464138,
    "a_lfo_1_attack": 1908656014,
    "a_lfo_1_decay": 3943202228,
    "a_lfo_1_deform": 1980287499,
    "a_lfo_1_hold": 1235707781,
    "a_lfo_1_phase": 3954372469,
    "a_lfo_1_rate": 1235992486,
    "a_lfo_1_release": 804747137,
    "a_lfo_1_sustain": 2157228445,
    "a_lfo_2_amplitude": 659512779,
    "a_lfo_2_attack": 3651466349,
    "a_lfo_2_decay": 535738613,
    "a_lfo_2_deform": 3723097834,
    "a_lfo_2_hold": 1264336932,
    "a_lfo_2_phase": 546908854,
    "a_lfo_2_rate": 1264621637,
    "a_lfo_2_release": 3292259970,
    "a_lfo_2_sustain": 349773982,
    "a_lfo_3_amplitude": 3157528716,
    "a_lfo_3_attack": 1099309388,
    "a_lfo_3_decay": 1423242294,
    "a_lfo_3_deform": 1170940873,
    "a_lfo_3_hold": 1292966083,
    "a_lfo_3_phase": 1434412535,
    "a_lfo_3_rate": 1293250788,
    "a_lfo_3_release": 1484805507,
    "a_lfo_3_sustain": 2837286815,
    "a_lfo_4_amplitude": 1360577357,
    "a_lfo_4_attack": 2842119723,
    "a_lfo_4_decay": 2310745975,
    "a_lfo_4_deform": 2913751208,
    "a_lfo_4_hold": 1321595234,
    "a_lfo_4_phase": 2321916216,
    "a_lfo_4_rate": 1321879939,
    "a_lfo_4_release": 3972318340,
    "a_lfo_4_sustain": 1029832352,
    "a_lfo_5_amplitude": 3858593294,
    "a_lfo_5_attack": 289962762,
    "a_lfo_5_decay": 3198249656,
    "a_lfo_5_deform": 361594247,
    "a_lfo_5_hold": 1350224385,
    "a_lfo_5_phase": 3209419897,
    "a_lfo_5_rate": 1350509090,
    "a_lfo_5_release": 2164863877,
    "a_lfo_5_sustain": 3517345185,
    "a_lfo_6_amplitude": 2061641935,
    "a_lfo_6_attack": 2032773097,
    "a_lfo_6_decay": 4085753337,
    "a_lfo_6_deform": 2104404582,
    "a_lfo_6_hold": 1378853536,
    "a_lfo_6_release": 357409414,
    "a_lfo_6_sustain": 1709890722,
}

SURGE_SIMPLE_PARAM_SPEC = ParamSpec(
    [
        ContinuousParameter(name="a_amp_eg_attack", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_amp_eg_decay", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_amp_eg_release", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_amp_eg_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_1_cutoff", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_1_feg_mod_amount", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_1_resonance", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_2_cutoff", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_2_feg_mod_amount", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_2_resonance", min=0.0, max=1.0),
        ContinuousParameter(name="a_filter_eg_attack", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_filter_eg_decay", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_filter_eg_release", min=0.0, max=0.77),  # max around 4s
        ContinuousParameter(name="a_filter_eg_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_highpass", min=0.0, max=1.0, constant_val_p=0.5),
        ContinuousParameter(name="a_noise_volume", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(
            name="a_osc_1_pitch", min=0.0, max=1.0, constant_val_p=0.5, constant_val=0.5
        ),
        ContinuousParameter(name="a_osc_1_sawtooth", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_width", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_sync", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_volume", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_pulse", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_1_triangle", min=0.0, max=1.0),
        ContinuousParameter(
            name="a_osc_2_pitch", min=0.0, max=1.0, constant_val_p=0.5, constant_val=0.5
        ),
        ContinuousParameter(name="a_osc_2_sawtooth", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_width", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_sync", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_volume", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_pulse", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_2_triangle", min=0.0, max=1.0),
        ContinuousParameter(
            name="a_osc_3_pitch", min=0.0, max=1.0, constant_val_p=0.5, constant_val=0.5
        ),
        ContinuousParameter(name="a_osc_3_sawtooth", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_width", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_sync", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_volume", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_pulse", min=0.0, max=1.0),
        ContinuousParameter(name="a_osc_3_triangle", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_1_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_1_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_1_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_1_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_1_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_1_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_1_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_1_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_1_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_2_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_2_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_2_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_2_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_2_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_2_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_2_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_2_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_2_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_3_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_3_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_3_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_3_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_3_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_3_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_3_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_3_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_3_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_4_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_4_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_4_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_4_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_4_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_4_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_4_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_4_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_4_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_5_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_5_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_5_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_5_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_5_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_5_phase", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_5_rate", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_5_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_5_sustain", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_6_amplitude", min=0.0, max=1.0, constant_val_p=0.67),
        ContinuousParameter(name="a_lfo_6_attack", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_6_decay", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_6_deform", min=0.0, max=1.0),
        ContinuousParameter(name="a_lfo_6_hold", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_6_release", min=0.0, max=0.77),
        ContinuousParameter(name="a_lfo_6_sustain", min=0.0, max=1.0),
    ],
    [
        DiscreteLiteralParameter(
            name="pitch",
            min=48,
            max=72,
        ),
        NoteDurationParameter(name="note_start_and_end", max_note_duration_seconds=4.0),
    ],
    clap_ids=SURGE_SIMPLE_CLAP_IDS,
    velocity=100,
)

PARAM_SPECS: dict[str, ParamSpec] = {"surge_simple": SURGE_SIMPLE_PARAM_SPEC}


def resolve_param_spec(name: str) -> ParamSpec:
    """Look up a parameter spec by name.

    :param name: Key of :data:`PARAM_SPECS`.
    :returns: The registered spec.
    :raises ValueError: No spec is registered under ``name``.
    """
    if name not in PARAM_SPECS:
        raise ValueError(f"unknown param_spec {name!r}; registered: {sorted(PARAM_SPECS)}")
    return PARAM_SPECS[name]


def export_events_onnx(spec: ParamSpec, path: Path) -> None:
    """Write a spec's event module as an ONNX graph with one named output per field.

    :param spec: Spec built with CLAP ids.
    :param path: File to write.
    :raises ValueError: The spec has no event module.
    """
    if spec.event_module is None:
        raise ValueError("the spec was built without CLAP ids, so it has no event module")
    torch.onnx.export(
        spec.event_module.eval(),
        (torch.zeros(1, spec.encoded_width),),
        str(path),
        input_names=["state"],
        output_names=list(EventTensors._fields),
        # TorchScript exporter: enough for a few elementwise ops.
        dynamo=False,
    )
