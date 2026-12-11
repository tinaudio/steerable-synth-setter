"""Parameter definitions, encoding, and the Surge "simple" parameter spec.

Synth values are renderer-native, encoded values use ``[0, 1]``, and model outputs use
``[-1, 1]``::

    synth_params, note_params = decode_model_output(row, SURGE_SIMPLE_PARAM_SPEC)
"""

import math
from collections.abc import Iterator, Mapping
from numbers import Integral, Real
from typing import TypedDict

import numpy as np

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
        """Return the number of encoded columns this parameter occupies.

        :raises NotImplementedError: The subclass defines no encoded width.
        """
        raise NotImplementedError

    def sample(self, rng: np.random.Generator) -> ParameterValue:
        """Draw one renderer-native value.

        :param rng: Generator that owns the deterministic sample stream.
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
        """Map this parameter's model-space columns onto the encoded ``[0, 1]`` domain.

        Saturates: each coordinate has an independent hard bound, so a prediction
        overshooting ``[-1, 1]`` lands on the nearest native bound.

        :param model: This parameter's columns on the model's ``[-1, 1]`` scale, shaped
            ``(..., len(self))``.
        :returns: The same columns clipped into ``[0, 1]``.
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

        :param rng: Generator that owns the deterministic sample stream.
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
        """Bind the finite native range and the constant-value sampling branch.

        :param name: Logical parameter name.
        :param min: Inclusive native lower bound.
        :param max: Inclusive native upper bound.
        :param constant_val_p: Probability of sampling ``constant_val``.
        :param constant_val: Native value of the constant sampling branch.
        :raises ValueError: The bounds or the constant branch cannot define a finite domain.
        """
        super().__init__(name)

        if not np.isfinite(min) or not np.isfinite(max):
            raise ValueError("bounds must be finite")
        if max <= min:
            raise ValueError("max must be greater than min")
        # Finite bounds can still overflow when normalization subtracts them.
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

        :param rng: Generator that owns the deterministic sample stream.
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

        :param rng: Generator that owns the deterministic sample stream.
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


# pydoclint check-class-attributes has no sphinx directive for TypedDict fields,
# so DOC601/DOC603 are unsatisfiable here.
class NoteParams(TypedDict):  # noqa: DOC601, DOC603
    """Complete MIDI note mapping required by the render boundary."""

    pitch: int
    note_start_and_end: tuple[float, float]


def require_scalar_synth_params(values: Mapping[str, ParameterValue]) -> dict[str, float]:
    """Validate and normalize synth values for a scalar-only renderer.

    :param values: Renderer-native synth values decoded by a parameter spec.
    :returns: Plain float values accepted by the renderer.
    :raises TypeError: A synth value is not a real scalar.
    """
    result: dict[str, float] = {}
    for name, value in values.items():
        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError(f"{name} must be a real scalar")
        result[name] = float(value)
    return result


def require_note_params(values: Mapping[str, object]) -> NoteParams:
    """Validate and normalize the complete MIDI mapping for a renderer.

    :param values: Renderer-native note values decoded by a parameter spec.
    :returns: Canonical Python pitch and note-window values.
    :raises TypeError: The pitch or note window has an invalid native type.
    :raises ValueError: The mapping has missing or extra note fields.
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


class ParamSpec:
    """Ordered synth and note parameters defining one encoded row layout.

    .. attribute :: synth_params
       Parameters written to the synth, in encoding order.
    .. attribute :: note_params
       Parameters describing the MIDI note, encoded after the synth parameters.
    """

    def __init__(
        self,
        synth_params: list[Parameter],
        note_params: list[Parameter],
    ) -> None:
        """Bind the ordered parameter groups.

        :param synth_params: Parameters written to the synth.
        :param note_params: Parameters describing the MIDI note.
        """
        self.synth_params = synth_params
        self.note_params = note_params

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
        """Return the complete encoded synth-and-note vector width."""
        return self.synth_param_length + self.note_param_length

    def encoded_slices(self) -> Iterator[tuple[Parameter, slice]]:
        """Pair each parameter with the columns it occupies in an encoded row.

        Spans are contiguous from 0, ordered ``synth_params`` then ``note_params``
        to match :meth:`encode`, and the final stop equals :attr:`encoded_width`.
        Callers must index encoded rows through these spans: a parameter may own
        several columns (note start/end), so there is no positional
        correspondence between parameters and encoded columns.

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
        """Draw one synth/note param set, every parameter drawing from ``rng``.

        :param rng: Generator all parameters draw from; ``None`` uses a fresh
            non-deterministic one (pass a seeded one for reproducible draws).
        :returns: Separate renderer-native synth and note value mappings; either may be empty.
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
        """Rescale encoded values onto the ``[-1, 1]`` scale the model predicts in.

        Elementwise, so it applies to a whole row or to any column span of one.

        :param encoded: Values in ``[0, 1]``.
        :returns: The same values on the model's ``[-1, 1]`` scale.
        """
        return encoded * 2 - 1

    def model_to_encoded(self, model: np.ndarray) -> np.ndarray:
        """Rescale model-space values onto the encoded ``[0, 1]`` domain.

        Inverse of :meth:`encoded_to_model` for in-range inputs. A full-width row (or a
        ``(..., width)`` batch) is dispatched to each parameter's
        :meth:`Parameter.model_to_encoded`. Any narrower column span cannot be
        attributed to parameters and falls back to the elementwise clip.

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

        Raw model outputs live in ``[-1, 1]`` and must go through
        :func:`decode_model_output` instead. Width is not validated: the row
        is consumed in per-parameter slices, so a wrong-width row truncates or
        raises late.

        :param params: Encoded row (output of :meth:`encode`), nominally ``encoded_width`` wide.
        :returns: Separate renderer-native synth and note value mappings; either may be empty.
        """
        # Split positionally, not by name: encoded_slices() yields synth spans first,
        # and a synth and note parameter may legitimately share a name.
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
    """Canonicalize one model-space row to the values used for rendering.

    :param row: Model-space parameter row shaped ``(spec.encoded_width,)``.
    :param spec: Parameter schema defining clipping and discrete values.
    :returns: Canonicalized model-space row with the same shape.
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
    """Invert the model-output scale and decode one prediction row.

    Model prediction rows live in ``[-1, 1]``; the encoded param domain is
    ``[0, 1]``, so the row goes through :meth:`ParamSpec.model_to_encoded`
    before :meth:`ParamSpec.decode`.

    :param row: One prediction row, nominally ``(spec.encoded_width,)`` wide, values in
        ``[-1, 1]``; width is not enforced (see :meth:`ParamSpec.decode`).
    :param spec: Spec the model was trained against.
    :returns: Renderer-native synth and note value mappings; note values may be empty.
    """
    return spec.decode(spec.model_to_encoded(row))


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
)
