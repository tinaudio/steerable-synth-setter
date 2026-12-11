"""Export a checkpoint as a v2 inference bundle: ``solve.onnx``, ``events.onnx``, state, manifest.

``solve.onnx`` is the ``torch.onnx`` export of :class:`Solve`, a module this file runs in
torch as well: audio front ends, guidance, the drawn-note sketch and the solver loop, with
the step count as a graph input. ``events.onnx`` is the parameter spec's event module.

Typical usage::

    synth-setter-export /runs/sketch/checkpoints/last.ckpt /data/surge-simple/stats.npz \\
        bundle-euler --solver euler
"""

import hashlib
import inspect
import json
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import librosa
import numpy as np
import onnx
import torch
from torch import nn
from torch._higher_order_ops.while_loop import while_loop
from torch.nn import functional as F  # noqa: N812 — torch convention

from synth_setter.fill import MEL_N_MELS
from synth_setter.model import (
    _STEPPERS,
    JointDrop,
    SampleMethod,
    VSTFlowMatchingModule,
    control_token_branches,
    fixed_sketch_noise,
)
from synth_setter.networks import JointSketchDiT
from synth_setter.params import SURGE_SIMPLE_PARAM_SPEC, export_events_onnx
from synth_setter.render_wclap import SURGE_XT_CLAP_ID
from synth_setter.sketch import (
    MEL_SKETCH_GROUP,
    SKETCH_PITCH_BINS,
    SketchControlSpec,
)
from synth_setter.sketch_adherence import DEFAULT_PESTO_CHECKPOINT, mel_hop_length, mel_n_fft
from synth_setter.utils import local_file

log = logging.getLogger(__name__)

SCHEMA_VERSION: Final = "2.0"
SAMPLE_RATE: Final = 44_100
SAMPLES: Final = 176_400
SURGE_XT_CLAP_VERSION: Final = "1.3.4"
# A .fxp is a 60-byte header, then the chunk the plugin loads as CLAP state.
FXP_HEADER_BYTES: Final = 60
BASE_PATCH: Final = Path(__file__).resolve().parents[2] / "presets" / "surge-simple.fxp"

_OPSET: Final = 18
_MEL_FRAMES: Final = SAMPLES // mel_hop_length(SAMPLE_RATE) + 1
_MEL_AMIN: Final = 1e-10
_MEL_TOP_DB: Final = 80.0
_LOUDNESS_SAMPLE_RATE: Final = 16_000
_LOUDNESS_N_FFT: Final = 1024
_LOUDNESS_MIN_DB: Final = -100.0
_LOUDNESS_MAX_DB: Final = 80.0
_LOUDNESS_PEAK_RANGE_DB: Final = 80.0
_MIN_HZ: Final = 440.0 * 2.0 ** (-69.0 / 12.0)
_PESTO_BINS: Final = 251
_PESTO_CROP: Final = 16
_PESTO_SHIFT_BINS: Final = 20
_PESTO_KERNEL_WIDTH: Final = 8192
# Drawn-note frames per second on the 32-frame, 4-second sketch grid.
_SKETCH_FRAMES_PER_SECOND: Final = 8.0


@dataclass(frozen=True)
class SolveInput:
    """One declared input of ``solve.onnx``.

    .. attribute :: name
        Graph input name and manifest ``inputs[k].name``.
    .. attribute :: kind
        Manifest kind.
    .. attribute :: dtype
        Element type of the graph input.
    .. attribute :: default
        Manifest default of a ``value`` input; ``None`` for the other kinds.
    .. attribute :: low
        Lower clamp applied in the graph to a ``value`` input.
    .. attribute :: high
        Upper clamp applied in the graph to a ``value`` input.
    .. attribute :: needs
        ``None`` for every checkpoint, ``"sketch"`` for sketch checkpoints.
    """

    name: str
    kind: Literal["audio", "noise", "value"]
    dtype: Literal["float32", "int64"] = "float32"
    default: int | float | None = None
    low: float = 0.0
    high: float = 1.0
    needs: str | None = None


# Order = positional order of Solve.forward = graph input order.
SOLVE_INPUTS: Final = (
    SolveInput("content", "audio"),
    SolveInput("sketch", "audio", needs="sketch"),
    SolveInput("noise", "noise"),
    SolveInput("steps", "value", "int64", 200, 1, 20_000),
    SolveInput("content_cfg", "value", "float32", 2.0, 0, 200),
    SolveInput("sketch_cfg", "value", "float32", 2.0, 0, 200, needs="sketch"),
    SolveInput("use_content", "value", "int64", 1),
    SolveInput("use_sketch", "value", "int64", 1, needs="sketch"),
    SolveInput("keep_loudness", "value", "int64", 1, needs="sketch"),
    SolveInput("keep_centroid", "value", "int64", 1, needs="sketch"),
    SolveInput("keep_pitch", "value", "int64", 1, needs="sketch"),
    SolveInput("draw_note", "value", "int64", 0, needs="sketch"),
    SolveInput("note_pitch", "value", "int64", 60, 0, 127, needs="sketch"),
    SolveInput("note_start", "value", "float32", 0.0, 0, 4, needs="sketch"),
    SolveInput("note_end", "value", "float32", 2.0, 0, 4, needs="sketch"),
    SolveInput("note_loudness", "value", "float32", -0.5, -1, 1, needs="sketch"),
    SolveInput("note_centroid", "value", "float32", 0.0, -1, 1, needs="sketch"),
)


def solve_inputs(sketch: SketchControlSpec | None) -> tuple[SolveInput, ...]:
    """Return the inputs a checkpoint declares, in graph order.

    :param sketch: The checkpoint's sketch controls, or ``None`` for a baseline checkpoint.
    :returns: The rows of :data:`SOLVE_INPUTS` that apply.
    """
    return tuple(row for row in SOLVE_INPUTS if sketch is not None or row.needs is None)


def _dft_kernels(n_fft: int, window: np.ndarray) -> torch.Tensor:
    """Build window-scaled DFT rows, so a strided convolution is an STFT.

    :param n_fft: Transform length in samples.
    :param window: Analysis window of that length.
    :returns: ``(2 * bins, 1, n_fft)`` float32 cosine rows, then negative sine rows.
    """
    bins = np.arange(n_fft // 2 + 1)
    phase = 2.0 * np.pi * np.outer(bins, np.arange(n_fft)) / n_fft
    kernels = np.concatenate((np.cos(phase), -np.sin(phase))) * window
    return torch.from_numpy(kernels[:, None, :].astype(np.float32))


def _spectrum(
    waveform: torch.Tensor, kernels: torch.Tensor, hop: int, pad_mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Centered STFT as a convolution: no STFT operator, no complex tensor.

    :param waveform: ``(rows, samples)`` waveforms.
    :param kernels: Kernels from :func:`_dft_kernels`.
    :param hop: Frame stride in samples.
    :param pad_mode: Padding of the half window on each side.
    :returns: Real and imaginary parts, ``(rows, bins, frames)`` each.
    """
    pad = kernels.shape[-1] // 2
    padded = F.pad(waveform[:, None], (pad, pad), mode=pad_mode)
    real, imag = F.conv1d(padded, kernels, stride=hop).chunk(2, dim=1)
    return real, imag


def _pool_windows(frames: int, output_frames: int) -> list[tuple[int, int]]:
    """Return the windows ``adaptive_*_pool1d`` uses, which has no fixed-kernel ONNX form.

    :param frames: Input length.
    :param output_frames: Pooled length.
    :returns: ``(start, end)`` per output frame.
    """
    return [
        (index * frames // output_frames, math.ceil((index + 1) * frames / output_frames))
        for index in range(output_frames)
    ]


class MelFrontEnd(nn.Module):
    """Stereo waveform to the standardised mel the encoder was trained on.

    Float32 form of :func:`synth_setter.fill.make_spectrogram` followed by the dataset
    standardisation.

    .. attribute :: kernels
        Hamming-windowed DFT kernels.
    .. attribute :: basis
        Slaney mel filterbank, ``(128, bins)``.
    .. attribute :: mean
        Training mel mean, ``(2, 128, frames)``.
    .. attribute :: std
        Training mel standard deviation, same shape, strictly positive.
    """

    kernels: torch.Tensor
    basis: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        """Bind the analysis kernels and the training statistics.

        :param mean: Mel mean broadcastable to ``(2, 128, frames)``.
        :param std: Mel standard deviation of the same shape.
        :raises ValueError: Statistics are non-finite, non-positive, or off the mel grid.
        """
        super().__init__()
        shape = (2, MEL_N_MELS, _MEL_FRAMES)
        if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
            raise ValueError("mel statistics must be finite with positive deviations")
        n_fft = mel_n_fft(SAMPLE_RATE)
        window = torch.hamming_window(n_fft, dtype=torch.float64).numpy()
        self.hop = mel_hop_length(SAMPLE_RATE)
        self.register_buffer("kernels", _dft_kernels(n_fft, window))
        basis = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=n_fft, n_mels=MEL_N_MELS)
        self.register_buffer("basis", torch.from_numpy(basis.astype(np.float32)))
        for name, values in (("mean", mean), ("std", std)):
            fitted = np.broadcast_to(np.asarray(values, dtype=np.float32), shape)
            self.register_buffer(name, torch.from_numpy(fitted.copy()))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Return the standardised log-mel of one stereo clip.

        :param audio: ``(1, 2, SAMPLES)`` waveform.
        :returns: ``(1, 2, 128, frames)`` standardised decibels.
        """
        real, imag = _spectrum(audio[0], self.kernels, self.hop, "constant")
        mel = torch.matmul(self.basis, real.square() + imag.square())
        peak = mel.amax(dim=(0, 1, 2)).clamp_min(_MEL_AMIN)
        db = 10.0 * (torch.log10(mel.clamp_min(_MEL_AMIN)) - torch.log10(peak))
        db = torch.maximum(db, db.amax(dim=(0, 1, 2)) - _MEL_TOP_DB)
        return ((db - self.mean) / self.std)[None]


class SketchFrontEnd(nn.Module):
    """Mono waveform to the stored sketch: loudness, centroid and PESTO pitch activations.

    Convolution form of :func:`synth_setter.sketch_adherence.extract_sketch_controls_batch`,
    then :func:`synth_setter.fill.pool_stored_sketch` and the pitch zero-binning.

    .. attribute :: a_weighting
        A-weighting of the loudness bins in dB.
    .. attribute :: centroid_frequencies
        Bin frequencies of the centroid transform in Hz.
    .. attribute :: centroid_kernels
        Hamming-windowed DFT kernels on the mel grid.
    .. attribute :: cqt_kernels
        PESTO's constant-Q kernels at this sample rate.
    .. attribute :: cqt_lengths
        PESTO's per-bin normalisation.
    .. attribute :: loudness_kernels
        Hann-windowed DFT kernels at 16 kHz.
    .. attribute :: resample_kernel
        torchaudio's 44.1 to 16 kHz sinc kernel.
    """

    a_weighting: torch.Tensor
    centroid_frequencies: torch.Tensor
    centroid_kernels: torch.Tensor
    cqt_kernels: torch.Tensor
    cqt_lengths: torch.Tensor
    loudness_kernels: torch.Tensor
    resample_kernel: torch.Tensor

    def __init__(self, sketch: SketchControlSpec) -> None:
        """Freeze the analysis kernels and PESTO's weights.

        :param sketch: The checkpoint's sketch controls: frame count and pitch threshold.
        :raises ValueError: PESTO's checkpoint is not the one the stored sketches used.
        """
        super().__init__()
        # Lazy imports: only an export needs the pitch model and the resampler.
        import pesto
        from torchaudio.transforms import Resample

        model: Any = pesto.load_model(DEFAULT_PESTO_CHECKPOINT, step_size=10.0).eval()
        # The constant-Q kernels exist only after a first call at the sample rate.
        model.preprocessor.hcqt(torch.zeros(1, SAMPLES), sr=SAMPLE_RATE)
        cqt = model.preprocessor.hcqt_kernels.cqt_kernels[0]
        shift_bins = round(float(model.shift) * model.bins_per_semitone)
        if (
            cqt.kernel_width != _PESTO_KERNEL_WIDTH
            or model.encoder.hparams["output_dim"] != SKETCH_PITCH_BINS
            or shift_bins != _PESTO_SHIFT_BINS
        ):
            raise ValueError(f"PESTO checkpoint is not {DEFAULT_PESTO_CHECKPOINT}")
        self.encoder = model.encoder
        self.register_buffer("cqt_kernels", cqt.conv.weight.detach().clone())
        self.register_buffer("cqt_lengths", cqt.sqrt_lengths.detach().clone())

        resampler = Resample(SAMPLE_RATE, _LOUDNESS_SAMPLE_RATE)
        self.register_buffer("resample_kernel", resampler.get_buffer("kernel").detach().clone())
        self.resample_width = resampler.width
        self.resample_stride = SAMPLE_RATE // math.gcd(SAMPLE_RATE, _LOUDNESS_SAMPLE_RATE)
        self.resampled = SAMPLES * _LOUDNESS_SAMPLE_RATE // SAMPLE_RATE
        self.loudness_hop = mel_hop_length(SAMPLE_RATE) * _LOUDNESS_SAMPLE_RATE // SAMPLE_RATE
        hann = torch.hann_window(_LOUDNESS_N_FFT, dtype=torch.float64).numpy()
        self.register_buffer("loudness_kernels", _dft_kernels(_LOUDNESS_N_FFT, hann))
        frequencies = librosa.fft_frequencies(sr=_LOUDNESS_SAMPLE_RATE, n_fft=_LOUDNESS_N_FFT)
        curve = np.full(frequencies.shape, -np.inf)
        curve[1:] = librosa.A_weighting(frequencies[1:], min_db=None) - 20.0
        self.register_buffer(
            "a_weighting", torch.tensor(curve, dtype=torch.float32)[None, :, None]
        )

        n_fft = mel_n_fft(SAMPLE_RATE)
        hamming = torch.hamming_window(n_fft, dtype=torch.float64).numpy()
        self.register_buffer("centroid_kernels", _dft_kernels(n_fft, hamming))
        self.register_buffer(
            "centroid_frequencies",
            torch.linspace(0, SAMPLE_RATE // 2, n_fft // 2 + 1)[None, :, None],
        )
        self.hop = mel_hop_length(SAMPLE_RATE)
        self.windows = _pool_windows(_MEL_FRAMES, sketch.num_frames)
        self.pitch_zero_threshold = sketch.pitch_zero_threshold

    def _loudness(self, mono: torch.Tensor) -> torch.Tensor:
        """A-weighted loudness on the signed-unit dB scale.

        :param mono: ``(1, SAMPLES)`` waveform.
        :returns: ``(1, 1, frames)`` track.
        """
        padded = F.pad(mono, (self.resample_width, self.resample_width + self.resample_stride))
        phases = F.conv1d(padded[:, None], self.resample_kernel, stride=self.resample_stride)
        resampled = phases.transpose(1, 2).reshape(1, -1)[:, : self.resampled]
        real, imag = _spectrum(resampled, self.loudness_kernels, self.loudness_hop, "constant")
        db = 10.0 * torch.log10((real.square() + imag.square()).clamp_min(1e-10))
        db = torch.maximum(db, db.amax(dim=(0, 1, 2)) - _LOUDNESS_PEAK_RANGE_DB)
        weighted = (db + self.a_weighting).clamp_min(_LOUDNESS_MIN_DB)
        unit = (weighted.mean(dim=1, keepdim=True) - _LOUDNESS_MIN_DB) / (
            _LOUDNESS_MAX_DB - _LOUDNESS_MIN_DB
        )
        return unit.clamp(0.0, 1.0) * 2.0 - 1.0

    def _centroid(self, mono: torch.Tensor) -> torch.Tensor:
        """Spectral centroid on the signed-unit MIDI scale.

        :param mono: ``(1, SAMPLES)`` waveform.
        :returns: ``(1, 1, frames)`` track.
        """
        real, imag = _spectrum(mono, self.centroid_kernels, self.hop, "reflect")
        magnitude = torch.sqrt(real.square() + imag.square())
        centroid = (magnitude * self.centroid_frequencies).sum(1) / magnitude.sum(1)
        # Silent frames divide 0/0; they take the MIDI floor.
        centroid = torch.where(torch.isnan(centroid), torch.zeros_like(centroid), centroid)
        midi = 69.0 + 12.0 * torch.log2(centroid.clamp_min(_MIN_HZ) / 440.0)
        return (midi.clamp(0.0, 127.0) / 127.0 * 2.0 - 1.0)[:, None]

    def _pitch(self, mono: torch.Tensor) -> torch.Tensor:
        """PESTO's pitch activations, without its confidence and frequency heads.

        :param mono: ``(1, SAMPLES)`` waveform.
        :returns: ``(1, 384, frames)`` activations.
        """
        half = _PESTO_KERNEL_WIDTH // 2
        padded = F.pad(mono[:, None], (half, half), mode="reflect")
        cqt = F.conv1d(padded, self.cqt_kernels, stride=self.hop)
        cqt = cqt.reshape(1, 2, _PESTO_BINS, _MEL_FRAMES)
        magnitude = torch.sqrt(cqt.square().sum(dim=1)) * self.cqt_lengths[None]
        decibels = 20.0 * torch.log10(magnitude.clamp_min(torch.finfo(torch.float32).eps))
        # PESTO rescales to natural-log power before it crops for the encoder.
        cropped = (decibels * (math.log(10.0) / 10.0))[:, _PESTO_CROP:-_PESTO_CROP]
        width = _PESTO_BINS - 2 * _PESTO_CROP
        activations = self.encoder(cropped.permute(0, 2, 1).reshape(-1, 1, width))
        activations = activations.reshape(1, _MEL_FRAMES, SKETCH_PITCH_BINS)
        return activations.roll(-_PESTO_SHIFT_BINS, dims=-1).transpose(1, 2)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Return the controls of one clip as the datamodule would hand them to the model.

        :param audio: ``(1, channels, SAMPLES)`` waveform.
        :returns: ``(1, 386, sketch frames)`` controls.
        """
        mono = audio.mean(dim=1)
        tracks = torch.cat((self._loudness(mono), self._centroid(mono)), dim=1)
        pitch = self._pitch(mono)
        pooled_tracks = [tracks[:, :, a:b].mean(dim=-1) for a, b in self.windows]
        pooled_pitch = [pitch[:, :, a:b].amax(dim=-1) for a, b in self.windows]
        pitch = torch.stack(pooled_pitch, dim=-1)
        pitch = torch.where(pitch >= self.pitch_zero_threshold, pitch, torch.zeros_like(pitch))
        return torch.cat((torch.stack(pooled_tracks, dim=-1), pitch), dim=1)


def _clamped(value: torch.Tensor, name: str) -> torch.Tensor:
    """Clamp a value input to its declared range.

    :param value: One-element graph input.
    :param name: Its row in :data:`SOLVE_INPUTS`.
    :returns: The clamped value, same type and shape.
    """
    row = next(row for row in SOLVE_INPUTS if row.name == name)
    if row.dtype == "int64":
        return value.clamp(int(row.low), int(row.high))
    return value.clamp(row.low, row.high)


class Solve(nn.Module):
    """Audio, noise and settings in; the model-space parameter row out.

    Positional inputs follow :func:`solve_inputs` for the checkpoint; every ``value`` input
    is a one-element tensor. The mel sketch group has no input: it is always kept, taken
    from the sketch clip, with a drawn note too.

    .. attribute :: frame_seconds
        Start time of each sketch frame in seconds, for the drawn note.
    .. attribute :: pitch_rows
        Row index of each pitch bin, for the drawn note.
    .. attribute :: sketch_noise
        Noise sketch of a joint-sketch checkpoint's unconditional branch; else ``None``.
    """

    frame_seconds: torch.Tensor
    pitch_rows: torch.Tensor
    sketch_noise: torch.Tensor | None

    def __init__(
        self,
        model: VSTFlowMatchingModule,
        mean: np.ndarray,
        std: np.ndarray,
        method: SampleMethod,
        joint_drop: JointDrop = "ignore",
    ) -> None:
        """Bind a checkpoint's networks to the front ends and one solver.

        :param model: Checkpoint in evaluation mode.
        :param mean: Mel mean of the checkpoint's training dataset.
        :param std: Mel standard deviation of that dataset.
        :param method: Solver baked into the graph.
        :param joint_drop: What the ``keep_*`` inputs of a joint-sketch checkpoint do at 0:
            nothing, or replace the group with noise. Other checkpoints zero the group.
        """
        super().__init__()
        self.joint_drop: JointDrop = joint_drop
        self.encoder = model.encoder
        self.field = model.vector_field
        self.sketch_tokens = model.sketch_tokens
        self.sketch_spec = model._sketch_controls
        self.mel_group = self.sketch_spec is not None and self.sketch_spec.has_mel_group
        self.mel = MelFrontEnd(mean, std)
        # Unwrapped: the loop operator rejects the shape-check bookkeeping of the typed step.
        self.step = inspect.unwrap(_STEPPERS[method])
        self.width = int(model.hparams["num_params"])
        self.inputs = solve_inputs(self.sketch_spec)
        if self.sketch_spec is not None:
            frames = self.sketch_spec.num_frames
            self.sketch = SketchFrontEnd(self.sketch_spec)
            self.windows = _pool_windows(_MEL_FRAMES, frames)
            self.register_buffer("frame_seconds", torch.arange(frames) / _SKETCH_FRAMES_PER_SECOND)
            self.register_buffer("pitch_rows", torch.arange(SKETCH_PITCH_BINS)[:, None])
        noise, spec, tokens = None, self.sketch_spec, self.sketch_tokens
        if spec is not None and tokens is not None and isinstance(self.field, JointSketchDiT):
            noise = fixed_sketch_noise(tokens, spec.num_frames)
        self.register_buffer("sketch_noise", noise)

    def _integrate(
        self,
        velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        noise: torch.Tensor,
        steps: torch.Tensor,
    ) -> torch.Tensor:
        """Run :func:`synth_setter.model.integrate_flow` with the step count as a tensor.

        :param velocity: Guided velocity over state and time.
        :param noise: ``(1, width)`` initial state.
        :param steps: One-element int64 step count.
        :returns: ``(1, width)`` terminal state.
        """
        limit = steps.reshape(())
        # float32 on purpose: onnxruntime-web's WebGPU bundle has no float64 kernels. Equal to
        # integrate_flow's float32(1.0 / steps) for every step count the input is clamped to.
        dt = 1.0 / steps.to(torch.float32)

        def running(index: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return index < limit

        def advance(
            index: torch.Tensor, x: torch.Tensor, t: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # The exporter forgets the carried shapes; the reshapes state them again.
            x, t = x.reshape(1, self.width), t.reshape(1, 1)
            next_t = t + dt
            return index + 1, self.step(velocity, x, t, next_t - t), next_t

        # The loop operator compares strides too; a caller's view of the noise may carry odd ones.
        state = noise.clone(memory_format=torch.contiguous_format)
        device = noise.device
        index = torch.zeros((), dtype=torch.int64, device=device)
        start = (index, state, torch.zeros(1, 1, device=device))
        return while_loop(running, advance, start)[1]

    def _controls(self, audio: torch.Tensor, settings: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the sketch the model is conditioned on: extracted, or one drawn note.

        :param audio: ``(1, channels, SAMPLES)`` sketch waveform.
        :param settings: Clamped value inputs by name.
        :returns: ``(1, controls, frames)`` sketch.
        """
        controls = self.sketch(audio)
        active = (self.frame_seconds >= settings["note_start"]) & (
            self.frame_seconds < settings["note_end"]
        )
        silent = torch.full_like(self.frame_seconds, -1.0)
        loudness = torch.where(active, settings["note_loudness"], silent)
        centroid = torch.where(active, settings["note_centroid"], silent)
        # Three bins per semitone; a drawn note lights the first bin of its key.
        pitch = ((self.pitch_rows == settings["note_pitch"] * 3) & active).to(torch.float32)
        drawn = torch.cat((loudness[None], centroid[None], pitch))[None]
        controls = torch.where(settings["draw_note"] > 0, drawn, controls)
        if not self.mel_group:
            return controls
        downmix = self.mel(audio).mean(dim=1)
        pooled = [downmix[:, :, a:b].mean(dim=-1) for a, b in self.windows]
        return torch.cat((controls, torch.stack(pooled, dim=-1)), dim=1)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """Solve the flow for one clip.

        :param *inputs: The checkpoint's inputs, in :func:`solve_inputs` order.
        :returns: ``(1, width)`` float32 model-space state, the input of ``events.onnx``.
        """
        given = dict(zip((row.name for row in self.inputs), inputs, strict=True))
        settings = {
            row.name: _clamped(given[row.name], row.name)
            for row in self.inputs
            if row.kind == "value"
        }
        conditioning = self.encoder(self.mel(given["content"]))
        content = settings["content_cfg"] * settings["use_content"]
        field = self.field
        spec, tokens = self.sketch_spec, self.sketch_tokens

        if spec is None or tokens is None:

            def velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return (1 - content) * field(x, t, None) + content * field(x, t, conditioning)

            return self._integrate(velocity, given["noise"], settings["steps"])

        switches = [
            torch.ones_like(settings["draw_note"])
            if group == MEL_SKETCH_GROUP
            else settings[f"keep_{group}"]
            for group in spec.layout.group_names
        ]
        branches = control_token_branches(
            field,
            tokens,
            self._controls(given["sketch"], settings),
            torch.stack(switches, dim=1) > 0,
            self.sketch_noise,
            self.joint_drop,
        )
        with_sketch, without = branches.conditional, branches.unconditional
        sketch = settings["sketch_cfg"] * settings["use_sketch"]
        both = content * settings["use_sketch"]
        content_only = content * (1 - settings["use_sketch"])

        def guided(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            # With both streams on this is model.multi_cfg_velocity, term for term.
            base = field(x, t, None, control_tokens=without)
            sketched = field(x, t, None, control_tokens=with_sketch)
            full = field(x, t, conditioning, control_tokens=with_sketch)
            contented = field(x, t, conditioning, control_tokens=without)
            return (
                base
                + sketch * (sketched - base)
                + both * (full - sketched)
                + content_only * (contented - base)
            )

        return self._integrate(guided, given["noise"], settings["steps"])

    def example_inputs(self) -> tuple[torch.Tensor, ...]:
        """Return each input at its default: silence, zero noise, manifest defaults.

        :returns: One tensor per input, in graph order.
        """
        shapes = {"audio": (1, 2, SAMPLES), "noise": (1, self.width), "value": (1,)}
        return tuple(
            torch.full(
                shapes[row.kind],
                row.default or 0,
                dtype=torch.int64 if row.dtype == "int64" else torch.float32,
                device=self.mel.mean.device,
            )
            for row in self.inputs
        )


def _entry(path: Path) -> dict[str, str | int]:
    """Describe one bundle file for the manifest.

    :param path: File inside the bundle directory.
    :returns: Its name, SHA-256 and size.
    """
    data = path.read_bytes()
    return {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _strip_node_metadata(path: Path) -> None:
    """Drop the exporter's per-node metadata: some torch builds put a stack trace on every node.

    :param path: ONNX file, rewritten in place.
    """
    model = onnx.load(path)
    graphs = [model.graph]
    while graphs:
        for node in graphs.pop().node:
            del node.metadata_props[:]
            graphs.extend(a.g for a in node.attribute if a.type == onnx.AttributeProto.GRAPH)
    onnx.save(model, path)


def export_bundle(
    ckpt_path: str,
    stats_path: str,
    output_dir: Path,
    method: SampleMethod,
    device: str = "auto",
    joint_drop: JointDrop = "ignore",
) -> dict[str, object]:
    """Write ``solve.onnx``, ``events.onnx``, ``state.bin`` and ``manifest.json``.

    :param ckpt_path: Checkpoint, named as ``ckpt_path`` is everywhere else.
    :param stats_path: ``stats.npz`` of the checkpoint's training dataset, named as a checkpoint is.
    :param output_dir: Bundle directory; must not exist.
    :param method: Solver baked into ``solve.onnx``.
    :param device: Torch device the model is loaded and traced on; ``auto`` prefers CUDA.
    :param joint_drop: What the ``keep_*`` inputs of a joint-sketch checkpoint do at 0.
    :returns: The manifest written.
    :raises ValueError: The parameter spec carries no event module.
    """
    if SURGE_SIMPLE_PARAM_SPEC.event_module is None:
        raise ValueError("parameter spec has no CLAP ids")
    target = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    # weights_only=False: the trust stance shared with train and eval checkpoint loading.
    model = VSTFlowMatchingModule.load_from_checkpoint(
        ckpt_path, map_location=target, weights_only=False
    ).eval()
    with np.load(local_file(stats_path)) as stats:
        solve = Solve(model, stats["mean"], stats["std"], method, joint_drop).to(target).eval()
    output_dir.mkdir(parents=True)
    # The fused attention and encoder-layer operators have no ONNX form.
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(
                solve,
                solve.example_inputs(),
                output_dir / "solve.onnx",
                input_names=[row.name for row in solve.inputs],
                output_names=["state"],
                opset_version=_OPSET,
                dynamo=True,
                external_data=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    _strip_node_metadata(output_dir / "solve.onnx")
    export_events_onnx(SURGE_SIMPLE_PARAM_SPEC, output_dir / "events.onnx")
    (output_dir / "state.bin").write_bytes(BASE_PATCH.read_bytes()[FXP_HEADER_BYTES:])

    inputs: list[dict[str, object]] = []
    for row in solve.inputs:
        declared: dict[str, object] = {"name": row.name, "kind": row.kind}
        if row.kind == "audio":
            declared["sampleRate"] = SAMPLE_RATE
        if row.kind == "value":
            declared["default"] = row.default
        inputs.append(declared)
    manifest: dict[str, object] = {
        "schemaVersion": SCHEMA_VERSION,
        "graphs": [
            {**_entry(output_dir / "solve.onnx"), "device": "any"},
            {**_entry(output_dir / "events.onnx"), "device": "cpu"},
        ],
        "state": _entry(output_dir / "state.bin"),
        "plugin": {"id": SURGE_XT_CLAP_ID, "versions": [SURGE_XT_CLAP_VERSION]},
        "inputs": inputs,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    """Export the bundle named on the command line.

    :param argv: Explicit arguments; ``None`` reads ``sys.argv``.
    """
    # Lazy import: only the command line needs it.
    import argparse

    parser = argparse.ArgumentParser(description="Export a checkpoint as a v2 inference bundle.")
    # Strings, not paths: Path would collapse the "//" of a URI.
    parser.add_argument("ckpt_path", help="Checkpoint, as ckpt_path elsewhere.")
    parser.add_argument("stats_path", help="stats.npz of the training dataset.")
    parser.add_argument("output_dir", type=Path, help="Bundle directory to create.")
    parser.add_argument("--solver", choices=sorted(_STEPPERS), default="euler")
    parser.add_argument("--device", default="auto", help="auto: cuda when available, else cpu.")
    parser.add_argument(
        "--joint-keep",
        choices=("ignore", "noise"),
        default="ignore",
        help="Joint-sketch checkpoints: a keep_* input at 0 does nothing, or noises the group.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    manifest = export_bundle(
        args.ckpt_path, args.stats_path, args.output_dir, args.solver, args.device, args.joint_keep
    )
    log.info("wrote %s: %s", args.output_dir, json.dumps(manifest["graphs"]))


if __name__ == "__main__":
    main()
