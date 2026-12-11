"""Score rendered predictions against their targets with audio-similarity metrics.

Expects one directory per sample::

    audio/
        sample_0/
            target.wav
            pred.wav
        sample_1/
            ...

and writes ``metrics.csv`` (one row per sample) and ``aggregated_metrics.csv`` (mean and
standard deviation per metric). The metrics are:

1. MSS: log-Mel multi-scale spectrogram, (10ms, 25ms, 100ms) windows, (5ms, 10ms, 50ms)
   hops, (32, 64, 128) mels, hann window, L1 distance.
2. wMFCC: dynamic time-warping cost between MFCCs (50ms window, 10ms hop, 128 mels), L1.
3. SOT: spectral optimal transport, the per-frame Wasserstein-1 distance between
   sum-normalised STFT magnitudes (50ms window, 20ms hop), averaged over frames.
4. RMS: cosine similarity of RMS amplitude envelopes (50ms window, 25ms hop).
5. MLDR: multi-scale loudness dynamic range (DiffVox, arXiv:2504.14735 eq. 14-15), the L1
   distance of the log ratio between short- and long-window energy envelopes at
   (50ms, 1s) and (100ms, 2s) integration times.
6. Stereo only: MLDR after an energy-preserving mid/side transform.

Typical usage::

    python -m synth_setter.audio_metrics audio/ metrics/ -w 2
"""

import argparse
import logging
import math
import multiprocessing
import numbers
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import SupportsFloat

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from dtw import dtw
from scipy.signal import lfilter

log = logging.getLogger(__name__)

# Column headers of the aggregated-metrics CSV.
AGGREGATED_METRICS_STATS: tuple[str, ...] = ("mean", "std")
METRICS_FILENAME = "metrics.csv"
AGGREGATED_METRICS_FILENAME = "aggregated_metrics.csv"

# Renders are stored as 16-bit PCM and decoded on the symmetric full-scale convention
# (32767 is 1.0, so -32768 is just below -1.0); every metric is defined on that scale.
_PCM16_SUBTYPE = "PCM_16"
_PCM16_DECODE_SCALE = np.float32(1.0) / np.float32(32767.0)

# (window ms, hop ms, mel bins) per MSS scale.
MEL_PARAMS = [
    (10, 5, 32),
    (25, 10, 64),
    (100, 50, 128),
]
_MSS_ANALYSIS_LENGTHS_MS = tuple(
    length
    for window_ms, hop_ms, _n_mels in MEL_PARAMS
    for length in (("n_fft", window_ms), ("hop_length", hop_ms))
)
_MFCC_WINDOW_MS = 50.0
_MFCC_HOP_MS = 10.0
_MFCC_ANALYSIS_LENGTHS_MS = (("n_fft", _MFCC_WINDOW_MS), ("hop_length", _MFCC_HOP_MS))
_STFT_WINDOW_MS = 50.0
_STFT_HOP_MS = 20.0
_STFT_ANALYSIS_LENGTHS_MS = (("n_fft", _STFT_WINDOW_MS), ("hop_length", _STFT_HOP_MS))
_RMS_WINDOW_MS = 50.0
_RMS_HOP_MS = 25.0
_RMS_ANALYSIS_LENGTHS_MS = (("frame_length", _RMS_WINDOW_MS), ("hop_length", _RMS_HOP_MS))

# (short, long) integration times in ms: DiffVox's ``s_taus``/``l_taus`` for the MLDR loss.
LDR_SCALES_MS: tuple[tuple[float, float], ...] = ((50.0, 1000.0), (100.0, 2000.0))
# Energy floor before the log, matching the reference implementation's ``clamp_min``.
_LDR_ENERGY_FLOOR = 1e-8
# Numerator used by torchcomp's ``ms2coef``.
_TORCHCOMP_MS_TO_COEF = 2200.0


def read_wav(path: Path) -> tuple[np.ndarray, float]:
    """Decode a 16-bit PCM WAV file to channel-first float32 audio.

    :param path: WAV file to read.
    :returns: Audio shaped ``(channels, samples)`` and its sample rate in Hz.
    :raises ValueError: The file is not 16-bit PCM.
    """
    subtype = sf.info(path).subtype
    if subtype != _PCM16_SUBTYPE:
        raise ValueError(f"{path} is {subtype}; audio metrics read {_PCM16_SUBTYPE} renders")
    samples, sample_rate = sf.read(path, dtype="int16", always_2d=True)
    # C order: reductions sum in memory order, so the layout is part of the result.
    audio = samples.T.astype(np.float32, order="C") * _PCM16_DECODE_SCALE
    return audio, float(sample_rate)


def find_sample_dirs(audio_dir: Path) -> list[Path]:
    """Return subdirs of ``audio_dir`` that contain both ``pred.wav`` and ``target.wav``.

    :param audio_dir: Root directory whose immediate children are candidate sample dirs.
    :returns: Matching subdirs (order is filesystem-dependent).
    """
    return [
        path
        for path in audio_dir.glob("*")
        if path.is_dir() and (path / "target.wav").exists() and (path / "pred.wav").exists()
    ]


def _validate_audio_pair(
    target: np.ndarray, pred: np.ndarray, *, stereo_only: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Validate one channel-first real numeric audio pair.

    Integer samples are widened to float64 without scaling; floating-point arrays retain
    their dtype and values.

    :param target: Integer or floating-point audio shaped ``(channels, samples)``.
    :param pred: Integer or floating-point audio with exactly the same shape.
    :param stereo_only: Whether the metric is defined for two channels only.
    :returns: Validated target and prediction arrays.
    :raises ValueError: Inputs are not finite, matching, nonempty channel-first arrays, or
        violate the stereo contract.
    """
    target_array = np.asarray(target)
    pred_array = np.asarray(pred)
    if target_array.ndim != 2 or pred_array.ndim != 2:
        raise ValueError(
            "target and pred must be channel-first (channels, samples) arrays; "
            f"got {target_array.shape} and {pred_array.shape}"
        )
    if target_array.shape != pred_array.shape:
        raise ValueError(
            "target and pred must have the same shape; "
            f"got {target_array.shape} and {pred_array.shape}"
        )
    channels, samples = target_array.shape
    if channels == 0 or samples == 0:
        raise ValueError("target and pred must have at least one channel and one sample")
    if stereo_only and channels != 2:
        raise ValueError(
            f"stereo-only metric requires shape (2, samples); got {target_array.shape}"
        )
    arrays = (target_array, pred_array)
    if any(array.dtype.kind not in "iuf" for array in arrays):
        raise ValueError("target and pred must be real numeric arrays")
    if np.issubdtype(target_array.dtype, np.integer):
        target_array = target_array.astype(np.float64)
    if np.issubdtype(pred_array.dtype, np.integer):
        pred_array = pred_array.astype(np.float64)
    if not (np.isfinite(target_array).all() and np.isfinite(pred_array).all()):
        raise ValueError("target and pred must contain only finite values")
    return target_array, pred_array


def _normalize_sample_rate(sample_rate: SupportsFloat) -> float:
    """Return a finite positive real sample rate as a float.

    :param sample_rate: Audio sample rate in Hz.
    :returns: Float accepted by downstream signal transforms.
    :raises ValueError: The rate is boolean, non-real, non-finite, or non-positive.
    """
    if not isinstance(sample_rate, numbers.Real) or isinstance(sample_rate, (bool, np.bool_)):
        raise ValueError("sample_rate must be a finite positive number")
    try:
        normalized = float(sample_rate)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("sample_rate must be a finite positive number") from exc
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise ValueError("sample_rate must be a finite positive number")
    return normalized


def _validate_analysis_lengths(
    metric_name: str,
    sample_rate: float,
    lengths_ms: tuple[tuple[str, float], ...],
) -> None:
    """Reject rates that truncate a metric's derived sample lengths to zero.

    :param metric_name: Public metric name used in validation errors.
    :param sample_rate: Validated sample rate in Hz.
    :param lengths_ms: Derived length names and their durations in milliseconds.
    :raises ValueError: Any derived length is not a positive sample count.
    """
    invalid = [
        f"{name} ({duration_ms:g} ms)"
        for name, duration_ms in lengths_ms
        if int(duration_ms * sample_rate / 1000.0) <= 0
    ]
    if invalid:
        raise ValueError(
            f"{metric_name} sample_rate must produce positive analysis lengths; "
            f"invalid {', '.join(invalid)}"
        )


def compute_mel_specs(y: np.ndarray, sample_rate: float = 44100.0) -> list[np.ndarray]:
    """Compute log-Mel spectrograms for each entry in ``MEL_PARAMS``.

    :param y: Audio waveform, shape ``(C, T)``.
    :param sample_rate: Sample rate in Hz.
    :returns: One dB-scaled mel spectrogram per ``MEL_PARAMS`` entry.
    """
    mel_specs = []
    for window_ms, hop_ms, n_mels in MEL_PARAMS:
        window_size = int(window_ms * sample_rate / 1000.0)
        hop_size = int(hop_ms * sample_rate / 1000.0)

        spec = librosa.feature.melspectrogram(
            y=y,
            sr=sample_rate,
            n_mels=n_mels,
            n_fft=window_size,
            hop_length=hop_size,
            window="hann",
        )
        mel_specs.append(librosa.power_to_db(spec, ref=np.max))

    return mel_specs


def compute_mss(
    target: np.ndarray, pred: np.ndarray, sample_rate: SupportsFloat = 44100.0
) -> float:
    """Return MSS distance over corresponding channels without downmixing.

    :param target: Target audio, shape ``(channels, samples)``.
    :param pred: Predicted audio with exactly the same shape.
    :param sample_rate: Finite positive sample rate in Hz.
    :returns: Mean absolute spectrogram difference across channels and mel scales.
    """
    target, pred = _validate_audio_pair(target, pred)
    sample_rate = _normalize_sample_rate(sample_rate)
    _validate_analysis_lengths("MSS", sample_rate, _MSS_ANALYSIS_LENGTHS_MS)
    target_specs = compute_mel_specs(target, sample_rate)
    pred_specs = compute_mel_specs(pred, sample_rate)

    dist = 0.0
    for target_spec, pred_spec in zip(target_specs, pred_specs):
        dist += np.mean(np.abs(target_spec - pred_spec))

    dist = dist / len(target_specs)
    return dist


def compute_mfcc(target: np.ndarray, sample_rate: float = 44100.0) -> np.ndarray:
    """Return MFCC features for ``target`` via librosa.

    :param target: Audio waveform, shape ``(C, T)``.
    :param sample_rate: Sample rate in Hz; governs window and hop lengths.
    :returns: MFCC array shaped ``(C, 20, frames)``.
    """
    window_length = int(_MFCC_WINDOW_MS * sample_rate / 1000.0)
    hop_length = int(_MFCC_HOP_MS * sample_rate / 1000.0)

    return librosa.feature.mfcc(
        y=target,
        sr=sample_rate,
        n_mfcc=20,
        n_fft=window_length,
        hop_length=hop_length,
        n_mels=128,
    )


def _l1_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return mean absolute element-wise difference between ``a`` and ``b``.

    :param a: First array.
    :param b: Second array; must be the same shape as ``a``.
    :returns: Scalar mean absolute difference.
    """
    return np.mean(np.abs(a - b))


def compute_wmfcc(
    target: np.ndarray, pred: np.ndarray, sample_rate: SupportsFloat = 44100.0
) -> float:
    """Return wMFCC after joining channel and coefficient dimensions.

    Multichannel DTW joins channel and coefficient dimensions; it does not downmix or
    score channels independently.

    :param target: Target audio, shape ``(channels, samples)``.
    :param pred: Predicted audio with exactly the same shape.
    :param sample_rate: Finite positive sample rate in Hz.
    :returns: DTW-normalised L1 distance between joint MFCC sequences.
    """
    target, pred = _validate_audio_pair(target, pred)
    sample_rate = _normalize_sample_rate(sample_rate)
    _validate_analysis_lengths("wMFCC", sample_rate, _MFCC_ANALYSIS_LENGTHS_MS)

    target_mfcc = compute_mfcc(target, sample_rate)
    pred_mfcc = compute_mfcc(pred, sample_rate)

    target_mfcc = target_mfcc.reshape(-1, target_mfcc.shape[-1])
    pred_mfcc = pred_mfcc.reshape(-1, pred_mfcc.shape[-1])

    dist = dtw(target_mfcc.T, pred_mfcc.T, dist_method=_l1_distance, distance_only=True)
    return dist.normalizedDistance


def get_stft(y: np.ndarray, sample_rate: float = 44100.0) -> np.ndarray:
    """Return the magnitude STFT of the channel mean of ``y``.

    :param y: Audio waveform, shape ``(C, T)``; channels are averaged before transform.
    :param sample_rate: Sample rate in Hz; governs window and hop lengths.
    :returns: Magnitude spectrogram, shape ``(frames, n_fft // 2 + 1)``.
    """
    win_length = int(_STFT_WINDOW_MS * sample_rate / 1000.0)
    hop_length = int(_STFT_HOP_MS * sample_rate / 1000.0)
    stft = librosa.stft(
        y.mean(axis=0),
        n_fft=win_length,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
    ).T
    return np.abs(stft)


def batched_wasserstein_distance_np(hist1: np.ndarray, hist2: np.ndarray) -> np.ndarray:
    """Return the Wasserstein-1 distance between row-normalised histograms.

    :param hist1: Normalised histogram batch, shape ``(frames, bins)``.
    :param hist2: Second batch, same shape as ``hist1``.
    :returns: Per-frame distance, shape ``(frames,)``.
    """
    bin_width = 1 / hist1.shape[-1]
    cdf1 = np.cumsum(hist1, axis=-1)
    cdf2 = np.cumsum(hist2, axis=-1)
    return np.sum(np.abs(cdf1 - cdf2), axis=-1) * bin_width


def compute_sot(
    target: np.ndarray, pred: np.ndarray, sample_rate: SupportsFloat = 44100.0
) -> float:
    """Return SOT after downmixing each waveform by channel mean.

    :param target: Target audio, shape ``(channels, samples)``.
    :param pred: Predicted audio with exactly the same shape.
    :param sample_rate: Finite positive sample rate in Hz.
    :returns: Mean Wasserstein distance across frequency bins after downmixing.
    """
    target, pred = _validate_audio_pair(target, pred)
    sample_rate = _normalize_sample_rate(sample_rate)
    _validate_analysis_lengths("SOT", sample_rate, _STFT_ANALYSIS_LENGTHS_MS)
    target_stft = get_stft(target, sample_rate)
    pred_stft = get_stft(pred, sample_rate)

    target_stft = target_stft / np.clip(target_stft.sum(axis=-1, keepdims=True), 1e-6, None)
    pred_stft = pred_stft / np.clip(pred_stft.sum(axis=-1, keepdims=True), 1e-6, None)

    dists = batched_wasserstein_distance_np(target_stft, pred_stft)
    return dists.mean()


def compute_rms(
    target: np.ndarray, pred: np.ndarray, sample_rate: SupportsFloat = 44100.0
) -> float:
    """Return RMS-envelope cosine similarity after channel-mean downmixing.

    :param target: Target audio, shape ``(channels, samples)``.
    :param pred: Predicted audio with exactly the same shape.
    :param sample_rate: Finite positive sample rate in Hz.
    :returns: Cosine similarity in ``[-1, 1]``, or ``0.0`` when either envelope is silent.
    """
    target, pred = _validate_audio_pair(target, pred)
    sample_rate = _normalize_sample_rate(sample_rate)
    _validate_analysis_lengths("RMS", sample_rate, _RMS_ANALYSIS_LENGTHS_MS)
    win_length = int(_RMS_WINDOW_MS * sample_rate / 1000.0)
    hop_length = int(_RMS_HOP_MS * sample_rate / 1000.0)

    target_rms = librosa.feature.rms(
        y=target.mean(axis=0), frame_length=win_length, hop_length=hop_length
    )
    pred_rms = librosa.feature.rms(
        y=pred.mean(axis=0), frame_length=win_length, hop_length=hop_length
    )

    target_norm = np.linalg.vector_norm(target_rms, axis=-1, ord=2)
    pred_norm = np.linalg.vector_norm(pred_rms, axis=-1, ord=2)

    # A silent render would make the cosine 0/0 or unbounded; scoring it 0 returns the
    # worst rating, so silence cannot be gamed into a higher score.
    denom = target_norm * pred_norm
    if float(denom) < 1e-12:
        log.warning(
            "compute_rms: denominator underflow (target_norm=%.3e, pred_norm=%.3e); returning 0",
            float(target_norm),
            float(pred_norm),
        )
        return 0.0
    cosine_sim = np.dot(target_rms[0], pred_rms[0]) / denom

    return cosine_sim.mean()


def _one_pole_average(energy: np.ndarray, time_ms: float, sample_rate: float) -> np.ndarray:
    """Return torchcomp's running-average envelope of ``energy`` along the last axis.

    :param energy: Non-negative signal, any leading shape.
    :param time_ms: Integration time in ms, converted with torchcomp's ``ms2coef``.
    :param sample_rate: Sample rate in Hz.
    :returns: Smoothed signal, same shape as ``energy``.
    """
    coef = 1.0 - math.exp(-_TORCHCOMP_MS_TO_COEF / (time_ms * sample_rate))
    return lfilter([coef], [1.0, coef - 1.0], energy, axis=-1)


def _loudness_dynamic_range(
    energy: np.ndarray, short_ms: float, long_ms: float, sample_rate: float
) -> np.ndarray:
    """Return the per-sample log ratio of the short to the delayed long energy envelope.

    The long envelope is advanced by half the integration-time gap (circularly, as the
    reference implementation's ``roll`` does) so both envelopes centre on the same instant.
    The roll is per row: DiffVox rolls the flattened tensor, which bleeds each channel's
    tail into the next channel and departs from the paper's per-signal definition.

    :param energy: Floored squared signal, shape ``(rows, T)``.
    :param short_ms: Short integration time in ms.
    :param long_ms: Long integration time in ms.
    :param sample_rate: Sample rate in Hz.
    :returns: Log loudness dynamic range, shape ``(rows, T)``.
    """
    half_gap_seconds = (long_ms - short_ms) / 1000.0 / 2.0
    align_shift = int(sample_rate * half_gap_seconds)
    short_env = _one_pole_average(energy, short_ms, sample_rate)
    long_env = np.roll(_one_pole_average(energy, long_ms, sample_rate), -align_shift, axis=-1)
    return np.log(short_env) - np.log(long_env)


def compute_mldr(
    target: np.ndarray, pred: np.ndarray, sample_rate: SupportsFloat = 44100.0
) -> float:
    """Return MLDR averaged over corresponding channels without downmixing.

    Sums, over ``LDR_SCALES_MS``, the mean absolute difference of the two signals' log
    short-to-long energy-envelope ratios (DiffVox eq. 15). Gain-invariant by construction.

    :param target: Target audio, shape ``(channels, samples)``.
    :param pred: Predicted audio with exactly the same shape.
    :param sample_rate: Finite positive sample rate in Hz.
    :returns: Non-negative distance in natural-log units.
    """
    target, pred = _validate_audio_pair(target, pred)
    sample_rate = _normalize_sample_rate(sample_rate)
    target_energy = np.maximum(np.square(target, dtype=np.float64), _LDR_ENERGY_FLOOR)
    pred_energy = np.maximum(np.square(pred, dtype=np.float64), _LDR_ENERGY_FLOOR)

    dist = 0.0
    for short_ms, long_ms in LDR_SCALES_MS:
        target_ldr = _loudness_dynamic_range(target_energy, short_ms, long_ms, sample_rate)
        pred_ldr = _loudness_dynamic_range(pred_energy, short_ms, long_ms, sample_rate)
        dist += float(np.mean(np.abs(target_ldr - pred_ldr)))
    return dist


def compute_mldr_mid_side(
    target: np.ndarray, pred: np.ndarray, sample_rate: SupportsFloat = 44100.0
) -> float:
    """Return MLDR after an energy-preserving stereo mid/side transform.

    :param target: Target stereo audio with shape ``(2, T)``.
    :param pred: Predicted stereo audio with the same shape as ``target``.
    :param sample_rate: Sample rate in Hz; governs the MLDR envelope time constants.
    :returns: Non-negative mid/side distance in natural-log units.
    :raises ValueError: Inputs are not finite, matching, nonempty stereo arrays.
    """
    target, pred = _validate_audio_pair(target, pred, stereo_only=True)
    sample_rate = _normalize_sample_rate(sample_rate)
    scale = math.sqrt(2.0)
    target_float = np.asarray(target, dtype=np.float64)
    pred_float = np.asarray(pred, dtype=np.float64)
    if not np.isfinite(target_float).all() or not np.isfinite(pred_float).all():
        raise ValueError("target and pred must contain only finite values")
    with np.errstate(over="ignore"):
        target_mid_side = np.stack(
            (
                (target_float[0] + target_float[1]) / scale,
                (target_float[0] - target_float[1]) / scale,
            )
        )
        pred_mid_side = np.stack(
            (
                (pred_float[0] + pred_float[1]) / scale,
                (pred_float[0] - pred_float[1]) / scale,
            )
        )
    if not np.isfinite(target_mid_side).all() or not np.isfinite(pred_mid_side).all():
        raise ValueError("mid/side transformed audio must contain only finite values")
    peak = max(float(np.abs(target_mid_side).max()), float(np.abs(pred_mid_side).max()))
    longest_window = max(1, int(2.0 * sample_rate))
    safe_energy_peak = math.sqrt(np.finfo(np.float64).max / longest_window)
    if peak > safe_energy_peak:
        target_mid_side /= peak
        pred_mid_side /= peak
    return compute_mldr(target_mid_side, pred_mid_side, sample_rate)


def compute_metrics_on_dir(sample_dir: Path) -> dict[str, float]:
    """Load one target/prediction pair and return its audio metrics.

    :param sample_dir: Directory containing ``target.wav`` and ``pred.wav``.
    :returns: Metric scores, including ``mldr_mid_side`` only for stereo pairs.
    :raises ValueError: The target and predicted WAV files have different sample rates.
    """
    target, target_sample_rate = read_wav(sample_dir / "target.wav")
    pred, pred_sample_rate = read_wav(sample_dir / "pred.wav")

    if target_sample_rate != pred_sample_rate:
        raise ValueError("target and predicted audio must have the same sample rate")
    metrics = {
        "mss": compute_mss(target, pred, target_sample_rate),
        "wmfcc": compute_wmfcc(target, pred, target_sample_rate),
        "sot": compute_sot(target, pred, target_sample_rate),
        "rms": compute_rms(target, pred, target_sample_rate),
        "mldr": compute_mldr(target, pred, target_sample_rate),
    }
    if target.shape[0] == 2 and pred.shape[0] == 2:
        metrics["mldr_mid_side"] = compute_mldr_mid_side(target, pred, target_sample_rate)
    return metrics


def compute_metrics(sample_dirs: list[Path], output_dir: Path) -> Path:
    """Score each dir in ``sample_dirs`` and write a per-sample CSV to ``output_dir``.

    :param sample_dirs: Sample dirs to score (each must contain ``target.wav`` + ``pred.wav``).
    :param output_dir: Directory for the per-worker ``metrics-<pid>.csv`` output file.
    :returns: Path to the written CSV file.
    """
    idxs = []
    rows = []
    for sample_dir in sample_dirs:
        rows.append(compute_metrics_on_dir(sample_dir))
        idxs.append(sample_dir.name.rsplit("_", 1)[-1])

    pid = multiprocessing.current_process().pid

    metric_file = output_dir / f"metrics-{pid}.csv"
    pd.DataFrame(rows, index=idxs).to_csv(metric_file)

    return metric_file


def _per_sample_metrics(sample_dirs: list[Path], work_dir: Path, num_workers: int) -> pd.DataFrame:
    """Run the parallel per-sample metrics pass and return the concatenated frame.

    Per-worker CSVs are written to ``work_dir`` and left there beside the aggregate. The
    frame is read back from them, so its values are the CSV-rounded ones.

    :param sample_dirs: Sample dirs to score (each must contain ``target.wav`` + ``pred.wav``).
    :param work_dir: Directory for per-worker ``metrics-<pid>.csv`` files.
    :param num_workers: Process-pool width; capped to ``len(sample_dirs)`` to avoid
        spawning idle processes.
    :returns: Concatenated per-sample metrics frame.
    """
    effective_workers = min(num_workers, len(sample_dirs)) if sample_dirs else 1
    sublist_length = math.ceil(len(sample_dirs) / effective_workers) if sample_dirs else 1
    sublists = [
        sublist
        for sublist in (
            sample_dirs[i * sublist_length : (i + 1) * sublist_length]
            for i in range(effective_workers)
        )
        if sublist
    ]
    metric_dfs = []
    with ProcessPoolExecutor(max_workers=effective_workers) as executor:
        futures = [executor.submit(compute_metrics, sublist, work_dir) for sublist in sublists]
        for future in as_completed(futures):
            metric_df = pd.read_csv(future.result())
            metric_df.set_index(metric_df.columns[0], inplace=True)
            metric_dfs.append(metric_df)
    if not metric_dfs:
        return pd.DataFrame()
    return pd.concat(metric_dfs)


def compute_audio_metrics(audio_dir: Path, output_dir: Path, num_workers: int) -> None:
    """Score rendered audio under ``audio_dir`` and write the metric CSVs to ``output_dir``.

    :param audio_dir: Root containing per-sample subdirectories (each must have
        ``pred.wav`` and ``target.wav``).
    :param output_dir: Destination for ``metrics.csv`` and ``aggregated_metrics.csv``.
    :param num_workers: Number of parallel worker processes.
    :raises ValueError: No valid sample dirs are found, or the input and output
        directories overlap.
    """
    resolved_audio_dir = audio_dir.resolve()
    resolved_output_dir = output_dir.resolve()
    paths_overlap = (
        resolved_output_dir == resolved_audio_dir
        or resolved_output_dir in resolved_audio_dir.parents
        or resolved_audio_dir in resolved_output_dir.parents
    )
    if paths_overlap:
        raise ValueError(
            "output_dir must not equal, contain, or be contained by audio_dir "
            "to preserve source artifacts."
        )
    os.makedirs(output_dir, exist_ok=True)

    sample_dirs = find_sample_dirs(audio_dir)
    if not sample_dirs:
        raise ValueError(
            f"No valid sample dirs with pred.wav and target.wav found under {audio_dir}."
        )

    df = _per_sample_metrics(sample_dirs, output_dir, num_workers)
    df.to_csv(output_dir / METRICS_FILENAME)

    columnwise_means = df.mean(axis=0)
    columnwise_stds = df.std(axis=0)
    log.info("metric means:\n%s", columnwise_means.to_string())
    log.info("metric stds:\n%s", columnwise_stds.to_string())

    pd.DataFrame({"mean": columnwise_means, "std": columnwise_stds}).to_csv(
        output_dir / AGGREGATED_METRICS_FILENAME
    )


def load_aggregated_metrics(csv_path: Path) -> dict[str, float]:
    """Flatten an aggregated-metrics CSV into ``{"<metric>_<stat>": value}``.

    Reads the layout this module writes: metric names as rows and
    :data:`AGGREGATED_METRICS_STATS` as columns. Keys are returned unprefixed;
    namespacing them is the caller's policy.

    :param csv_path: Aggregated-metrics CSV to read.
    :returns: One entry per ``(metric, stat)`` cell.
    :raises FileNotFoundError: The metrics stage exited 0 without writing the CSV.
    :raises ValueError: The CSV is missing a required stat column.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"{csv_path.name} missing at {csv_path}: the audio metrics stage returned 0 "
            "but did not write the aggregated CSV."
        )
    df = pd.read_csv(csv_path, index_col=0)
    missing = [stat for stat in AGGREGATED_METRICS_STATS if stat not in df.columns]
    if missing:
        raise ValueError(
            f"{csv_path} missing required stat columns {missing}; got {list(df.columns)}."
        )
    flattened: dict[str, float] = {}
    for metric in df.index:
        for stat in AGGREGATED_METRICS_STATS:
            flattened[f"{metric}_{stat}"] = float(df.at[metric, stat])
    return flattened


def _positive_int(text: str) -> int:
    """Parse a worker count.

    :param text: Command-line value.
    :returns: The parsed count.
    :raises argparse.ArgumentTypeError: The value is below one.
    """
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not a positive integer")
    return value


def main(argv: Sequence[str] | None = None) -> None:
    """Score the rendered audio named on the command line.

    :param argv: Explicit arguments; ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("output_dir", type=Path, nargs="?", default=Path("metrics"))
    parser.add_argument("--num_workers", "-w", type=_positive_int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    compute_audio_metrics(args.audio_dir, args.output_dir, args.num_workers)


if __name__ == "__main__":
    main()
