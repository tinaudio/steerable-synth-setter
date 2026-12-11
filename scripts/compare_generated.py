"""Compare a generated dataset with a reference dataset drawn from the same seed.

Prints one table and exits 1 when a row is outside its bound. The generated train rows are
compared with the reference rows of the same index (same draws) and, for distributions, with a
disjoint slice of the reference train split.

Typical usage::

    python scripts/compare_generated.py /path/to/generated /path/to/reference
"""

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
from pyloudnorm import Meter
from scipy.stats import ks_2samp

from synth_setter.generate import ATTEMPT_FIELD, draw_seed
from synth_setter.synths import SURGE_SIMPLE_PARAM_SPEC

# Two-sample KS critical value coefficient at alpha = 0.001.
_KS_COEFFICIENT = 1.95
_MIN_IDENTICAL_SHARE = 0.97
_MAX_REDRAW_SHARE_GAP = 0.01
_MAX_MEAN_ATTEMPT_RATIO_GAP = 0.02
_MAX_MEAN_Z_P999 = 4.0
_STD_RATIO_BAND = (0.97, 1.03)
_MIN_STD_RATIO_SHARE = 0.99
_MAX_ATTEMPTS = 100
_PITCH_ACTIVE = 0.1
_SAMPLE_RATE = 44_100

FEATURES = (
    "sketch loudness mean",
    "sketch centroid mean",
    "sketch pitch mean",
    "sketch pitch share > 0.1",
    "mel mean",
    "mel std",
)


def _batches(root: Path, start: int, stop: int, columns: list[str]) -> Iterator[pa.RecordBatch]:
    """Scan the train rows whose ``source_row`` lies in ``[start, stop)``.

    :param root: Dataset root.
    :param start: First row index.
    :param stop: Row index after the last.
    :param columns: Columns to read besides ``source_row``.
    :returns: Record batches, unordered.
    """
    scanner = lance.dataset(str(root / "train.lance")).scanner(
        columns=[*columns, "source_row"],
        filter=f"source_row >= {start} AND source_row < {stop}",
        batch_size=256,
    )
    return scanner.to_batches()


def read_parameters(root: Path, start: int, stop: int, *extra: str) -> dict[str, np.ndarray]:
    """Read ``param_array`` and flat extra columns of a row range, in row order.

    :param root: Dataset root.
    :param start: First row index.
    :param stop: Row index after the last.
    :param *extra: Further flat columns.
    :returns: Columns sorted by ``source_row``.
    """
    parts: dict[str, list[np.ndarray]] = {
        name: [] for name in ("param_array", "source_row", *extra)
    }
    for batch in _batches(root, start, stop, ["param_array", *extra]):
        parts["param_array"].append(batch["param_array"].to_numpy_ndarray())
        for name in ("source_row", *extra):
            parts[name].append(batch[name].to_numpy())
    columns = {name: np.concatenate(values) for name, values in parts.items()}
    order = np.argsort(columns["source_row"])
    return {name: values[order] for name, values in columns.items()}


def read_features(root: Path, start: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduce each row's sketch and mel to the scalars of :data:`FEATURES`.

    :param root: Dataset root.
    :param start: First row index.
    :param stop: Row index after the last.
    :returns: ``(rows, len(FEATURES))`` values, unordered, then the mel mean and standard
        deviation per element over the rows.
    """
    rows = []
    total: np.ndarray = np.zeros(1)
    squares: np.ndarray = np.zeros(1)
    for batch in _batches(root, start, stop, ["sketch", "mel_spec"]):
        sketch = batch["sketch"]
        count = len(batch)
        loudness = sketch.field("loudness").flatten().to_numpy().reshape(count, -1)
        centroid = sketch.field("centroid").flatten().to_numpy().reshape(count, -1)
        pitch = sketch.field("pitch").to_numpy_ndarray().reshape(count, -1)
        mel = batch["mel_spec"].to_numpy_ndarray().reshape(count, -1).astype(np.float64)
        total = total + mel.sum(axis=0)
        squares = squares + np.square(mel).sum(axis=0)
        rows.append(
            np.stack(
                [
                    loudness.mean(axis=1),
                    centroid.mean(axis=1),
                    pitch.mean(axis=1),
                    (pitch > _PITCH_ACTIVE).mean(axis=1),
                    mel.mean(axis=1),
                    mel.std(axis=1),
                ],
                axis=1,
            )
        )
    features = np.concatenate(rows)
    mean = total / len(features)
    return features, mean, np.sqrt(np.maximum(squares / len(features) - np.square(mean), 0.0))


def ks_statistic(first: np.ndarray, second: np.ndarray) -> float:
    """Return the two-sample Kolmogorov-Smirnov statistic.

    :param first: One sample.
    :param second: The other sample.
    :returns: Largest gap between the two empirical distribution functions.
    """
    statistic, _ = ks_2samp(first, second)
    return float(np.asarray(statistic))


def recover_attempts(params: np.ndarray, seed: int) -> np.ndarray:
    """Find the draw each stored row is, by redrawing its row index.

    :param params: ``(rows, width)`` stored parameters of rows ``0..rows-1``.
    :param seed: Split seed.
    :returns: Accepted attempt per row; -1 where no draw matches.
    """
    spec = SURGE_SIMPLE_PARAM_SPEC
    attempts = np.full(len(params), -1)
    for row, stored in enumerate(params):
        for attempt in range(_MAX_ATTEMPTS):
            rng = np.random.default_rng(draw_seed(seed, row, attempt))
            if np.array_equal(spec.encode(*spec.sample(rng)).astype(np.float32), stored):
                attempts[row] = attempt
                break
    return attempts


def test_split_loudness(root: Path) -> np.ndarray:
    """Measure the integrated loudness of every stored test row.

    :param root: Dataset root whose test split stores ``audio``.
    :returns: LUFS per row.
    """
    meter = Meter(_SAMPLE_RATE)
    table = lance.dataset(str(root / "test.lance")).to_table(columns=["audio"])
    audio = table["audio"].combine_chunks().to_numpy_ndarray().astype(np.float32)
    return np.asarray([meter.integrated_loudness(row.T) for row in audio])


def main() -> None:
    """Print the comparison table and exit 1 when a bound is broken."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generated", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--rows", type=int, default=40_000)
    parser.add_argument("--reference-offset", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-loudness", type=float, default=-55.0)
    args = parser.parse_args()
    rows, offset = args.rows, args.reference_offset
    ks_bound = _KS_COEFFICIENT * np.sqrt(2.0 / rows)
    table: list[tuple[str, str, str, bool | np.bool_ | None]] = []

    generated = read_parameters(args.generated, 0, rows, ATTEMPT_FIELD)
    same = read_parameters(args.reference, 0, rows)
    other = read_parameters(args.reference, offset, offset + rows)
    assert len(generated["param_array"]) == len(same["param_array"]) == rows
    assert len(other["param_array"]) == rows

    identical = (generated["param_array"] == same["param_array"]).all(axis=1).mean()
    table.append(
        (
            "rows bit-equal to the reference row of the same index",
            f"{identical:.4%}",
            f">= {_MIN_IDENTICAL_SHARE:.0%}",
            bool(identical >= _MIN_IDENTICAL_SHARE),
        )
    )

    statistics = [
        ks_statistic(generated["param_array"][:, column], other["param_array"][:, column])
        for column in range(generated["param_array"].shape[1])
    ]
    worst = int(np.argmax(statistics))
    table.append(
        (
            f"parameter marginals, max KS over {len(statistics)} columns (column {worst})",
            f"{max(statistics):.4f} (median {np.median(statistics):.4f})",
            f"<= {ks_bound:.4f}",
            bool(max(statistics) <= ks_bound),
        )
    )

    reference_attempts = recover_attempts(same["param_array"], args.seed)
    matched = reference_attempts >= 0
    redrawn = float((generated[ATTEMPT_FIELD] > 0).mean())
    reference_redrawn = float((reference_attempts[matched] > 0).mean())
    table.append(
        (
            "share of redrawn rows, generated / reference",
            f"{redrawn:.4%} / {reference_redrawn:.4%}",
            f"gap <= {_MAX_REDRAW_SHARE_GAP:.1%}",
            abs(redrawn - reference_redrawn) <= _MAX_REDRAW_SHARE_GAP,
        )
    )
    mean_attempt = float(generated[ATTEMPT_FIELD].mean())
    reference_mean_attempt = float(reference_attempts[matched].mean())
    table.append(
        (
            "mean accepted attempt, generated / reference",
            f"{mean_attempt:.4f} / {reference_mean_attempt:.4f}",
            f"within {_MAX_MEAN_ATTEMPT_RATIO_GAP:.0%}",
            abs(mean_attempt / reference_mean_attempt - 1.0) <= _MAX_MEAN_ATTEMPT_RATIO_GAP,
        )
    )
    table.append(
        (
            "reference rows no draw below attempt 100 reproduces",
            f"{int((~matched).sum())} of {rows}",
            "reported",
            None,
        )
    )
    table.append(
        (
            "largest accepted attempt, generated / reference",
            f"{int(generated[ATTEMPT_FIELD].max())} / {int(reference_attempts.max())}",
            "reported",
            None,
        )
    )

    features, mean, std = read_features(args.generated, 0, rows)
    reference_features, control_mean, control_std = read_features(
        args.reference, offset, offset + rows
    )
    for index, name in enumerate(FEATURES):
        statistic = ks_statistic(features[:, index], reference_features[:, index])
        means = (
            f"means {features[:, index].mean():.4f} / {reference_features[:, index].mean():.4f}"
        )
        table.append(
            (
                f"per-row {name}, KS",
                f"{statistic:.4f} ({means})",
                f"<= {ks_bound:.4f}",
                statistic <= ks_bound,
            )
        )

    with np.load(args.reference / "stats.npz") as stats:
        reference_mean, reference_std = stats["mean"].reshape(-1), stats["std"].reshape(-1)

    def z_p999(sample_mean: np.ndarray) -> float:
        z = np.abs(sample_mean - reference_mean) / (reference_std / np.sqrt(rows))
        return float(np.quantile(z, 0.999))

    table.append(
        (
            "mel element means against the reference stats.npz, 99.9th percentile of |z|, "
            "generated / reference slice",
            f"{z_p999(mean):.2f} / {z_p999(control_mean):.2f}",
            f"<= {_MAX_MEAN_Z_P999}",
            z_p999(mean) <= _MAX_MEAN_Z_P999,
        )
    )
    # Paired with the same draws: a disjoint slice differs by more than the renders do.
    _, same_mean, same_std = read_features(args.reference, 0, rows)
    ratio = std / same_std
    share = float(((ratio >= _STD_RATIO_BAND[0]) & (ratio <= _STD_RATIO_BAND[1])).mean())
    table.append(
        (
            f"mel element stds within {list(_STD_RATIO_BAND)} of the reference rows of the "
            "same index",
            f"{share:.4%} (ratio {ratio.min():.3f}..{ratio.max():.3f})",
            f">= {_MIN_STD_RATIO_SHARE:.0%}",
            share >= _MIN_STD_RATIO_SHARE,
        )
    )
    table.append(
        (
            "mel element means against the reference rows of the same index, max / median gap",
            f"{np.abs(mean - same_mean).max():.3f} / {np.median(np.abs(mean - same_mean)):.4f} dB",
            "reported",
            None,
        )
    )

    loudness = test_split_loudness(args.generated)
    table.append(
        (
            "generated test split LUFS from stored audio, min / median / max",
            f"{loudness.min():.2f} / {np.median(loudness):.2f} / {loudness.max():.2f}",
            f"min >= {args.min_loudness - 0.1}",
            bool(loudness.min() >= args.min_loudness - 0.1),
        )
    )

    sys.stdout.write("| Check | Value | Bound | Verdict |\n| --- | --- | --- | --- |\n")
    for check, value, bound, verdict in table:
        shown = "" if verdict is None else "pass" if verdict else "FAIL"
        sys.stdout.write(f"| {check} | {value} | {bound} | {shown} |\n")
    sys.exit(any(verdict is not None and not verdict for *_, verdict in table))


if __name__ == "__main__":
    main()
