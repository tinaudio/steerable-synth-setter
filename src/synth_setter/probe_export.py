"""Pack a run's validation audio probes into a Lance dataset and a zip to listen to.

One row per rendered probe sample: the staged prediction row, both WAV files, their
measured format and level, and the sample's audio metrics. The zip holds plain folders::

    index.csv
    step-<global_step>/<condition>/sample_<row>/
        reference.wav  predicted.wav  params.json  metrics.json

Typical usage::

    python -m synth_setter.probe_export logs/train/.../val_audio_probe samples.lance samples.zip
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import zipfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import lance
import numpy as np
import pandas as pd
import pyarrow as pa
import soundfile as sf

from synth_setter.audio_metrics import METRICS_FILENAME
from synth_setter.predict import SOURCE_ROW_FIELD
from synth_setter.probe import MISMATCHED_DIRNAME, PREDICTIONS_DATASET
from synth_setter.sketch_adherence import AUDIO_DIRNAME, METRICS_DIRNAME, PREDICTIONS_DIRNAME

log = logging.getLogger(__name__)

STEP_FIELD = "step"
CONDITION_FIELD = "condition"
REFERENCE_WAV_FIELD = "reference_wav"
PREDICTED_WAV_FIELD = "predicted_wav"
PARAMS_FIELD = "params_json"
METRIC_PREFIX = "metric_"
INDEX_FILENAME = "index.csv"
OWN_CONDITION = "own_sketch"
SWAPPED_CONDITION = "swapped_sketch"

# Probe sub-directory of each condition, relative to ``step-<n>/``.
_CONDITION_DIRS = {OWN_CONDITION: "", SWAPPED_CONDITION: MISMATCHED_DIRNAME}
_STEP_PREFIX = "step-"
_WAVS = {"reference": "target.wav", "predicted": "pred.wav"}


def _wav_facts(path: Path, side: str) -> dict[str, Any]:
    """Measure one WAV file's format and level.

    :param path: WAV file.
    :param side: ``reference`` or ``predicted``, prefixing every returned key.
    :returns: Sample rate, channels, frames, peak and RMS on a full scale of 1.
    """
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return {
        f"{side}_sample_rate": int(sample_rate),
        f"{side}_channels": int(audio.shape[1]),
        f"{side}_frames": int(audio.shape[0]),
        f"{side}_peak": float(np.abs(audio).max(initial=0.0)),
        f"{side}_rms": float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))),
    }


def _sample_metrics(metrics_dir: Path) -> dict[int, dict[str, float]]:
    """Read the per-sample audio metrics of one probe condition.

    :param metrics_dir: ``metrics/`` directory; may be absent while a probe is in flight.
    :returns: Metric values by sample row; empty when nothing was scored.
    """
    path = metrics_dir / METRICS_FILENAME
    if not path.is_file():
        return {}
    records = pd.read_csv(path).to_dict(orient="records")
    # The first, unnamed column is the sample row; the rest are metric names.
    return {
        int(next(iter(record.values()))): {
            str(name): float(value) for name, value in list(record.items())[1:]
        }
        for record in records
    }


def probe_sample_rows(probe_root: Path) -> Iterator[dict[str, Any]]:
    """Yield one record per rendered sample under ``probe_root``, in step order.

    A staged row without both WAV files (a probe skipped or still rendering) is left out.

    :param probe_root: Directory of ``step-<global_step>/`` probes.
    :yields: Staged prediction columns, WAV bytes and facts, parameters and metrics.
    :ytype: dict[str, Any]
    """
    steps = sorted(
        int(path.name.removeprefix(_STEP_PREFIX)) for path in probe_root.glob(f"{_STEP_PREFIX}*")
    )
    for step in steps:
        for condition, sub_dir in _CONDITION_DIRS.items():
            probe_dir = probe_root / f"{_STEP_PREFIX}{step}" / sub_dir
            staged = probe_dir / PREDICTIONS_DIRNAME / PREDICTIONS_DATASET
            if not staged.is_dir():
                continue
            metrics = _sample_metrics(probe_dir / METRICS_DIRNAME)
            for row in lance.dataset(str(staged)).to_table().to_pylist():
                sample_dir = probe_dir / AUDIO_DIRNAME / f"sample_{row[SOURCE_ROW_FIELD]}"
                wavs = {side: sample_dir / name for side, name in _WAVS.items()}
                if not all(path.is_file() for path in wavs.values()):
                    continue
                record: dict[str, Any] = {STEP_FIELD: step, CONDITION_FIELD: condition, **row}
                for side, path in wavs.items():
                    record[f"{side}_wav"] = path.read_bytes()
                    record.update(_wav_facts(path, side))
                record[PARAMS_FIELD] = pd.read_csv(
                    sample_dir / "params.csv", index_col=0
                ).to_json()
                for name, value in metrics.get(row[SOURCE_ROW_FIELD], {}).items():
                    record[f"{METRIC_PREFIX}{name}"] = value
                yield record


def _sample_folder(record: dict[str, Any]) -> str:
    return (
        f"{_STEP_PREFIX}{record[STEP_FIELD]}/{record[CONDITION_FIELD]}"
        f"/sample_{record[SOURCE_ROW_FIELD]}"
    )


def _write_zip(zip_path: Path, records: list[dict[str, Any]], zip_rows: int | None) -> None:
    """Write the sample folders and their index.

    :param zip_path: Zip file to create.
    :param records: Every exported sample.
    :param zip_rows: Leading rows per step and condition whose audio is zipped; ``None`` is
        all. The index lists every sample either way.
    """
    index = []
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for record in records:
            folder = _sample_folder(record)
            zipped = zip_rows is None or record[SOURCE_ROW_FIELD] < zip_rows
            scalars = {
                key: value
                for key, value in record.items()
                if isinstance(value, (int, float, str)) and key != PARAMS_FIELD
            }
            index.append({"folder": folder if zipped else "", **scalars})
            if not zipped:
                continue
            archive.writestr(f"{folder}/reference.wav", record[REFERENCE_WAV_FIELD])
            archive.writestr(f"{folder}/predicted.wav", record[PREDICTED_WAV_FIELD])
            archive.writestr(f"{folder}/params.json", record[PARAMS_FIELD])
            metrics = {k: v for k, v in scalars.items() if k.startswith(METRIC_PREFIX)}
            archive.writestr(f"{folder}/metrics.json", json.dumps(metrics, indent=2))
        buffer = io.StringIO()
        pd.DataFrame(index).to_csv(buffer, index=False)
        archive.writestr(INDEX_FILENAME, buffer.getvalue())


def export_probe_samples(
    probe_root: Path, dataset_path: Path, zip_path: Path, *, zip_rows: int | None = None
) -> int:
    """Write every rendered probe sample to a Lance dataset and a zip of sample folders.

    :param probe_root: Directory of ``step-<global_step>/`` probes.
    :param dataset_path: Lance dataset to create or overwrite.
    :param zip_path: Zip file to create or overwrite.
    :param zip_rows: Leading rows per step and condition whose audio is zipped; ``None`` is
        all. The dataset always holds every sample.
    :returns: Number of samples exported.
    :raises ValueError: No rendered sample exists under ``probe_root``.
    """
    records = list(probe_sample_rows(probe_root))
    if not records:
        raise ValueError(f"no rendered probe samples under {probe_root}")
    # A sample scored after its neighbours leaves metric columns ragged; pandas fills NaN.
    table = pa.Table.from_pandas(pd.DataFrame(records), preserve_index=False)
    lance.write_dataset(table, str(dataset_path), mode="overwrite")
    _write_zip(zip_path, records, zip_rows)
    log.info("exported %d probe samples to %s and %s", len(records), dataset_path, zip_path)
    return len(records)


def main(argv: Sequence[str] | None = None) -> None:
    """Export the probe directory named on the command line.

    :param argv: Explicit arguments; ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description="Pack validation audio probes to listen to.")
    parser.add_argument("probe_root", type=Path, help="A run's val_audio_probe directory.")
    parser.add_argument("dataset", type=Path, help="Lance dataset to write.")
    parser.add_argument("zip", type=Path, help="Zip of sample folders to write.")
    parser.add_argument(
        "--zip-rows", type=int, default=None, help="Zip only this many leading rows per probe."
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    export_probe_samples(args.probe_root, args.dataset, args.zip, zip_rows=args.zip_rows)


if __name__ == "__main__":
    main()
