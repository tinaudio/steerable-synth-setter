"""Derive ``mel_spec`` and ``sketch`` from stored audio into a dataset a run can train on live.

The source dataset holds ``param_array`` and ``audio`` only. DataLoader workers read source
rows and derive both columns on the configured device; the
filler process commits one Lance fragment per shard (a fixed contiguous range of source rows), so a reader only
ever sees whole shards. The source is opened read-only and never written.

Typical usage::

    synth-setter-fill --source /data/surge-simple-audio --out ~/data/surge-simple-derived
"""

import argparse
import fcntl
import functools
import itertools
import logging
import shutil
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import lance
import librosa
import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from lance.fragment import write_fragments
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Dataset

from synth_setter.sketch import (
    SKETCH_CENTROID_CHILD,
    SKETCH_CENTROID_ROW,
    SKETCH_LOUDNESS_CHILD,
    SKETCH_LOUDNESS_ROW,
    SKETCH_PITCH_CHILD,
    SKETCH_PITCH_SLICE,
    SKETCH_STORAGE_FRAMES,
    SKETCH_STRUCT_FIELD,
)
from synth_setter.sketch_adherence import (
    extract_sketch_controls_batch,
    mel_hop_length,
    mel_n_fft,
)

log = logging.getLogger(__name__)

SPLITS = ("val", "test", "train")
SOURCE_ROW_FIELD = "source_row"
MEL_N_MELS = 128
# librosa.power_to_db defaults.
_MEL_AMIN = 1e-10
_MEL_TOP_DB = 80.0
_STORAGE_VERSION = "2.2"
_WORKER_RESTARTS = 3
# Rows per derivation call: bounds each worker's GPU memory (about 11 GB at 64 rows).
_DERIVE_ROWS = 8

type RawBatch = dict[str, torch.Tensor]


class FillConfig(BaseModel):
    """Validated filler settings.

    .. attribute :: model_config
        Strict immutable Pydantic model configuration.
    .. attribute :: source
        Dataset root holding ``<split>.lance`` with ``param_array`` and ``audio``.
    .. attribute :: out
        Dataset root to create or resume; must differ from ``source``.
    .. attribute :: splits
        Splits to fill, in order. Validation and test go first so a run can start early.
    .. attribute :: shard_rows
        Source rows per committed fragment; fixed for the life of an output dataset.
    .. attribute :: batch_size
        Rows per worker batch.
    .. attribute :: num_workers
        Worker processes, each holding its own pitch model; 0 derives in the filler process.
    .. attribute :: device
        Torch device the mel and the sketch are derived on.
    .. attribute :: sample_rate
        Sample rate of the stored audio in Hz.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    source: Path
    out: Path
    splits: tuple[str, ...] = SPLITS
    shard_rows: PositiveInt = 10_000
    batch_size: PositiveInt = 64
    num_workers: NonNegativeInt = 12
    device: str = "cuda"
    sample_rate: PositiveInt = 44_100


@functools.cache
def _mel_basis(sample_rate: int) -> np.ndarray:
    """Return librosa's Slaney mel filterbank for the stored mel grid.

    :param sample_rate: Audio sample rate in Hz.
    :returns: ``(MEL_N_MELS, n_fft // 2 + 1)`` filter weights.
    """
    return librosa.filters.mel(sr=sample_rate, n_fft=mel_n_fft(sample_rate), n_mels=MEL_N_MELS)


def make_spectrogram(audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Compute the log-mel spectrogram stored as ``mel_spec``, on the audio's device.

    Reproduces ``librosa.power_to_db(librosa.feature.melspectrogram(...), ref=np.max)`` with
    a Hamming window, as the stored datasets were built, to within 1e-4 dB.

    :param audio: ``(B, channels, samples)`` waveforms.
    :param sample_rate: Audio sample rate in Hz.
    :returns: ``(B, channels, MEL_N_MELS, frames)`` float32 decibels relative to each
        row's maximum over both channels, floored 80 dB below it.
    """
    # float64: in float32 the result drifts up to 7e-3 dB from librosa.
    audio = audio.to(torch.float64)
    rows, channels, samples = audio.shape
    n_fft = mel_n_fft(sample_rate)
    spectrum = torch.stft(
        audio.reshape(rows * channels, samples),
        n_fft=n_fft,
        hop_length=mel_hop_length(sample_rate),
        window=torch.hamming_window(n_fft, dtype=audio.dtype, device=audio.device),
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    basis = torch.from_numpy(_mel_basis(sample_rate)).to(audio)
    mel = (basis @ spectrum.abs().square()).reshape(rows, channels, MEL_N_MELS, -1)
    peak = mel.amax(dim=(1, 2, 3), keepdim=True)
    db = 10.0 * (torch.log10(mel.clamp_min(_MEL_AMIN)) - torch.log10(peak.clamp_min(_MEL_AMIN)))
    return torch.maximum(db, db.amax(dim=(1, 2, 3), keepdim=True) - _MEL_TOP_DB).float()


def pool_stored_sketch(controls: torch.Tensor) -> torch.Tensor:
    """Pool extracted controls onto the storage grid as the existing datasets were pooled.

    Stored sketches average the scalar tracks and maximum-pool pitch (``avgmax32``), which
    is not :func:`synth_setter.sketch.pool_sketch_controls`: that one averages pitch too.

    :param controls: ``(B, NUM_SKETCH_CONTROLS, frames)`` extracted controls.
    :returns: ``(B, NUM_SKETCH_CONTROLS, SKETCH_STORAGE_FRAMES)`` stored controls.
    """
    tracks = F.adaptive_avg_pool1d(controls[:, : SKETCH_PITCH_SLICE.start], SKETCH_STORAGE_FRAMES)
    pitch = F.adaptive_max_pool1d(controls[:, SKETCH_PITCH_SLICE], SKETCH_STORAGE_FRAMES)
    return torch.cat((tracks, pitch), dim=1)


class _SourceRows(Dataset[RawBatch]):
    """Read source rows and derive their stored columns, one whole batch per call."""

    def __init__(self, uri: str, sample_rate: int, device: str) -> None:
        """Remember the source; the Lance handle opens lazily in the reading process.

        :param uri: Source Lance dataset.
        :param sample_rate: Sample rate of the stored audio in Hz.
        :param device: Torch device the mel and the sketch are derived on.
        """
        self.uri = uri
        self.sample_rate = sample_rate
        self.device = device
        self._ds: lance.LanceDataset | None = None

    def __getitems__(self, indices: Sequence[int]) -> RawBatch:
        """Fetch one batch of source rows and derive ``mel_spec`` and the pooled sketch.

        :param indices: Contiguous source row indices.
        :returns: ``source_row``, ``param_array``, ``mel_spec`` and ``sketch`` tensors;
            tensors, because workers hand those over in shared memory.
        :raises ValueError: A derived value is non-finite or outside its stored range.
        """
        if self._ds is None:
            self._ds = lance.dataset(self.uri)
        table = self._ds.take(list(indices), columns=["param_array", "audio"])
        audio = table["audio"].combine_chunks().to_numpy_ndarray().astype(np.float32)
        mels, sketches = [], []
        for start in range(0, len(audio), _DERIVE_ROWS):
            chunk = torch.from_numpy(audio[start : start + _DERIVE_ROWS]).to(self.device)
            mels.append(make_spectrogram(chunk, self.sample_rate).cpu())
            controls = extract_sketch_controls_batch(chunk, self.sample_rate)
            sketches.append(pool_stored_sketch(controls).cpu())
        mel, sketch = torch.cat(mels), torch.cat(sketches)
        tracks, pitch = sketch[:, : SKETCH_PITCH_SLICE.start], sketch[:, SKETCH_PITCH_SLICE]
        if not bool(torch.isfinite(mel).all() and torch.isfinite(sketch).all()):
            raise ValueError("derived mel_spec or sketch contains non-finite values")
        if tracks.abs().max() > 1.0 or pitch.min() < 0.0 or pitch.max() > 1.0:
            raise ValueError("derived sketch is outside its stored range")
        params = table["param_array"].combine_chunks().to_numpy_ndarray()
        return {
            SOURCE_ROW_FIELD: torch.tensor(list(indices), dtype=torch.int64),
            "param_array": torch.from_numpy(params.copy()),
            "mel_spec": mel,
            SKETCH_STRUCT_FIELD: sketch,
        }


def _identity(batch: RawBatch) -> RawBatch:
    """Pass a pre-collated batch through; a lambda would not pickle into spawned workers.

    :param batch: Batch built by :meth:`_SourceRows.__getitems__`.
    :returns: The same batch.
    """
    return batch


def _single_thread_worker(worker_id: int) -> None:
    """Keep each worker on one core so the pool, not BLAS, sets the parallelism.

    :param worker_id: DataLoader worker index.
    """
    del worker_id
    torch.set_num_threads(1)
    threadpool_limits(limits=1)


def _tensor(values: torch.Tensor) -> pa.Array:
    """Pack ``(B, *shape)`` values as a float32 fixed-shape tensor column.

    :param values: Row-leading tensor.
    :returns: Arrow tensor array.
    """
    return pa.FixedShapeTensorArray.from_numpy_ndarray(
        np.ascontiguousarray(values.numpy(), dtype=np.float32)
    )


def _fixed_list(values: torch.Tensor) -> pa.Array:
    """Pack ``(B, width)`` values as a float32 fixed-size-list column.

    :param values: Row-leading matrix.
    :returns: Arrow fixed-size-list array.
    """
    flat = np.ascontiguousarray(values.numpy(), dtype=np.float32).reshape(-1)
    return pa.FixedSizeListArray.from_arrays(pa.array(flat), values.shape[1])


def _record_batch(raw: RawBatch) -> pa.RecordBatch:
    """Assemble one derived batch into the stored column layout.

    :param raw: Batch built by :meth:`_SourceRows.__getitems__`.
    :returns: ``param_array``, ``mel_spec``, ``sketch`` and ``source_row`` rows.
    """
    sketch = raw[SKETCH_STRUCT_FIELD]
    columns = {
        "param_array": _tensor(raw["param_array"]),
        "mel_spec": _tensor(raw["mel_spec"]),
        SKETCH_STRUCT_FIELD: pa.StructArray.from_arrays(
            [
                _fixed_list(sketch[:, SKETCH_LOUDNESS_ROW]),
                _fixed_list(sketch[:, SKETCH_CENTROID_ROW]),
                _tensor(sketch[:, SKETCH_PITCH_SLICE]),
            ],
            names=[SKETCH_LOUDNESS_CHILD, SKETCH_CENTROID_CHILD, SKETCH_PITCH_CHILD],
        ),
        SOURCE_ROW_FIELD: pa.array(raw[SOURCE_ROW_FIELD].numpy()),
    }
    schema = pa.schema([pa.field(k, v.type, nullable=False) for k, v in columns.items()])
    return pa.record_batch(list(columns.values()), schema=schema)


@contextmanager
def split_lock(out: Path, split: str) -> Iterator[None]:
    """Hold the one-writer lock of one output split.

    :param out: Output dataset root.
    :param split: Split name. :yields: Control while the lock is held. :ytype: None
    :raises RuntimeError: Another filler already holds the split.
    """
    with (out / f".fill-{split}.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another filler is writing {split} under {out}") from None
        yield


def committed_rows(uri: Path) -> np.ndarray:
    """Return the source rows an output split already holds.

    :param uri: Output Lance dataset, which may not exist yet.
    :returns: Committed ``source_row`` values, unordered.
    """
    if not uri.exists():
        return np.empty(0, dtype=np.int64)
    return (
        lance.dataset(str(uri)).to_table(columns=[SOURCE_ROW_FIELD])[SOURCE_ROW_FIELD].to_numpy()
    )


def _commit(uri: Path, fragments: list[Any], schema: pa.Schema) -> None:
    """Publish one shard's fragments as a new dataset version.

    :param uri: Output Lance dataset.
    :param fragments: Fragment metadata from ``write_fragments``.
    :param schema: Schema of the written rows.
    """
    if uri.exists() and (uri / "_versions").exists():
        dataset = lance.dataset(str(uri))
        operation = lance.LanceOperation.Append(fragments)
        lance.LanceDataset.commit(dataset, operation, read_version=dataset.version)
    else:
        lance.LanceDataset.commit(str(uri), lance.LanceOperation.Overwrite(schema, fragments))


def _loader(cfg: FillConfig, split: str, shards: list[range]) -> DataLoader:
    """Build the loader over the pending shards; no batch crosses a shard boundary.

    :param cfg: Filler settings.
    :param split: Split being filled.
    :param shards: Pending source row ranges, in order.
    :returns: Loader yielding one :data:`RawBatch` per batch of source rows.
    """
    batches = [
        list(shard[start : start + cfg.batch_size])
        for shard in shards
        for start in range(0, len(shard), cfg.batch_size)
    ]
    dataset = _SourceRows(str(cfg.source / f"{split}.lance"), cfg.sample_rate, cfg.device)
    common: dict[str, Any] = {"batch_sampler": batches, "collate_fn": _identity}
    if cfg.num_workers == 0:
        return DataLoader(dataset, **common)
    # Spawn context: Lance datasets are not fork-safe.
    return DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        multiprocessing_context="spawn",
        worker_init_fn=_single_thread_worker,
        prefetch_factor=2,
        **common,
    )


def _fill_shards(cfg: FillConfig, split: str, shards: list[range], done_rows: int) -> None:
    """Write and commit each pending shard in order from one worker pool.

    :param cfg: Filler settings.
    :param split: Split being filled.
    :param shards: Pending source row ranges, in order.
    :param done_rows: Rows the split held before this call, for progress reporting.
    """
    uri = cfg.out / f"{split}.lance"
    batches = iter(_loader(cfg, split, shards))
    started = time.monotonic()
    filled = 0
    for shard in shards:
        num_batches = -(-len(shard) // cfg.batch_size)
        records = (_record_batch(raw) for raw in itertools.islice(batches, num_batches))
        first = next(records)
        reader = pa.RecordBatchReader.from_batches(first.schema, itertools.chain([first], records))
        fragments = write_fragments(
            reader,
            str(uri),
            max_rows_per_file=cfg.shard_rows,
            data_storage_version=_STORAGE_VERSION,
        )
        _commit(uri, list(fragments), first.schema)
        filled += len(shard)
        rate = filled / (time.monotonic() - started)
        log.info(
            f"split={split} shard_start={shard.start} rows_committed={done_rows + filled} "
            f"rate={rate:.1f} rows/s"
        )


def fill_split(cfg: FillConfig, split: str) -> int:
    """Fill every source shard the output split does not hold yet.

    :param cfg: Filler settings.
    :param split: Split to fill.
    :returns: Rows the output split holds afterwards.
    :raises RuntimeError: Workers kept dying after the allowed restarts.
    """
    total = lance.dataset(str(cfg.source / f"{split}.lance")).count_rows()
    uri = cfg.out / f"{split}.lance"
    with split_lock(cfg.out, split):
        for attempt in range(_WORKER_RESTARTS + 1):
            # A shard commits whole, so holding its first row means holding all of it.
            done = set(committed_rows(uri).tolist())
            shards = [
                range(start, min(start + cfg.shard_rows, total))
                for start in range(0, total, cfg.shard_rows)
                if start not in done
            ]
            if not shards:
                return len(done)
            log.info(f"split={split} rows_committed={len(done)}/{total} shards_left={len(shards)}")
            try:
                _fill_shards(cfg, split, shards, len(done))
            except RuntimeError as err:
                # A dead DataLoader worker surfaces as RuntimeError; resume from the commits.
                if "DataLoader worker" not in str(err) or attempt == _WORKER_RESTARTS:
                    raise
                log.warning(f"split={split} worker died ({err}); restarting the pool")
        return len(committed_rows(uri))


def fill(cfg: FillConfig) -> dict[str, int]:
    """Fill the configured splits in order and copy the source mel statistics.

    :param cfg: Filler settings.
    :returns: Rows held per filled split.
    :raises ValueError: The output root is the source root.
    """
    if cfg.out.resolve() == cfg.source.resolve():
        raise ValueError("the output root must differ from the source root")
    cfg.out.mkdir(parents=True, exist_ok=True)
    # The source statistics, so a run normalises exactly as runs on the source did.
    if not (cfg.out / "stats.npz").exists():
        shutil.copyfile(cfg.source / "stats.npz", cfg.out / "stats.npz")
    return {split: fill_split(cfg, split) for split in cfg.splits}


def main(argv: Sequence[str] | None = None) -> None:
    """Run the filler from the command line.

    :param argv: Arguments; defaults to ``sys.argv``.
    """
    defaults = FillConfig.model_fields
    parser = argparse.ArgumentParser(description="Derive mel_spec and sketch from stored audio.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    for name in ("shard_rows", "batch_size", "num_workers", "sample_rate"):
        flag = f"--{name.replace('_', '-')}"
        parser.add_argument(flag, type=int, default=defaults[name].default)
    parser.add_argument("--device", default=defaults["device"].default)
    args = vars(parser.parse_args(argv))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fill(FillConfig(**{**args, "splits": tuple(args["splits"])}))


if __name__ == "__main__":
    main()
