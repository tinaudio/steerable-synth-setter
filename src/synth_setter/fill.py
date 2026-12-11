"""Derive ``mel_spec`` and ``sketch`` from audio into a dataset a run can train on live.

Each shard (a fixed contiguous range of rows) commits whole, so a reader only ever sees whole
shards. :func:`write_split` is fed by a row reader: :func:`fill` reads the stored audio of a
source that holds ``param_array`` and ``audio`` only and is never written;
:mod:`synth_setter.generate` renders the audio.

Typical usage::

    synth-setter-fill --source /data/audio --out ~/data/derived
"""

import argparse
import fcntl
import functools
import itertools
import logging
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lance
import librosa
import numpy as np
import pyarrow as pa
import torch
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
    SKETCH_STRUCT_FIELD,
    pool_stored_sketch,
)
from synth_setter.sketch_adherence import (
    extract_sketch_controls_batch,
    mel_hop_length,
    mel_n_fft,
)

log = logging.getLogger(__name__)

SPLITS = ("val", "test", "train")
SOURCE_ROW_FIELD = "source_row"
AUDIO_FIELD = "audio"
MEL_N_MELS = 128
# librosa.power_to_db defaults.
_MEL_AMIN = 1e-10
_MEL_TOP_DB = 80.0
_STORAGE_VERSION = "2.2"
_WORKER_RESTARTS = 3
# Rows per derivation call; bounds each worker's GPU memory.
_DERIVE_ROWS = 8

type RawBatch = dict[str, torch.Tensor]
type SourceBatch = dict[str, np.ndarray]
type ReadRows = Callable[[Sequence[int]], SourceBatch]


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

    Matches ``librosa.power_to_db(librosa.feature.melspectrogram(...), ref=np.max)`` with a
    Hamming window to within 1e-4 dB.

    :param audio: ``(B, channels, samples)`` waveforms.
    :param sample_rate: Audio sample rate in Hz.
    :returns: ``(B, channels, MEL_N_MELS, frames)`` float32 decibels relative to each
        row's maximum over both channels, floored 80 dB below it.
    """
    # float64: float32 drifts from librosa.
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


class StoredAudio:
    """Read ``param_array`` and ``audio`` rows of an audio-only split."""

    def __init__(self, uri: str) -> None:
        """Remember the source; the Lance handle opens lazily in the reading process.

        :param uri: Source Lance dataset.
        """
        self.uri = uri
        self._ds: lance.LanceDataset | None = None

    def __call__(self, indices: Sequence[int]) -> SourceBatch:
        """Fetch one batch of source rows.

        :param indices: Contiguous source row indices.
        :returns: ``param_array`` and float32 ``audio``.
        """
        if self._ds is None:
            self._ds = lance.dataset(self.uri)
        table = self._ds.take(list(indices), columns=["param_array", "audio"])
        return {
            "param_array": table["param_array"].combine_chunks().to_numpy_ndarray().copy(),
            "audio": table["audio"].combine_chunks().to_numpy_ndarray().astype(np.float32),
        }


@dataclass(frozen=True)
class SplitJob:
    """One output split to derive and commit shard by shard.

    .. attribute :: out
        Output dataset root.
    .. attribute :: split
        Split name.
    .. attribute :: total
        Rows the split holds when complete.
    .. attribute :: read
        Returns ``param_array`` and float32 ``(B, channels, samples)`` ``audio`` for a batch
        of row indices; any further key is stored as a column of its own.
    .. attribute :: shard_rows
        Rows per committed fragment; fixed for the life of an output dataset.
    .. attribute :: batch_size
        Rows per worker batch.
    .. attribute :: num_workers
        Worker processes; 0 reads and derives in this process.
    .. attribute :: device
        Torch device the mel and the sketch are derived on.
    .. attribute :: sample_rate
        Sample rate of the audio in Hz.
    .. attribute :: store_audio
        Whether the split also stores ``audio``, as float16.
    .. attribute :: derive_in_workers
        Whether each worker derives, holding its own pitch model on ``device``, or hands its
        audio to this process, which then derives alone.
    """

    out: Path
    split: str
    total: int
    read: ReadRows
    shard_rows: int
    batch_size: int
    num_workers: int
    device: str
    sample_rate: int
    store_audio: bool = False
    derive_in_workers: bool = True


def _derive(raw: RawBatch, job: SplitJob) -> RawBatch:
    """Replace a batch's audio by its ``mel_spec`` and pooled sketch.

    :param raw: Batch read by :class:`_Rows`, holding float32 ``audio``.
    :param job: Split being written.
    :returns: The batch with ``mel_spec`` and ``sketch``, and float16 ``audio`` when stored.
    :raises ValueError: A derived value is non-finite or outside its stored range.
    """
    audio = raw.pop(AUDIO_FIELD)
    mels, sketches = [], []
    for start in range(0, len(audio), _DERIVE_ROWS):
        chunk = audio[start : start + _DERIVE_ROWS].to(job.device)
        mels.append(make_spectrogram(chunk, job.sample_rate).cpu())
        controls = extract_sketch_controls_batch(chunk, job.sample_rate)
        sketches.append(pool_stored_sketch(controls).cpu())
    mel, sketch = torch.cat(mels), torch.cat(sketches)
    tracks, pitch = sketch[:, : SKETCH_PITCH_SLICE.start], sketch[:, SKETCH_PITCH_SLICE]
    if not bool(torch.isfinite(mel).all() and torch.isfinite(sketch).all()):
        raise ValueError("derived mel_spec or sketch contains non-finite values")
    if tracks.abs().max() > 1.0 or pitch.min() < 0.0 or pitch.max() > 1.0:
        raise ValueError("derived sketch is outside its stored range")
    stored = {AUDIO_FIELD: audio.to(torch.float16)} if job.store_audio else {}
    return raw | {"mel_spec": mel, SKETCH_STRUCT_FIELD: sketch} | stored


class _Rows(Dataset[RawBatch]):
    """Read rows, and derive their stored columns when the job derives in its workers."""

    def __init__(self, job: SplitJob) -> None:
        """Remember the job; its reader opens what it needs in the reading process.

        :param job: Split being written.
        """
        self.job = job

    def __getitems__(self, indices: Sequence[int]) -> RawBatch:
        """Fetch one whole batch of rows.

        :param indices: Contiguous row indices.
        :returns: ``source_row`` and the reader's columns, derived or still holding ``audio``;
            tensors, because workers hand those over in shared memory.
        """
        source = {
            name: torch.from_numpy(values) for name, values in self.job.read(indices).items()
        }
        raw = {SOURCE_ROW_FIELD: torch.tensor(list(indices), dtype=torch.int64)} | source
        return _derive(raw, self.job) if self.job.derive_in_workers else raw


def _identity(batch: RawBatch) -> RawBatch:
    """Pass a pre-collated batch through; a lambda would not pickle into spawned workers.

    :param batch: Batch built by :meth:`_Rows.__getitems__`.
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
    """Pack ``(B, *shape)`` values as a fixed-shape tensor column of their own dtype.

    :param values: Row-leading tensor.
    :returns: Arrow tensor array.
    """
    return pa.FixedShapeTensorArray.from_numpy_ndarray(np.ascontiguousarray(values.numpy()))


def _fixed_list(values: torch.Tensor) -> pa.Array:
    """Pack ``(B, width)`` values as a float32 fixed-size-list column.

    :param values: Row-leading matrix.
    :returns: Arrow fixed-size-list array.
    """
    flat = np.ascontiguousarray(values.numpy(), dtype=np.float32).reshape(-1)
    return pa.FixedSizeListArray.from_arrays(pa.array(flat), values.shape[1])


def _record_batch(raw: RawBatch) -> pa.RecordBatch:
    """Assemble one derived batch into the stored column layout.

    :param raw: Derived batch.
    :returns: ``param_array``, ``mel_spec``, ``sketch``, ``audio`` when stored, then
        ``source_row`` and the reader's further columns.
    """
    sketch = raw[SKETCH_STRUCT_FIELD]
    columns = {
        "param_array": _tensor(raw["param_array"].float()),
        "mel_spec": _tensor(raw["mel_spec"].float()),
        SKETCH_STRUCT_FIELD: pa.StructArray.from_arrays(
            [
                _fixed_list(sketch[:, SKETCH_LOUDNESS_ROW]),
                _fixed_list(sketch[:, SKETCH_CENTROID_ROW]),
                _tensor(sketch[:, SKETCH_PITCH_SLICE].float()),
            ],
            names=[SKETCH_LOUDNESS_CHILD, SKETCH_CENTROID_CHILD, SKETCH_PITCH_CHILD],
        ),
    }
    if AUDIO_FIELD in raw:
        columns[AUDIO_FIELD] = _tensor(raw[AUDIO_FIELD])
    columns |= {
        name: pa.array(values.numpy()) for name, values in raw.items() if name not in columns
    }
    schema = pa.schema([pa.field(k, v.type, nullable=False) for k, v in columns.items()])
    return pa.record_batch(list(columns.values()), schema=schema)


@contextmanager
def split_lock(out: Path, split: str) -> Iterator[None]:
    """Hold the one-writer lock of one output split.

    :param out: Output dataset root.
    :param split: Split name. :yields: Control while the lock is held. :ytype: None
    :raises RuntimeError: Another fill or generate run already holds the split.
    """
    with (out / f".fill-{split}.lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another run is writing {split} under {out}") from None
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


def _loader(job: SplitJob, shards: list[range]) -> DataLoader:
    """Build the loader over the pending shards; no batch crosses a shard boundary.

    :param job: Split being written.
    :param shards: Pending row ranges, in order.
    :returns: Loader yielding one :data:`RawBatch` per batch of rows.
    """
    batches = [
        list(shard[start : start + job.batch_size])
        for shard in shards
        for start in range(0, len(shard), job.batch_size)
    ]
    common: dict[str, Any] = {"batch_sampler": batches, "collate_fn": _identity}
    if job.num_workers == 0:
        return DataLoader(_Rows(job), **common)
    # Spawn context: Lance datasets are not fork-safe.
    return DataLoader(
        _Rows(job),
        num_workers=job.num_workers,
        multiprocessing_context="spawn",
        worker_init_fn=_single_thread_worker,
        prefetch_factor=2,
        **common,
    )


def _write_shards(job: SplitJob, shards: list[range], done_rows: int) -> None:
    """Write and commit each pending shard in order from one worker pool.

    :param job: Split being written.
    :param shards: Pending row ranges, in order.
    :param done_rows: Rows the split held before this call, for progress reporting.
    """
    uri = job.out / f"{job.split}.lance"
    batches = iter(_loader(job, shards))
    started = time.monotonic()
    written = 0
    for shard in shards:
        num_batches = -(-len(shard) // job.batch_size)
        derived = (
            raw if job.derive_in_workers else _derive(raw, job)
            for raw in itertools.islice(batches, num_batches)
        )
        records = (_record_batch(raw) for raw in derived)
        first = next(records)
        reader = pa.RecordBatchReader.from_batches(first.schema, itertools.chain([first], records))
        fragments = write_fragments(
            reader,
            str(uri),
            max_rows_per_file=job.shard_rows,
            data_storage_version=_STORAGE_VERSION,
        )
        _commit(uri, list(fragments), first.schema)
        written += len(shard)
        rate = written / (time.monotonic() - started)
        log.info(
            f"split={job.split} shard_start={shard.start} "
            f"rows_committed={done_rows + written} rate={rate:.1f} rows/s"
        )


def write_split(job: SplitJob) -> int:
    """Derive and commit every shard of the first ``job.total`` rows the split lacks.

    :param job: Split to write.
    :returns: Rows the output split holds afterwards.
    :raises RuntimeError: Workers kept dying after the allowed restarts.
    """
    uri = job.out / f"{job.split}.lance"
    with split_lock(job.out, job.split):
        for attempt in range(_WORKER_RESTARTS + 1):
            # A shard commits whole, so holding its first row means holding all of it.
            done = set(committed_rows(uri).tolist())
            shards = [
                range(start, min(start + job.shard_rows, job.total))
                for start in range(0, job.total, job.shard_rows)
                if start not in done
            ]
            if not shards:
                return len(done)
            log.info(
                f"split={job.split} rows_committed={len(done)}/{job.total} "
                f"shards_left={len(shards)}"
            )
            try:
                _write_shards(job, shards, len(done))
            except RuntimeError as err:
                # A dead DataLoader worker surfaces as RuntimeError; resume from the commits.
                if "DataLoader worker" not in str(err) or attempt == _WORKER_RESTARTS:
                    raise
                log.warning(f"split={job.split} worker died ({err}); restarting the pool")
        return len(committed_rows(uri))


def fill_split(cfg: FillConfig, split: str) -> int:
    """Fill every source shard the output split does not hold yet.

    :param cfg: Filler settings.
    :param split: Split to fill.
    :returns: Rows the output split holds afterwards.
    """
    source = str(cfg.source / f"{split}.lance")
    return write_split(
        SplitJob(
            out=cfg.out,
            split=split,
            total=lance.dataset(source).count_rows(),
            read=StoredAudio(source),
            shard_rows=cfg.shard_rows,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            device=cfg.device,
            sample_rate=cfg.sample_rate,
        )
    )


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
