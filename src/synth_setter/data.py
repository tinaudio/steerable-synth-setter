"""The batch contract: Lance rows in, model-ready tensors out.

The dataset is assumed present on disk as ``<dataset_root>/{train,val,test}.lance`` plus
``<dataset_root>/stats.npz`` (mel ``mean`` and ``std``). Stored columns:

- ``param_array``  ``(92,)`` synth parameters in ``[0, 1]``
- ``mel_spec``     ``(2, 128, 401)`` log-mel spectrogram
- ``sketch``       struct of ``loudness (32,)``, ``centroid (32,)``, ``pitch (384, 32)``
- ``audio``        ``(2, 176400)`` waveform, read only for prediction

Each batch the model sees is a dict::

    mel          (B, 2, 128, 401)  standardised with stats.npz
    params       (B, 92)           rescaled to [-1, 1]
    noise        (B, 92)           the flow's x0, drawn HERE, not in the model
    sketch_ctrl  (B, 386 | 514, 32) or None
    audio        (B, 2, 176400) or None

Two things happen in the loader that a reader would otherwise look for in the model:

- **Noise and OT coupling.** The noise is drawn per batch from a per-worker generator and,
  on the training split only, Hungarian-matched to the parameters (minibatch optimal
  transport). So ``num_workers`` is part of the seed.
- **The sketch-mel group reads no extra column.** It is the stored mel, standardised with
  the same statistics as the encoder input, channel-averaged, and mean-pooled to the sketch
  frame grid.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import lance
import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from lance.torch.data import SafeLanceDataset, get_safe_loader
from lightning import LightningDataModule
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from synth_setter.sketch import (
    MEL_SKETCH_CONTROLS,
    MEL_SKETCH_GROUP,
    NUM_SKETCH_TRACK_ROWS,
    SKETCH_CENTROID_CHILD,
    SKETCH_CTRL_FIELD,
    SKETCH_LOUDNESS_CHILD,
    SKETCH_PITCH_BINS,
    SKETCH_PITCH_CHILD,
    SKETCH_PITCH_SLICE,
    SketchControlProfile,
    SketchControls,
    SketchControlSpec,
    resolve_sketch_controls,
    sketch_control_layout,
)

log = logging.getLogger(__name__)

_SEED_BOUND = torch.iinfo(torch.int64).max
_LIVE_TRAIN_RECORD = "live_train_epochs.jsonl"
_SHARD_SUFFIX = ".lance"

type ModelBatch = dict[str, torch.Tensor | None]


# --------------------------------------------------------------------------------------
# Lance -> tensors
# --------------------------------------------------------------------------------------


def _column_to_tensor(array: pa.Array | pa.ChunkedArray, name: str) -> torch.Tensor:
    """Convert one Arrow column to a writable tensor, keeping tensor inner shapes.

    :param array: Column values for one batch.
    :param name: Column name, for error messages.
    :returns: ``(rows, *inner_shape)`` tensor owning its memory.
    :raises TypeError: The column type has no tensor representation.
    :raises ValueError: The column contains nulls.
    """
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    if array.null_count:
        raise ValueError(f"column {name!r} contains nulls; expected nullable=False data")
    if isinstance(array.type, pa.FixedShapeTensorType):
        values = array.to_numpy_ndarray()
    elif pa.types.is_fixed_size_list(array.type):
        values = array.flatten().to_numpy().reshape(len(array), array.type.list_size)
    else:
        raise TypeError(f"column {name!r} type {array.type} has no tensor representation")
    # Arrow buffers are read-only; torch.from_numpy over a read-only view is
    # undefined behavior on write, so copy unless numpy already owns the memory.
    return torch.from_numpy(values if values.flags.writeable else values.copy())


def _expand_column(
    array: pa.Array | pa.ChunkedArray, name: str, out: dict[str, torch.Tensor]
) -> None:
    """Convert one column into ``out``, flattening struct children to dotted keys.

    :param array: Column values for one batch.
    :param name: Column name; struct children append ``.child``.
    :param out: Destination mapping receiving one tensor per leaf column.
    """
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    if pa.types.is_struct(array.type):
        struct = cast(pa.StructArray, array)
        for index, field in enumerate(struct.type):
            _expand_column(struct.field(index), f"{name}.{field.name}", out)
        return
    out[name] = _column_to_tensor(array, name)


class LanceMapDataset(SafeLanceDataset):
    """Map-style dataset yielding dict-of-tensor batches from a Lance dataset.

    Inherits ``SafeLanceDataset``'s worker-safe lazy open (each spawned worker
    reopens its own handle) and swaps the ``to_pylist`` decode for a direct
    Arrow-to-tensor conversion that keeps schema tensor shapes and dtypes.
    """

    def __init__(
        self, uri: str | Path, *, columns: Sequence[str], version: int | None = None
    ) -> None:
        """Open the dataset lazily for map-style access.

        :param uri: Dataset directory.
        :param columns: Columns each item carries.
        :param version: Dataset version every process reads; ``None`` reads the latest.
        """
        super().__init__(str(uri), dataset_options={} if version is None else {"version": version})
        self._columns = list(columns)
        self._opening_pid: int | None = None

    def __getitems__(self, indices: Sequence[int]) -> dict[str, torch.Tensor]:
        """Fetch a batch of rows in one ``take`` call, already collated.

        Returns the whole batch as one column dict rather than a list of per-row samples:
        splitting rows out only for ``default_collate`` to re-stack them would copy every
        column.

        :param indices: Row indices, in the order the batch should carry them.
        :returns: One ``(len(indices), *inner_shape)`` tensor per column.
        """
        current_pid = os.getpid()
        if self._ds is None or self._opening_pid != current_pid:
            # Forked workers must reopen rather than reuse an inherited Lance handle.
            self._ds = lance.dataset(self.uri, **self.dataset_options)
            self._opening_pid = current_pid
        table = self._ds.take(list(indices), columns=self._columns)
        tensors: dict[str, torch.Tensor] = {}
        for name in table.column_names:
            _expand_column(table[name], name, tensors)
        return tensors

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Fetch one row as a dict of per-row tensors.

        :param idx: Row index.
        :returns: One ``(*inner_shape,)`` tensor per column.
        """
        return {name: rows[0] for name, rows in self.__getitems__([idx]).items()}


# --------------------------------------------------------------------------------------
# Stored columns -> model batch
# --------------------------------------------------------------------------------------


def load_dataset_statistics(dataset_root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate the mel statistics stored in the dataset root.

    :param dataset_root: Directory containing ``stats.npz``.
    :returns: Broadcasting ``(mean, std)`` arrays.
    :raises FileNotFoundError: If ``stats.npz`` is missing.
    :raises ValueError: If values are non-finite or standard deviations are not positive.
    """
    stats_file = Path(dataset_root) / "stats.npz"
    if not stats_file.exists():
        raise FileNotFoundError(f"Could not find statistics file {stats_file}.")
    with np.load(stats_file) as stats:
        mean = stats["mean"]
        std = stats["std"]
    if not np.isfinite(mean).all():
        raise ValueError("mean must contain only finite values")
    if not np.isfinite(std).all():
        raise ValueError("std must contain only finite values")
    if np.any(std <= 0):
        raise ValueError("std values must be positive")
    return mean, std


def _hungarian_match(noise: torch.Tensor, params: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Pair each noise row with a parameter row by minimum total Euclidean distance.

    Minibatch optimal-transport coupling: straighter noise-to-data paths than random pairing.

    :param noise: ``(batch, params)`` noise rows.
    :param params: ``(batch, params)`` target rows.
    :returns: Row indices into ``noise`` and the matched row indices into ``params``.
    """
    cost = torch.cdist(noise, params).numpy()
    with threadpool_limits(limits=1):
        return linear_sum_assignment(cost)


def _mel_sketch_group(
    mel: np.ndarray, mean: np.ndarray, std: np.ndarray, frames: int
) -> np.ndarray:
    """Derive the ``mel`` sketch group from stored mel rows.

    The mel is standardised exactly as the AST input is (same statistics), averaged over
    channels, and mean-pooled onto the sketch grid, so the group is in the model's own mel units.

    :param mel: ``(B, channels, MEL_SKETCH_CONTROLS, mel frames)`` stored mel rows.
    :param mean: Mel mean to subtract.
    :param std: Mel standard deviation to divide by.
    :param frames: Frame count of the sketch struct children.
    :returns: ``(B, MEL_SKETCH_CONTROLS, frames)`` float32 block.
    """
    mel = (mel - mean) / std
    # float32 so a float64 statistics file cannot upcast the whole control stack.
    downmix = mel.mean(axis=1).astype(np.float32, copy=False)
    if downmix.shape[-1] == frames:
        return downmix
    return F.adaptive_avg_pool1d(torch.from_numpy(downmix), frames).numpy()


def _validation_error(raw: dict[str, np.ndarray]) -> str | None:
    """Return the first stored-value contract violation, if any.

    :param raw: Stored columns, plus the stacked ``sketch_ctrl`` when configured.
    :returns: Validation message, or ``None`` when every stored value is valid.
    """
    for column in ("param_array", "mel_spec", SKETCH_CTRL_FIELD, "audio"):
        array = raw.get(column)
        if array is not None and not np.isfinite(array).all():
            return f"{column} contains non-finite values"
    params = raw["param_array"]
    if np.any((params < 0) | (params > 1)):
        return "param_array values must be within [0, 1]"
    audio = raw.get("audio")
    if audio is not None and np.any((audio < -1) | (audio > 1)):
        return "audio values must be within [-1, 1]"
    sketch = raw.get(SKETCH_CTRL_FIELD)
    if sketch is None:
        return None
    tracks = sketch[:, :NUM_SKETCH_TRACK_ROWS]
    if np.any((tracks < -1) | (tracks > 1)):
        return "sketch_ctrl loudness/centroid values must be within [-1, 1]"
    pitch = sketch[:, SKETCH_PITCH_SLICE]
    if np.any((pitch < 0) | (pitch > 1)):
        return "sketch_ctrl pitch activations must be within [0, 1]"
    return None


def prepare_batch(
    raw: dict[str, np.ndarray],
    *,
    mean: np.ndarray,
    std: np.ndarray,
    ot: bool,
    generator: torch.Generator,
    sketch_pitch_zero_threshold: float | None = None,
) -> ModelBatch:
    """Turn one batch of stored columns into model-ready tensors.

    :param raw: Stored columns ``param_array``, ``mel_spec``, optional ``audio``, and the
        stacked ``sketch_ctrl`` when a sketch is configured.
    :param mean: Mel mean to subtract.
    :param std: Mel standard deviation.
    :param ot: Whether to Hungarian-match noise to parameters.
    :param generator: RNG for the noise draw.
    :param sketch_pitch_zero_threshold: Zero-bin ``sketch_ctrl`` pitch activations below
        this value, or ``None`` to skip.
    :returns: Model batch with float32 contiguous tensors and ``None`` for unread modalities.
    :raises ValueError: If stored or transformed values violate the numeric contract.
    """
    validation_error = _validation_error(raw)
    if validation_error is not None:
        raise ValueError(validation_error)

    audio_raw = raw.get("audio")
    audio = torch.from_numpy(audio_raw).to(dtype=torch.float32) if audio_raw is not None else None

    mel_raw = raw["mel_spec"]
    with np.errstate(over="ignore", invalid="ignore"):
        mel_raw = (mel_raw - mean) / std
    if not np.isfinite(mel_raw).all():
        raise ValueError("mel_spec normalization produced non-finite values")
    mel = torch.from_numpy(mel_raw).to(dtype=torch.float32)
    if not torch.isfinite(mel).all():
        raise ValueError("mel_spec float32 conversion produced non-finite values")

    sketch_raw = raw.get(SKETCH_CTRL_FIELD)
    if sketch_raw is not None:
        sketch = torch.from_numpy(sketch_raw).to(dtype=torch.float32)
        if sketch_pitch_zero_threshold is not None:
            # Clone: from_numpy shares storage, and binning must not mutate the
            # caller's stored batch.
            sketch = sketch.clone()
            pitch = sketch[:, SKETCH_PITCH_SLICE]
            sketch[:, SKETCH_PITCH_SLICE] = pitch.where(pitch >= sketch_pitch_zero_threshold, 0.0)
    else:
        sketch = None

    params = torch.from_numpy(raw["param_array"] * 2 - 1).to(dtype=torch.float32)
    noise = torch.empty_like(params).normal_(generator=generator)

    if ot:
        noise_rows, data_rows = _hungarian_match(noise, params)
        noise = noise[noise_rows]
        # Everything describing a data row moves with its parameters.
        params, mel = params[data_rows], mel[data_rows]
        sketch = sketch[data_rows] if sketch is not None else None
        audio = audio[data_rows] if audio is not None else None

    return {
        "mel": mel.contiguous(),
        SKETCH_CTRL_FIELD: sketch.contiguous() if sketch is not None else None,
        "params": params.contiguous(),
        "noise": noise.contiguous(),
        "audio": audio.contiguous() if audio is not None else None,
    }


class PrepareBatchCollate:
    """Transform pre-collated Lance columns with a process-local noise RNG."""

    def __init__(
        self,
        *,
        mean: np.ndarray,
        std: np.ndarray,
        ot: bool,
        sketch: SketchControlSpec | None,
    ) -> None:
        """Configure model-batch transformation semantics.

        :param mean: Mel mean.
        :param std: Mel standard deviation.
        :param ot: Whether to Hungarian-match noise to parameters.
        :param sketch: Sketch spec whose stored struct children are reassembled into
            ``sketch_ctrl``, or ``None`` on the baseline path.
        """
        self.mean = mean
        self.std = std
        self.ot = ot
        self.sketch_column = sketch.column if sketch is not None else None
        self.sketch_profile: SketchControlProfile = (
            sketch.profile if sketch is not None else "music"
        )
        self.sketch_pitch_zero_threshold = (
            sketch.pitch_zero_threshold if sketch is not None else None
        )
        # Drawn from the global RNG at construction, so each split's noise stream follows
        # from the run seed and the order the splits are built in.
        self._seed = int(torch.randint(_SEED_BOUND, (1,)).item())
        self._generator: torch.Generator | None = None

    def __getstate__(self) -> dict[str, object]:
        """Drop the process-local generator before worker serialization.

        :returns: Pickle state with a lazily recreated generator.
        """
        state = self.__dict__.copy()
        state["_generator"] = None
        return state

    def _live_generator(self) -> torch.Generator:
        """Return this process's lazily seeded noise generator.

        :returns: Generator seeded per worker, or from the collate's own seed in-process.
        """
        generator = self._generator
        if generator is None:
            generator = torch.Generator()
            worker_info = torch.utils.data.get_worker_info()
            generator.manual_seed((worker_info.seed if worker_info else self._seed) % (2**64))
            self._generator = generator
        return generator

    def _stack_sketch(self, raw: dict[str, np.ndarray]) -> np.ndarray:
        """Reassemble the stored struct children into the ``(B, channels, frames)`` stack.

        :param raw: Stored columns; the sketch struct's dotted children are consumed.
        :returns: Control stack in the profile's channel order.
        """
        prefix = f"{self.sketch_column}."
        layout = sketch_control_layout(self.sketch_profile)
        children = {
            name: raw.pop(f"{prefix}{name}")
            for name in layout.group_names
            if name != MEL_SKETCH_GROUP
        }
        frames = next(iter(children.values())).shape[-1]
        if MEL_SKETCH_GROUP in layout.group_names:
            children[MEL_SKETCH_GROUP] = _mel_sketch_group(
                raw["mel_spec"], self.mean, self.std, frames
            )
        # Unread companions (e.g. the vec child) never reach prepare_batch.
        for key in [key for key in raw if key.startswith(prefix)]:
            del raw[key]
        groups = [
            values[:, None] if values.ndim == 2 else values
            for values in (children[name] for name in layout.group_names)
        ]
        return np.concatenate(groups, axis=1)

    def __call__(self, batch: object) -> ModelBatch:
        """Convert stored Lance columns to the model batch contract.

        :param batch: Pre-collated stored columns from :class:`LanceMapDataset`.
        :returns: Float32 model batch with generated noise.
        """
        columns = cast(dict[str, torch.Tensor], batch)
        raw = {name: tensor.numpy() for name, tensor in columns.items()}
        if self.sketch_column is not None:
            raw[SKETCH_CTRL_FIELD] = self._stack_sketch(raw)
        return prepare_batch(
            raw,
            mean=self.mean,
            std=self.std,
            ot=self.ot,
            generator=self._live_generator(),
            sketch_pitch_zero_threshold=self.sketch_pitch_zero_threshold,
        )


# --------------------------------------------------------------------------------------
# Schema checks
# --------------------------------------------------------------------------------------


def _fixed_shape(field: pa.Field) -> tuple[int, ...]:
    """Return a tensor-like field's fixed per-row shape.

    :param field: Arrow field expected to hold fixed-shape floating-point rows.
    :returns: Fixed per-row shape.
    :raises TypeError: If storage is variable-length, non-tensor, or non-floating.
    """
    field_type = field.type
    if isinstance(field_type, pa.FixedShapeTensorType):
        shape = tuple(field_type.shape)
    elif pa.types.is_fixed_size_list(field_type):
        shape = (field_type.list_size,)
    else:
        raise TypeError(
            f"column {field.name!r} has unsupported type {field_type}; "
            "expected fixed-size list or Lance fixed-shape tensor"
        )
    if not pa.types.is_floating(field_type.value_type):
        raise TypeError(
            f"column {field.name!r} must contain floating-point values, "
            f"got {field_type.value_type}"
        )
    return shape


def _validate_sketch_column(shard_path: Path, sketch: SketchControlSpec) -> None:
    """Validate one Lance split against the nested sketch storage layout.

    :param shard_path: Lance dataset selected for a Lightning split.
    :param sketch: Configured sketch-control spec.
    :raises KeyError: If the configured struct column, or ``mel_spec`` when the profile
        needs it, is absent.
    :raises ValueError: If the column is not a struct, a child is missing or mis-shaped,
        the split is empty, or its first row is non-finite or out of range.
    """
    dataset = lance.dataset(str(shard_path))
    column_index = dataset.schema.get_field_index(sketch.column)
    if column_index < 0:
        raise KeyError(f"sketch column {sketch.column!r} is absent from {shard_path}")
    field = dataset.schema.field(column_index)
    if not pa.types.is_struct(field.type):
        raise ValueError(
            f"sketch column {sketch.column!r} in {shard_path} has non-struct type {field.type}"
        )
    child_shapes = {
        SKETCH_LOUDNESS_CHILD: (sketch.num_frames,),
        SKETCH_CENTROID_CHILD: (sketch.num_frames,),
        SKETCH_PITCH_CHILD: (SKETCH_PITCH_BINS, sketch.num_frames),
    }
    for child, expected_shape in child_shapes.items():
        child_index = field.type.get_field_index(child)
        if child_index < 0:
            raise ValueError(
                f"sketch column {sketch.column!r} in {shard_path} is missing "
                f"struct child {child!r}"
            )
        shape = _fixed_shape(field.type.field(child_index))
        if shape != expected_shape:
            raise ValueError(
                f"sketch child {child!r} in {shard_path} has shape {shape}, "
                f"expected {expected_shape}"
            )
    if dataset.count_rows() == 0:
        raise ValueError(
            f"sketch column {sketch.column!r} cannot be sampled from empty {shard_path}"
        )
    sample = dataset.take([0], columns=[sketch.column]).combine_chunks()
    tensors: dict[str, torch.Tensor] = {}
    _expand_column(sample[sketch.column], sketch.column, tensors)
    for child in child_shapes:
        values = tensors[f"{sketch.column}.{child}"]
        if not torch.isfinite(values).all():
            raise ValueError(
                f"sketch child {child!r} sample in {shard_path} contains non-finite values"
            )
        minimum = 0.0 if sketch.profile == "music" and child == SKETCH_PITCH_CHILD else -1.0
        if torch.any((values < minimum) | (values > 1.0)):
            raise ValueError(
                f"sketch child {child!r} sample in {shard_path} has values outside "
                f"[{minimum:g}, 1]"
            )
    if sketch.has_mel_group:
        mel_index = dataset.schema.get_field_index("mel_spec")
        if mel_index < 0:
            raise KeyError(f"mel column 'mel_spec' is absent from {shard_path}")
        mel_shape = _fixed_shape(dataset.schema.field(mel_index))
        if len(mel_shape) != 3 or mel_shape[1] != MEL_SKETCH_CONTROLS:
            raise ValueError(
                f"mel column 'mel_spec' in {shard_path} has shape {mel_shape}, "
                f"expected (channels, {MEL_SKETCH_CONTROLS}, frames)"
            )


# --------------------------------------------------------------------------------------
# DataModule
# --------------------------------------------------------------------------------------


class LanceVSTDataModule(LightningDataModule):
    """Read the train/val/test Lance splits through sample-indexed map semantics."""

    _ALL_SPLITS = ("train", "val", "test", "predict")
    _STAGE_SPLITS = {
        "fit": ("train", "val"),
        "validate": ("val",),
        "test": ("test",),
        "predict": ("predict",),
    }

    def __init__(
        self,
        dataset_root: str | Path,
        *,
        batch_size: int = 1024,
        ot: bool = True,
        num_workers: int = 0,
        val_num_workers: int = 0,
        sketch: SketchControls = None,
        pin_memory: bool = True,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        live_train: bool = False,
        live_train_min_rows: int = 200_000,
    ) -> None:
        """Store loader configuration; nothing is opened until :meth:`setup`.

        :param dataset_root: Local directory holding the per-split Lance datasets and
            ``stats.npz``.
        :param batch_size: Samples per model batch.
        :param ot: Whether training batches use optimal-transport matching.
        :param num_workers: Worker processes for training, test, and prediction loaders.
        :param val_num_workers: Worker processes for the validation loader.
        :param sketch: Optional sketch-control spec adding its stored column to every
            split's read set.
        :param pin_memory: Whether dataloaders pin returned tensors.
        :param persistent_workers: Whether positive worker counts persist between iterators.
        :param prefetch_factor: Batches prefetched per worker; ``None`` keeps PyTorch's
            default, and in-process loading ignores it.
        :param live_train: Reopen the train split at its latest version on every
            :meth:`train_dataloader` call, for a dataset ``synth-setter-fill`` is still
            committing to. Needs ``trainer.reload_dataloaders_every_n_epochs=1``.
        :param live_train_min_rows: Fewest train rows a live epoch may start on. A run that
            starts on one 10,000-row shard re-reads it for whole epochs; the default is a
            tenth of the 2M-row dataset.
        :raises ValueError: ``live_train`` is combined with ``persistent_workers``, whose
            workers would keep reading the version they first opened.
        """
        super().__init__()
        if live_train and persistent_workers:
            raise ValueError("live_train requires persistent_workers=false")
        self.live_train = live_train
        self.live_train_min_rows = live_train_min_rows
        self.dataset_root = Path(dataset_root)
        self.batch_size = batch_size
        self.ot = ot
        self.num_workers = num_workers
        self.val_num_workers = val_num_workers
        self.sketch_controls: SketchControlSpec | None = resolve_sketch_controls(sketch)
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        self._datasets: dict[str, LanceMapDataset] = {}
        self._collates: dict[str, PrepareBatchCollate] = {}
        self._setup_stage: str | None = None

    def _columns(self, *, read_audio: bool) -> list[str]:
        """Derive the stored columns one split reads.

        :param read_audio: Whether the split additionally serves prediction audio.
        :returns: Column projection.
        """
        columns = ["param_array", "mel_spec"]
        if self.sketch_controls is not None:
            columns.append(self.sketch_controls.column)
        if read_audio:
            columns.append("audio")
        return columns

    def setup(self, stage: str | None = None) -> None:
        """Build the sample-indexed splits required by a Lightning stage.

        :param stage: Lightning stage hint; ``None`` builds every split.
        """
        split_names = (
            self._ALL_SPLITS if stage is None else self._STAGE_SPLITS.get(stage, self._ALL_SPLITS)
        )
        paths = {
            "train": self.dataset_root / f"train{_SHARD_SUFFIX}",
            "val": self.dataset_root / f"val{_SHARD_SUFFIX}",
            "test": self.dataset_root / f"test{_SHARD_SUFFIX}",
            # Prediction reads the test split, plus its audio.
            "predict": self.dataset_root / f"test{_SHARD_SUFFIX}",
        }
        mean, std = load_dataset_statistics(self.dataset_root)
        self._datasets, self._collates = {}, {}
        for name in split_names:
            if self.sketch_controls is not None:
                _validate_sketch_column(paths[name], self.sketch_controls)
            self._datasets[name] = LanceMapDataset(
                paths[name], columns=self._columns(read_audio=name == "predict")
            )
            # OT reorders rows within a batch, so it is confined to training.
            self._collates[name] = PrepareBatchCollate(
                mean=mean,
                std=std,
                ot=self.ot if name == "train" else False,
                sketch=self.sketch_controls,
            )
        self._setup_stage = stage

    def _dataloader(self, split: str, *, shuffle: bool, drop_last: bool) -> DataLoader:
        """Build one map-style dataloader.

        Worker processes use Lance's ``get_safe_loader`` (spawn context: Lance datasets
        are not fork-safe).

        :param split: Split key created by :meth:`setup`.
        :param shuffle: Whether to randomize sample order.
        :param drop_last: Whether to discard a ragged final batch.
        :returns: Dataloader yielding model-ready batches.
        :raises RuntimeError: If :meth:`setup` did not build the requested split.
        """
        if split not in self._datasets:
            raise RuntimeError(
                f"{split} split was not built by setup(stage={self._setup_stage!r})"
            )
        num_workers = self.val_num_workers if split == "val" else self.num_workers
        common: dict[str, Any] = {
            "batch_size": self.batch_size,
            "shuffle": shuffle,
            "sampler": None,
            "collate_fn": self._collates[split],
            "pin_memory": self.pin_memory,
            "drop_last": drop_last,
            "persistent_workers": self.persistent_workers and num_workers > 0,
        }
        if num_workers == 0:
            # In-process loading needs plain DataLoader; get_safe_loader requires workers,
            # and PyTorch forbids prefetch_factor without them.
            return DataLoader(self._datasets[split], **common)
        return get_safe_loader(
            self._datasets[split],
            num_workers=num_workers,
            prefetch_factor=self.prefetch_factor,
            **common,
        )

    def train_dataloader(self) -> DataLoader:
        """Return the shuffled training loader with ragged tails dropped.

        :returns: Sample-indexed training dataloader.
        """
        if self.live_train:
            self._reopen_live_train()
        return self._dataloader("train", shuffle=True, drop_last=True)

    def _reopen_live_train(self) -> None:
        """Pin the train split to its latest committed version and record what was read.

        :raises ValueError: The split holds fewer than ``live_train_min_rows`` rows.
        """
        uri = self.dataset_root / f"train{_SHARD_SUFFIX}"
        # Pinned, so workers spawned mid-epoch cannot see rows the sampler did not index.
        version = lance.dataset(str(uri)).version
        dataset = LanceMapDataset(uri, columns=self._columns(read_audio=False), version=version)
        if len(dataset) < self.live_train_min_rows:
            raise ValueError(
                f"{uri} holds {len(dataset)} rows, fewer than live_train_min_rows="
                f"{self.live_train_min_rows}; wait for the fill or lower the floor"
            )
        self._datasets["train"] = dataset
        trainer = self.trainer
        record = {
            "epoch": trainer.current_epoch if trainer is not None else None,
            "step": trainer.global_step if trainer is not None else None,
            "version": version,
            "rows": len(dataset),
        }
        # Every epoch, so a fill that has died shows as a row count that stopped growing.
        log.info(f"train rows visible: {len(dataset)} (dataset version {version})")
        if trainer is not None:
            with (Path(trainer.default_root_dir) / _LIVE_TRAIN_RECORD).open("a") as handle:
                handle.write(json.dumps(record) + "\n")

    def val_dataloader(self) -> DataLoader:
        """Return the ordered validation loader, retaining a ragged tail.

        :returns: Sample-indexed validation dataloader.
        """
        return self._dataloader("val", shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        """Return the ordered test loader, retaining a ragged tail.

        :returns: Sample-indexed test dataloader.
        """
        return self._dataloader("test", shuffle=False, drop_last=False)

    def predict_dataloader(self) -> DataLoader:
        """Return the ordered prediction loader including source audio.

        :returns: Sample-indexed prediction dataloader.
        """
        return self._dataloader("predict", shuffle=False, drop_last=False)

    def teardown(self, stage: str | None = None) -> None:
        """Release references to process-local Lance datasets.

        :param stage: Lightning stage hint; all splits are released together.
        """
        del stage
        self._datasets, self._collates = {}, {}
