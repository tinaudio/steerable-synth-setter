"""The batch contract: Lance rows in, model-ready tensors out.

``<dataset_root>`` holds ``{train,val,test}.lance`` and ``stats.npz`` (mel ``mean`` and
``std``). Stored columns:

- ``param_array``  ``(P,)`` synth parameters in ``[0, 1]``, ``P`` the spec's encoded width
- ``mel_spec``     ``(2, 128, 401)`` log-mel spectrogram
- ``sketch``       struct of ``loudness (32,)``, ``centroid (32,)``, ``pitch (384, 32)``
- ``audio``        ``(2, 176400)`` waveform, read only for prediction

A model batch is a dict::

    mel          (B, 2, 128, 401)  standardised with stats.npz
    params       (B, P)            rescaled to [-1, 1]
    noise        (B, P)            the flow's x0, drawn here, not in the model
    sketch_ctrl  (B, 386 | 514, 32) or None
    audio        (B, 2, 176400) or None

- Noise comes from a per-worker generator, so ``num_workers`` is part of the seed. On the
  training split it is Hungarian-matched to the parameters.
- The sketch-mel group reads no extra column: it is the standardised mel, channel-averaged
  and mean-pooled to the sketch frames.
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
# Columns of the control row, beside the reference row's own.
CONTROL_PREFIX = "control."
REFERENCE_SKETCH_FIELD = "reference_sketch_ctrl"
CONTROL_PARAMS_FIELD = "control_params"

type ModelBatch = dict[str, torch.Tensor | None]


def _column_to_tensor(array: pa.Array | pa.ChunkedArray, name: str) -> torch.Tensor:
    """Convert one Arrow column to a writable tensor.

    :param array: Column values for one batch.
    :param name: Column name, for error messages.
    :returns: Writable ``(rows, *inner_shape)`` tensor.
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
    # Arrow buffers are read-only, and writing through torch.from_numpy over one is undefined.
    return torch.from_numpy(values if values.flags.writeable else values.copy())


def _expand_column(
    array: pa.Array | pa.ChunkedArray, name: str, out: dict[str, torch.Tensor]
) -> None:
    """Convert one column into ``out``, flattening struct children to dotted keys.

    :param array: Column values for one batch.
    :param name: Column name; struct children append ``.child``.
    :param out: Receives one tensor per leaf column.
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
    """Map-style Lance dataset yielding dict-of-tensor batches with schema shapes and dtypes."""

    def __init__(
        self,
        uri: str | Path,
        *,
        columns: Sequence[str],
        version: int | None = None,
        control_rows: np.ndarray | None = None,
    ) -> None:
        """Store what to read; the dataset opens on first access.

        :param uri: Dataset directory.
        :param columns: Columns to read.
        :param version: Dataset version to read; ``None`` reads the latest.
        :param control_rows: Row whose columns each row also carries, under
            :data:`CONTROL_PREFIX`; ``None`` reads each row alone.
        """
        super().__init__(str(uri), dataset_options={} if version is None else {"version": version})
        self._columns = list(columns)
        self._control_rows = control_rows
        self._opening_pid: int | None = None

    def __getitems__(self, indices: Sequence[int]) -> dict[str, torch.Tensor]:
        """Fetch a batch of rows as one column dict, already collated.

        :param indices: Row indices, in batch order.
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
        if self._control_rows is not None:
            columns = [name for name in self._columns if name != "audio"]
            control = self._ds.take(self._control_rows[list(indices)].tolist(), columns=columns)
            for name in control.column_names:
                _expand_column(control[name], f"{CONTROL_PREFIX}{name}", tensors)
        return tensors

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Fetch one row as a dict of per-row tensors.

        :param idx: Row index.
        :returns: One ``(*inner_shape,)`` tensor per column.
        """
        return {name: rows[0] for name, rows in self.__getitems__([idx]).items()}


def control_rows(num_rows: int, seed: int) -> np.ndarray:
    """Pair every row with another by a seeded single-cycle permutation.

    :param num_rows: Rows in the split.
    :param seed: Permutation seed.
    :returns: ``rows[i]``, the control row of row ``i``; never ``i``.
    :raises ValueError: Fewer than two rows.
    """
    if num_rows < 2:
        raise ValueError(f"pairing needs at least two rows, got {num_rows}")
    order = np.random.default_rng(seed).permutation(num_rows)
    rows = np.empty(num_rows, dtype=np.int64)
    rows[order] = np.roll(order, -1)
    return rows


def load_dataset_statistics(dataset_root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate the dataset's mel statistics.

    :param dataset_root: Directory containing ``stats.npz``.
    :returns: ``(mean, std)`` arrays.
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
    """Derive the ``mel`` sketch group: standardised, channel-averaged, mean-pooled mel.

    :param mel: ``(B, channels, MEL_SKETCH_CONTROLS, mel frames)`` stored mel rows.
    :param mean: Mel mean.
    :param std: Mel standard deviation.
    :param frames: Sketch frame count.
    :returns: ``(B, MEL_SKETCH_CONTROLS, frames)`` float32 block.
    """
    mel = (mel - mean) / std
    # float32 so a float64 statistics file cannot upcast the whole control stack.
    downmix = mel.mean(axis=1).astype(np.float32, copy=False)
    if downmix.shape[-1] == frames:
        return downmix
    return F.adaptive_avg_pool1d(torch.from_numpy(downmix), frames).numpy()


def _validation_error(raw: dict[str, np.ndarray]) -> str | None:
    """Return the first non-finite or out-of-range stored value, if any.

    :param raw: Stored columns, plus the stacked ``sketch_ctrl`` when configured.
    :returns: Error message, or ``None`` when every value is valid.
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
    :param mean: Mel mean.
    :param std: Mel standard deviation.
    :param ot: Whether to Hungarian-match noise to parameters.
    :param generator: RNG for the noise draw.
    :param sketch_pitch_zero_threshold: Pitch activations below this are zeroed; ``None``
        skips.
    :returns: Float32 contiguous tensors, ``None`` for unread modalities.
    :raises ValueError: A stored or normalised value is non-finite or out of range.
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
            # Clone: from_numpy shares storage with the caller's batch.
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
    """Collate stored Lance columns into a model batch, with a per-process noise RNG."""

    def __init__(
        self,
        *,
        mean: np.ndarray,
        std: np.ndarray,
        ot: bool,
        sketch: SketchControlSpec | None,
    ) -> None:
        """Store the batch settings and draw the noise seed.

        :param mean: Mel mean.
        :param std: Mel standard deviation.
        :param ot: Whether to Hungarian-match noise to parameters.
        :param sketch: Sketch spec, or ``None`` on the baseline path.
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
        # Drawn from the global RNG: the noise depends on the run seed and split build order.
        self._seed = int(torch.randint(_SEED_BOUND, (1,)).item())
        self._generator: torch.Generator | None = None

    def __getstate__(self) -> dict[str, object]:
        """Drop the generator before pickling to a worker.

        :returns: Pickle state without the generator.
        """
        state = self.__dict__.copy()
        state["_generator"] = None
        return state

    def _live_generator(self) -> torch.Generator:
        """Return this process's noise generator, seeding it on first use.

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
        """Stack the stored sketch children into ``(B, channels, frames)``.

        :param raw: Stored columns; the sketch children are removed from it.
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

    def _prepare(self, raw: dict[str, np.ndarray], generator: torch.Generator) -> ModelBatch:
        """Stack the sketch and prepare one set of rows.

        :param raw: Stored columns of the rows.
        :param generator: RNG for the noise draw.
        :returns: Model batch.
        """
        if self.sketch_column is not None:
            raw[SKETCH_CTRL_FIELD] = self._stack_sketch(raw)
        return prepare_batch(
            raw,
            mean=self.mean,
            std=self.std,
            ot=self.ot,
            generator=generator,
            sketch_pitch_zero_threshold=self.sketch_pitch_zero_threshold,
        )

    def __call__(self, batch: object) -> ModelBatch:
        """Convert stored Lance columns to a model batch.

        With control rows the sketch is the control's and the row's own moves to
        :data:`REFERENCE_SKETCH_FIELD`.

        :param batch: Column dict from :class:`LanceMapDataset`.
        :returns: Model batch.
        """
        columns = cast(dict[str, torch.Tensor], batch)
        raw = {name: tensor.numpy() for name, tensor in columns.items()}
        control = {
            name.removeprefix(CONTROL_PREFIX): raw.pop(name)
            for name in list(raw)
            if name.startswith(CONTROL_PREFIX)
        }
        prepared = self._prepare(raw, self._live_generator())
        if control:
            # Own generator: the control's noise is unused and must not move the row noise.
            control_batch = self._prepare(control, torch.Generator().manual_seed(0))
            prepared[REFERENCE_SKETCH_FIELD] = prepared[SKETCH_CTRL_FIELD]
            prepared[SKETCH_CTRL_FIELD] = control_batch[SKETCH_CTRL_FIELD]
            prepared[CONTROL_PARAMS_FIELD] = control_batch["params"]
        return prepared


def _fixed_shape(field: pa.Field) -> tuple[int, ...]:
    """Return a field's fixed per-row shape.

    :param field: Arrow field holding fixed-shape floating-point rows.
    :returns: Per-row shape.
    :raises TypeError: The field is not a fixed-shape floating-point column.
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
    """Validate one Lance split's sketch column; values are checked on the first row only.

    :param shard_path: Lance dataset of one split.
    :param sketch: Sketch-control spec.
    :raises KeyError: The sketch column, or ``mel_spec`` when the profile needs it, is absent.
    :raises ValueError: The column is not a struct, a child is missing or mis-shaped, the
        split is empty, or its first row is non-finite or out of range.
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


class LanceVSTDataModule(LightningDataModule):
    """Serve the train, val and test Lance splits as model batches."""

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
        control_seed: int | None = None,
    ) -> None:
        """Store loader configuration; nothing is opened until :meth:`setup`.

        :param dataset_root: Local directory holding the split datasets and ``stats.npz``.
        :param batch_size: Rows per batch.
        :param ot: Whether training batches are Hungarian-matched.
        :param num_workers: Workers for the training, test and prediction loaders.
        :param val_num_workers: Workers for the validation loader.
        :param sketch: Sketch-control spec, or ``None`` on the baseline path.
        :param pin_memory: Whether loaders pin tensors.
        :param persistent_workers: Whether workers persist between iterators.
        :param prefetch_factor: Batches prefetched per worker; ``None`` keeps PyTorch's
            default, and in-process loading ignores it.
        :param live_train: Reopen the train split at its latest version on every
            :meth:`train_dataloader` call. Needs
            ``trainer.reload_dataloaders_every_n_epochs=1``.
        :param live_train_min_rows: Fewest train rows a live epoch may start on.
        :param control_seed: Test and prediction rows take their sketch from another row
            of the split, paired by :func:`control_rows` with this seed; ``None`` keeps
            each row's own.
        :raises ValueError: ``live_train`` with ``persistent_workers``, whose workers keep
            the version they first opened.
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
        self.control_seed = control_seed
        self._datasets: dict[str, LanceMapDataset] = {}
        self._collates: dict[str, PrepareBatchCollate] = {}
        self._setup_stage: str | None = None

    def _columns(self, *, read_audio: bool) -> list[str]:
        """Return the stored columns one split reads.

        :param read_audio: Whether to read ``audio`` as well.
        :returns: Column names.
        """
        columns = ["param_array", "mel_spec"]
        if self.sketch_controls is not None:
            columns.append(self.sketch_controls.column)
        if read_audio:
            columns.append("audio")
        return columns

    def setup(self, stage: str | None = None) -> None:
        """Build the splits a Lightning stage needs.

        :param stage: Lightning stage; ``None`` builds every split.
        """
        split_names = (
            self._ALL_SPLITS if stage is None else self._STAGE_SPLITS.get(stage, self._ALL_SPLITS)
        )
        paths = {
            "train": self.dataset_root / f"train{_SHARD_SUFFIX}",
            "val": self.dataset_root / f"val{_SHARD_SUFFIX}",
            "test": self.dataset_root / f"test{_SHARD_SUFFIX}",
            # Prediction reads the test split.
            "predict": self.dataset_root / f"test{_SHARD_SUFFIX}",
        }
        mean, std = load_dataset_statistics(self.dataset_root)
        self._datasets, self._collates = {}, {}
        for name in split_names:
            if self.sketch_controls is not None:
                _validate_sketch_column(paths[name], self.sketch_controls)
            stored = lance.dataset(str(paths[name]))
            pairs = None
            if self.control_seed is not None and name in ("test", "predict"):
                pairs = control_rows(stored.count_rows(), self.control_seed)
            # Prediction reads audio where the split stores it; renders need parameters only.
            read_audio = name == "predict" and "audio" in stored.schema.names
            self._datasets[name] = LanceMapDataset(
                paths[name], columns=self._columns(read_audio=read_audio), control_rows=pairs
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
        """Build one split's dataloader.

        :param split: Split built by :meth:`setup`.
        :param shuffle: Whether to shuffle rows.
        :param drop_last: Whether to drop a short final batch.
        :returns: Dataloader yielding model batches.
        :raises RuntimeError: :meth:`setup` did not build the split.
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
            # get_safe_loader requires workers, and PyTorch forbids prefetch_factor without them.
            return DataLoader(self._datasets[split], **common)
        return get_safe_loader(
            self._datasets[split],
            num_workers=num_workers,
            prefetch_factor=self.prefetch_factor,
            **common,
        )

    def train_dataloader(self) -> DataLoader:
        """Return the shuffled training loader; a short final batch is dropped.

        :returns: Training dataloader.
        """
        if self.live_train:
            self._reopen_live_train()
        return self._dataloader("train", shuffle=True, drop_last=True)

    def _reopen_live_train(self) -> None:
        """Pin the train split to its latest version and record the version and row count.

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
        """Return the ordered validation loader.

        :returns: Validation dataloader.
        """
        return self._dataloader("val", shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader:
        """Return the ordered test loader.

        :returns: Test dataloader.
        """
        return self._dataloader("test", shuffle=False, drop_last=False)

    def predict_dataloader(self) -> DataLoader:
        """Return the ordered prediction loader, which also reads audio.

        :returns: Prediction dataloader.
        """
        return self._dataloader("predict", shuffle=False, drop_last=False)

    def teardown(self, stage: str | None = None) -> None:
        """Release every split's dataset.

        :param stage: Unused.
        """
        del stage
        self._datasets, self._collates = {}, {}
