"""A tiny on-disk dataset with the production column layout, written at test time."""

from pathlib import Path

import lance
import numpy as np
import pyarrow as pa

from synth_setter.params import SURGE_SIMPLE_PARAM_SPEC
from synth_setter.sketch import SKETCH_PITCH_BINS, SKETCH_STORAGE_FRAMES

MEL_SHAPE = (2, 128, 401)
AUDIO_SHAPE = (2, 176_400)
SPLIT_ROWS = {"train": 64, "val": 32, "test": 8}


def _tensor(values: np.ndarray) -> pa.Array:
    return pa.FixedShapeTensorArray.from_numpy_ndarray(
        np.ascontiguousarray(values, dtype=np.float32)
    )


def _fixed_list(values: np.ndarray) -> pa.Array:
    values = np.ascontiguousarray(values, dtype=np.float32)
    return pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1)), values.shape[1])


def write_dataset(root: Path) -> Path:
    """Write ``train/val/test.lance`` and ``stats.npz`` under ``root``.

    The mel is a fixed linear image of the parameters plus noise, so a model that learns
    reduces its parameter error and "converges" is a real claim, not noise fitting. Only
    the test split carries audio, because only prediction reads it.

    :param root: Directory to create.
    :returns: ``root``.
    """
    root.mkdir(parents=True, exist_ok=True)
    width = SURGE_SIMPLE_PARAM_SPEC.encoded_width
    projection = np.random.default_rng(99).standard_normal((width, int(np.prod(MEL_SHAPE))))
    projection = (projection / np.sqrt(width)).astype(np.float32)
    for seed, (split, rows) in enumerate(SPLIT_ROWS.items()):
        rng = np.random.default_rng(seed)
        # Drawn from the spec, so every row decodes to a renderable patch and note window.
        params = np.stack(
            [
                SURGE_SIMPLE_PARAM_SPEC.encode(*SURGE_SIMPLE_PARAM_SPEC.sample(rng))
                for _ in range(rows)
            ]
        ).astype(np.float32)
        mel = (params @ projection).reshape(rows, *MEL_SHAPE)
        mel = mel + 0.1 * rng.standard_normal(mel.shape, dtype=np.float32)
        loudness = rng.uniform(-1, 1, (rows, SKETCH_STORAGE_FRAMES)).astype(np.float32)
        centroid = rng.uniform(-1, 1, (rows, SKETCH_STORAGE_FRAMES)).astype(np.float32)
        pitch = rng.random((rows, SKETCH_PITCH_BINS, SKETCH_STORAGE_FRAMES), dtype=np.float32)
        columns = {
            "param_array": _tensor(params),
            "mel_spec": _tensor(mel),
            "sketch": pa.StructArray.from_arrays(
                [_fixed_list(loudness), _fixed_list(centroid), _tensor(pitch)],
                names=["loudness", "centroid", "pitch"],
            ),
        }
        if split == "test":
            columns["audio"] = _tensor(0.1 * rng.standard_normal((rows, *AUDIO_SHAPE)))
        schema = pa.schema([pa.field(k, v.type, nullable=False) for k, v in columns.items()])
        batch = pa.record_batch(list(columns.values()), schema=schema)
        lance.write_dataset(
            iter([batch]),
            str(root / f"{split}.lance"),
            schema=schema,
            mode="overwrite",
            data_storage_version="2.2",
        )
        if split == "train":
            np.savez(root / "stats.npz", mean=mel.mean(axis=0), std=mel.std(axis=0) + 1e-3)
    return root
