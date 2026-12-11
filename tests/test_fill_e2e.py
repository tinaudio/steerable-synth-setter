"""The filler derives a trainable dataset from stored audio, and a run reads it while it grows."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lance
import librosa
import numpy as np
import pyarrow as pa
import pytest
import torch
from lightning import Callback, LightningModule, Trainer

from synth_setter import fill as fill_module
from synth_setter.fill import FillConfig, fill, make_spectrogram, split_lock
from synth_setter.synths import SURGE_SIMPLE_PARAM_SPEC

SAMPLE_RATE = 44_100
SHARD_ROWS = 16
SPLIT_ROWS = {"train": 16, "val": 16, "test": 16}


def _append_source_rows(root: Path, split: str, rows: int, seed: int) -> None:
    """Append rows of the audio-only source layout: ``param_array`` and float16 ``audio``.

    :param root: Source dataset root.
    :param split: Split to append to, created when absent.
    :param rows: Rows to append.
    :param seed: Seed of the appended values.
    """
    rng = np.random.default_rng(seed)
    params = np.stack(
        [SURGE_SIMPLE_PARAM_SPEC.encode(*SURGE_SIMPLE_PARAM_SPEC.sample(rng)) for _ in range(rows)]
    ).astype(np.float32)
    audio = (0.1 * rng.standard_normal((rows, 2, 4 * SAMPLE_RATE))).astype(np.float16)
    columns = {
        "param_array": pa.FixedShapeTensorArray.from_numpy_ndarray(params),
        "audio": pa.FixedShapeTensorArray.from_numpy_ndarray(audio),
    }
    schema = pa.schema([pa.field(k, v.type, nullable=False) for k, v in columns.items()])
    uri = root / f"{split}.lance"
    lance.write_dataset(
        iter([pa.record_batch(list(columns.values()), schema=schema)]),
        str(uri),
        schema=schema,
        mode="append" if uri.exists() else "create",
        data_storage_version="2.2",
    )


def _write_source(root: Path, split_rows: dict[str, int]) -> Path:
    root.mkdir(parents=True)
    for seed, (split, rows) in enumerate(split_rows.items()):
        _append_source_rows(root, split, rows, seed)
    np.savez(root / "stats.npz", mean=np.float32(-40.0), std=np.float32(20.0))
    return root


def _config(source: Path, out: Path, *splits: str) -> FillConfig:
    return FillConfig(
        source=source,
        out=out,
        splits=splits,
        shard_rows=SHARD_ROWS,
        batch_size=8,
        num_workers=0,
        device="cpu",
    )


def _column(uri: Path, name: str) -> np.ndarray:
    column = lance.dataset(str(uri)).to_table(columns=[name])[name].combine_chunks()
    if isinstance(column.type, pa.FixedShapeTensorType):
        return column.to_numpy_ndarray()
    return column.to_numpy()


def test_fill_killed_before_a_commit_resumes_without_duplicate_or_missing_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write_source(tmp_path / "source", {"train": 40})
    cfg = _config(source, tmp_path / "out", "train")
    commit = fill_module._commit
    calls = 0

    def die_on_second_commit(uri: Path, fragments: list[Any], schema: pa.Schema) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        commit(uri, fragments, schema)

    monkeypatch.setattr(fill_module, "_commit", die_on_second_commit)
    with pytest.raises(KeyboardInterrupt):
        fill(cfg)
    # The second shard is on disk but unpublished: readers see whole shards only.
    assert _column(cfg.out / "train.lance", "source_row").tolist() == list(range(SHARD_ROWS))

    monkeypatch.setattr(fill_module, "_commit", commit)
    assert fill(cfg) == {"train": 40}

    rows = _column(cfg.out / "train.lance", "source_row")
    assert sorted(rows.tolist()) == list(range(40))
    np.testing.assert_array_equal(
        _column(cfg.out / "train.lance", "param_array"),
        _column(source / "train.lance", "param_array")[rows],
    )


def test_fill_second_filler_on_a_locked_split_is_refused(tmp_path: Path) -> None:
    source = _write_source(tmp_path / "source", {"train": 8})
    cfg = _config(source, tmp_path / "out", "train")
    cfg.out.mkdir()

    with (
        split_lock(cfg.out, "train"),
        pytest.raises(RuntimeError, match="another run is writing train"),
    ):
        fill(cfg)


class GrowTrainSplit(Callback):
    """Stand in for a concurrent filler: commit one more train shard after the first epoch."""

    def __init__(self, source: str, out: str) -> None:
        """Remember both roots.

        :param source: Audio-only source root.
        :param out: Filled root the run trains on.
        """
        self.source, self.out = Path(source), Path(out)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Grow the source by one shard and fill it, once.

        :param trainer: Running trainer.
        :param pl_module: Unused.
        """
        if trainer.current_epoch == 0:
            _append_source_rows(self.source, "train", SHARD_ROWS, seed=7)
            fill(_config(self.source, self.out, "train"))


def test_live_training_reads_rows_committed_after_it_started(
    tmp_path: Path, run_training: Callable[..., Path]
) -> None:
    source = _write_source(tmp_path / "source", SPLIT_ROWS)
    out = tmp_path / "out"
    fill(_config(source, out, "val", "test", "train"))

    run_dir = run_training(
        "sketch",
        f"datamodule.dataset_root={out}",
        "datamodule.live_train=true",
        f"datamodule.live_train_min_rows={SHARD_ROWS}",
        "+trainer.reload_dataloaders_every_n_epochs=1",
        "trainer.min_steps=4",
        "trainer.max_steps=4",
        "trainer.val_check_interval=1",
        f"+callbacks.grow._target_={__name__}.GrowTrainSplit",
        f"+callbacks.grow.source={source}",
        f"+callbacks.grow.out={out}",
    )

    lines = (run_dir / "live_train_epochs.jsonl").read_text().splitlines()
    epochs = [json.loads(line) for line in lines]
    # One 16-row batch in the first epoch, then two 16-row batches per epoch.
    assert [(epoch["step"], epoch["rows"]) for epoch in epochs] == [(0, 16), (1, 32), (3, 32)]


def test_make_spectrogram_matches_the_librosa_mel_the_stored_datasets_were_built_with() -> None:
    rng = np.random.default_rng(0)
    # A decaying tone over noise: energy spans the 80 dB range down to the floor.
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    tone = np.sin(2 * np.pi * 440.0 * time) * np.exp(-12.0 * time)
    audio = (tone + 1e-3 * rng.standard_normal((2, 2, SAMPLE_RATE))).astype(np.float32)
    audio[1, 1] *= 0.05

    expected = np.stack(
        [
            librosa.power_to_db(
                librosa.feature.melspectrogram(
                    y=row, sr=SAMPLE_RATE, n_mels=128, n_fft=1102, hop_length=441, window="hamming"
                ),
                ref=np.max,
            )
            for row in audio
        ]
    )

    actual = make_spectrogram(torch.from_numpy(audio), SAMPLE_RATE).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)


def test_live_training_on_fewer_rows_than_the_floor_refuses_to_start(
    run_training: Callable[..., Path],
) -> None:
    with pytest.raises(ValueError, match="live_train_min_rows=200000"):
        run_training(
            "baseline",
            "datamodule.live_train=true",
            "+trainer.reload_dataloaders_every_n_epochs=1",
        )
