"""The generator renders a trainable dataset from a seed, and a run reads it while it grows."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lance
import numpy as np
import pyarrow as pa
import pytest
from lightning import Callback, LightningModule, Trainer

from synth_setter import fill as fill_module
from synth_setter import generate as generate_module
from synth_setter.fill import FillConfig, fill
from synth_setter.generate import GenerateConfig, draw_seed, generate
from synth_setter.params import require_note_params
from synth_setter.render import RenderConfig
from synth_setter.synths import SURGE_SIMPLE_PARAM_SPEC

SHARD_ROWS = 16
TRAIN_ROWS = 40
_SAMPLE_RATE = 44_100


class _ToneRenderer:
    """Stand in for the synth, repeatably: a tone at the drawn pitch, silent on odd pitches."""

    def __init__(self, config: RenderConfig) -> None:
        """Take the audio length from the render settings.

        :param config: Render settings.
        """
        self.samples = int(config.sample_rate * config.signal_duration_seconds)

    def render(
        self,
        params: object,
        midi_note: int,
        velocity: int,
        note_start_and_end: tuple[float, float],
    ) -> np.ndarray:
        del params, velocity, note_start_and_end
        time = np.arange(self.samples) / _SAMPLE_RATE
        level = 0.2 * (midi_note % 2 == 0)
        tone = level * np.sin(2 * np.pi * 440.0 * 2.0 ** ((midi_note - 69) / 12) * time)
        return np.stack([tone, 0.5 * tone]).astype(np.float32)


def _config(out: Path, *, seconds: float = 1.0, **overrides: Any) -> GenerateConfig:
    settings: dict[str, Any] = {
        "out": str(out),
        "train_rows": TRAIN_ROWS,
        "val_rows": 8,
        "test_rows": 8,
        "shard_rows": SHARD_ROWS,
        "stats_rows": SHARD_ROWS,
        "batch_size": 8,
        "num_workers": 0,
        "device": "cpu",
        "render": RenderConfig(
            sample_rate=_SAMPLE_RATE,
            channels=2,
            velocity=100,
            signal_duration_seconds=seconds,
            param_spec="surge_simple",
        ),
    }
    return GenerateConfig(**(settings | overrides))


def _rows(root: Path, split: str) -> dict[str, np.ndarray]:
    """Read one split's flat columns in row order.

    :param root: Dataset root.
    :param split: Split to read.
    :returns: Every non-struct column, sorted by ``source_row``.
    """
    table = lance.dataset(str(root / f"{split}.lance")).to_table()
    order = np.argsort(table["source_row"].to_numpy())
    columns = {}
    for name in table.column_names:
        column = table[name].combine_chunks()
        if isinstance(column.type, pa.FixedShapeTensorType):
            columns[name] = column.to_numpy_ndarray()[order]
        elif not pa.types.is_struct(column.type):
            columns[name] = column.to_numpy()[order]
    return columns


def _stop_at_commit(monkeypatch: pytest.MonkeyPatch, number: int) -> None:
    """Make the given shard commit of the run raise instead of publishing.

    :param monkeypatch: Pytest patcher.
    :param number: One-based commit to die at.
    """
    commit = fill_module._commit
    calls = 0

    def die(uri: Path, fragments: list[Any], schema: pa.Schema) -> None:
        nonlocal calls
        calls += 1
        if calls == number:
            raise KeyboardInterrupt
        commit(uri, fragments, schema)

    monkeypatch.setattr(fill_module, "_commit", die)


@pytest.fixture
def tone_renderer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render with the repeatable stand-in, so equal seeds must give equal datasets.

    :param monkeypatch: Pytest patcher.
    """
    monkeypatch.setattr(generate_module, "make_renderer", _ToneRenderer)


def test_draw_seed_of_a_row_and_attempt_is_the_pinned_value() -> None:
    # The existing datasets were drawn with this derivation; changing it reseeds every row.
    assert draw_seed(42, 7, 3) == 4723297182499435018


def test_generate_stopped_mid_split_resumes_to_the_rows_of_an_unstopped_run(
    tmp_path: Path, tone_renderer: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    whole = _config(tmp_path / "whole", batch_size=5)
    generate(whole)

    stopped = _config(tmp_path / "stopped")
    # Commits: val, test, train shard 0, then train shard 1 dies unpublished.
    _stop_at_commit(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        generate(stopped)
    assert _rows(tmp_path / "stopped", "train")["source_row"].tolist() == list(range(SHARD_ROWS))
    monkeypatch.undo()
    monkeypatch.setattr(generate_module, "make_renderer", _ToneRenderer)

    assert generate(stopped) == {"val": 8, "test": 8, "train": TRAIN_ROWS}

    for split in ("train", "val", "test"):
        expected, actual = _rows(tmp_path / "whole", split), _rows(tmp_path / "stopped", split)
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=f"{split}.{name}")
    assert (tmp_path / "stopped" / "stats.npz").read_bytes() == (
        tmp_path / "whole" / "stats.npz"
    ).read_bytes()


def test_generate_keeps_per_row_the_first_draw_whose_render_passes_the_gate(
    tmp_path: Path, tone_renderer: None
) -> None:
    cfg = _config(tmp_path / "out")
    generate(cfg)

    rows = _rows(tmp_path / "out", "val")
    spec = SURGE_SIMPLE_PARAM_SPEC
    for row, (stored, attempt) in enumerate(zip(rows["param_array"], rows["attempt"])):
        draws = [
            spec.sample(np.random.default_rng(draw_seed(cfg.seed + 1, row, tried)))
            for tried in range(attempt + 1)
        ]
        # Odd pitches render silent: every draw before the kept one, and not the kept one.
        pitches = [require_note_params(note)["pitch"] for _, note in draws]
        assert [pitch % 2 for pitch in pitches] == [1] * attempt + [0]
        np.testing.assert_array_equal(stored, spec.encode(*draws[-1]).astype(np.float32))
    assert rows["attempt"].max() > 0


def test_generate_statistics_are_the_mel_moments_of_the_leading_train_shard(
    tmp_path: Path, tone_renderer: None
) -> None:
    generate(_config(tmp_path / "out"))

    mel = _rows(tmp_path / "out", "train")["mel_spec"][:SHARD_ROWS].astype(np.float64)
    with np.load(tmp_path / "out" / "stats.npz") as stats:
        np.testing.assert_allclose(stats["mean"], mel.mean(axis=0), rtol=0, atol=1e-4)
        varying = mel.std(axis=0) > 0
        np.testing.assert_allclose(
            stats["std"][varying], mel.std(axis=0)[varying], rtol=0, atol=1e-4
        )
        # Elements no row varies in are given a deviation the loader accepts.
        assert not varying.all() and (stats["std"][~varying] == 1.0).all()


def test_generate_stores_audio_only_where_the_setting_names_it(
    tmp_path: Path, tone_renderer: None
) -> None:
    generate(_config(tmp_path / "out", train_rows=8, shard_rows=8, stats_rows=8))

    stored = {
        split: lance.dataset(str(tmp_path / "out" / f"{split}.lance")).schema
        for split in ("train", "val", "test")
    }
    assert [split for split, schema in stored.items() if "audio" in schema.names] == ["test"]
    audio = stored["test"].field("audio").type
    assert (audio.shape, audio.value_type) == ([2, _SAMPLE_RATE], pa.float16())


def test_generated_columns_are_the_ones_a_fill_of_the_stored_audio_derives(
    tmp_path: Path, tone_renderer: None
) -> None:
    generate(_config(tmp_path / "out", store_audio="all"))

    fill(
        FillConfig(
            source=tmp_path / "out",
            out=tmp_path / "filled",
            splits=("val",),
            shard_rows=SHARD_ROWS,
            batch_size=8,
            num_workers=0,
            device="cpu",
        )
    )

    generated = lance.dataset(str(tmp_path / "out" / "val.lance")).to_table()
    filled = lance.dataset(str(tmp_path / "filled" / "val.lance")).to_table()
    for name in ("param_array", "mel_spec", "sketch"):
        assert filled[name].combine_chunks().equals(generated[name].combine_chunks()), name


def test_generate_into_a_root_made_with_another_seed_is_refused(
    tmp_path: Path, tone_renderer: None
) -> None:
    generate(_config(tmp_path / "out", train_rows=8, shard_rows=8, stats_rows=8))

    with pytest.raises(ValueError, match="other settings: seed"):
        generate(_config(tmp_path / "out", train_rows=8, shard_rows=8, stats_rows=8, seed=7))


class ResumeGeneration(Callback):
    """Stand in for the still-running generator: finish the dataset after the first epoch."""

    def __init__(self, out: str) -> None:
        """Remember the dataset root.

        :param out: Root the run trains on.
        """
        self.out = Path(out)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Generate the shards the stopped run left, once.

        :param trainer: Running trainer.
        :param pl_module: Unused.
        """
        if trainer.current_epoch == 0:
            generate(_live_config(self.out, num_workers=0))


def _live_config(out: Path, num_workers: int) -> GenerateConfig:
    return _config(
        out, seconds=4.0, train_rows=2 * SHARD_ROWS, val_rows=SHARD_ROWS, num_workers=num_workers
    )


@pytest.mark.requires_surgepy
def test_live_training_starts_on_a_half_generated_dataset_and_reads_the_rest(
    tmp_path: Path, run_training: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    # Commits: val, test, train shard 0 (then stats.npz), and train shard 1 dies unpublished.
    _stop_at_commit(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        generate(_live_config(out, num_workers=2))
    monkeypatch.undo()
    statistics = (out / "stats.npz").read_bytes()

    run_dir = run_training(
        "sketch_mel",
        f"datamodule.dataset_root={out}",
        "datamodule.live_train=true",
        f"datamodule.live_train_min_rows={SHARD_ROWS}",
        "+trainer.reload_dataloaders_every_n_epochs=1",
        "trainer.min_steps=4",
        "trainer.max_steps=4",
        "trainer.val_check_interval=1",
        f"+callbacks.resume._target_={__name__}.ResumeGeneration",
        f"+callbacks.resume.out={out}",
    )

    lines = (run_dir / "live_train_epochs.jsonl").read_text().splitlines()
    epochs = [json.loads(line) for line in lines]
    # One 16-row batch in the first epoch, then two 16-row batches per epoch.
    assert [(epoch["step"], epoch["rows"]) for epoch in epochs] == [(0, 16), (1, 32), (3, 32)]
    assert (out / "stats.npz").read_bytes() == statistics
