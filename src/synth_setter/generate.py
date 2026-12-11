"""Sample parameter rows, render them and write a dataset a run can train on live.

Row ``i`` of a split is the first draw of ``(split seed, i, attempt)`` whose render passes the
loudness gate, so it does not depend on the shard layout, the workers or earlier stops. The
shards are derived and committed by :func:`synth_setter.fill.write_split`.

Typical usage::

    synth-setter-generate out=/path/to/dataset
"""

import hashlib
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import hydra
import lance
import numpy as np
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt
from pyloudnorm import Meter

from synth_setter.fill import SOURCE_ROW_FIELD, SourceBatch, SplitJob, write_split
from synth_setter.params import require_note_params
from synth_setter.render import NonFiniteAudioError, RenderConfig, Renderer, make_renderer
from synth_setter.synths import resolve_param_spec

log = logging.getLogger(__name__)

# Validation and test first, so a run can start as soon as the train floor is reached.
SPLIT_SEED_OFFSETS = {"val": 1, "test": 2, "train": 0}
ATTEMPT_FIELD = "attempt"
MANIFEST_NAME = "generate.json"
_STATS_BATCH_ROWS = 64


class GenerateConfig(BaseModel):
    """Validated generator settings (Hydra boundary).

    .. attribute :: model_config
       Strict, frozen, no unknown keys.
    .. attribute :: out
       Dataset root to create or resume.
    .. attribute :: seed
       Train split seed; validation and test use ``seed + 1`` and ``seed + 2``.
    .. attribute :: train_rows
       Rows of the train split.
    .. attribute :: val_rows
       Rows of the validation split.
    .. attribute :: test_rows
       Rows of the test split.
    .. attribute :: shard_rows
       Rows per committed fragment.
    .. attribute :: min_loudness
       Integrated loudness in LUFS below which a draw is replaced.
    .. attribute :: max_attempts
       Draws tried per row before the run fails.
    .. attribute :: store_audio
       Splits that also store the rendered audio.
    .. attribute :: stats_rows
       Leading train rows ``stats.npz`` is computed from, rounded up to whole shards.
    .. attribute :: batch_size
       Rows per worker batch.
    .. attribute :: num_workers
       Rendering processes; 0 renders in the generator process.
    .. attribute :: device
       Torch device the generator process derives the mel and the sketch on.
    .. attribute :: render
       Synth and audio format of every render.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    out: str = Field(min_length=1)
    seed: NonNegativeInt = 42
    train_rows: PositiveInt = 2_000_000
    val_rows: PositiveInt = 40_000
    test_rows: PositiveInt = 10_000
    shard_rows: PositiveInt = 2_500
    # Non-strict so a Hydra integer override like ``min_loudness=-60`` widens to float.
    min_loudness: float = Field(default=-55.0, strict=False)
    max_attempts: PositiveInt = 100
    store_audio: Literal["none", "test", "all"] = "test"
    stats_rows: PositiveInt = 200_000
    batch_size: PositiveInt = 16
    num_workers: NonNegativeInt = 16
    device: str = "cuda"
    render: RenderConfig

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> "GenerateConfig":
        """Validate the generator fields of a composed Hydra config.

        :param cfg: Composed config; keys that are not generator fields are ignored.
        :returns: Strict settings.
        :raises TypeError: The config did not resolve to a mapping.
        """
        values = OmegaConf.to_container(
            OmegaConf.masked_copy(cfg, list(cls.model_fields)), resolve=True
        )
        if not isinstance(values, dict):
            raise TypeError("generate config must resolve to a mapping")
        return cls.model_validate({**values, "render": RenderConfig.from_cfg(cfg.render)})

    def split_rows(self) -> dict[str, int]:
        """Return the size of each split, in generation order.

        :returns: Rows per split.
        """
        sizes = {"val": self.val_rows, "test": self.test_rows, "train": self.train_rows}
        return {split: sizes[split] for split in SPLIT_SEED_OFFSETS}

    def manifest(self) -> dict[str, Any]:
        """Return the settings that decide what the dataset's rows are.

        :returns: JSON-ready settings; how fast the rows are made is left out.
        """
        return self.model_dump(mode="json", exclude={"out", "batch_size", "num_workers", "device"})


def draw_seed(split_seed: int, row: int, attempt: int) -> int:
    """Derive the seed of one draw of one row.

    :param split_seed: Seed of the split.
    :param row: Row index within the split.
    :param attempt: Draws of this row already replaced.
    :returns: A seed in ``[0, 2**64)``.
    """
    digest = hashlib.sha256(f"{split_seed}:{row}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


class RenderedRows:
    """Sample and render the rows of one split."""

    def __init__(self, cfg: GenerateConfig, split: str) -> None:
        """Remember the settings; the renderer is built lazily in the rendering process.

        :param cfg: Generator settings.
        :param split: Split whose seed the rows are drawn with.
        """
        self.cfg = cfg
        self.split_seed = cfg.seed + SPLIT_SEED_OFFSETS[split]
        self._renderer: Renderer | None = None
        self._meter: Meter | None = None

    def _accepted_draw(self, row: int) -> tuple[np.ndarray, np.ndarray, int]:
        """Draw and render one row until a render passes the gate.

        :param row: Row index within the split.
        :returns: Encoded parameters, ``(channels, samples)`` audio holding float16 values,
            and how many draws were replaced.
        :raises RuntimeError: No draw passed within ``max_attempts``.
        """
        render = self.cfg.render
        spec = resolve_param_spec(render.param_spec)
        if self._renderer is None:
            self._renderer = make_renderer(render)
            self._meter = Meter(render.sample_rate)
        assert self._meter is not None
        for attempt in range(self.cfg.max_attempts):
            rng = np.random.default_rng(draw_seed(self.split_seed, row, attempt))
            synth_params, note_params = spec.sample(rng)
            note = require_note_params(note_params)
            try:
                audio = self._renderer.render(
                    synth_params, note["pitch"], render.velocity, note["note_start_and_end"]
                )
            except NonFiniteAudioError:
                continue
            if np.abs(audio).max() > 1.0:
                continue
            if self._meter.integrated_loudness(audio.T) < self.cfg.min_loudness:
                continue
            params = spec.encode(synth_params, note_params).astype(np.float32)
            # Rounded as stored, so the columns are the ones a fill of this audio derives.
            return params, audio.astype(np.float16).astype(np.float32), attempt
        raise RuntimeError(
            f"row {row} had no accepted render in {self.cfg.max_attempts} draws; raise "
            "max_attempts or lower min_loudness"
        )

    def __call__(self, indices: Sequence[int]) -> SourceBatch:
        """Sample and render one batch of rows.

        :param indices: Row indices within the split.
        :returns: ``param_array``, ``audio`` and the ``attempt`` each row was accepted at.
        """
        params, audio, attempts = zip(*(self._accepted_draw(row) for row in indices), strict=True)
        return {
            "param_array": np.stack(params),
            "audio": np.stack(audio),
            ATTEMPT_FIELD: np.asarray(attempts, dtype=np.int16),
        }


def write_statistics(out: Path, rows: int) -> None:
    """Write ``stats.npz``: the mel mean and standard deviation of the leading train rows.

    :param out: Dataset root whose train split holds the rows.
    :param rows: Leading train rows to read.
    """
    scanner = lance.dataset(str(out / "train.lance")).scanner(
        columns=["mel_spec"], filter=f"{SOURCE_ROW_FIELD} < {rows}", batch_size=_STATS_BATCH_ROWS
    )
    count, total, squares = 0, np.float64(0.0), np.float64(0.0)
    for batch in scanner.to_batches():
        mel = batch["mel_spec"].to_numpy_ndarray().astype(np.float64)
        count += len(mel)
        total = total + mel.sum(axis=0)
        squares = squares + np.square(mel).sum(axis=0)
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - np.square(mean), 0.0))
    constant = std == 0
    if constant.any():
        # The loader refuses a zero deviation; 1 standardises a constant element to 0.
        log.warning(
            f"{int(constant.sum())} mel elements are constant over {count} rows; std set to 1"
        )
        std[constant] = 1.0
    # Renamed into place, so a run never reads a partial file.
    partial = out / "stats.partial.npz"
    np.savez(partial, mean=mean.astype(np.float32), std=std.astype(np.float32))
    os.replace(partial, out / "stats.npz")
    log.info(f"wrote stats.npz from {count} train rows")


def _claim_root(cfg: GenerateConfig) -> None:
    """Create the dataset root, or check that it was started with the same settings.

    :param cfg: Generator settings.
    :raises ValueError: The root holds a dataset generated with other settings.
    """
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / MANIFEST_NAME
    if not manifest.exists():
        manifest.write_text(json.dumps(cfg.manifest(), indent=2) + "\n")
        return
    stored = json.loads(manifest.read_text())
    changed = sorted(
        key
        for key in stored.keys() | cfg.manifest().keys()
        if stored.get(key) != cfg.manifest().get(key)
    )
    if changed:
        raise ValueError(f"{out} was generated with other settings: {', '.join(changed)}")


def generate(cfg: GenerateConfig) -> dict[str, int]:
    """Generate every split and write ``stats.npz`` once the train split can supply it.

    :param cfg: Generator settings.
    :returns: Rows held per split.
    """
    _claim_root(cfg)
    out = Path(cfg.out)

    def write(split: str, total: int) -> int:
        return write_split(
            SplitJob(
                out=out,
                split=split,
                total=total,
                read=RenderedRows(cfg, split),
                shard_rows=cfg.shard_rows,
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
                device=cfg.device,
                sample_rate=cfg.render.sample_rate,
                store_audio=cfg.store_audio == "all"
                or (cfg.store_audio == "test" and split == "test"),
                # Rendering is the slow part: the workers stay off the device.
                derive_in_workers=False,
            )
        )

    sizes = cfg.split_rows()
    rows = {split: write(split, sizes[split]) for split in ("val", "test")}
    stats_rows = min(cfg.train_rows, -(-cfg.stats_rows // cfg.shard_rows) * cfg.shard_rows)
    write("train", stats_rows)
    if not (out / "stats.npz").exists():
        write_statistics(out, stats_rows)
    return rows | {"train": write("train", cfg.train_rows)}


@hydra.main(version_base="1.3", config_path="pkg://synth_setter.configs", config_name="generate")
def main(cfg: DictConfig) -> None:
    """Run the generator entrypoint.

    :param cfg: Hydra-composed config.
    """
    generate(GenerateConfig.from_cfg(cfg))


if __name__ == "__main__":
    main()
