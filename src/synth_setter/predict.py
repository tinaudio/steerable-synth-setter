"""Predict synth parameters for one Lance split and write them as a render-ready Lance dataset.

One prediction row per source row. No audio is read or rendered;
:func:`synth_setter.render.render_prediction_table` renders the dataset later. The settings a
run used are written beside the dataset as JSON.

Typical usage::

    synth-setter-predict dataset_root=/data/surge-simple split=test \\
        ckpt_path=/runs/sketch/checkpoints/last.ckpt output_path=/preds/sketch-test.lance
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import hydra
import lance
import numpy as np
import pyarrow as pa
import torch
from lance.torch.data import get_safe_loader
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt
from torch.utils.data import DataLoader, Subset

from synth_setter.data import (
    LanceMapDataset,
    ModelBatch,
    PrepareBatchCollate,
    load_dataset_statistics,
)
from synth_setter.model import SampleMethod, VSTFlowMatchingModule
from synth_setter.params import ParamSpec, resolve_param_spec, spec_quantize_model_output

log = logging.getLogger(__name__)

SOURCE_ROW_FIELD = "source_row"
PRED_PARAMS_RAW_FIELD = "pred_params_raw"
PRED_PARAMS_EFFECTIVE_FIELD = "pred_params_effective"
TARGET_PARAMS_FIELD = "target_params"
_LANCE_DATA_STORAGE_VERSION = "2.2"


class PredictConfig(BaseModel):
    """Validated prediction request (Hydra boundary).

    ``None`` inherits: solver settings from the checkpoint's test settings, the source
    version from the latest.

    .. attribute :: model_config
       Strict, frozen, no unknown keys.
    .. attribute :: dataset_root
       Directory holding ``<split>.lance`` and ``stats.npz``.
    .. attribute :: ckpt_path
       Lightning checkpoint to sample from: a local path or an ``hf://`` URI.
    .. attribute :: output_path
       Lance dataset to create; an existing one is refused.
    .. attribute :: split
       Split to predict.
    .. attribute :: param_spec
       Registered name of the parameter spec the checkpoint was trained against.
    .. attribute :: source_version
       Source Lance version to read.
    .. attribute :: sample_steps
       Integration steps.
    .. attribute :: cfg_strength
       Content guidance scale.
    .. attribute :: sketch_cfg_strength
       Sketch guidance scale.
    .. attribute :: sample_method
       Integrator, ``rk4`` or ``euler``.
    .. attribute :: batch_size
       Rows per sampled batch; part of what a seed reproduces.
    .. attribute :: limit
       Predict only the first rows.
    .. attribute :: device
       Torch device; ``auto`` prefers CUDA.
    .. attribute :: precision
       ``fp32``, or ``bf16`` autocast; stored rows are float32.
    .. attribute :: seed
       Seed of the sampling noise.
    .. attribute :: num_workers
       Spawned loader workers; 0 loads in-process.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    dataset_root: str = Field(min_length=1)
    ckpt_path: str = Field(min_length=1)
    output_path: str = Field(min_length=1)
    split: Literal["train", "val", "test"] = "test"
    param_spec: str = Field(default="surge_simple", min_length=1)
    source_version: PositiveInt | None = None
    sample_steps: PositiveInt | None = None
    # Non-strict so a Hydra integer override like ``cfg_strength=2`` widens to float.
    cfg_strength: float | None = Field(default=None, ge=0, allow_inf_nan=False, strict=False)
    sketch_cfg_strength: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, strict=False
    )
    sample_method: SampleMethod | None = None
    batch_size: PositiveInt = 128
    limit: PositiveInt | None = None
    device: str = "auto"
    precision: Literal["fp32", "bf16"] = "fp32"
    seed: NonNegativeInt = 0
    num_workers: NonNegativeInt = 0

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> PredictConfig:
        """Validate the request fields of a composed Hydra config.

        :param cfg: Composed config; keys that are not request fields are ignored.
        :returns: Strict request.
        :raises TypeError: The config did not resolve to a mapping.
        """
        values = OmegaConf.to_container(
            OmegaConf.masked_copy(cfg, list(cls.model_fields)), resolve=True
        )
        if not isinstance(values, dict):
            raise TypeError("predict config must resolve to a mapping")
        return cls.model_validate(values)


def used_config_path(output_path: str | Path) -> Path:
    """Return where the settings a run used are written.

    :param output_path: The run's prediction dataset.
    :returns: ``<output_path>`` with its suffix replaced by ``.json``.
    """
    return Path(output_path).with_suffix(".json")


def _schema(num_params: int) -> pa.Schema:
    """Build the output schema.

    :param num_params: Width of every parameter column.
    :returns: Output Arrow schema.
    """
    params = pa.list_(pa.float32(), num_params)
    return pa.schema(
        [
            pa.field(SOURCE_ROW_FIELD, pa.int64(), nullable=False),
            pa.field(PRED_PARAMS_RAW_FIELD, params, nullable=False),
            pa.field(PRED_PARAMS_EFFECTIVE_FIELD, params, nullable=False),
            pa.field(TARGET_PARAMS_FIELD, params, nullable=False),
        ]
    )


def _record_batch(
    first_row: int, raw: np.ndarray, target: np.ndarray, spec: ParamSpec
) -> pa.RecordBatch:
    """Assemble the output rows of one predicted batch.

    :param first_row: Source row of the batch's first prediction.
    :param raw: ``(rows, num_params)`` model output.
    :param target: ``(rows, num_params)`` ground truth in model space.
    :param spec: Spec that quantizes ``raw`` into the effective column.
    :returns: Record batch matching :func:`_schema`.
    """
    rows, num_params = raw.shape
    effective = np.stack([spec_quantize_model_output(row, spec) for row in raw])

    def fixed(values: np.ndarray) -> pa.Array:
        flat = pa.array(np.ascontiguousarray(values, dtype=np.float32).reshape(-1))
        return pa.FixedSizeListArray.from_arrays(flat, num_params)

    return pa.record_batch(
        [
            pa.array(np.arange(first_row, first_row + rows), pa.int64()),
            fixed(raw),
            fixed(effective),
            fixed(target),
        ],
        schema=_schema(num_params),
    )


def _write_dataset(output: Path, batches: Iterable[pa.RecordBatch], num_params: int) -> None:
    """Create the prediction dataset from output rows.

    :param output: Lance dataset to create.
    :param batches: Output rows matching :func:`_schema`.
    :param num_params: Width of every parameter column.
    """
    schema = _schema(num_params)
    lance.write_dataset(
        pa.RecordBatchReader.from_batches(schema, batches),
        str(output),
        schema=schema,
        mode="create",
        data_storage_version=_LANCE_DATA_STORAGE_VERSION,
    )


def write_prediction_rows(
    output: Path, raw: np.ndarray, target: np.ndarray, spec: ParamSpec
) -> None:
    """Write already-sampled rows as a prediction dataset, numbered from source row 0.

    :param output: Lance dataset to create.
    :param raw: ``(rows, num_params)`` model output.
    :param target: ``(rows, num_params)`` ground truth in model space.
    :param spec: Spec that quantizes ``raw`` into the effective column.
    """
    _write_dataset(output, [_record_batch(0, raw, target, spec)], raw.shape[1])


def _prediction_batches(
    loader: DataLoader[ModelBatch],
    model: VSTFlowMatchingModule,
    used: PredictConfig,
    device: torch.device,
    spec: ParamSpec,
) -> Iterator[pa.RecordBatch]:
    """Sample each loader batch and yield its output rows.

    A fixed seed, batch size and row selection reproduce every prediction.

    :param loader: Ordered loader over the source rows.
    :param model: Evaluation model on ``device``.
    :param used: Request with every solver setting resolved.
    :param device: Inference device.
    :param spec: Spec the predictions are quantized with.
    :yields: Output rows in source order.
    :ytype: pa.RecordBatch
    """
    assert used.cfg_strength is not None and used.sketch_cfg_strength is not None
    generator = torch.Generator(device="cpu").manual_seed(used.seed)
    autocast = (
        torch.autocast(device.type, dtype=torch.bfloat16)
        if used.precision == "bf16"
        else nullcontext()
    )
    first_row = 0
    for batch in loader:
        target = batch["params"]
        assert target is not None
        noise = torch.randn(target.shape, generator=generator)
        on_device: dict[str, torch.Tensor | None] = {
            key: None if value is None else value.to(device) for key, value in batch.items()
        }
        with autocast:
            sampled = model.sample_batch(
                on_device,
                noise=noise.to(device),
                content_cfg_strength=used.cfg_strength,
                sketch_cfg_strength=used.sketch_cfg_strength,
                sample_steps=used.sample_steps,
            )
        yield _record_batch(first_row, sampled.float().cpu().numpy(), target.numpy(), spec)
        first_row += target.shape[0]
        log.info("predicted %d rows", first_row)


def predict(config: PredictConfig) -> PredictConfig:
    """Predict parameters for every selected source row and write one Lance dataset.

    :param config: Validated request.
    :returns: The request as it ran, with every inherited field filled in; the same is
        written to :func:`used_config_path`.
    :raises FileExistsError: The output dataset already exists.
    :raises ValueError: ``config.param_spec`` is not as wide as the checkpoint's rows.
    """
    output = Path(config.output_path)
    if output.exists():
        raise FileExistsError(f"prediction dataset already exists: {output}")
    spec = resolve_param_spec(config.param_spec)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if config.device == "auto"
        else config.device
    )
    # weights_only=False: checkpoints are trusted, as in train and eval.
    model = VSTFlowMatchingModule.load_from_checkpoint(
        config.ckpt_path, map_location=device, weights_only=False
    )
    model = model.to(device).eval()
    hparams = model.hparams
    if spec.encoded_width != hparams["num_params"]:
        raise ValueError(
            f"param_spec {config.param_spec!r} is {spec.encoded_width} wide, but the "
            f"checkpoint predicts {hparams['num_params']} columns"
        )
    if config.sample_method is not None:
        hparams["sample_method"] = config.sample_method
    sketch = model._sketch_controls

    root = Path(config.dataset_root)
    source_path = root / f"{config.split}.lance"
    source_version = lance.dataset(str(source_path), version=config.source_version).version

    def inherit(value: float | None, checkpoint_setting: str) -> float:
        return hparams[checkpoint_setting] if value is None else value

    used = config.model_copy(
        update={
            "source_version": source_version,
            "sample_steps": config.sample_steps or hparams["test_sample_steps"],
            "cfg_strength": float(inherit(config.cfg_strength, "test_cfg_strength")),
            "sketch_cfg_strength": float(
                inherit(config.sketch_cfg_strength, "test_sketch_cfg_strength")
            ),
            "sample_method": hparams["sample_method"],
            "device": str(device),
        }
    )

    columns = ["param_array", "mel_spec"] + ([] if sketch is None else [sketch.column])
    dataset = LanceMapDataset(source_path, columns=columns, version=source_version)
    rows = len(dataset) if config.limit is None else min(config.limit, len(dataset))
    mean, std = load_dataset_statistics(root)
    loader_options = {
        "batch_size": config.batch_size,
        "shuffle": False,
        # ot=False: optimal transport reorders rows, and output rows must stay in source order.
        "collate_fn": PrepareBatchCollate(mean=mean, std=std, ot=False, sketch=sketch),
    }
    selected = Subset(dataset, range(rows))
    loader: DataLoader[ModelBatch] = (
        DataLoader(selected, **loader_options)
        if config.num_workers == 0
        else get_safe_loader(selected, num_workers=config.num_workers, **loader_options)
    )
    with torch.inference_mode():
        _write_dataset(
            output,
            _prediction_batches(loader, model, used, device, spec),
            hparams["num_params"],
        )
    used_config_path(output).write_text(used.model_dump_json(indent=2) + "\n")
    log.info("wrote %d predictions to %s", rows, output)
    return used


@hydra.main(version_base="1.3", config_path="pkg://synth_setter.configs", config_name="predict")
def main(cfg: DictConfig) -> None:
    """Run the prediction entrypoint.

    :param cfg: Hydra-composed config.
    """
    torch.set_float32_matmul_precision(cfg.float32_matmul_precision)
    predict(PredictConfig.from_cfg(cfg))


if __name__ == "__main__":
    main()
