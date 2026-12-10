"""Resume training from a full-repository checkpoint and compare its sound with the native load.

Three legs on the same leading validation rows, each rendered and scored by the validation
audio probe's own code:

- ``train-<step>``: every probe of a training run resumed from the checkpoint. The first
  validation runs before any optimizer step, so its probe is the loaded weights.
- ``carve``: this repository's ``load_from_checkpoint``, validation solver settings.
- ``native``: the full repository's load and sampler (``scripts/sample_native.py``) on the
  ``carve`` leg's features and noise.

Thresholds are fixed here, from recorded results. Recorded reference: W&B run
``flow_sketch_prelim-20261106T155616402Z`` (the full repository,
same model and data family), its 30 five-row probes between steps 72k and 130k.

Writes ``samples.lance``, ``index.json`` and ``index.md`` under ``--out`` and a zip of
per-row folders; exits 1 when a check fails.

Typical usage::

    python scripts/demo_checkpoint_e2e.py --dataset-root /data/surge-simple \
        --native-python /path/to/full-repo/.venv/bin/python --out /tmp/e2e --zip /tmp/e2e.zip
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import lance
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from hydra import compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from torch.utils.data import DataLoader, Subset

from synth_setter.data import LanceMapDataset, PrepareBatchCollate, load_dataset_statistics
from synth_setter.model import VSTFlowMatchingModule
from synth_setter.params import resolve_param_spec
from synth_setter.predict import (
    PRED_PARAMS_EFFECTIVE_FIELD,
    PRED_PARAMS_RAW_FIELD,
    TARGET_PARAMS_FIELD,
    write_prediction_rows,
)
from synth_setter.probe import PREDICTIONS_DATASET, run_audio_probe
from synth_setter.render import RenderConfig
from synth_setter.sketch import SKETCH_CTRL_FIELD
from synth_setter.sketch_adherence import (
    AUDIO_DIRNAME,
    METRICS_DIRNAME,
    PREDICTIONS_DIRNAME,
    SKETCH_META_FILENAME,
    SKETCH_TARGETS_FILENAME,
)
from synth_setter.utils import local_file, register_resolvers

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
DEMO_CHECKPOINT = (
    "hf://khaledtin/surge-browser-comparison@16be86f391829413923322ff9f2185a5bad4d69c"
    "/checkpoints/simple-sketch/model.ckpt"
)

# Good: the worst probe mean of the recorded reference. For scale, a model of under 1k steps
# probes at mss 20-22, wmfcc 14-16, mldr 6.2, sot 0.23-0.27, rms 0.19-0.27 (W&B du9tcxxz, 4bkkabh8).
GOOD = {
    "mss": ("<=", 5.5),
    "wmfcc": ("<=", 8.2),
    "mldr": ("<=", 2.2),
    "sot": ("<=", 0.051),
    "rms": (">=", 0.63),
}
# Similar: two probes of fresh noise differ by sqrt(2) recorded standard deviations; twice that.
# Recorded standard deviations: mss 0.52, wmfcc 1.01, mldr 0.28, sot 0.0061, rms 0.086.
SIMILAR = {"mss": 1.48, "wmfcc": 2.85, "mldr": 0.80, "sot": 0.017, "rms": 0.24}
# Same weights, features and noise: the two loads must sample the same parameters.
SAME_PARAMS_ATOL = 1e-5


def _run(argv: list[str]) -> None:
    log.info("running %s", " ".join(argv))
    subprocess.run(argv, check=True, cwd=REPO)  # noqa: S603


def train(args: argparse.Namespace, run_dir: Path, start_step: int) -> None:
    """Resume training from the checkpoint with the audio probe on.

    :param args: Parsed command line.
    :param run_dir: Run directory to create.
    :param start_step: Global step of the checkpoint.
    """
    last = start_step + args.train_steps
    _run(
        [
            sys.executable,
            "-m",
            "synth_setter.train",
            "experiment=sketch",
            f"ckpt_path='{args.ckpt_path}'",
            f"datamodule.dataset_root={args.dataset_root}",
            f"datamodule.num_workers={args.num_workers}",
            "model.compile=false",
            f"model.validation_sample_steps={args.sample_steps}",
            f"trainer.accelerator={'gpu' if args.device == 'cuda' else 'cpu'}",
            f"trainer.max_steps={last}",
            f"trainer.min_steps={last}",
            f"trainer.val_check_interval={args.train_steps}",
            "trainer.limit_val_batches=1",
            "training.val_audio_probe=true",
            f"training.val_audio_probe_samples={args.rows}",
            f"render.plugin_state_path={REPO / 'presets' / 'surge-simple.fxp'}",
            "run_name=demo_checkpoint_e2e",
            f"hydra.run.dir={run_dir}",
            "callbacks.rich_progress_bar=null",
            "callbacks.model_summary=null",
        ]
    )


def stage_loaded_legs(
    args: argparse.Namespace, out: Path, hparams: dict[str, Any], param_spec: str
) -> None:
    """Sample the rows with both loads and stage each as a probe directory.

    :param args: Parsed command line.
    :param out: Output directory; ``carve/`` and ``native/`` are created in it.
    :param hparams: Hyperparameters of the checkpoint as this repository loads it.
    :param param_spec: Registered name of the spec the rows are quantized with.
    :raises SystemExit: The checkpoint has no sketch.
    """
    model = VSTFlowMatchingModule.load_from_checkpoint(
        args.ckpt_path, map_location=args.device, weights_only=False
    ).eval()
    sketch = model._sketch_controls
    if sketch is None:
        raise SystemExit("the checkpoint has no sketch; this run compares a sketch model")
    mean, std = load_dataset_statistics(args.dataset_root)
    dataset = LanceMapDataset(
        Path(args.dataset_root) / "val.lance",
        columns=["param_array", "mel_spec", sketch.column],
    )
    loader = DataLoader(
        Subset(dataset, range(args.rows)),
        batch_size=args.rows,
        shuffle=False,
        collate_fn=PrepareBatchCollate(mean=mean, std=std, ot=False, sketch=sketch),
    )
    batch = next(iter(loader))
    target = batch["params"]
    noise = torch.randn(target.shape, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        carve = model.sample_batch(
            {
                key: None if value is None else value.to(args.device)
                for key, value in batch.items()
            },
            noise=noise.to(args.device),
            content_cfg_strength=float(hparams["validation_cfg_strength"]),
            sketch_cfg_strength=float(hparams["validation_sketch_cfg_strength"]),
            sample_steps=args.sample_steps,
        )
    features = out / "features.npz"
    np.savez(
        features,
        mel=batch["mel"].numpy(),
        sketch_ctrl=batch[SKETCH_CTRL_FIELD].numpy(),
        noise=noise.numpy(),
    )
    native_out = out / "native.npz"
    _run(
        [
            args.native_python,
            str(REPO / "scripts" / "sample_native.py"),
            local_file(args.ckpt_path),
            str(native_out),
            f"--features={features}",
            f"--steps={args.sample_steps}",
            f"--cfg={hparams['validation_cfg_strength']}",
            f"--sketch-cfg={hparams['validation_sketch_cfg_strength']}",
            f"--device={args.device}",
        ]
    )
    with np.load(native_out) as native:
        samples = {"carve": carve.float().cpu().numpy(), "native": native["pred"]}
    for leg, pred in samples.items():
        predictions = out / leg / PREDICTIONS_DIRNAME
        predictions.mkdir(parents=True)
        write_prediction_rows(
            predictions / PREDICTIONS_DATASET, pred, target.numpy(), resolve_param_spec(param_spec)
        )
        torch.save(batch[SKETCH_CTRL_FIELD], predictions / SKETCH_TARGETS_FILENAME)
        (predictions / SKETCH_META_FILENAME).write_text(
            json.dumps(
                {
                    "pitch_zero_threshold": float(sketch.pitch_zero_threshold or 0.0),
                    "sample_rate": args.sample_rate,
                }
            )
        )


def read_leg(probe_dir: Path) -> dict[str, Any]:
    """Read one scored probe directory.

    :param probe_dir: Directory holding ``predictions/``, ``audio/`` and ``metrics/``.
    :returns: Staged parameter columns, per-row metrics, means and sketch adherence.
    """
    table = lance.dataset(str(probe_dir / PREDICTIONS_DIRNAME / PREDICTIONS_DATASET)).to_table()
    per_row = pd.read_csv(probe_dir / METRICS_DIRNAME / "metrics.csv", index_col=0).sort_index()
    adherence = probe_dir / METRICS_DIRNAME / "sketch_adherence.json"
    return {
        "dir": probe_dir,
        "params": {
            name: np.asarray(table[name].to_pylist(), dtype=np.float32)
            for name in (PRED_PARAMS_RAW_FIELD, PRED_PARAMS_EFFECTIVE_FIELD, TARGET_PARAMS_FIELD)
        },
        "per_row": per_row,
        "mean": {name: float(value) for name, value in per_row.mean().to_dict().items()},
        "sketch": json.loads(adherence.read_text()) if adherence.is_file() else {},
    }


def check_legs(legs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply every threshold.

    :param legs: Scored legs by name; ``carve`` and ``native`` are required.
    :returns: One record per check: what, value, threshold and ``pass``.
    """
    checks: list[dict[str, Any]] = []

    def add(check: str, leg: str, metric: str, value: float, op: str, bound: float) -> None:
        passed = value <= bound if op == "<=" else value >= bound
        checks.append(
            {
                "check": check,
                "leg": leg,
                "metric": metric,
                "value": value,
                "op": op,
                "threshold": bound,
                "pass": bool(passed),
            }
        )

    native = legs["native"]
    for name, leg in legs.items():
        difference = np.abs(
            leg["params"][TARGET_PARAMS_FIELD] - native["params"][TARGET_PARAMS_FIELD]
        )
        add("same rows as native", name, "target max abs", float(difference.max()), "<=", 0.0)
    raw = np.abs(
        legs["carve"]["params"][PRED_PARAMS_RAW_FIELD] - native["params"][PRED_PARAMS_RAW_FIELD]
    )
    add(
        "same parameters as native",
        "carve",
        "raw max abs",
        float(raw.max()),
        "<=",
        SAME_PARAMS_ATOL,
    )
    for name, leg in legs.items():
        for metric, (op, bound) in GOOD.items():
            add("good", name, metric, leg["mean"][metric], op, bound)
    for name, leg in legs.items():
        if name == "native":
            continue
        for metric, bound in SIMILAR.items():
            gap = abs(leg["mean"][metric] - native["mean"][metric])
            add("similar to native", name, metric, gap, "<=", bound)
    return checks


def write_artifacts(
    legs: dict[str, dict[str, Any]],
    checks: list[dict[str, Any]],
    out: Path,
    zip_path: Path,
    zip_legs: list[str],
) -> None:
    """Write the sample dataset, the index and the zip of per-row folders.

    :param legs: Scored legs by name.
    :param checks: Records of :func:`check_legs`.
    :param out: Output directory.
    :param zip_path: Zip file to write.
    :param zip_legs: Legs whose renders go into the zip; every leg is in the dataset.
    """
    rows = len(next(iter(legs.values()))["per_row"])
    reference_leg = zip_legs[0]
    records = []
    for name, leg in legs.items():
        for row in range(rows):
            sample = leg["dir"] / AUDIO_DIRNAME / f"sample_{row}"
            records.append(
                {
                    "leg": name,
                    "row": row,
                    **{field: values[row].tolist() for field, values in leg["params"].items()},
                    **{
                        metric: float(leg["per_row"].loc[row, metric]) for metric in leg["per_row"]
                    },
                    "pred_wav": (sample / "pred.wav").read_bytes(),
                    "target_wav": (sample / "target.wav").read_bytes(),
                }
            )
    lance.write_dataset(
        pa.Table.from_pylist(records), str(out / "samples.lance"), mode="overwrite"
    )

    index = {
        "legs": {
            name: {"mean": leg["mean"], "sketch": leg["sketch"], "probe_dir": str(leg["dir"])}
            for name, leg in legs.items()
        },
        "reference": f"target.wav of {reference_leg}: each leg is scored against its own render "
        "of the same target parameters",
        "thresholds": {"good": GOOD, "similar": SIMILAR, "same_params_atol": SAME_PARAMS_ATOL},
        "checks": checks,
        "passed": all(check["pass"] for check in checks),
    }
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    metrics = list(GOOD)
    lines = [
        f"passed: {index['passed']}",
        "",
        "| leg | " + " | ".join(metrics) + " |",
        "| --- |" + " --- |" * len(metrics),
        *(
            f"| {name} | " + " | ".join(f"{leg['mean'][m]:.4f}" for m in metrics) + " |"
            for name, leg in legs.items()
        ),
        "",
        "| check | leg | metric | value | threshold | pass |",
        "| --- | --- | --- | --- | --- | --- |",
        *(
            f"| {c['check']} | {c['leg']} | {c['metric']} | {c['value']:.6g} | "
            f"{c['op']} {c['threshold']:g} | {'pass' if c['pass'] else 'FAIL'} |"
            for c in checks
        ),
    ]
    (out / "index.md").write_text("\n".join(lines) + "\n")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(out / "index.json", "index.json")
        archive.write(out / "index.md", "index.md")
        for row in range(rows):
            folder = f"row-{row}"
            reference = legs[reference_leg]["dir"] / AUDIO_DIRNAME / f"sample_{row}" / "target.wav"
            archive.write(reference, f"{folder}/reference.wav")
            for name in zip_legs:
                pred = legs[name]["dir"] / AUDIO_DIRNAME / f"sample_{row}" / "pred.wav"
                archive.write(pred, f"{folder}/{name}.wav")
            archive.writestr(
                f"{folder}/params.json",
                json.dumps(
                    {
                        name: {
                            field: values[row].tolist() for field, values in leg["params"].items()
                        }
                        for name, leg in legs.items()
                    }
                ),
            )
            archive.writestr(
                f"{folder}/metrics.json",
                json.dumps(
                    {name: leg["per_row"].loc[row].to_dict() for name, leg in legs.items()},
                    indent=2,
                ),
            )


def main() -> None:
    """Run the three legs, score them and write the artifacts.

    :raises SystemExit: A probe is missing, or with status 1 a check failed.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--ckpt-path", default=DEMO_CHECKPOINT)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument(
        "--native-python", required=True, help="Interpreter of the full repository."
    )
    parser.add_argument("--out", type=Path, required=True, help="Directory to create.")
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=8)
    # Long enough for the first probe to finish: a probe still rendering skips the next one.
    parser.add_argument("--train-steps", type=int, default=500)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse the training run and staged legs in --out."
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    args.out.mkdir(parents=True, exist_ok=args.resume)

    register_resolvers()
    GlobalHydra.instance().clear()
    with initialize_config_module("synth_setter.configs", version_base="1.3"):
        cfg = compose(
            "train.yaml",
            overrides=[
                "experiment=sketch",
                f"datamodule.dataset_root={args.dataset_root}",
                f"render.plugin_state_path={REPO / 'presets' / 'surge-simple.fxp'}",
            ],
        )
    settings = RenderConfig.from_cfg(cfg.render)
    args.sample_rate = settings.sample_rate

    checkpoint = torch.load(local_file(args.ckpt_path), map_location="cpu", weights_only=False)
    start_step = int(checkpoint["global_step"])
    hparams = checkpoint["hyper_parameters"]

    run_dir = args.out / "run"
    if not run_dir.exists():
        train(args, run_dir, start_step)
    if not (args.out / "native").exists():
        stage_loaded_legs(args, args.out, hparams, settings.param_spec)
    for leg in ("carve", "native"):
        run_audio_probe(args.out / leg, start_step, settings=settings)

    legs = {
        f"train-{path.name.removeprefix('step-')}": read_leg(path)
        for path in sorted(
            (run_dir / "val_audio_probe").iterdir(),
            key=lambda p: int(p.name.removeprefix("step-")),
        )
    }
    legs["carve"] = read_leg(args.out / "carve")
    legs["native"] = read_leg(args.out / "native")
    checks = check_legs(legs)
    trained = [name for name in legs if name.startswith("train-")]
    if len(trained) < 2:
        raise SystemExit(f"need a probe before and after training; got {trained}")
    write_artifacts(legs, checks, args.out, args.zip, [trained[0], trained[-1], "carve", "native"])
    log.info("%s", (args.out / "index.md").read_text())
    if not all(check["pass"] for check in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
