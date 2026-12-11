"""Aggregate a steering grid run by ``scripts/eval_steer.sh`` into a table and examples.

Reads ``OUT/runs/<entry>/<condition>/``, one ``synth-setter-eval mode=predict`` run each:
``strength_<s>`` sampled from the reference's mel and the control's sketch, ``matched`` from
the reference's own sketch. Writes::

    baselines/{reference,control}/  the two rows' own parameters, rendered and scored the same way
    table.csv  table.md             one row per entry and condition
    examples/manifest.json          the examples, the table and per-entry settings for a page
    examples/pair_<k>/*.wav         reference, control, and each entry at a few strengths

Pitch accuracy is pooled over every target-voiced frame of a condition; the other measures
are mean and sample standard deviation over renders, silent ones included.

Typical usage::

    python scripts/steer_table.py <out>
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import lance
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from synth_setter.audio_metrics import METRICS_FILENAME, SILENT_PEAK, compute_audio_metrics
from synth_setter.data import control_rows
from synth_setter.render import RenderConfig, render_prediction_dir
from synth_setter.sketch import MEL_SKETCH_GROUP, resolve_sketch_controls, sketch_control_layout

TIMBRE = {"key": "wmfcc", "label": "wMFCC", "better": "lower"}
AUDIO = ("mss", "wmfcc", "sot", "rms")
# Table name of an adherence measure to its per-sample metrics column.
ADHERENCE = {
    "loudness_l1": "sketch_loudness_l1",
    "centroid_l1": "sketch_centroid_l1",
    "rpa": "sketch_pitch_rpa_50c",
    "rca": "sketch_pitch_rca_50c",
    "voicing_recall": "sketch_pitch_voicing_recall",
    "voiced_frames": "sketch_pitch_voiced_frames",
}
PITCH = ("rpa", "rca", "voicing_recall")
# Sketch each render is scored against, and the prefix of its per-sample columns.
TARGETS = (("control", ""), ("reference", "reference_"))
BASELINES = ("reference", "control")
MATCHED = "matched"
_LOG_TIME = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})\]")


def strength_condition(strength: float) -> str:
    """Name the condition of one steering strength.

    :param strength: Sketch guidance scale.
    :returns: ``strength_<s>``.
    """
    return f"strength_{strength:g}"


def run_config(run: Path) -> DictConfig:
    """Load the config a run was composed with.

    :param run: Run directory.
    :returns: Its resolved Hydra config.
    """
    return OmegaConf.load(run / ".hydra" / "config.yaml")  # pyright: ignore[reportReturnType]


def per_sample(run: Path) -> pd.DataFrame:
    """Read one run's per-sample metrics, adherence columns named by target.

    :param run: Directory holding ``metrics/metrics.csv``.
    :returns: One row per sample in sample order.
    """
    frame = pd.read_csv(run / "metrics" / METRICS_FILENAME, index_col=0).sort_index()
    rows = pd.DataFrame({name: frame[name] for name in (*AUDIO, "silent")})
    for target, prefix in TARGETS:
        # A matched run has one sketch: the reference's, staged as the control.
        source = prefix if f"{prefix}{ADHERENCE['loudness_l1']}" in frame else ""
        for name, column in ADHERENCE.items():
            rows[f"{target}_{name}"] = frame.get(f"{source}{column}", np.nan)
    return rows


def summarise(rows: pd.DataFrame) -> dict[str, float]:
    """Aggregate one condition's renders.

    :param rows: Output of :func:`per_sample`.
    :returns: ``pairs``, shares, ``<measure>_mean`` and ``_std``, and pooled pitch ratios.
    """
    row: dict[str, float] = {
        "pairs": len(rows),
        "silent_share": float(rows["silent"].to_numpy(dtype=np.float64).mean()),
        "unplayable_share": 0.0,
    }
    measures = [*AUDIO] + [
        f"{target}_{name}"
        for target, _ in TARGETS
        for name in ADHERENCE
        if name != "voiced_frames"
    ]
    for measure in measures:
        values = rows[measure].to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        row[f"{measure}_mean"] = values.mean() if values.size else np.nan
        row[f"{measure}_std"] = values.std(ddof=1) if values.size > 1 else np.nan
    for target, _ in TARGETS:
        frames = rows[f"{target}_voiced_frames"].to_numpy(dtype=np.float64)
        for name in PITCH:
            ratio = rows[f"{target}_{name}"].to_numpy(dtype=np.float64)
            defined = np.isfinite(ratio) & (frames > 0)
            # Frame-weighted per-render ratios are the ratio over every frame.
            row[f"{target}_{name}_pooled"] = (
                float((ratio[defined] * frames[defined]).sum() / frames[defined].sum())
                if defined.any()
                else np.nan
            )
    return row


def make_baseline(out: Path, run: Path, name: str, workers: int) -> Path:
    """Render and score one row's own parameters against the reference, once.

    :param out: Grid output directory.
    :param run: A paired run whose staged predictions give the rows and sketches.
    :param name: ``reference`` or ``control``.
    :param workers: Render and metrics pool width.
    :returns: The baseline's directory, laid out like a run.
    """
    dest = out / "baselines" / name
    if (dest / "metrics" / METRICS_FILENAME).is_file():
        return dest
    shutil.rmtree(dest, ignore_errors=True)
    staged, predictions = run / "predictions", dest / "predictions"
    predictions.mkdir(parents=True)
    params = "target-params" if name == "reference" else "control-params"
    for path in staged.glob(f"{params}-*.pt"):
        batch = path.stem.rsplit("-", 1)[1]
        shutil.copyfile(path, predictions / f"pred-{batch}.pt")
        for other in ("target-params", "sketch", "reference-sketch"):
            shutil.copyfile(staged / f"{other}-{batch}.pt", predictions / f"{other}-{batch}.pt")
    cfg = run_config(run)
    render_prediction_dir(
        predictions, dest / "audio", RenderConfig.from_cfg(cfg.render), workers=workers
    )
    sketch = resolve_sketch_controls(cfg.model.sketch_controls)
    assert sketch is not None
    compute_audio_metrics(dest / "audio", dest / "metrics", workers, sketch.pitch_zero_threshold)
    return dest


def stage_seconds(run: Path) -> dict[str, float]:
    """Time a run's stages from its log.

    :param run: Run directory holding Hydra's ``*.log``.
    :returns: ``sample_seconds`` (start to rendering), ``render_seconds`` and
        ``metrics_seconds`` (to the last line).
    """
    stamps: dict[str, datetime] = {}
    for line in next(run.glob("*.log")).read_text().splitlines():
        found = _LOG_TIME.match(line)
        if found is None:
            continue
        stamp = datetime.strptime(found.group(1), "%Y-%m-%d %H:%M:%S,%f")
        stamps.setdefault("start", stamp)
        stamps["end"] = stamp
        for key, text in (("render", "Rendering predicted audio"), ("metrics", "Computing audio")):
            if text in line:
                stamps[key] = stamp

    def gap(first: str, last: str) -> float:
        return (stamps[last] - stamps[first]).total_seconds()

    return {
        "sample_seconds": gap("start", "render"),
        "render_seconds": gap("render", "metrics"),
        "metrics_seconds": gap("metrics", "end"),
    }


def entry_record(entry: dict, runs: list[Path], pairs: int) -> dict[str, object]:
    """Describe one entry's settings and the seconds its runs took.

    :param entry: ``entry.json`` written by the grid script.
    :param runs: The entry's run directories.
    :param pairs: Pairs evaluated.
    :returns: The manifest's per-entry record.
    """
    cfg = run_config(next(run for run in runs if run.name != MATCHED))
    model = cfg.model
    sketch = resolve_sketch_controls(model.sketch_controls)
    assert sketch is not None
    dropped = list(model.get("sample_dropped_groups") or [])
    joint = model.vector_field._target_.endswith("JointSketchDiT")
    sketch_time = float(model.get("sample_sketch_time", 1.0)) if joint else None
    has_mel = MEL_SKETCH_GROUP in sketch_control_layout(sketch.profile).group_names
    seconds = [stage_seconds(run) for run in runs]
    return {
        "timing": {
            "pairs": pairs,
            "runs": len(runs),
            "workers": cfg.evaluation.num_workers,
            **{key: round(sum(s[key] for s in seconds), 1) for key in seconds[0]},
        },
        "display_name": entry["display_name"],
        "page": True,
        "order": entry["order"],
        "sketch_time": sketch_time,
        "mel_time": None,
        "stamp_time": sketch_time,
        "ast_kept": not model.get("sample_content_dropped", False),
        "constant_by_construction": bool(entry.get("strength_constant", False)),
        "dropped_groups": dropped,
        "mel_kept": (MEL_SKETCH_GROUP not in dropped) if has_mel else None,
        "experiment": cfg.run_name,
        "checkpoint": Path(str(cfg.ckpt_path)).name,
        "evaluated_pairs": pairs,
        "test_rows": lance.dataset(
            str(Path(cfg.datamodule.dataset_root) / "test.lance")
        ).count_rows(),
        "seed": cfg.seed,
        "control_seed": cfg.datamodule.control_seed,
        "content_cfg_strength": float(model.test_cfg_strength),
        "matched_sketch_cfg_strength": float(
            run_config(
                next(run for run in runs if run.name == MATCHED)
            ).model.test_sketch_cfg_strength
        ),
        "sample_steps": model.test_sample_steps,
        "sample_method": model.sample_method,
        "silent_peak": SILENT_PEAK,
    }


def table_markdown(table: pd.DataFrame) -> str:
    """Render the table as two Markdown tables, one per axis.

    :param table: One row per entry and condition.
    :returns: Markdown text.
    """

    def cell(row: pd.Series, measure: str) -> str:
        return f"{row[f'{measure}_mean']:.3f} ± {row[f'{measure}_std']:.3f}"

    similarity = [
        "| model | condition | pairs | silent | unplayable | MSS ↓ | wMFCC ↓ | SOT ↓ | RMS ↑ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    adherence = [
        "| model | condition | target | RPA ↑ | RCA ↑ | voicing recall ↑ | loudness L1 ↓ "
        "| centroid L1 ↓ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in table.iterrows():
        name, condition = row["display_name"], row["condition"]
        similarity.append(
            f"| {name} | {condition} | {row['pairs']} | {row['silent_share']:.1%} "
            f"| {row['unplayable_share']:.1%} | "
            + " | ".join(cell(row, measure) for measure in AUDIO)
            + " |"
        )
        for target, _ in TARGETS:
            pitch = [f"{row[f'{target}_{measure}_pooled']:.3f}" for measure in PITCH]
            tracks = [
                cell(row, f"{target}_{measure}") for measure in ("loudness_l1", "centroid_l1")
            ]
            adherence.append(
                f"| {name} | {condition} | {target} | " + " | ".join(pitch + tracks) + " |"
            )
    return "\n".join(
        [
            "# Steering evaluation",
            "",
            "## Similarity to the reference",
            "",
            "Mean ± standard deviation over renders. Silent renders are included.",
            "",
            *similarity,
            "",
            "## Adherence to the control and to the reference",
            "",
            "RPA, RCA and voicing recall against the target's sketch, over all target-voiced "
            "frames pooled; L1 in stored sketch units as mean ± standard deviation over renders.",
            "",
            *adherence,
            "",
        ]
    )


def _number(value: object) -> object:
    """Make a value JSON can hold.

    :param value: Scalar.
    :returns: ``None`` for NaN, a plain number for a numpy one, else ``value``.
    """
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    return value.item() if isinstance(value, np.generic) else value


def main() -> None:
    """Write the baselines, the table and the examples of the grid named on the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--examples", type=int, default=3, help="Pairs to listen to.")
    parser.add_argument("--example-strengths", type=float, nargs="+", default=[0.0, 2.0, 8.0])
    parser.add_argument("--seed", type=int, default=0, help="Picks the example pairs.")
    parser.add_argument("--workers", type=int, default=16, help="Baseline render and metrics.")
    args = parser.parse_args()
    out: Path = args.out

    entries = sorted(
        (json.loads(path.read_text()) for path in out.glob("runs/*/entry.json")),
        key=lambda entry: entry["order"],
    )
    strengths = sorted(float(s) for s in entries[0]["strengths"])
    first = out / "runs" / entries[0]["key"] / strength_condition(strengths[0])
    baselines = {
        name: per_sample(make_baseline(out, first, name, args.workers)) for name in BASELINES
    }
    pairs = len(baselines["reference"])
    cfg = run_config(first)
    test_rows = lance.dataset(str(Path(cfg.datamodule.dataset_root) / "test.lance")).count_rows()
    controls = control_rows(test_rows, cfg.datamodule.control_seed)

    records, rows, renders, entry_runs = {}, [], {}, {}
    for entry in entries:
        key = entry["key"]
        conditions = {strength_condition(s): s for s in strengths} | {MATCHED: None}
        # A strength-constant entry ran its first strength only and stands for every one.
        runs = {
            name: out
            / "runs"
            / key
            / (
                strength_condition(strengths[0])
                if entry.get("strength_constant") and name != MATCHED
                else name
            )
            for name in conditions
        }
        records[key] = entry_record(entry, sorted(set(runs.values())), pairs)
        entry_runs[key] = runs
        frames = {**baselines, **{name: per_sample(run) for name, run in runs.items()}}
        for name, frame in frames.items():
            renders[key, name] = frame
            strength = conditions.get(name)
            if name == MATCHED:
                strength = records[key]["matched_sketch_cfg_strength"]
            rows.append(
                {
                    "model": key,
                    "condition": name,
                    "sketch_cfg_strength": strength,
                    **summarise(frame),
                    "display_name": entry["display_name"],
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / "table.csv", index=False)
    (out / "table.md").write_text(table_markdown(table))

    entry_fields = {
        "model_name": "display_name",
        "page": "page",
        "sketch_time": "sketch_time",
        "mel_time": "mel_time",
        "stamp_time": "stamp_time",
        "dropped_groups": "dropped_groups",
        "ast_kept": "ast_kept",
        "constant_by_construction": "constant_by_construction",
        "mel_kept": "mel_kept",
    }
    by_condition = table.set_index(["model", "condition"])
    steered = table[table["condition"].str.startswith("strength_")]
    manifest_table = [
        {
            "model": row["model"],
            **{name: records[row["model"]][field] for name, field in entry_fields.items()},
            "strength": row["sketch_cfg_strength"],
            "pairs": row["pairs"],
            "silent_share": row["silent_share"],
            "unplayable_share": row["unplayable_share"],
            "timbre_mean": row[f"{TIMBRE['key']}_mean"],
            "timbre_std": row[f"{TIMBRE['key']}_std"],
            **{
                f"{prefix}{name}": row[f"{target}_{name}_pooled"]
                for target, prefix in TARGETS
                for name in PITCH
            },
            **{
                f"{prefix}{name}_{stat}": row[f"{target}_{name}_{stat}"]
                for target, prefix in TARGETS
                for name in ("loudness_l1", "centroid_l1")
                for stat in ("mean", "std")
            },
        }
        for _, row in steered.iterrows()
    ]
    anchors = {
        key: {
            "reference_rpa_own": by_condition.loc[(key, "reference"), "reference_rpa_pooled"],
            "control_rpa_own": by_condition.loc[(key, "control"), "control_rpa_pooled"],
            "chance_rpa": by_condition.loc[(key, "reference"), "control_rpa_pooled"],
            "matched_rpa_own": by_condition.loc[(key, MATCHED), "reference_rpa_pooled"],
            "matched_timbre_mean": by_condition.loc[(key, MATCHED), f"{TIMBRE['key']}_mean"],
            "control_timbre_mean": by_condition.loc[(key, "control"), f"{TIMBRE['key']}_mean"],
        }
        for key in records
    }

    examples = out / "examples"
    shutil.rmtree(examples, ignore_errors=True)
    picks = sorted(np.random.default_rng(args.seed).choice(pairs, args.examples, replace=False))
    example_pairs = []
    for number, sample in enumerate(picks):
        pair_dir = examples / f"pair_{number:03d}"
        pair_dir.mkdir(parents=True)
        files = []
        for role, source in (
            (
                "reference",
                out / "baselines" / "reference" / "audio" / f"sample_{sample}" / "target.wav",
            ),
            ("control", out / "baselines" / "control" / "audio" / f"sample_{sample}" / "pred.wav"),
        ):
            shutil.copyfile(source, pair_dir / f"{role}.wav")
            files.append(
                {
                    "role": role,
                    "model": None,
                    **dict.fromkeys(entry_fields),
                    "strength": None,
                    "label": role.capitalize(),
                    "file": f"{pair_dir.name}/{role}.wav",
                    "silent": bool(renders[entries[0]["key"], role]["silent"].iloc[sample]),
                    "unplayable": False,
                    "metrics": None,
                }
            )
        for entry in entries:
            key = entry["key"]
            for strength in (s for s in args.example_strengths if s in strengths):
                condition = strength_condition(strength)
                name = f"{key}__{condition}.wav"
                shutil.copyfile(
                    entry_runs[key][condition] / "audio" / f"sample_{sample}" / "pred.wav",
                    pair_dir / name,
                )
                render = renders[key, condition].iloc[sample]
                files.append(
                    {
                        "role": "render",
                        "model": key,
                        **{field: records[key][source] for field, source in entry_fields.items()},
                        "strength": strength,
                        "label": "Generated",
                        "file": f"{pair_dir.name}/{name}",
                        "silent": bool(render["silent"]),
                        "unplayable": False,
                        "metrics": {
                            "timbre": render[TIMBRE["key"]],
                            "rpa": render["control_rpa"],
                            "loudness_l1": render["control_loudness_l1"],
                            "centroid_l1": render["control_centroid_l1"],
                        },
                    }
                )
        example_pairs.append(
            {
                "pair": number,
                "reference_row": int(sample),
                "control_row": int(controls[sample]),
                "rows": files,
            }
        )
    manifest = {
        "placeholder": False,
        "source": records,
        "strengths": strengths,
        "timbre_measure": TIMBRE,
        "table": manifest_table,
        "anchors": anchors,
        "pairs": example_pairs,
    }
    text = json.dumps(manifest, indent=2, default=_number)
    # NaN reaches JSON as a bare constant; the page reads it as null.
    manifest = json.loads(text, parse_constant=lambda _: None)
    (examples / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
