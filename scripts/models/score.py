"""Score an exported bundle on validation rows: note key, and audio distance after rendering.

Every prediction comes from the bundle's ``solve.onnx`` under onnxruntime, fed the raw
validation clip as content and sketch, Euler at the manifest's defaults. On CPU 200 steps take
minutes per clip under load; ``--provider cuda`` needs onnxruntime's GPU build, which the lock
file does not have: ``uv run --no-sync --with "onnxruntime-gpu[cuda,cudnn]" python ...``.

  keys   rows 0..N-1 of the stored dataset (their source clips): note key and parameter error
  audio  rows 0..N-1 of the audio dataset: prediction rendered by the synth's WCLAP, compared
         with the clip by the third-octave band profile; a folder per row for listening

Typical usage::

    .venv/bin/python scripts/models/score.py keys --bundle bundle --source /data/audio \\
        --stored /data/derived --rows 512 --param-spec surge_simple \\
        --out local/models/joint_mel/keys.json
    .venv/bin/python scripts/models/score.py audio --bundle bundle --source /data/audio \\
        --rows 64 --param-spec surge_simple --out local/models/samples/joint_mel
"""

import argparse
import itertools
import json
import logging
import multiprocessing
import struct
import sys
from pathlib import Path

import lance
import numpy as np
import onnxruntime
import torch

from synth_setter.params import ParamSpec, decode_model_output, require_note_params
from synth_setter.render import RenderConfig, make_renderer
from synth_setter.render_wclap import WclapRenderer
from synth_setter.synths import resolve_param_spec

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
RATE, FRAMES = 44_100, 176_400
# The headless test's threshold, as scripts/match_quality of the match-quality PR uses it.
MATCH_PROFILE_LIMIT_DB = 6.0
# The match-quality run drew its noise for 64 rows and 6 draws at once; the rows keep theirs.
AUDIO_NOISE_ROWS = 70
THREADS = 4
_session: onnxruntime.InferenceSession | None = None


def _open(path: str, provider: str) -> None:
    """Open the graph once per worker process.

    :param path: ``solve.onnx``.
    :param provider: ``cpu`` or ``cuda``.
    :raises RuntimeError: The CUDA provider was asked for and did not load.
    """
    global _session  # noqa: PLW0603 — one session per worker
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.log_severity_level = 3
    name = "CPUExecutionProvider"
    if provider == "cuda":
        # The GPU build's own CUDA libraries, not the ones torch loaded.
        onnxruntime.preload_dlls()
        name = "CUDAExecutionProvider"
    _session = onnxruntime.InferenceSession(path, options, providers=[name])
    if _session.get_providers()[0] != name:
        raise RuntimeError(f"onnxruntime did not load {name}")


type _Job = tuple[str, int, int, np.ndarray, dict[str, dict[str, object]]]


def _solve(job: _Job) -> np.ndarray:
    """Run the graph on one clip.

    :param job: Audio dataset path, the content row, the sketch row, the noise, and the
        manifest's inputs with any overridden defaults.
    :returns: ``(params,)`` model-space state.
    """
    root, row, sketch_row, noise, inputs = job
    assert _session is not None
    taken = lance.dataset(root).take([row, sketch_row], columns=["audio"]).to_pydict()["audio"]
    clips = {
        name: np.asarray(audio, dtype=np.float32).reshape(1, 2, -1)
        for name, audio in zip(("content", "sketch"), (taken[0], taken[-1]), strict=True)
    }
    feeds = {}
    for graph_input in _session.get_inputs():
        declared = inputs[graph_input.name]
        if declared["kind"] == "audio":
            feeds[graph_input.name] = clips[graph_input.name]
        elif declared["kind"] == "noise":
            feeds[graph_input.name] = noise[None]
        else:
            dtype = np.int64 if graph_input.type == "tensor(int64)" else np.float32
            feeds[graph_input.name] = np.array([declared["default"]], dtype=dtype)
    return np.asarray(_session.run(None, feeds)[0])[0]


def solve_rows(
    bundle: Path,
    root: Path,
    rows: list[int],
    noise: np.ndarray,
    overrides: list[str],
    workers: int,
    provider: str,
) -> np.ndarray:
    """Predict every row through the bundle's graph.

    :param bundle: Bundle directory.
    :param root: Audio dataset root.
    :param rows: Rows of its ``val.lance``.
    :param noise: ``(rows, params)`` initial states.
    :param overrides: ``name=value`` settings replacing manifest defaults.
    :param workers: Worker processes, each with its own session.
    :param provider: ``cpu`` or ``cuda``.
    :returns: ``(rows, params)`` model-space states.
    """
    inputs = declared_inputs(bundle, dict(override.split("=") for override in overrides))
    jobs = [(str(root / "val.lance"), row, row, noise[i], inputs) for i, row in enumerate(rows)]
    return solve_jobs(bundle, jobs, workers, provider)


def declared_inputs(bundle: Path, overrides: dict[str, str]) -> dict[str, dict[str, object]]:
    """Return the manifest's inputs by name, with some defaults replaced.

    :param bundle: Bundle directory.
    :param overrides: Setting name to its value.
    :returns: Manifest input rows by name.
    """
    manifest = json.loads((bundle / "manifest.json").read_text())
    inputs = {row["name"]: dict(row) for row in manifest["inputs"]}
    for name, value in overrides.items():
        inputs[name]["default"] = float(value)
    return inputs


def solve_jobs(bundle: Path, jobs: list[_Job], workers: int, provider: str) -> np.ndarray:
    """Run the bundle's graph over jobs in worker processes.

    :param bundle: Bundle directory.
    :param jobs: One job per prediction.
    :param workers: Worker processes, each with its own session.
    :param provider: ``cpu`` or ``cuda``.
    :returns: ``(jobs, params)`` model-space states.
    """
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, _open, (str(bundle / "solve.onnx"), provider)) as pool:
        return np.stack(pool.map(_solve, jobs, chunksize=1))


def note_of(state: np.ndarray, spec: ParamSpec) -> tuple[int, tuple[float, float]]:
    """Decode the note of one model-space row.

    :param state: Model-space parameters.
    :param spec: Spec the row is encoded with.
    :returns: Key, and the note's start and end in seconds.
    """
    _, note = decode_model_output(np.asarray(state, dtype=np.float32), spec)
    midi = require_note_params(note)
    start, end = midi["note_start_and_end"]
    return midi["pitch"], (float(start), float(end))


def key_summary(states: np.ndarray, target: np.ndarray, spec: ParamSpec) -> dict[str, object]:
    """Compare predicted and true note keys and parameters.

    :param states: ``(rows, params)`` predictions.
    :param target: ``(rows, params)`` truth in model space.
    :param spec: Spec the rows are encoded with.
    :returns: Key and parameter error statistics.
    """
    pairs = zip(states, target, strict=True)
    off = np.array([abs(note_of(a, spec)[0] - note_of(b, spec)[0]) for a, b in pairs])
    return {
        "rows": len(off),
        "key_exact": float((off == 0).mean()),
        "key_within_1": float((off <= 1).mean()),
        "key_abs_error_mean": float(off.mean()),
        "key_abs_error_median": float(np.median(off)),
        "param_mae_model_space": float(np.abs(states - target).mean()),
    }


def band_profile(mono: np.ndarray) -> np.ndarray:
    """Return third-octave band levels in dB relative to the loudest, floored at -60.

    :param mono: Mono samples.
    :returns: 24 band levels.
    """
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / RATE)
    edges = 50 * 2 ** (np.arange(25) / 3)
    energy = np.array(
        [spectrum[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in itertools.pairwise(edges)]
    )
    level = 10 * np.log10(energy + 1e-12)
    return np.maximum(level - level.max(), -60)


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return the mean absolute band profile difference of two clips in dB.

    :param a: ``(channels, frames)`` samples.
    :param b: ``(channels, frames)`` samples.
    :returns: The distance.
    """
    return float(np.abs(band_profile(a.mean(axis=0)) - band_profile(b.mean(axis=0))).mean())


def write_wav(path: Path, audio: np.ndarray) -> None:
    """Write float32 stereo audio as 16-bit PCM.

    :param path: Output file.
    :param audio: ``(2, frames)`` samples.
    """
    pcm = np.round(np.clip(audio, -1, 1) * 32767).astype("<i2").T.tobytes()
    sizes = (36 + len(pcm), 16, 1, 2, RATE, RATE * 4, 4, 16, len(pcm))
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI", b"RIFF", sizes[0], b"WAVE", b"fmt ", *sizes[1:8], b"data", sizes[8]
    )
    path.write_bytes(header + pcm)


def wclap(node: str, param_spec: str) -> WclapRenderer:
    """Build the synth's WCLAP renderer at clock seed 0.

    :param node: Node.js executable.
    :param param_spec: Registered name of the synth.
    :returns: The renderer.
    """
    renderer = make_renderer(
        RenderConfig.model_validate(
            {
                "param_spec": param_spec,
                "sample_rate": RATE,
                "channels": 2,
                "velocity": resolve_param_spec(param_spec).velocity,
                "signal_duration_seconds": FRAMES / RATE,
                "backend": "wclap",
                "wclap": {
                    "module_path": str(REPO / "wclap/module.wasm"),
                    "node_path": node,
                    "seed": 0,
                },
            }
        )
    )
    assert isinstance(renderer, WclapRenderer)
    return renderer


def keys(args: argparse.Namespace) -> None:
    """Predict the stored dataset's first rows and write the key summary and the states.

    :param args: Parsed command line.
    """
    stored = lance.dataset(str(args.stored / "val.lance"))
    taken = stored.take(list(range(args.rows)), columns=["source_row", "param_array"]).to_pydict()
    target = np.asarray(taken["param_array"], dtype=np.float32) * 2 - 1
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(target.shape, generator=generator).numpy()
    states = solve_rows(
        args.bundle, args.source, taken["source_row"], noise, args.set, args.workers, args.provider
    )
    result = {
        "bundle": str(args.bundle),
        "settings": args.set,
        "provider": args.provider,
        **key_summary(states, target, resolve_param_spec(args.param_spec)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    np.savez(args.out.with_suffix(".npz"), states=states, target=target)
    log.info("%s", json.dumps(result))


def audio(args: argparse.Namespace) -> None:  # noqa: PLR0915 — one row loop, top to bottom
    """Predict, render and score the audio dataset's first rows; write a folder per row.

    :param args: Parsed command line.
    """
    rows = list(range(args.rows))
    table = lance.dataset(str(args.source / "val.lance")).take(rows, columns=["param_array"])
    target = np.asarray(table.to_pydict()["param_array"], dtype=np.float32) * 2 - 1
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn((AUDIO_NOISE_ROWS, target.shape[1]), generator=generator).numpy()
    states = solve_rows(
        args.bundle, args.source, rows, noise, args.set, args.workers, args.provider
    )
    renderer = wclap(args.node, args.param_spec)
    spec = resolve_param_spec(args.param_spec)
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = lance.dataset(str(args.source / "val.lance"))
    index = []
    for row, state, truth in zip(rows, states, target, strict=True):
        folder = args.out / f"val-row-{row:03d}"
        folder.mkdir(exist_ok=True)
        clip = dataset.take([row], columns=["audio"]).to_pydict()["audio"][0]
        reference = np.asarray(clip, dtype=np.float32).reshape(2, -1)
        synth, _ = decode_model_output(state, spec)
        true_synth, _ = decode_model_output(truth, spec)
        (key, span), (true_key, true_span) = note_of(state, spec), note_of(truth, spec)
        playable = 0.0 <= span[0] < span[1] <= FRAMES / RATE
        rerender = renderer.render(true_synth, true_key, spec.velocity, true_span)
        write_wav(folder / "reference.wav", reference)
        write_wav(folder / "truth-rerender.wav", rerender)
        metrics = {
            "sample": folder.name,
            "truth_key": true_key,
            "predicted_key": key,
            "predicted_note_seconds": list(span),
            "predicted_note_playable": playable,
            "match_profile_db": None,
            "truth_rerender_profile_db": distance(rerender, reference),
            "param_mae_model_space": float(np.abs(state - truth).mean()),
        }
        if playable:
            match = renderer.render(synth, key, spec.velocity, span)
            write_wav(folder / "match.wav", match)
            metrics["match_profile_db"] = distance(match, reference)
        metrics["pass"] = bool(playable and metrics["match_profile_db"] < MATCH_PROFILE_LIMIT_DB)
        params = {"predicted": {"synth": synth, "key": key, "note_seconds": list(span)}}
        (folder / "params.json").write_text(json.dumps(params, indent=1, default=float) + "\n")
        (folder / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
        index.append(metrics)
    renderer.close()
    scored = np.array([m["match_profile_db"] for m in index if m["match_profile_db"] is not None])
    oracle = np.array([m["truth_rerender_profile_db"] for m in index])
    unplayable = sum(not m["predicted_note_playable"] for m in index)
    summary = {
        "bundle": str(args.bundle),
        "settings": args.set,
        "provider": args.provider,
        "limit_db": MATCH_PROFILE_LIMIT_DB,
        "unplayable_predicted_note": unplayable,
        "match_profile_db_median": float(np.median(scored)),
        "match_profile_db_mean": float(scored.mean()),
        "match_profile_db_p90": float(np.percentile(scored, 90)),
        "match_at_or_over_limit": int((scored >= MATCH_PROFILE_LIMIT_DB).sum()) + unplayable,
        "truth_rerender_profile_db_median": float(np.median(oracle)),
        "truth_rerender_at_or_over_limit": int((oracle >= MATCH_PROFILE_LIMIT_DB).sum()),
        **key_summary(states, target, spec),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    log.info("%s", json.dumps(summary))


SWITCH_GROUPS = ("loudness", "centroid", "pitch")
# Semitones (three pitch bins each) a rendered frame's pitch may be off and still follow.
_PITCH_BINS = 3


def adherence(rendered: np.ndarray, sketch: np.ndarray) -> dict[str, float | None]:
    """Score how a render follows a sketch, per group, as the estimate's switch experiment did.

    :param rendered: ``(channels, frames)`` sketch of the rendered prediction.
    :param sketch: ``(channels, frames)`` sketch of the clip that was the sketch input.
    :returns: Mean abs error of loudness and centroid; one minus the share of the sketch's
        voiced frames whose rendered pitch is voiced and within a semitone; mel mean squared
        error. Pitch is ``None`` when the sketch has no voiced frame.
    """
    pitch, theirs = sketch[2:386], rendered[2:386]
    voiced = pitch.max(0) >= 0.1
    hit = (np.abs(pitch.argmax(0) - theirs.argmax(0)) <= _PITCH_BINS) & (theirs.max(0) >= 0.1)
    return {
        "loudness": float(np.abs(rendered[0] - sketch[0]).mean()),
        "centroid": float(np.abs(rendered[1] - sketch[1]).mean()),
        "pitch": float(1 - hit[voiced].mean()) if voiced.any() else None,
        "mel": float(((rendered[386:] - sketch[386:]) ** 2).mean()),
    }


def switches(args: argparse.Namespace) -> None:  # noqa: PLR0915 — one table, top to bottom
    """Measure what a joint bundle's keep inputs do: the estimate's switch experiment.

    Variants: every group on, each group's keep input at 0, and no sketch. Matched design
    (a row's own clip as its sketch): parameter error and note key. Swapped design (the clip
    half the rows further on as the sketch): the prediction is rendered and scored for how it
    follows that clip, per group, with the bundle's own front ends.

    :param args: Parsed command line.
    """
    # Imported here: only this command builds the torch front ends.
    from synth_setter.export import SAMPLES, Solve
    from synth_setter.model import VSTFlowMatchingModule

    rows = list(range(args.rows))
    swapped = [(row + args.rows // 2) % args.rows for row in rows]
    root = str(args.source / "val.lance")
    table = lance.dataset(root).take(rows, columns=["param_array", "audio"]).to_pydict()
    target = np.asarray(table["param_array"], dtype=np.float32) * 2 - 1
    noise = torch.randn(target.shape, generator=torch.Generator().manual_seed(0)).numpy()
    variants = {"all": {}, "none": {"use_sketch": "0"}}
    variants |= {f"off_{group}": {f"keep_{group}": "0"} for group in SWITCH_GROUPS}
    jobs, legs = [], []
    for name, overrides in variants.items():
        inputs = declared_inputs(args.bundle, overrides)
        for design, sketch_rows in (("matched", rows), ("swapped", swapped)):
            legs.append((name, design))
            jobs += [(root, row, sketch_rows[i], noise[i], inputs) for i, row in enumerate(rows)]
    solved = solve_jobs(args.bundle, jobs, args.workers, args.provider)
    states = dict(zip(legs, solved.reshape(len(legs), args.rows, -1), strict=True))

    model = VSTFlowMatchingModule.load_from_checkpoint(
        args.ckpt, map_location="cpu", weights_only=False
    ).eval()
    with np.load(args.stats) as stats:
        solve = Solve(model, stats["mean"], stats["std"], "euler").eval()
    defaults = {
        row.name: torch.tensor(
            [row.default], dtype=torch.int64 if row.dtype == "int64" else torch.float32
        )
        for row in solve.inputs
        if row.kind == "value"
    }

    def sketch_of(clip: np.ndarray) -> np.ndarray:
        waveform = torch.from_numpy(np.asarray(clip, dtype=np.float32).reshape(1, 2, SAMPLES))
        with torch.no_grad():
            return solve._controls(waveform, defaults)[0].numpy()

    references = [sketch_of(np.asarray(clip, dtype=np.float32)) for clip in table["audio"]]
    renderer = wclap(args.node, args.param_spec)
    spec = resolve_param_spec(args.param_spec)
    result: dict[str, object] = {
        "bundle": str(args.bundle),
        "rows": args.rows,
        "provider": args.provider,
        "matched": {},
        "swapped": {},
    }
    for (name, design), leg in states.items():
        if design == "matched":
            result["matched"][name] = key_summary(leg, target, spec)  # type: ignore[index]
            continue
        scores: dict[str, list[float]] = {group: [] for group in (*SWITCH_GROUPS, "mel")}
        unplayable = 0
        for index, state in enumerate(leg):
            synth, _ = decode_model_output(state, spec)
            key, span = note_of(state, spec)
            if not 0.0 <= span[0] < span[1] <= FRAMES / RATE:
                unplayable += 1
                continue
            rendered = sketch_of(renderer.render(synth, key, spec.velocity, span))
            for group, value in adherence(rendered, references[swapped[index]]).items():
                if value is not None:
                    scores[group].append(value)
        result["swapped"][name] = {  # type: ignore[index]
            **{group: float(np.mean(values)) for group, values in scores.items()},
            "unplayable": unplayable,
        }
        log.info("%s %s", name, json.dumps(result["swapped"][name]))  # type: ignore[index]
    renderer.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    log.info("%s", json.dumps(result["matched"]))


def main() -> None:
    """Run the command named on the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("keys", "audio", "switches"))
    parser.add_argument("--ckpt", help="For switches: a checkpoint, for its sketch front ends.")
    parser.add_argument("--stats", help="For switches: its stats.npz.")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--param-spec", required=True, help="Registered name of the synth the bundle is of."
    )
    parser.add_argument("--source", type=Path, required=True, help="Root with val.lance audio.")
    parser.add_argument("--stored", type=Path, help="Root with stored columns; for keys.")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--set", nargs="*", default=[], help="name=value settings.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--provider", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--node", default="node")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    {"keys": keys, "audio": audio, "switches": switches}[args.command](args)


if __name__ == "__main__":
    main()
