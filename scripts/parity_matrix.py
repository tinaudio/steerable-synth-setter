"""The parity matrix of the v2 suite: one sound, one seed, every prediction path.

Legs, all on ``reference.wav`` with noise ``gaussianNoise(17, width)``, both guidances 2:

- ``original-ckpt``: the checkpoint under the full repository's code
  (``scripts/parity_original.py``), live or as recorded in ``tests/data/parity_original_rk4.npz``;
- ``demo``: the online demo: the v1 bundle's four graphs under onnxruntime with the v1 worker's
  sampler, and the records the demo published (``parity-records.json``,
  ``reference-expected-<steps>.json``);
- ``converted-ckpt``: the same checkpoint as this repository loads it, under this repository's
  torch code;
- ``v2-onnx``: the v2 bundle ``synth-setter-export`` writes: under onnxruntime here, and the
  record of a match through the studio's UI under onnxruntime-web (``v2-match.mjs``).

Then the WCLAP renders of ``demo``, ``converted-ckpt`` and ``v2-onnx``.

Rows with a tolerance run torch on the CPU; one outside its tolerance makes the exit code 1.
With a GPU the torch rows run again there, twice, and are reported without a verdict, beside the
difference of the two runs and the difference from the CPU.

The reference sound, the studio's noise generator and the demo's records are read from a checkout
of the DAW repository (``tinaudio/webdaw-sound-match``), named by ``--daw``. Rows whose files are
absent are listed as not run.

Typical usage::

    python scripts/parity_matrix.py --daw ../webdaw-sound-match
    python scripts/parity_matrix.py --daw ../webdaw-sound-match --browser euler:20:record.json

The record, on Linux x86-64::

    python scripts/parity_matrix.py --daw ../webdaw-sound-match \
        --original-python /path/to/full-repo/.venv/bin/python --write-record
"""

import argparse
import hashlib
import json
import logging
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import lance
import numpy as np
import onnxruntime
import pyarrow as pa
import soundfile
import torch

from synth_setter.export import SAMPLE_RATE, SAMPLES, Solve, export_bundle
from synth_setter.fill import make_spectrogram, pool_stored_sketch
from synth_setter.model import SampleMethod, VSTFlowMatchingModule
from synth_setter.params import EventModule, EventTensors
from synth_setter.render import RenderConfig, make_renderer
from synth_setter.render_wclap import WclapRenderer
from synth_setter.sketch import SKETCH_PITCH_SLICE
from synth_setter.sketch_adherence import extract_sketch_controls_batch
from synth_setter.utils import local_file

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
DEMO = (
    "hf://khaledtin/surge-browser-comparison@16be86f391829413923322ff9f2185a5bad4d69c"
    "/checkpoints/simple-sketch"
)
# Inside a checkout of the DAW repository (--daw).
DAW_E2E = "sound-match/e2e/opendaw"
DAW_NOISE_MODULE = "packages/app/studio/public/sound-match/fdn/noise.mjs"
SEED, CFG = 17, 2.0
# Same weights, same arithmetic: this repository's load must repeat the original's bits.
TOLERANCE_MODEL = 0.0
# Different graph bytes and kernels round differently; the demo's own bar for a re-export.
TOLERANCE_GRAPH = 1e-5
# The graph's float32 front ends against the dataset's float64 ones.
TOLERANCE_FEATURES = 1e-3
ROWS: list[dict[str, object]] = []
NOT_RUN: list[dict[str, str]] = []
SAMPLERS: tuple[SampleMethod, ...] = ("euler", "rk4")


def compare(
    pair: str,
    what: str,
    a: np.ndarray,
    b: np.ndarray,
    tolerance: float | None,
    device: str = "cpu",
) -> float:
    """Record the largest absolute difference of one pair and whether it is within tolerance.

    :param pair: Legs compared, for the table.
    :param what: Setting and space compared.
    :param a: First values.
    :param b: Second values, same shape.
    :param tolerance: Largest difference allowed, or ``None`` for a reported-only row.
    :param device: Device the torch side ran on.
    :returns: The largest absolute difference.
    """
    delta = float(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)).max())
    verdict = "reported" if tolerance is None else "ok" if delta <= tolerance else "FAIL"
    ROWS.append(
        {
            "pair": pair,
            "what": what,
            "device": device,
            "max_abs": delta,
            "tolerance": tolerance,
            "verdict": verdict,
        }
    )
    log.info("%-32s %-5s %-62s %.3e %s", pair, device, what, delta, verdict)
    return delta


def skip(rows: str, why: str) -> None:
    """Record rows that did not run.

    :param rows: The rows, as the table would name them.
    :param why: What was missing.
    """
    NOT_RUN.append({"rows": rows, "why": why})
    log.info("not run: %s (%s)", rows, why)


def sha256(path: Path) -> str:
    """Hash a file.

    :param path: File to read.
    :returns: Its SHA-256, in hex.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded(module: EventModule, state: np.ndarray) -> np.ndarray:
    """Decode a model-space row with the spec's event module.

    :param module: Event module of the checkpoint's parameter spec.
    :param state: ``(1, width)`` model-space parameters.
    :returns: The parameter values, the note key, and the note's start and end in seconds.
    """
    values, key, times = module.decode(torch.from_numpy(np.asarray(state, dtype=np.float32)))
    return np.concatenate([values.numpy(), [float(key)], times.numpy()])


def record_vector(
    module: EventModule, parameters: list[dict[str, Any]], note: dict[str, Any]
) -> np.ndarray:
    """Put a published record's named parameters and note into the layout of :func:`decoded`.

    :param module: Event module of the checkpoint's parameter spec.
    :param parameters: ``{"name", "value"}`` rows named as the plugin reports them.
    :param note: ``pitch`` and ``note_start_and_end``.
    :returns: Values in spec order, the key, the start and end.
    """
    reported = json.loads((REPO / "tests/data/wclap_hello_params.json").read_text())
    name_of = {clap_id: name for clap_id, name in reported}
    by_name = {row["name"]: row["value"] for row in parameters}
    values = [by_name[name_of[clap_id]] for clap_id in module.get_buffer("param_id").tolist()]
    return np.array([*values, note["pitch"], *note["note_start_and_end"]], dtype=np.float64)


def browser_vector(record: dict[str, Any]) -> np.ndarray:
    """Put a worker record's event columns into the layout of :func:`decoded`.

    :param record: Record written by ``v2-match.mjs``.
    :returns: Values in spec order, the key, the start and end.
    """
    outputs = record["outputs"]
    return np.array(
        [*outputs["param_value"], outputs["note_key"][0], *outputs["note_time"]], dtype=np.float64
    )


def chromium_pcm16(path: Path) -> np.ndarray:
    """Decode a 16-bit sound to the float32 samples Chromium's ``decodeAudioData`` gives the studio.

    Chromium scales negative samples by 1/32768 and positive ones by 1/32767, in float32;
    a symmetric decode differs by 1.5e-6 on the reference sound, which moves predictions 2e-5.

    :param path: Stereo 16-bit PCM file at the bundle's sample rate and clip length.
    :returns: ``(1, 2, SAMPLES)`` float32 samples.
    """
    pcm, rate = soundfile.read(path, dtype="int16", always_2d=True)
    assert rate == SAMPLE_RATE and pcm.shape == (SAMPLES, 2)
    scale = np.where(pcm < 0, np.float32(1 / 32768), np.float32(1 / 32767))
    return np.ascontiguousarray((pcm.astype(np.float32) * scale).T)[None]


def js_noise(node: str, module: Path, width: int) -> np.ndarray:
    """Draw the studio's noise with the studio's own generator.

    :param node: Node.js executable.
    :param module: The studio's ``noise.mjs``.
    :param width: Parameter-vector width.
    :returns: ``(1, width)`` float32 noise.
    """
    script = (
        f"const {{gaussianNoise}} = await import({json.dumps(module.resolve().as_uri())});"
        f"console.log(JSON.stringify(Array.from(gaussianNoise({SEED}, {width}))));"
    )
    out = subprocess.run(  # noqa: S603 — fixed arguments, no shell
        [node, "--input-type=module", "-e", script], check=True, capture_output=True, text=True
    )
    return np.array(json.loads(out.stdout), dtype=np.float32)[None]


def v1_sample(
    bundle: Path, audio: np.ndarray, noise: np.ndarray, sampler: str, steps: int
) -> np.ndarray:
    """Run the v1 bundle as the demo's worker does: four graphs and its JavaScript sampler.

    :param bundle: Directory of the v1 bundle.
    :param audio: ``(1, 2, SAMPLES)`` float32 sound, fed as content and as sketch.
    :param noise: ``(1, width)`` float32 initial state.
    :param sampler: ``euler`` or ``rk4``.
    :param steps: Step count.
    :returns: ``(1, width)`` float32 model-space parameters.
    """

    def session(name: str) -> onnxruntime.InferenceSession:
        return onnxruntime.InferenceSession(
            bundle / f"{name}.onnx", providers=["CPUExecutionProvider"]
        )

    (mel,) = session("frontend").run(None, {"waveform": audio})
    (controls,) = session("sketch").run(None, {"waveform": audio})
    encoded = dict(
        zip(
            ("conditioning", "controls", "null_controls"),
            session("conditioning").run(
                None,
                {"mel": mel, "sketch_ctrl": controls, "sketch_keep": np.ones((1, 3), np.float32)},
            ),
            strict=True,
        )
    )
    # guidance.mjs, mode "both": unconditional, sketch-only, content-only, full.
    weights = np.array([1 - CFG, CFG - CFG, 0.0, CFG], dtype=np.float32)
    velocity = session("velocity")

    def field(x: np.ndarray, t: float) -> np.ndarray:
        feeds = {**encoded, "x": x, "t": np.array([[t]], np.float32), "branch_weights": weights}
        return np.asarray(velocity.run(None, feeds)[0])

    def advance(x: np.ndarray, slope: np.ndarray, dt: float) -> np.ndarray:
        # Float32Array.from(x, value => value + dt * slope): double arithmetic, stored as float32.
        return (x.astype(np.float64) + dt * slope.astype(np.float64)).astype(np.float32)

    x, t, dt = noise.copy(), 0.0, float(np.float32(1 / steps))
    for _ in range(steps):
        if sampler == "euler":
            x = advance(x, field(x, t), dt)
        else:
            half = float(np.float32(t + dt / 2))
            k1 = field(x, t)
            k2 = field(advance(x, k1, dt / 2), half)
            k3 = field(advance(x, k2, dt / 2), half)
            k4 = field(advance(x, k3, dt), float(np.float32(t + dt)))
            slope = (
                k1.astype(np.float64) + 2 * k2.astype(np.float64) + 2 * k3.astype(np.float64) + k4
            )
            x = (x.astype(np.float64) + (dt / 6) * slope).astype(np.float32)
        t = float(np.float32(t + dt))
    return x


def v2_sample(
    bundle: Path, audio: np.ndarray, noise: np.ndarray, steps: int
) -> tuple[np.ndarray, EventTensors]:
    """Run a v2 bundle as a host does: its graphs in order, every value input at its default.

    :param bundle: Directory of the v2 bundle.
    :param audio: ``(1, 2, SAMPLES)`` float32 sound, fed to every audio input.
    :param noise: ``(1, width)`` float32 noise.
    :param steps: Value of the ``steps`` input.
    :returns: The model-space state and the event columns.
    """
    manifest = json.loads((bundle / "manifest.json").read_text())
    solve, events = (
        onnxruntime.InferenceSession(bundle / graph["file"], providers=["CPUExecutionProvider"])
        for graph in manifest["graphs"]
    )
    kinds = {row["name"]: row for row in manifest["inputs"]}
    feeds = {}
    for graph_input in solve.get_inputs():
        row = kinds[graph_input.name]
        dtype = np.int64 if graph_input.type == "tensor(int64)" else np.float32
        value = steps if row["name"] == "steps" else row.get("default")
        feeds[row["name"]] = {"audio": audio, "noise": noise}.get(
            row["kind"], np.array([value], dtype)
        )
    state = np.asarray(solve.run(None, feeds)[0])
    columns = events.run(None, {"state": state})
    names = [output.name for output in events.get_outputs()]
    return state, EventTensors(
        **{n: torch.from_numpy(c) for n, c in zip(names, columns, strict=True)}
    )


def profile_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mean difference of two clips' third-octave profiles in dB, the studio checks' timbre measure.

    :param a: Mono samples.
    :param b: Mono samples.
    :returns: The distance, as a zero-dimensional array.
    """
    return np.abs(band_profile(a) - band_profile(b)).mean()


def band_profile(samples: np.ndarray) -> np.ndarray:
    """Third-octave band levels in dB relative to the loudest band, floored at -60.

    :param samples: Mono samples.
    :returns: 24 band levels.
    """
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) ** 2
    freqs = np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)
    edges = 50 * 2 ** (np.arange(25) / 3)
    energy = np.array(
        [spectrum[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in zip(edges, edges[1:])]
    )
    level = 10 * np.log10(energy + 1e-12)
    return np.maximum(level - level.max(), -60)


def original_sample(
    python: str,
    checkpoint: str,
    features: dict[str, np.ndarray],
    device: str,
    steps: list[int],
    output: Path | None = None,
) -> dict[str, np.ndarray]:
    """Run ``scripts/parity_original.py`` under the full repository's interpreter.

    :param python: Interpreter of the full repository.
    :param checkpoint: Local checkpoint file.
    :param features: ``mel``, ``sketch_ctrl`` and ``noise``.
    :param device: Torch device.
    :param steps: Step counts.
    :param output: File to keep the samples in; ``None`` keeps none.
    :returns: One RK4 sample per step count, keyed ``rk4_<steps>``.
    """
    with tempfile.TemporaryDirectory() as scratch:
        stored = Path(scratch) / "features.npz"
        output = output or Path(scratch) / "out.npz"
        np.savez(
            stored,
            mel=features["mel"],
            sketch_ctrl=features["sketch_ctrl"],
            noise=features["noise"],
        )
        subprocess.run(  # noqa: S603 — fixed arguments, no shell
            [python, str(REPO / "scripts/parity_original.py"), checkpoint]
            + [str(stored), str(output), device, *map(str, steps)],
            check=True,
        )
        with np.load(output) as loaded:
            return {key: loaded[key] for key in loaded.files}


def original_identity(python: str) -> dict[str, str]:
    """Name the full repository behind an interpreter.

    :param python: Interpreter of the full repository.
    :returns: Its commit and torch version.
    """
    probe = "import synth_setter, torch; print(synth_setter.__file__); print(torch.__version__)"
    package, version = subprocess.run(  # noqa: S603 — fixed arguments, no shell
        [python, "-c", probe], check=True, capture_output=True, text=True
    ).stdout.split()
    commit = subprocess.run(  # noqa: S603 — fixed arguments, no shell
        [shutil.which("git") or "git", "-C", str(Path(package).parent), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {"commit": commit, "torch": version}


def write_samples(out: Path, reference: np.ndarray, renders: dict[str, np.ndarray]) -> None:
    """Write the renders to listen to: one folder per setting, a Lance dataset and a zip.

    :param out: Output directory.
    :param reference: ``(2, SAMPLES)`` reference sound.
    :param renders: ``(2, SAMPLES)`` renders keyed ``<leg> <sampler> <steps>``.
    """
    rows = []
    with zipfile.ZipFile(out / "samples.zip", "w") as archive:
        for name, audio in renders.items():
            leg, setting = name.split(" ", 1)
            folder = out / "samples" / setting.replace(" ", "-")
            folder.mkdir(parents=True, exist_ok=True)
            for stem, clip in (("reference", reference), (leg, audio)):
                soundfile.write(folder / f"{stem}.wav", clip.T, SAMPLE_RATE, subtype="FLOAT")
                if f"{folder.name}/{stem}.wav" not in archive.namelist():
                    archive.write(folder / f"{stem}.wav", f"{folder.name}/{stem}.wav")
            rows.append(
                {
                    "setting": setting,
                    "leg": leg,
                    "sample_rate": SAMPLE_RATE,
                    "audio": np.ascontiguousarray(audio, dtype=np.float32).ravel(),
                    "reference": np.ascontiguousarray(reference, dtype=np.float32).ravel(),
                }
            )
    lance.write_dataset(pa.Table.from_pylist(rows), out / "samples.lance", mode="overwrite")


def main(argv: list[str] | None = None) -> None:  # noqa: C901, PLR0912, PLR0915 — one table, top to bottom
    """Run every leg, write ``matrix.json`` and ``matrix.md``, exit 1 on a pair out of tolerance.

    :param argv: Explicit arguments; ``None`` reads ``sys.argv``.
    :raises ValueError: The record was made from another sound or noise than the checkout's.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--daw",
        type=Path,
        required=True,
        help="Checkout of tinaudio/webdaw-sound-match: the reference sound, noise and records.",
    )
    parser.add_argument("--ckpt", default=f"{DEMO}/model.ckpt", help="As ckpt_path elsewhere.")
    parser.add_argument("--stats", default=f"{DEMO}/stats.npz", help="Named as a checkpoint is.")
    parser.add_argument(
        "--original-python",
        help="Interpreter of the full repository; runs the original-ckpt leg live.",
    )
    parser.add_argument(
        "--original-record",
        type=Path,
        default=REPO / "tests/data/parity_original_rk4.npz",
        help="original-ckpt as recorded; read without --original-python.",
    )
    parser.add_argument(
        "--write-record",
        action="store_true",
        help="With --original-python: rewrite the record and the .json beside it.",
    )
    parser.add_argument("--steps", type=int, nargs="+", default=[20])
    parser.add_argument(
        "--v1-bundle", type=Path, help="The demo's v1 bundle; omitted, its rows are."
    )
    parser.add_argument(
        "--euler-bundle", type=Path, help="Default <out>/bundle-euler, exported when absent."
    )
    parser.add_argument("--rk4-bundle", type=Path, help="An RK4 export; omitted, its rows are.")
    parser.add_argument("--wclap-module", type=Path, default=REPO / "wclap/module.wasm")
    parser.add_argument("--node", default="node")
    parser.add_argument("--out", type=Path, default=REPO / "parity-out")
    parser.add_argument("--no-cuda", action="store_true", help="Leave out the reported CUDA rows.")
    parser.add_argument(
        "--browser",
        action="append",
        default=[],
        metavar="SAMPLER:STEPS:RECORD",
        help="A v2-match.mjs record made with that bundle and step count; repeatable.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    started = time.monotonic()

    model = VSTFlowMatchingModule.load_from_checkpoint(
        args.ckpt, map_location="cpu", weights_only=False
    ).eval()
    module = model._param_spec.event_module
    spec = model._sketch_controls
    assert module is not None and spec is not None
    e2e = args.daw / DAW_E2E
    audio = chromium_pcm16(e2e / "reference.wav")
    noise = js_noise(args.node, args.daw / DAW_NOISE_MODULE, model._param_spec.encoded_width)
    sources = {
        "checkpoint": {"uri": args.ckpt, "sha256": sha256(Path(local_file(args.ckpt)))},
        "stats": {"uri": args.stats, "sha256": sha256(Path(local_file(args.stats)))},
        "reference.wav": {"sha256": sha256(e2e / "reference.wav")},
        "noise": {"sha256": hashlib.sha256(noise.tobytes()).hexdigest(), "seed": SEED},
        "parity_original.py": {"sha256": sha256(REPO / "scripts/parity_original.py")},
    }

    # Features as the dataset pipeline makes them: what original-ckpt and converted-ckpt are both fed.
    with np.load(local_file(args.stats)) as stats:
        mean, std = stats["mean"], stats["std"]
    mel = ((make_spectrogram(torch.from_numpy(audio), SAMPLE_RATE).numpy() - mean) / std).astype(
        np.float32
    )
    controls = pool_stored_sketch(
        extract_sketch_controls_batch(torch.from_numpy(audio), SAMPLE_RATE)
    )
    pitch = controls[:, SKETCH_PITCH_SLICE]
    controls[:, SKETCH_PITCH_SLICE] = pitch.where(pitch >= spec.pitch_zero_threshold, 0.0)
    features = {"mel": mel, "sketch_ctrl": controls.numpy(), "noise": noise}

    def torch_states(device: str) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
        """Sample every setting from the dataset features and, by ``Solve``, from the sound.

        :param device: Torch device.
        :returns: Both states per sampler and step count.
        """
        model.to(device)
        batch = {
            name: torch.from_numpy(features[name]).to(device) for name in ("mel", "sketch_ctrl")
        }
        states = {}
        for sampler in SAMPLERS:
            model.hparams["sample_method"] = sampler
            solve = Solve(model, mean, std, sampler).to(device).eval()
            inputs = list(solve.example_inputs())
            names = [row.name for row in solve.inputs]
            for name, value in (("content", audio), ("sketch", audio), ("noise", noise)):
                inputs[names.index(name)] = torch.from_numpy(value)
            for steps in args.steps:
                inputs[names.index("steps")] = torch.tensor([steps])
                from_features = model.sample_batch(
                    batch,
                    noise=torch.from_numpy(noise).to(device),
                    content_cfg_strength=CFG,
                    sketch_cfg_strength=CFG,
                    sample_steps=steps,
                )
                from_sound = solve(*(value.to(device) for value in inputs))
                states[sampler, steps] = (from_features.cpu().numpy(), from_sound.cpu().numpy())
        model.to("cpu")
        return states

    cpu = torch_states("cpu")
    log.info("torch on cpu: %.0f s", time.monotonic() - started)

    live = args.original_python is not None
    if live:
        original = original_sample(
            args.original_python,
            local_file(args.ckpt),
            features,
            "cpu",
            args.steps,
            args.original_record if args.write_record else None,
        )
        if args.write_record:
            made = {
                "command": shlex.join(["python", "scripts/parity_matrix.py", *sys.argv[1:]]),
                "platform": platform.platform(),
                "full repository": original_identity(args.original_python),
                "sources": sources,
                "sha256": sha256(args.original_record),
            }
            args.original_record.with_suffix(".json").write_text(json.dumps(made, indent=2) + "\n")
    else:
        made = json.loads(args.original_record.with_suffix(".json").read_text())
        for name in ("checkpoint", "stats", "reference.wav", "noise"):
            if made["sources"][name]["sha256"] != sources[name]["sha256"]:
                raise ValueError(f"{args.original_record.name} was recorded from another {name}")
        with np.load(args.original_record) as loaded:
            original = {key: loaded[key] for key in loaded.files}
    # A record made on another machine went through other kernels than this run's.
    original_what = "same features" if live else "as recorded"
    original_tolerance = TOLERANCE_MODEL if live else TOLERANCE_GRAPH

    euler_bundle = args.euler_bundle or args.out / "bundle-euler"
    if not euler_bundle.exists():
        export_bundle(args.ckpt, args.stats, euler_bundle, "euler")
        log.info("export: %.0f s", time.monotonic() - started)
    bundles: dict[str, Path | None] = {"euler": euler_bundle, "rk4": args.rk4_bundle}
    sources["v2 bundle"] = {"manifest sha256": sha256(euler_bundle / "manifest.json")}
    if args.rk4_bundle is None:
        skip("converted-ckpt ~ v2-onnx, demo ~ v2-onnx: rk4", "no --rk4-bundle")
    if args.v1_bundle is None:
        skip("demo ~ v2-onnx, demo ~ demo: v1 bundle (onnxruntime)", "no --v1-bundle")

    published, site = [], {}
    if (e2e / "parity-records.json").exists():
        published = json.loads((e2e / "parity-records.json").read_text())["records"]
    else:
        skip("demo ~ v2-onnx: demo record (ort-web)", "no parity-records.json in --daw")
    for steps in args.steps:
        path = e2e / (
            "reference-expected.json" if steps == 200 else f"reference-expected-{steps}.json"
        )
        if path.exists():
            record = json.loads(path.read_text())
            site[steps] = record.get("patch", record)
        else:
            skip(
                f"demo ~ v2-onnx: rk4 {steps}, site's published record", f"no {path.name} in --daw"
            )
    browser = {}
    for item in args.browser:
        sampler, steps, path = item.split(":", 2)
        browser[sampler, int(steps)] = json.loads(Path(path).read_text())
    if not browser:
        skip("v2-onnx ~ v2-onnx, converted-ckpt ~ v2-onnx: ort-web through the UI", "no --browser")
    events: dict[str, EventTensors] = {}
    onnx_states: dict[tuple[str, int], np.ndarray] = {}
    browser_audio: dict[str, np.ndarray] = {}

    for steps in args.steps:
        if f"rk4_{steps}" in original:
            compare(
                "original-ckpt ~ converted-ckpt",
                f"rk4 {steps}, model space, {original_what}",
                original[f"rk4_{steps}"],
                cpu["rk4", steps][0],
                original_tolerance,
            )
        else:
            skip(f"original-ckpt ~ converted-ckpt: rk4 {steps}", "not in the record")
        for sampler in SAMPLERS:
            setting = f"{sampler} {steps}"
            converted_features, converted_audio = cpu[sampler, steps]
            compare(
                "converted-ckpt ~ converted-ckpt",
                f"{setting}, dataset features vs the graph's front ends",
                decoded(module, converted_features),
                decoded(module, converted_audio),
                TOLERANCE_FEATURES,
            )
            bundle = bundles[sampler]
            if bundle is None:
                continue
            onnx_state, onnx_events = v2_sample(bundle, audio, noise, steps)
            onnx_states[sampler, steps] = onnx_state
            compare(
                "converted-ckpt ~ v2-onnx",
                f"{setting}, torch Solve vs v2 bundle (onnxruntime)",
                decoded(module, converted_audio),
                decoded(module, onnx_state),
                TOLERANCE_GRAPH,
            )
            demo_local = None
            if args.v1_bundle is not None:
                demo_local = v1_sample(args.v1_bundle, audio, noise, sampler, steps)
                compare(
                    "demo ~ v2-onnx",
                    f"{setting}, v1 bundle (onnxruntime) vs v2 bundle (onnxruntime)",
                    decoded(module, demo_local),
                    decoded(module, onnx_state),
                    TOLERANCE_GRAPH,
                )
            for row in published:
                if (row["sampler"], row["steps"]) == (sampler, steps):
                    vector = record_vector(module, row["parameters"], row["note"])
                    if demo_local is not None:
                        compare(
                            "demo ~ demo",
                            f"{setting}, demo record (ort-web) vs v1 bundle here",
                            vector,
                            decoded(module, demo_local),
                            TOLERANCE_GRAPH,
                        )
                    compare(
                        "demo ~ v2-onnx",
                        f"{setting}, demo record (ort-web) vs v2 bundle (onnxruntime)",
                        vector,
                        decoded(module, onnx_state),
                        TOLERANCE_GRAPH,
                    )
            if sampler == "rk4" and steps in site:
                vector = record_vector(module, site[steps]["parameters"], site[steps]["note"])
                compare(
                    "demo ~ v2-onnx",
                    f"{setting}, site's published record vs v2 bundle (onnxruntime)",
                    vector,
                    decoded(module, onnx_state),
                    TOLERANCE_GRAPH,
                )
            if (sampler, steps) in browser:
                record = browser[sampler, steps]
                state = np.array(record["lastInputs"]["state"], dtype=np.float32)[None]
                compare(
                    "v2-onnx ~ v2-onnx",
                    f"{setting}, v2 bundle: ort-web through the UI vs onnxruntime",
                    decoded(module, state),
                    decoded(module, onnx_state),
                    TOLERANCE_GRAPH,
                )
                compare(
                    "converted-ckpt ~ v2-onnx",
                    f"{setting}, torch Solve vs v2 bundle (ort-web through the UI)",
                    decoded(module, converted_audio),
                    browser_vector(record),
                    TOLERANCE_GRAPH,
                )
                for row in published:
                    if (row["sampler"], row["steps"]) == (sampler, steps):
                        vector = record_vector(module, row["parameters"], row["note"])
                        compare(
                            "demo ~ v2-onnx",
                            f"{setting}, demo record (ort-web) vs v2 bundle (ort-web through the UI)",
                            vector,
                            browser_vector(record),
                            TOLERANCE_GRAPH,
                        )
                browser_audio[setting] = np.array(record["audio"], dtype=np.float32)
            if sampler == "euler":
                if demo_local is not None:
                    events[f"demo {setting}"] = module(torch.from_numpy(demo_local))
                events[f"converted-ckpt {setting}"] = module(torch.from_numpy(converted_audio))
                events[f"v2-onnx {setting}"] = onnx_events
    log.info("cpu rows: %.0f s", time.monotonic() - started)

    # The CPU rows again with torch on CUDA, and what two CUDA runs of one input differ by.
    if args.no_cuda or not torch.cuda.is_available():
        skip("every cuda row", "--no-cuda" if args.no_cuda else "no CUDA device")
    else:
        first, second = torch_states("cuda"), torch_states("cuda")
        originals = [
            original_sample(
                args.original_python, local_file(args.ckpt), features, "cuda", args.steps
            )
            for _ in range(2 if live else 0)
        ]
        if not live:
            skip("original-ckpt ~ converted-ckpt: cuda", "no --original-python")
        for steps in args.steps:
            if live:
                compare(
                    "original-ckpt ~ converted-ckpt",
                    f"rk4 {steps}, model space, same features",
                    originals[0][f"rk4_{steps}"],
                    first["rk4", steps][0],
                    None,
                    "cuda",
                )
                compare(
                    "original-ckpt ~ original-ckpt",
                    f"rk4 {steps}, model space, two runs",
                    originals[0][f"rk4_{steps}"],
                    originals[1][f"rk4_{steps}"],
                    None,
                    "cuda",
                )
            for sampler in SAMPLERS:
                setting = f"{sampler} {steps}"
                for index, what in enumerate(("sample_batch", "torch Solve")):
                    compare(
                        "converted-ckpt ~ converted-ckpt",
                        f"{setting}, {what}, two runs",
                        decoded(module, first[sampler, steps][index]),
                        decoded(module, second[sampler, steps][index]),
                        None,
                        "cuda",
                    )
                    compare(
                        "converted-ckpt ~ converted-ckpt",
                        f"{setting}, {what}, cuda vs cpu",
                        decoded(module, first[sampler, steps][index]),
                        decoded(module, cpu[sampler, steps][index]),
                        None,
                        "cuda",
                    )
                compare(
                    "converted-ckpt ~ converted-ckpt",
                    f"{setting}, dataset features vs the graph's front ends",
                    decoded(module, first[sampler, steps][0]),
                    decoded(module, first[sampler, steps][1]),
                    None,
                    "cuda",
                )
                if (sampler, steps) in onnx_states:
                    compare(
                        "converted-ckpt ~ v2-onnx",
                        f"{setting}, torch Solve vs v2 bundle (onnxruntime, cpu)",
                        decoded(module, first[sampler, steps][1]),
                        decoded(module, onnx_states[sampler, steps]),
                        None,
                        "cuda",
                    )
        log.info("cuda rows: %.0f s", time.monotonic() - started)

    # Renders: every leg's events through one seeded WCLAP host, the demo's render path.
    def host(seed: int) -> WclapRenderer:
        config = {
            "param_spec": model.hparams["param_spec"],
            "sample_rate": SAMPLE_RATE,
            "channels": 2,
            "velocity": model._param_spec.velocity,
            "signal_duration_seconds": SAMPLES / SAMPLE_RATE,
            "backend": "wclap",
            "wclap": {"module_path": str(args.wclap_module), "node_path": args.node, "seed": seed},
        }
        made = make_renderer(RenderConfig.model_validate(config))
        assert isinstance(made, WclapRenderer)
        return made

    digests: dict[str, str] = {}
    if not args.wclap_module.exists():
        skip("every render row", f"no {args.wclap_module}: make wclap-bridge wclap-module")
        events = {}
    else:
        renderer, reseeded = host(0), host(1)
        renders = {
            name: renderer.render_event_tensors(columns, SAMPLES)
            for name, columns in events.items()
        }
        digests = {
            name: hashlib.sha256(np.ascontiguousarray(r).tobytes()).hexdigest()
            for name, r in renders.items()
        }
        write_samples(args.out, audio[0], renders)
    for setting in [f"euler {steps}" for steps in args.steps if events]:
        again = renderer.render_event_tensors(events[f"v2-onnx {setting}"], SAMPLES)
        compare(
            "render v2-onnx ~ v2-onnx",
            f"{setting}, the same events rendered twice (sample hash equal)",
            renders[f"v2-onnx {setting}"],
            again,
            0.0,
        )
        peak = float(np.abs(renders[f"converted-ckpt {setting}"]).max())
        for other in ("v2-onnx", "demo") if f"demo {setting}" in renders else ("v2-onnx",):
            delta = compare(
                f"render converted-ckpt ~ {other}",
                f"{setting}, largest sample difference, clip peak {peak:.3f}",
                renders[f"converted-ckpt {setting}"],
                renders[f"{other} {setting}"],
                None,
            )
            ROWS[-1]["relative_to_peak"] = delta / peak
        if setting in browser_audio:
            # The browser gives the plugin a real clock and random source, so samples differ; timbre must not.
            ours, theirs = (
                renders[f"v2-onnx {setting}"].mean(axis=0),
                browser_audio[setting].mean(axis=0),
            )
            other_seed = reseeded.render_event_tensors(events[f"v2-onnx {setting}"], SAMPLES).mean(
                axis=0
            )
            zero = np.array(0.0)
            compare(
                "render v2-onnx ~ v2-onnx",
                f"{setting}, two seeds of one host: mean band profile difference, dB",
                profile_distance(ours, other_seed),
                zero,
                None,
            )
            compare(
                "render v2-onnx ~ v2-onnx",
                f"{setting}, browser vs seeded host: mean band profile difference, dB",
                profile_distance(ours, theirs),
                zero,
                3.0,
            )
            rms = [float(np.sqrt(np.mean(x**2))) for x in (ours, theirs)]
            compare(
                "render v2-onnx ~ v2-onnx",
                f"{setting}, browser vs seeded host: RMS ratio - 1",
                np.array(rms[1] / rms[0]),
                np.array(1.0),
                0.1,
            )

    elapsed = time.monotonic() - started
    report = {
        "rows": ROWS,
        "not_run": NOT_RUN,
        "render_sha256": digests,
        "sources": sources,
        "versions": {"torch": torch.__version__, "onnxruntime": onnxruntime.__version__},
        "seconds": round(elapsed),
    }
    (args.out / "matrix.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "| Pair | Device | What | Max abs difference | Tolerance | |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in ROWS:
        tolerance = "" if row["tolerance"] is None else f"{row['tolerance']:g}"
        lines.append(
            f"| {row['pair']} | {row['device']} | {row['what']} | {row['max_abs']:.2e} | {tolerance} | {row['verdict']} |"
        )
    lines += ["", "Not run:", ""] + [f"- {row['rows']}: {row['why']}" for row in NOT_RUN]
    (args.out / "matrix.md").write_text("\n".join(lines) + "\n")
    failed = [row for row in ROWS if row["verdict"] == "FAIL"]
    log.info(
        "%d rows, %d failed, %.0f s; %s", len(ROWS), len(failed), elapsed, args.out / "matrix.md"
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
