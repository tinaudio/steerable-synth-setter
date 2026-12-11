# synth-setter (minimal research repo)

Infer the parameters of a synthesiser patch from its audio with a conditional
flow-matching model, with and without a time-varying **sketch** of the sound as extra
conditioning. One synth (Surge XT, the 92-wide `surge_simple` parameter spec), one
model, three experiments:

| Experiment   | `model.sketch_controls`                       | Control tokens | Channels |
| ------------ | --------------------------------------------- | -------------- | -------- |
| `baseline`   | `null`                                        | none           | n/a      |
| `sketch`     | loudness, spectral centroid, pitch activation | 32             | 386      |
| `sketch_mel` | the same plus a pooled-mel group              | 32             | 514      |

They differ in nothing else. `tests/test_config.py` pins that claim.

## Read these, in this order

| # | File | What it holds |
| - | ---- | ------------- |
| 1 | `src/synth_setter/configs/train.yaml` + `configs/experiment/*.yaml` | Every hyperparameter in one place; the three experiments as three short diffs |
| 2 | `src/synth_setter/model.py` | The LightningModule: flow-matching objective, CFG dropout, two- and three-branch guidance, RK4 or Euler sampler, validation/test/predict |
| 3 | `src/synth_setter/networks.py` | AST encoder, DiT vector field, learnt parameter-to-token projection, sketch control tokens |
| 4 | `src/synth_setter/data.py` | The batch contract: Lance read, mel normalisation, sketch stacking, the mel-derived fourth group, noise draw, minibatch OT coupling |
| 5 | `src/synth_setter/sketch.py` | What a sketch is: the 386- and 514-channel layouts and the validated spec |
| 6 | `src/synth_setter/eval.py` | Test and predict modes, SurgePy re-render, audio metrics |

Supporting files you do not need first: `params.py` (the parameter spec), `render.py`
(SurgePy), `metrics.py` (parameter-space metrics), `audio_metrics.py`, `probe.py` and
`sketch_adherence.py` (the validation audio probe), `utils.py`, and `train.py`, which is
instantiate-then-fit and carries no ideas.

Two things that are easy to look for in the wrong file:

- **Noise and OT coupling live in the data loader, not the model.** The model takes
  `x0 = batch["noise"]`; the noise is drawn and Hungarian-matched to the parameters in the
  collate, on the training split only.
- **Sketch-mel reads no extra column.** Its fourth group is the stored mel, standardised
  with the dataset statistics, channel-averaged and pooled to 32 frames in the collate.

## Install

```bash
uv sync --extra cu128   # Linux GPU
uv sync --extra cpu     # Linux CPU
uv sync                 # macOS
```

The backend extra decides which torch build is installed, and a bare `uv run <cmd>`
re-syncs the environment **without** it, silently swapping the pinned torch 2.11.0+cu128
for PyPI's default build. Use `uv run --no-sync <cmd>` (the Makefile and the pre-commit
hooks do) or call `.venv/bin/<cmd>` directly.

SurgePy is built from source at a pinned commit on Linux x86_64 (it needs a C++
toolchain and CMake below 4; the first install takes several minutes). Nothing else
native is required: no VST3 plugin, no display server.

## Data

The dataset is assumed to be on disk; this repo neither generates nor downloads it.
`datamodule.dataset_root` must contain:

```text
train.lance  val.lance  test.lance   # Lance datasets
stats.npz                            # mel `mean` and `std`
```

| Column        | Shape           | Notes                                                |
| ------------- | --------------- | ---------------------------------------------------- |
| `param_array` | `(92,)`         | parameters in `[0, 1]`                               |
| `mel_spec`    | `(2, 128, 401)` | log-mel spectrogram                                  |
| `sketch`      | struct          | `loudness (32,)`, `centroid (32,)`, `pitch (384, 32)` |
| `audio`       | `(2, 176400)`   | read only by `mode=predict`                          |

`SYNTH_SETTER_DATASET_ROOT=/path/to/dataset uv run pytest tests/test_real_dataset.py`
checks a real dataset against this layout.

### Filling a dataset that has audio only

`synth-setter-fill` derives `mel_spec` and `sketch` from a dataset holding only
`param_array` and `audio`, into a new root (the source is never written):

```bash
synth-setter-fill --source /path/to/audio-only --out /path/to/dataset
```

It commits one fragment per 10,000 source rows, validation and test first, and resumes
from what is committed. A run can train while the train split is still filling:

```bash
synth-setter-train experiment=sketch datamodule.dataset_root=/path/to/dataset \
    datamodule.live_train=true datamodule.persistent_workers=false \
    +trainer.reload_dataloaders_every_n_epochs=1
```

Each epoch reopens the train split at its latest version and appends the version and row
count to `<run dir>/live_train_epochs.jsonl`. It also logs `train rows visible: N`, so a
fill that has died shows as a count that stopped growing. An epoch refuses to start on
fewer than `datamodule.live_train_min_rows` rows (default 200,000).

#### How close the derived columns are to the original ones

Measured on the first 10,000 validation rows against the columns the existing datasets
were built with (test rows give the same figures):

| Column | Difference from the original |
| ------ | ---------------------------- |
| `param_array` | identical, row order preserved |
| `sketch.centroid` | identical |
| `sketch.loudness` | at most 2e-7 |
| `mel_spec` | mean 0.004 dB, maximum 8.4 dB; 0.05% of cells differ by more than 0.5 dB |
| `sketch.pitch` | 0.06% of all cells differ by more than 0.05 after the loader's 0.1 zero-binning, which is about 8% of the 0.78% of cells that are active; the strongest bin agrees on 98% of active frames |

- **The mel is computed with torch on the fill device**, not with librosa. It reproduces the
  librosa mel the datasets were built with to within 2.3e-5 dB (`tests/test_fill_e2e.py`
  pins 1e-4), so the mel row above is the same for either implementation.
- **Pitch is maximum-pooled** to the 32-frame grid, as the existing datasets were stored
  (`avgmax32`). `sketch.pool_sketch_controls` averages pitch and is 25 times further from
  the stored values.
- **The pitch difference is unexplained.** It is the same on CPU and GPU, at any batch
  size, with TF32 on or off; frame shifts of one to three frames, channel choice and
  resampling before extraction all make it worse. The pitch model and its version are the
  ones the datasets were built with.
- **Unverified hypothesis** for both residuals: the original features were computed from
  the audio before it was stored as float16. Against it for pitch: loudness and centroid,
  extracted from the same audio in the same call, match to 2e-7.

## Train

```bash
synth-setter-train experiment=baseline   datamodule.dataset_root=/path/to/dataset
synth-setter-train experiment=sketch     datamodule.dataset_root=/path/to/dataset
synth-setter-train experiment=sketch_mel datamodule.dataset_root=/path/to/dataset
```

Outputs go to `logs/train/<experiment_name>/<run_name>-<timestamp>/`. The default logger
is CSV; add `logger=wandb` for Weights & Biases.

On a many-core host, launch with the thread pools capped. Every data-loader worker
otherwise starts a Lance pool and a BLAS pool sized to the core count (about 260 threads
per worker on 128 cores, about 45 with the cap), nearly all of them idle:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKIO_WORKER_THREADS=8 LANCE_IO_THREADS=8 LANCE_CPU_THREADS=8 \
    synth-setter-train experiment=sketch datamodule.dataset_root=/path/to/dataset
```

`TOKIO_WORKER_THREADS` is the one that sizes Lance's background pool (pylance 9.0.0);
`LANCE_IO_THREADS` alone leaves it at the core count. Training speed was unchanged.

After each validation the **audio probe** renders five validation predictions and their
targets with SurgePy on a background thread and logs audio similarity and, on the sketch
paths, sketch adherence as `val_audio/*` at the next validation. Renders are written to
`<run dir>/val_audio_probe/step-<N>/`. Disable it with `training.val_audio_probe=false`.

## Evaluate

```bash
# parameter-error metrics on the test split (mode=test is the default; mode=validate also works)
synth-setter-eval experiment=sketch_mel ckpt_path=/path/to/last.ckpt \
    datamodule.dataset_root=/path/to/dataset

# sample the test split, render predictions and targets with SurgePy, score the audio
synth-setter-eval experiment=sketch_mel ckpt_path=/path/to/last.ckpt \
    datamodule.dataset_root=/path/to/dataset \
    mode=predict evaluation.render_vst=true evaluation.compute_metrics=true
```

Pass the same `experiment=` the checkpoint was trained with. Every mode writes
`<run dir>/metrics/metrics.json`; predict mode also writes `predictions/`, and
`audio/sample_<i>/{pred.wav,target.wav,params.csv}` when rendering. Targets are always
re-rendered from their parameters, so both sides of an audio comparison come from the
same engine. Evaluation is unseeded unless you pass `seed=<int>`.

Sampling integrates with RK4 by default. `model.sample_method=euler` switches validation,
test and prediction to explicit Euler, which costs one field evaluation per step where RK4
costs four; it applies to training-time validation and to evaluating an existing checkpoint.

Run training and evaluation from the repository root: `render.plugin_state_path` names
`presets/surge-simple.fxp` relative to the working directory.

## WCLAP render backend (optional)

`render.backend=wclap` renders through the Surge XT **WCLAP** (the CLAP plugin compiled to
WebAssembly, Surge XT 1.3.4) instead of SurgePy. The default is `surgepy`, and nothing
changes unless you set it.

The plugin is hosted by openDAW's own code, not a re-implementation of it: `WclapBridges`
(openDAW's CLAP host) driven by `BridgeRender.render` (the render stage of openDAW's Sound
Match), both vendored from the openDAW fork under `third_party/opendaw/`. One warm Node.js process
per renderer (`src/synth_setter/wclap_host/host.mjs`) runs them; `WclapRenderer`
(`render_wclap.py`) talks to it over stdin/stdout. Every render is a fresh plugin instance.

```bash
# 1. Node.js 22 or later (tested with 26.14). Not on PATH? Name it with render.wclap.node_path.
# 2. The openDAW bridge bundle, built once from third_party/opendaw/src (needs npm):
make wclap-bridge
# 3. The golden bundle's module.wasm, written to wclap/module.wasm (6.8 MB, not committed):
make wclap-module WCLAP_ARCHIVE=/path/to/surge-xt-1.3.4.wclap.tgz   # or, without an archive,
make wclap-module                                                   # from this repo's release wclap-module-v1
synth-setter-eval experiment=sketch_mel ckpt_path=/path/to/last.ckpt \
    datamodule.dataset_root=/path/to/dataset \
    mode=predict evaluation.render_vst=true evaluation.compute_metrics=true \
    render.backend=wclap
```

The renderer refuses any `module.wasm` whose SHA-256 is not the golden bundle's
(`WCLAP_MODULE_SHA256` in `render_wclap.py`), and any patch other than the pinned base
patch. It never falls back to SurgePy. A rendered audio directory gets a
`render_provenance.json` naming the openDAW commit, the module digest, the seed and the
Node version.

**No file access, so no factory content.** The module imports no call that opens a
file, and the host gives it none. Surge's factory content (wavetables, anything under its
data directory) is unreachable: **a patch that needs a wavetable or other factory content
renders wrong, without an error.** The shipped base patch was checked: scene A's three
oscillators are Modern (type 8) and scene B's are Classic (type 0), no oscillator is
Wavetable or Window, the patch embeds no wavetable, and no parameter in the spec changes
an oscillator type. That is why the patch is pinned by SHA-256.

**Determinism.** Surge starts its oscillators at random phases, seeded from the wall
clock's whole seconds; SurgePy therefore differs from render to render. The host replaces
the clock and the random bytes the plugin reads and resets both before every render from
`render.wclap.seed` (default 0), so a render is a function of the module, the patch, the
parameters, the note and the seed: bit-identical in one process, across processes, and
whatever was rendered before it. Different seeds give different phase draws, spread like
SurgePy's own (below). `render.wclap.seed=null` gives the plugin the real clock and
entropy, as openDAW does.

**Parity with SurgePy** is measured, not bit-equal (`tests/test_render_wclap.py`, note
60, 3 s, seeds 0-7 against 12 SurgePy renders per patch): the pitch is identical for
every seed, each seed's loudness envelope correlates at 0.98 or better with a SurgePy
render, and loudness and spectral centroid spread over the same range in both engines
(base patch: -22.6 to -14.9 dB against -21.7 to -15.9 dB). The note onset lands up to 31
samples later than SurgePy's, because the plugin applies a note at its next 32-sample
block and the SurgePy renderer realigns its output; the WCLAP output is left as openDAW
renders it.

**Cost.** About 2.8 times SurgePy per 4 s clip once the host is warm (425 ms against
150 ms, measured side by side on one loaded machine), plus about one second, once per
renderer, to start Node and compile the module. The host is restarted after 500 renders
or above 1 GB of memory.

**Failures.** A request openDAW's `BridgeRender` refuses (an unknown parameter id, a value
outside the plugin's range, more than 128 notes on one frame) raises `ValueError` and the
host stays up. A plugin failure raises `WclapRenderError` and the host is replaced. A host
that dies or does not answer (30 s for its first reply, 10 s after) is restarted and the
render retried once.

### Protocol parity with the openDAW bridge host

The plugin is driven by `BridgeRender.render` itself, so the sequence below is openDAW's
code path, not a port kept in step by hand:

| Step | What the host does |
| --- | --- |
| State | The base patch's `sub3` chunk is handed over before the load: `clap.state` load runs before `activate` and `start_processing` |
| Parameters | One `PARAM_VALUE` per id (cookie 0; note id, port, channel, key -1), delivered in discarded 128-frame settling calls: `max(1, ceil(n / 128))` calls, at most 128 events a call |
| Notes | Built as openDAW's Sound Match builds them (`events.mjs`): note on at `floor(start * rate)`, note off at `ceil(end * rate)`, both clamped to the last frame, release velocity 0; channel 0, port 0, note id -1. The render is split at each note's frame, so a note is at time 0 of its call; more than 128 notes on one frame are refused |
| Render | Plain process calls of at most 128 frames; only these are kept |
| End | `saveState` (a `clap.params` flush when one is pending, then `clap.state` save), then release: `stop_processing`, `deactivate`, `destroy` |

What differs from openDAW running the same code: Node's V8 instead of a browser's; the
seeded clock and random bytes above (openDAW runs with real ones; `seed=null` matches
it); and no browser around the worker. One bridge behaviour to know about: it does not
send a parameter event whose value equals what the plugin already reports for that id.

Between Python and the host, a frame is `WCL1`, a little-endian u32 header length, a JSON
header, then `payloadBytes` raw bytes. The render request body is openDAW's
`BridgeRender.Events` as it is; the reply carries the left then the right channel as
float32. `host.mjs` documents every message.

## Tests

```bash
make test       # end-to-end on CPU: train, eval, render, probe, determinism
make test-gpu   # compiled-path regression test; needs a CUDA GPU
make format     # pre-commit: ruff, pyright, pydoclint, typing lint, ...
```

The tests write a tiny dataset with the production column layout at test time and train
a small model with `debug=smoke`. Rendering tests skip when SurgePy is not installed.
The WCLAP tests skip unless Node.js is found (`SYNTH_SETTER_NODE`, default `node` on
PATH), the bridge bundle is built (`make wclap-bridge`) and `wclap/module.wasm` exists
(`make wclap-module`, or `SYNTH_SETTER_WCLAP_MODULE`).
CI has all three and fails instead of skipping.

## What to know before trusting a number

- **`compile: true` needs the Inductor option in `model.py`.** torch 2.11's loop
  reordering after fusion reads stale memory in the compiled bf16 encoder.
  `_INDUCTOR_OPTIONS` disables it; `make test-gpu` fails without it. GitHub-hosted
  runners have no GPU, so that test is not part of CI.
- **GPU runs are not bit-reproducible** with `trainer.deterministic: false` (the
  default): two runs of one config and seed differ from the first step. With
  `trainer.deterministic=true` they are identical.
- **SurgePy renders are not bit-reproducible** either: two renders of one patch differ.
  Audio metrics therefore carry render noise; compare distributions, not single values.
- **`val/param_mse` is noisy**: about ±0.005 between consecutive validations of one
  configuration at `limit_val_batches: 20`.
- **There is no baseline arm among the existing 2M-step runs.** `experiment=baseline` is
  their shared recipe with the sketch switched off, and has not been run at that scale.
- **Checkpoints from the full repository do not load here.** The weights are compatible
  (state-dict keys are unchanged) but the pickled hyperparameters name modules that no
  longer exist: extract `state_dict` and load it into a freshly built model.

## Licences

- This repository's own code is licensed under the **GNU GPL, version 3** (`LICENSE`).
- `third_party/opendaw/src/` is an exact copy of eight files of the openDAW fork (interim, until the fork merges into this repository). Seven are upstream
  openDAW (`WclapBridges` and what it imports), licensed under the **GNU AGPL, version 3
  or later** (`third_party/opendaw/LICENSE`). The eighth, `BridgeRender.ts`, is fork-only
  code, not part of openDAW and not under the AGPL: it carries this repository's licence.
- **Combined work.** With `render.backend=wclap`, this repository's code
  (`render_wclap.py`, `wclap_host/host.mjs`, `BridgeRender.ts`) runs together with the AGPL
  bridge. Section 13
  of the GPLv3 permits that combination; the openDAW part stays under the AGPL, and the
  AGPL's section 13 (offering the source to users who interact with the program over a
  network) applies to the combination. With the default `render.backend=surgepy` none of
  the AGPL code is loaded.
- The WCLAP module the backend runs (`module.wasm`, not committed) is a build of Surge XT
  (GPL-3.0); its licence texts and notices travel with it.

## Where everything else went

This repository was carved from the full synth-setter code base.
Dataset generation, object storage, other synths and renderers, other models, the unit
test suite, docs, CI and agent tooling were removed with `git rm` in a handful of
commits; `git log --diff-filter=D --name-only` lists every file, and
`git show ef8e4659:<path>` restores any of them.
