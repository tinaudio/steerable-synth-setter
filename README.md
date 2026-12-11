# synth-setter

Infers a Surge XT patch's parameters from its audio with a conditional flow-matching
model, optionally conditioned on a time-varying sketch of the sound.

| Experiment   | Sketch conditioning                           |
| ------------ | --------------------------------------------- |
| `baseline`   | none                                          |
| `sketch`     | loudness, spectral centroid, pitch activation |
| `sketch_mel` | the same plus a pooled-mel group              |

From a fresh clone on macOS to the tests, a demo bundle and the studio, step by step:
`LOCAL-QUICKSTART.md`.

## Install

```bash
uv sync --extra cu128   # Linux GPU
uv sync --extra cpu     # Linux CPU
uv sync                 # macOS
```

Run commands with `uv run --no-sync <cmd>` or `.venv/bin/<cmd>`: a bare `uv run` re-syncs
without the extra and swaps the torch build.

SurgePy is built from source on Linux x86_64 and needs a C++ toolchain and CMake below 4.

## Data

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
| `audio`       | `(2, 176400)`   | read only by `mode=predict`, from the test split     |

`SYNTH_SETTER_DATASET_ROOT=/path/to/dataset uv run pytest tests/test_real_dataset.py`
checks a real dataset against this layout.

## Generate

`synth-setter-generate` makes a dataset from nothing: it samples parameter rows, renders each
with SurgePy, derives `mel_spec` and `sketch`, and commits whole shards. It resumes where it
stopped, with any number of workers.

```bash
synth-setter-generate out=/path/to/dataset
synth-setter-generate out=/path/to/small train_rows=20000 val_rows=2000 test_rows=1000 \
    stats_rows=10000 num_workers=8
```

Options are in `src/synth_setter/configs/generate.yaml`; the defaults are 2,000,000 / 40,000 /
10,000 rows of `surge_simple` from seeds 42 / 43 / 44.

- Row `i` of a split is the first draw of `(split seed, i, attempt)` whose render is finite,
  within `[-1, 1]` and at least `min_loudness` LUFS. The accepted draw is stored in `attempt`.
  SurgePy renders are not bit-reproducible, so a draw whose loudness is at the gate can go either
  way: two runs of one seed differ in about 1.5% of their rows, each by its accepted attempt.
  Every other row has the same parameters in every run.
- Validation and test are written first, then train. `audio` is stored as float16 for the test
  split only, the one `mode=predict` reads; `store_audio=all` or `none` changes that.
- `stats.npz` is the mel mean and standard deviation of the first `stats_rows` train rows,
  written once when they are committed and not changed as the split grows.
- `generate.json` records the settings that decide the rows; a root is refused under others.

## Fill

`synth-setter-fill` derives `mel_spec` and `sketch` from a dataset holding only
`param_array` and `audio`, into a new root, with the code `synth-setter-generate` derives and
commits with. It resumes where it stopped and copies the source's `stats.npz`.

```bash
synth-setter-fill --source /path/to/audio-only --out /path/to/dataset
```

The derived `mel_spec` and `sketch.pitch` are close to the existing datasets' columns, not
identical.

## Live training

A run can train on a train split that `synth-setter-generate` or `synth-setter-fill` is still
writing:

```bash
synth-setter-train experiment=sketch datamodule.dataset_root=/path/to/dataset \
    datamodule.live_train=true datamodule.persistent_workers=false \
    +trainer.reload_dataloaders_every_n_epochs=1
```

Each epoch reads the shards committed when it starts and records its row count in
`<run dir>/live_train_epochs.jsonl`. An epoch refuses to start on fewer than
`datamodule.live_train_min_rows` rows; with a generated dataset keep that at or above
`stats_rows`, so `stats.npz` exists when the run starts.

## Train

```bash
synth-setter-train experiment=baseline   datamodule.dataset_root=/path/to/dataset
synth-setter-train experiment=sketch     datamodule.dataset_root=/path/to/dataset
synth-setter-train experiment=sketch_mel datamodule.dataset_root=/path/to/dataset
```

Outputs go to `logs/train/<experiment_name>/<run_name>-<timestamp>/`. Add `logger=wandb`
for Weights & Biases.

On a many-core host, cap the thread pools:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKIO_WORKER_THREADS=8 LANCE_IO_THREADS=8 LANCE_CPU_THREADS=8 \
    synth-setter-train experiment=sketch datamodule.dataset_root=/path/to/dataset
```

After each validation the audio probe renders validation predictions with the configured
backend and logs `val_audio/*`. Disable it with `training.val_audio_probe=false`.

Every validation is probed. The probe renders while training continues and is logged at
its validation's step once it finishes; a validation waits only for an earlier probe still
running, and the fit waits for the last. `logger=wandb` also gets the reference and
prediction audio of the first `training.val_audio_probe_logged_audio_rows` rows. Targets are
rendered once per run, under `val_audio_probe/reference/`.
`training.val_audio_probe_blocking=true` holds each validation until its own probe is logged.

## Pitch measures

The probe scores how well each render follows the sketch it was conditioned on and logs it
as `val_audio/sketch_*`. The render's sketch is extracted and pooled to the stored 32 frames
as a dataset's is: tracks averaged, pitch activations by their maximum over time. Pitch is
scored with [`mir_eval.melody`](https://github.com/mir-evaluation/mir_eval), the library
CREPE's and PESTO's evaluations report from, with their conventions: a frame's pitch is the
strongest of its 384 bins (three per semitone) in cents, a sketch frame is unvoiced when that
activation is under `pitch_zero_threshold`, the render offers a pitch on every frame, and the
frames of all rows are pooled before a ratio is taken.

| measure | definition |
| --- | --- |
| `sketch_pitch_rpa_50c` | Raw Pitch Accuracy: the share of the sketch's voiced frames on which the render's pitch is strictly within 50 cents. Whether the render calls the frame voiced is ignored. |
| `sketch_pitch_rca_50c` | Raw Chroma Accuracy: the same after removing whole octaves from the difference, so an octave error counts as correct. |
| `sketch_pitch_voicing_recall` | The share of the sketch's voiced frames the render also voices (strongest activation at or over the threshold). |
| `sketch_pitch_voicing_false_alarm` | The share of the sketch's unvoiced frames the render voices. |
| `sketch_pitch_overall_accuracy_50c` | The share of all frames that are right: voiced in both with the pitch within 50 cents, or unvoiced in both. |
| `sketch_pitch_transport_semitones` | Wasserstein-1 distance along the pitch axis between the render's and the sketch's activations, summed inside tiles of 4 and of 16 frames and averaged over the tiles and the two sizes. In semitones; it is the training loss's pitch term times the 128-semitone range. |

A measure whose denominator is empty (no voiced sketch frame, or no unvoiced one) is left out.

`experiment=joint_mel` trains the sketch as a second flow state, and logs its pitch term in
the same units:

- `train/sketch_pitch_transport_semitones/<band>`: the transport of the one-step clean-sketch
  estimate over the rows whose sketch time is in the band. `t_below_100` is every row with a
  noised sketch; `t_00` the rows given pure noise, `t_00_50` and `t_50_100` the two halves in
  between. Rows with a clean sketch score exactly 0 and are in no band.
- `val/sketch_*_loss/t_25`, `t_50`, `t_75`: each sketch loss term with parameters and sketch
  both noised to that time, the mel given, nothing dropped and seeded noise.
- `val/sketch_pitch_transport_semitones/t_*` and `val/sketch_pitch_rpa_50c/t_*`: the transport
  and the Raw Pitch Accuracy of the clean-sketch estimate against the true sketch at that time.

`scripts/pitch_metrics_check.py` compares these with `mir_eval` and with the measures they
replaced, on a checkpoint and rendered predictions.

## Checkpoints

`ckpt_path` takes a local path or a Hugging Face URI, `hf://<repo_id>[@<revision>]/<file>`, in
train, eval and predict alike. A URI is downloaded once into the Hugging Face cache.

A checkpoint of the full synth-setter repository loads as is. The published demo's:

```text
hf://khaledtin/surge-browser-comparison@16be86f391829413923322ff9f2185a5bad4d69c/checkpoints/simple-sketch/model.ckpt
```

SHA-256 `87a0fcb20f9efbcb56fffc6e3ee6e1c8743c47013c297e33516b472543468c07`; `experiment=sketch`.
`scripts/demo_checkpoint_e2e.py` resumes training from it on a GPU and compares its validation
audio with the full repository's load of the same file.

## Evaluate

```bash
# parameter metrics on the test split (mode=validate also works)
synth-setter-eval experiment=sketch_mel ckpt_path=/path/to/last.ckpt \
    datamodule.dataset_root=/path/to/dataset

# sample the test split, render with SurgePy, score the audio
synth-setter-eval experiment=sketch_mel ckpt_path=/path/to/last.ckpt \
    datamodule.dataset_root=/path/to/dataset \
    mode=predict evaluation.render_vst=true evaluation.compute_metrics=true
```

Pass the same `experiment=` the checkpoint was trained with. Metrics go to
`<run dir>/metrics/metrics.json`; predict mode also writes `predictions/` and, when
rendering, `audio/`. Evaluation is unseeded unless you pass `seed=<int>`.
Evaluation logs to W&B (needs `WANDB_API_KEY`); `logger=csv` or `logger=null` opts out.
`model.sample_method=euler` samples with Euler instead of RK4.

Renders start from the synth's own base state; `render.plugin_state_path` names another,
relative to the working directory.

### Steering

`datamodule.control_seed=<int>` gives every test row the sketch of another test row, paired
by a seeded permutation that never pairs a row with itself: the mel (the reference) and the
sketch (the control) then come from two sounds. With a sketch model, predict mode's metrics
pass also scores each render's sketch adherence (`sketch_pitch_rpa_50c`,
`sketch_loudness_l1`, `sketch_centroid_l1`, ...) against the sketch it was given and, with
pairing, against the reference's own (`reference_sketch_*`), beside the audio metrics
against the reference and a `silent` flag (peak under 0.001). `model.test_sketch_cfg_strength`
is the steering strength. Three sampling options vary what the model hears:
`model.sample_dropped_groups=[mel]` drops a sketch group through the keep mask training
used; `model.sample_content_dropped=true` drops the mel content as training drops it, so the
content branch equals the sketch branch and content guidance has no effect; and, for the
joint model, `model.sample_sketch_time=<t>` gives it the control's sketch moved to flow time
`t` toward the noise sketch and stamped `t`; at 0 the sketch branch equals the unconditional
one and the strength has no effect.

```bash
scripts/eval_steer.sh /path/to/dataset out \
    'cond_music;sketch;/path/to/music.ckpt;cond_music' \
    'cond_mel_meldrop;sketch_mel;/path/to/mel.ckpt;cond_mel (mel dropped);model.sample_dropped_groups=[mel]' \
    'joint_t0_noast;joint_mel;/path/to/joint.ckpt;joint_mel (sketch t = 0, AST dropped);model.sample_sketch_time=0 model.sample_content_dropped=true'
```

runs every entry at each strength in `STRENGTHS` on the first `PAIRS` test rows (a sketch
time 0 entry once), plus the entry with its own sketch (`matched`); without entries it runs
seven defaults from `MUSIC_CKPT`, `MEL_CKPT` and `JOINT_CKPT`. `scripts/steer_table.py`
then writes `out/table.csv`, `out/table.md` and listening examples with
`out/examples/manifest.json`.

## Synths

`src/synth_setter/synths.py` is the one place a synth is named: each entry of `SYNTHS` joins a
parameter spec to its plugin id and versions, WCLAP module digest, base state and SurgePy map.
`param_spec=<name>` selects an entry for training; the checkpoint records it, and predict,
render and export follow the checkpoint. Only `surge_simple` ships. A new entry needs its own
dataset and, to render or export, an engine: a WCLAP module, or a SurgePy map.

## Predict

`synth-setter-predict` samples one split into a Lance dataset; rendering is a separate,
resumable step.

```bash
synth-setter-predict dataset_root=/path/to/dataset split=test \
    ckpt_path=/path/to/last.ckpt output_path=/path/to/predictions.lance

python -m synth_setter.render /path/to/predictions.lance /path/to/audio \
    --config '{"param_spec": "surge_simple", "sample_rate": 44100, "channels": 2,
               "velocity": 100, "signal_duration_seconds": 4.0}'
```

Options are in `src/synth_setter/configs/predict.yaml`. Predict decodes with the checkpoint's
parameter spec; the render config names it in `param_spec`. Use a fresh audio directory when
the predictions or the render settings change.

## WCLAP

`render.backend=wclap` renders with the Surge XT WCLAP in Node.js instead of SurgePy.

```bash
make wclap-bridge   # needs Node.js 22 or later and npm
make wclap-module   # add WCLAP_ARCHIVE=/path/to/surge-xt-1.3.4.wclap.tgz to use a local archive
synth-setter-eval experiment=sketch_mel ckpt_path=/path/to/last.ckpt \
    datamodule.dataset_root=/path/to/dataset \
    mode=predict evaluation.render_vst=true evaluation.compute_metrics=true \
    render.backend=wclap
```

The WCLAP has no file access: a patch that needs wavetables or other Surge factory content
renders wrong, without an error. Renders are deterministic per `render.wclap.seed`.

## Export

`synth-setter-export` turns a checkpoint into the bundle a Sound Match host runs. Outside the
dev group it needs the `export` extra (`uv sync --extra export`, with your torch extra).

```bash
synth-setter-export <ckpt_path> <stats_path> <output_dir> --solver euler   # or --solver rk4
```

`<ckpt_path>` is named as `ckpt_path=` is elsewhere; `<output_dir>` must not exist. `--device`
is `auto` by default: CUDA when available, else CPU.

| File | What it is |
| --- | --- |
| `solve.onnx` | `torch.onnx` export of `export.Solve`, a module this repository also runs in torch: mel and sketch front ends (PESTO included), the drawn-note sketch, the keep mask, guidance, and the solver as one ONNX `Loop` with `steps` as an input. Value inputs are clamped in the graph |
| `events.onnx` | The parameter spec's event module: `state` in, CLAP event columns out |
| `state.bin` | `presets/surge-simple.fxp` without its 60-byte header: the plugin state the events are laid over |
| `manifest.json` | Five keys: `schemaVersion`, `graphs`, `state`, `plugin`, `inputs` |

- One bundle per checkpoint and solver. `stats.npz` is the one of the checkpoint's training dataset.
- A baseline checkpoint declares `content`, `noise`, `steps`, `content_cfg`, `use_content`. A sketch
  checkpoint adds the sketch sound, its guidance, `keep_loudness`, `keep_centroid`, `keep_pitch` and
  the drawn-note inputs. The mel group of a `music_mel` checkpoint has no input: it is always on.
- A checkpoint of the full repository's joint-sketch model exports too. It never trained with one
  sketch group missing, so its `keep_*` inputs do nothing; `--joint-keep noise` exports a graph
  that replaces the group with noise instead.
- The graph's front ends are float32 convolution forms of `fill.make_spectrogram` and the
  `sketch_adherence` extraction (`torch.stft` and complex tensors do not export). Against the
  dataset's float64 mel they differ by up to 7e-3 dB; `tests/test_export_e2e.py` holds predictions
  to 2e-3 against `sample_batch` and to 2e-5 against the torch module.
- `solve.onnx` has no float64: onnxruntime-web's WebGPU build has no float64 kernels. Per-node
  exporter metadata is stripped, so its size does not depend on the torch build.

## Parity

`scripts/parity_matrix.py` predicts one sound from one seed along every path and compares them.
It reads the sound, the noise generator and the demo's records from a checkout of the DAW
repository, exports the demo checkpoint's Euler bundle if `parity-out/bundle-euler` is absent,
and writes `parity-out/matrix.md`.

```bash
python scripts/parity_matrix.py --daw ../webdaw-sound-match
```

| Leg | What runs |
| --- | --- |
| `original-ckpt` | The checkpoint under the full repository's code: live with `--original-python`, else `tests/data/parity_original_rk4.npz` |
| `demo` | The demo's v1 bundle (`--v1-bundle`) and the records it published |
| `converted-ckpt` | The same checkpoint as this repository loads it, in torch |
| `v2-onnx` | The exported bundle under onnxruntime; under onnxruntime-web with `--browser` |

| Pair | Tolerance |
| --- | --- |
| `original-ckpt` ~ `converted-ckpt`, live | 0 |
| any two graphs, or a record made elsewhere | 1e-5 |
| dataset features ~ the graph's front ends | 1e-3 |

- Rows with a tolerance run torch on the CPU, 20 steps by default (`--steps`); one outside its
  tolerance makes the exit code 1. With a GPU the torch rows run again on it and are reported
  without a verdict.
- A row whose files are absent is listed under "Not run".
- `tests/data/parity_original_rk4.json` holds the command and source digests that made the
  record; the script refuses the record on another sound, noise, checkpoint or statistics.
- With the WCLAP module built, the Euler legs are rendered to `parity-out/samples/`,
  `samples.lance` and `samples.zip`.

## Tests

```bash
make test       # end-to-end on CPU
make test-gpu   # compiled-path regression test; needs a CUDA GPU, not run in CI
make format     # every pre-commit hook
```

Rendering tests skip when SurgePy is not installed. WCLAP tests skip until
`make wclap-bridge` and `make wclap-module` have run.
`tests/test_export_e2e.py` exports the three tiny checkpoints and compares `solve.onnx` with
`sample_batch`.

`tests/test_train_validate_e2e.py` trains with a probe at every validation: on the default
background path into an offline W&B run, and blocking with the targets staged as the
predictions. The default path on real data, checked and packed to listen to:

```bash
synth-setter-train experiment=sketch datamodule.dataset_root=/path/to/dataset \
    model.compile=false trainer.max_steps=100 trainer.min_steps=100 \
    trainer.val_check_interval=20 trainer.limit_val_batches=1 logger=wandb
python -m synth_setter.probe_check <run dir> --wandb-run <entity>/<project>/<run id>
python -m synth_setter.probe_export <run dir>/val_audio_probe samples.lance samples.zip
```

## Caveats

- `compile: true` needs `_INDUCTOR_OPTIONS` in `model.py`; `make test-gpu` fails without it.
- GPU runs are bit-reproducible only with `trainer.deterministic=true`.
- SurgePy renders are not bit-reproducible: compare distributions of audio metrics, not
  single values.

## Licences

- This repository's code: **GNU GPL, version 3** (`LICENSE`).
- `third_party/opendaw/src/`: openDAW, **GNU AGPL, version 3 or later**
  (`third_party/opendaw/LICENSE`), except `BridgeRender.ts`, which carries this
  repository's licence.
- `render.backend=wclap` runs this repository's code together with the AGPL bridge; the
  AGPL's section 13 then applies to the combination. The default backend loads no AGPL code.
- `module.wasm` (not committed) is a build of Surge XT (GPL-3.0).
