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

## Train

```bash
synth-setter-train experiment=baseline   datamodule.dataset_root=/path/to/dataset
synth-setter-train experiment=sketch     datamodule.dataset_root=/path/to/dataset
synth-setter-train experiment=sketch_mel datamodule.dataset_root=/path/to/dataset
```

Outputs go to `logs/train/<experiment_name>/<run_name>-<timestamp>/`. The default logger
is CSV; add `logger=wandb` for Weights & Biases.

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

## Tests

```bash
make test       # end-to-end on CPU: train, eval, render, probe, determinism
make test-gpu   # compiled-path regression test; needs a CUDA GPU
make format     # pre-commit: ruff, pyright, pydoclint, typing lint, ...
```

The tests write a tiny dataset with the production column layout at test time and train
a small model with `debug=smoke`. Rendering tests skip when SurgePy is not installed.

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

## Where everything else went

This repository was carved from the full synth-setter code base.
Dataset generation, object storage, other synths and renderers, other models, the unit
test suite, docs, CI and agent tooling were removed with `git rm` in a handful of
commits; `git log --diff-filter=D --name-only` lists every file, and
`git show ef8e4659:<path>` restores any of them.
