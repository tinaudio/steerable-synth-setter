# Quickstart

For macOS on Apple Silicon: from a fresh clone to a passing test suite, a bundle exported from the
demo weights, and the studio that runs it. The studio is not here: it is the DAW repository,
`tinaudio/webdaw-sound-match` (Studio, below).

**How this was checked.** Install, Tests, Export and Parity were run on Linux x86-64 with a GPU.
Nothing was run on macOS, and `scripts/install-macos.sh` has only been syntax-checked. Where
macOS differs, the step says **macOS: expected, not tested**.

## Limits

What cannot run on macOS:

- **SurgePy.** The dependency installs on Linux x86-64 only. `render.backend=surgepy` does not run,
  and the tests that need it skip. Rendering on macOS is the WCLAP backend, which needs only Node.
- **`make test-gpu`.** It needs a CUDA GPU.

## Tools

macOS only:

```bash
scripts/install-macos.sh
```

It installs Homebrew if absent, then git, Node, uv with Python 3.12 and gh. It logs in to nothing;
at the end it says whether GitHub access is set. Then open a new terminal.

On Linux install the same tools yourself; the versions used for the check were Node 26.14 and
uv 0.11.

## Credentials

| For | What | Used by |
| --- | --- | --- |
| The WCLAP module of the Python render backend | GitHub access to this repository: `gh auth login`, or `GH_TOKEN` | `make wclap-module` |
| The studio | GitHub access to `tinaudio/webdaw-sound-match` | Studio |

## Install

```bash
uv sync --frozen   # macOS. Linux: add --extra cu128 (GPU) or --extra cpu
```

**macOS: expected, not tested.** `uv sync --frozen` takes the arm64 CPU wheels of torch and
torchaudio from PyPI (they are in `uv.lock`); there is no CUDA and no extra to name.

## Tests

```bash
make wclap-bridge   # bundles openDAW's CLAP host for the WCLAP render backend (npm)
make wclap-module   # the plugin's DSP module, 6.8 MB, from this repository's release
make test
```

- Linux x86-64: 86 passed, 2 skipped, 1 deselected, in 18 minutes on a loaded machine. The first
  run downloads the demo checkpoint (482 MB) into the Hugging Face cache.
- **macOS: expected, not tested.** More tests skip: every one marked `requires_surgepy`. The WCLAP
  tests run. Their golden sample hash was recorded on Linux x86-64; the module is WebAssembly and
  its random source is seeded, so the hash should hold on arm64. If
  `test_wclap_base_patch_renders_to_the_golden_samples` fails there, that is a finding, not a setup
  error.

## Checkpoint

The demo weights are on Hugging Face, public, no token. A checkpoint is named in `ckpt_path` by a
local path or by `hf://<repo_id>[@<revision>]/<path>`; the model's own loading fetches it into the
Hugging Face cache and reads a full-repository checkpoint as is.

| What | URI | SHA-256 |
| --- | --- | --- |
| checkpoint | `hf://khaledtin/surge-browser-comparison@16be86f391829413923322ff9f2185a5bad4d69c/checkpoints/simple-sketch/model.ckpt` | `87a0fcb20f9efbcb56fffc6e3ee6e1c8743c47013c297e33516b472543468c07` |
| stats | `hf://khaledtin/surge-browser-comparison@16be86f391829413923322ff9f2185a5bad4d69c/checkpoints/simple-sketch/stats.npz` | `c0c45d75a8b77004b3802c761bc77b5b34e7709a08343b2cf70fee04b7f52a19` |

## Export

One command turns a checkpoint into the bundle a Sound Match host runs. Three checkpoints of the
full repository are published, public, no token; each has its `stats.npz` beside it:

| Model | Checkpoint URI | SHA-256 |
| --- | --- | --- |
| demo | `hf://khaledtin/surge-browser-comparison@16be86f391829413923322ff9f2185a5bad4d69c/checkpoints/simple-sketch/model.ckpt` | `87a0fcb20f9efbcb56fffc6e3ee6e1c8743c47013c297e33516b472543468c07` |
| cond_mel | `hf://khaledtin/surge-browser-comparison@ebdd0d30729b29fc2d3b2e7e3b9a4c80316d7d23/checkpoints/simple-cond-mel/model.ckpt` | `98ed31c3bc42fc273202ecf95b6d71001f43c9e00992dc29931ef2da1fc557b5` |
| joint_mel | `hf://khaledtin/surge-browser-comparison@ebdd0d30729b29fc2d3b2e7e3b9a4c80316d7d23/checkpoints/simple-joint-mel/model.ckpt` | `71cfb09bd2112543e37f2796c29b5df5fb1a9f1b3b899600003802a6fb42d3ca` |

```bash
DEMO=hf://khaledtin/surge-browser-comparison@16be86f391829413923322ff9f2185a5bad4d69c/checkpoints/simple-sketch
MELS=hf://khaledtin/surge-browser-comparison@ebdd0d30729b29fc2d3b2e7e3b9a4c80316d7d23/checkpoints
uv run --no-sync synth-setter-export $DEMO/model.ckpt $DEMO/stats.npz parity-out/bundle-euler --solver euler --device cpu
uv run --no-sync synth-setter-export $MELS/simple-cond-mel/model.ckpt $MELS/simple-cond-mel/stats.npz parity-out/cond_mel --solver euler --device cpu
uv run --no-sync synth-setter-export $MELS/simple-joint-mel/model.ckpt $MELS/simple-joint-mel/stats.npz parity-out/joint_mel --solver euler --device cpu
```

Each writes `solve.onnx`, `events.onnx`, `state.bin` and `manifest.json` to its directory, which
must not exist. The three manifests declare the same 17 inputs. `--solver rk4` makes the other
bundle; that one was not run. For joint_mel, `--joint-keep noise` makes the variant whose
`keep_*` inputs replace a sketch group with noise; by default they do nothing for that model.

On Linux, exported on the CPU as above, each took about a minute (torch 2.11.0+cu128):

| Model | `solve.onnx` bytes | SHA-256 |
| --- | --- | --- |
| demo | 193331968 | `08973fa2b80f92d33986ec9781a638a34a1a324bcebf51b020e34a75927bd61f` |
| cond_mel | 193609536 | `c0bae2cd50a47a7bd9dfb3d4ed643e7c7d65f588ab3cc9c34fa9d405b0d920b5` |
| joint_mel | 195260716 | `e36b0adfaddb4778aa4ef10bdcb65349c4d96f2f8006c56f3da630cbcab0484e` |

`events.onnx` (9373 bytes, `a0b2ca1c32f9d6c05b76be3509183ff6c1bcc25e7d695fb1a39bf566b658d519`) and
`state.bin` (52602 bytes, `56fd4900e1b9432c1beb2becf4a71ada5340b16248ba7e53fde8fffc61ca28a2`) are the
same for the three. `events.onnx` names the torch version that wrote it, so its digest follows the
torch build. The demo's `solve.onnx` is not the bytes of the released sound-match-model-v3 graph
(`86e3a592...`); `scripts/models/same_graph.py` compares the two.
**macOS: expected, not tested.** Whether `solve.onnx` has the same bytes there is not known.

## Parity

With a checkout of the DAW repository beside this one:

```bash
uv run --no-sync python scripts/parity_matrix.py --daw ../webdaw-sound-match
```

It predicts the DAW's reference sound with the checkpoint in torch and with the bundle under
onnxruntime, compares both with the full repository's recorded sample, renders them through the
WCLAP backend, and writes `parity-out/matrix.md`. Exit code 0: every row is within its tolerance.

On Linux, against a checkout of the DAW repository, with `--no-cuda`: 6 rows, 0 failed, 4 minutes.
The largest difference with a tolerance was 1.5e-6, torch against the bundle (tolerance 1e-5).

## Studio

The studio, its plugin build and the match through its UI are the DAW repository's:
`tinaudio/webdaw-sound-match`, on its `main`. Its host reads a bundle (`manifest.json`,
`solve.onnx`, `events.onnx`, `state.bin`) from `packages/app/studio/public/sound-match/model/`,
which is git-ignored there, and holds no model constant. Building the plugin and the studio and
serving it are in that repository's `sound-match/README.md` (Run).
