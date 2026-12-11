#!/usr/bin/env bash
# cond_mel and joint_mel beside the demo checkpoint, measured locally. Each step is under ten minutes.
#   [COND=<cond_mel ckpt_path>] [JOINT=<joint_mel ckpt_path>] VAL=<dataset root: val.lance with audio> \
#     STORED=<dataset root: val.lance with mel_spec, sketch, source_row; stats.npz> \
#     NATIVE_PYTHON=<interpreter of a full-repository environment> \
#     NATIVE_COND=<src of the full synth-setter repository at 8b804202> NATIVE_JOINT=<src at f612c003> \
#     V3_SOLVE=<solve.onnx of the released sound-match-model-v3> \
#     [OUT=<dir>] [BUNDLES=<dir>] [ZIP=<file.zip>] [STAGES="parity export check audio switches keys zip"] scripts/models/run.sh
# Needs: make wclap-module wclap-bridge, node on PATH, gh (reads the v3 manifest from the DAW repository's release).
#   parity  this repository's samples against each training commit's own code (parity.py)
#   export  bundles of demo, cond_mel, joint_mel and joint_mel-noise (--joint-keep noise)
#   check   each bundle against the v3 manifest and the torch path (bundle_check.py, same_graph.py)
#   audio     64 rows through each bundle, rendered and compared with the clip (score.py, onnxruntime on CUDA)
#   switches  what the joint bundles' keep inputs do, 32 rows, the estimate's switch experiment
#   keys      note key on 512 rows through each bundle
#   zip       the per-row folders of the audio step
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
: "${VAL:?}" "${STORED:?}"
MELS="hf://khaledtin/surge-browser-comparison@ebdd0d30729b29fc2d3b2e7e3b9a4c80316d7d23/checkpoints"
COND="${COND:-$MELS/simple-cond-mel/model.ckpt}"
JOINT="${JOINT:-$MELS/simple-joint-mel/model.ckpt}"
OUT="${OUT:-$repo/local/models}"
BUNDLES="${BUNDLES:-$OUT/bundles}"
ZIP="${ZIP:-$OUT/models-samples.zip}"
STAGES="${STAGES:-parity export check audio switches keys zip}"
python="$repo/.venv/bin/python"
DEMO="hf://khaledtin/surge-browser-comparison@16be86f391829413923322ff9f2185a5bad4d69c/checkpoints/simple-sketch"
# One statistics file serves the three checkpoints; each is exported with its own URI's.
stats="$STORED/stats.npz"
mkdir -p "$OUT" "$BUNDLES"
cd "$repo"
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has parity; then
  "$python" scripts/models/parity.py --model cond_mel --ckpt "$COND" --stored "$STORED" \
    --native-python "$NATIVE_PYTHON" --native-src "$NATIVE_COND" --out "$OUT/cond_mel/parity.json"
  "$python" scripts/models/parity.py --model joint_mel --ckpt "$JOINT" --stored "$STORED" \
    --native-python "$NATIVE_PYTHON" --native-src "$NATIVE_JOINT" --out "$OUT/joint_mel/parity.json"
fi

if has export; then
  rm -rf "$BUNDLES/demo" "$BUNDLES/cond_mel" "$BUNDLES/joint_mel" "$BUNDLES/joint_mel-noise"
  export_one() { "$repo/.venv/bin/synth-setter-export" "$@" --solver euler --device cpu; }
  export_one "$DEMO/model.ckpt" "$DEMO/stats.npz" "$BUNDLES/demo"
  export_one "$COND" "${COND%/*}/stats.npz" "$BUNDLES/cond_mel"
  export_one "$JOINT" "${JOINT%/*}/stats.npz" "$BUNDLES/joint_mel"
  export_one "$JOINT" "${JOINT%/*}/stats.npz" "$BUNDLES/joint_mel-noise" --joint-keep noise
  sha256sum "$BUNDLES"/*/manifest.json | tee "$OUT/manifests.sha256"
fi

if has check; then
  mkdir -p "$OUT/v3"
  gh release download sound-match-model-v3 -R tinaudio/webdaw-sound-match -p manifest.json \
    --dir "$OUT/v3" --clobber
  check() {
    "$python" scripts/models/bundle_check.py --ckpt "$1" --stats "$stats" --bundle "$BUNDLES/$2" \
      --v3-manifest "$OUT/v3/manifest.json" --source "$VAL" --stored "$STORED" \
      --out "$OUT/$2/bundle-check.json" --joint-keep "$3"
  }
  check "$COND" cond_mel ignore
  check "$JOINT" joint_mel ignore
  check "$JOINT" joint_mel-noise noise
  (cd "$here" && "$python" same_graph.py "${V3_SOLVE:?}" "$BUNDLES/demo/solve.onnx" \
    --source "$VAL" --out "$OUT/demo/same-graph.json")
fi

# onnxruntime's GPU build is not in the lock file; on CPU a row takes minutes under load.
score() {
  uv run --no-sync --with "onnxruntime-gpu[cuda,cudnn]" python scripts/models/score.py "$@" \
    --source "$VAL" --provider cuda --param-spec surge_simple
}

if has audio; then
  for model in demo cond_mel joint_mel; do
    score audio --bundle "$BUNDLES/$model" --rows 64 --out "$OUT/models-samples/$model"
  done
fi

if has switches; then
  # In joint_mel a keep input does nothing; joint_mel-noise is the variant where it acts.
  score switches --bundle "$BUNDLES/joint_mel-noise" --ckpt "$JOINT" --stats "$stats" --rows 32 \
    --out "$OUT/switches/joint_mel-noise.json"
  score switches --bundle "$BUNDLES/joint_mel" --ckpt "$JOINT" --stats "$stats" --rows 32 \
    --out "$OUT/switches/joint_mel.json"
fi

if has keys; then
  for model in demo cond_mel joint_mel; do
    score keys --bundle "$BUNDLES/$model" --stored "$STORED" --rows 512 --out "$OUT/$model/keys.json"
  done
fi

if has zip; then
  cat > "$OUT/models-samples/index.md" <<'INDEX'
# Samples

64 real validation rows of the training dataset through three exported bundles (onnxruntime on CUDA,
raw audio in, Euler 200 steps, guidance 2/2), made by `scripts/models/run.sh` of
`tinaudio/steerable-synth-setter`. One folder per model (`demo`, `cond_mel`, `joint_mel`), then per row:
`reference.wav` (the input), `match.wav` (the prediction rendered by the Surge XT 1.3.4 WCLAP, absent when
the predicted note cannot be played), `truth-rerender.wav` (the true parameters rendered the same way),
`params.json`, `metrics.json`. `summary.json` and `index.json` per model. 16-bit PCM, 44.1 kHz stereo, 4 s.
Failures are in the folders with everything else.
INDEX
  rm -f "$ZIP"
  "$python" -c "import shutil, sys; shutil.make_archive(sys.argv[1][:-4], 'zip', root_dir=sys.argv[2], base_dir='models-samples')" "$ZIP" "$OUT"
  echo "$ZIP"
fi
