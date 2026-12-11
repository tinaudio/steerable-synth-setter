#!/usr/bin/env bash
# Evaluate checkpoints on one dataset root: parameter metrics (mode=test), then
# sample, render with SurgePy and score the audio (mode=predict).
#
# Usage: scripts/eval_checkpoints.sh DATASET_ROOT OUTPUT_DIR EXPERIMENT=CKPT [...]
#
# DATASET_ROOT holds test.lance (param_array, mel_spec, sketch, audio) and the
# stats.npz the checkpoints were trained with. CKPT is a local path or hf:// URI.
#
# Env: WANDB_API_KEY  (eval logs to W&B by default),
#      SEED           (default 42; nonzero, since eval skips seeding for 0),
#      WORKERS        (render and audio-metrics process pools; default 100).
# One seed across checkpoints gives them the same sampling draws; SurgePy renders
# are not bit-reproducible, so compare audio-metric distributions, not exact values.
#
# Writes OUTPUT_DIR/<experiment>-<ckpt stem>/{test,predict}/metrics/metrics.json.
# Run from the repository root: render.plugin_state_path is relative to it.
set -euo pipefail

if (( $# < 3 )); then
  echo "usage: $0 DATASET_ROOT OUTPUT_DIR EXPERIMENT=CKPT [...]" >&2
  exit 2
fi
dataset_root=$1
output_dir=$2
shift 2
seed=${SEED:-42}
workers=${WORKERS:-100}

for pair in "$@"; do
  experiment=${pair%%=*}
  ckpt=${pair#*=}
  run_dir=$output_dir/$experiment-$(basename "$ckpt" .ckpt)
  common=(
    "experiment=$experiment"
    "ckpt_path=$ckpt"
    "datamodule.dataset_root=$dataset_root"
    "seed=$seed"
  )
  .venv/bin/synth-setter-eval "${common[@]}" mode=test "hydra.run.dir=$run_dir/test"
  .venv/bin/synth-setter-eval "${common[@]}" mode=predict \
    evaluation.render_vst=true evaluation.compute_metrics=true \
    "evaluation.render_workers=$workers" "evaluation.num_workers=$workers" \
    "hydra.run.dir=$run_dir/predict"
done
