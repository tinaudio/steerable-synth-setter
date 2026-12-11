#!/usr/bin/env bash
# Steering grid: for each entry and sketch guidance scale, sample presets from one test
# row's mel (the reference) and another row's sketch (the control), render them and score
# timbre against the reference and sketch adherence against the control; then aggregate.
#
# Usage: scripts/eval_steer.sh DATASET_ROOT OUTPUT_DIR ['KEY;EXPERIMENT;CKPT;DISPLAY NAME[;OVERRIDES]' ...]
#
# OVERRIDES are space-separated Hydra overrides for that entry, for example
# 'model.sample_dropped_groups=[mel]', 'model.sample_content_dropped=true' or
# 'model.sample_sketch_time=0'. At sketch time 0 the sketch branch is the unconditional
# one, so the entry runs at the first strength only and stands for every strength.
# Without entries: the examples-page grid from MUSIC_CKPT, MEL_CKPT and JOINT_CKPT: cond_music,
# cond_mel with the mel group kept, and joint_mel at sketch time 1, 0.75, 0.5 and 0.25 (the
# joint model was trained to noise the sketch, not to drop groups or the AST).
#
# Env: STRENGTHS     (default "0 1 2 4 8"; model.test_sketch_cfg_strength),
#      PAIRS         (default 50; the first PAIRS test rows are the references),
#      BATCH         (default 25; must divide PAIRS),
#      SEED          (default 42; sampling noise, nonzero),
#      CONTROL_SEED  (default 0; datamodule.control_seed, the pairing),
#      WORKERS       (default 16; render and metrics process pools),
#      LOGGER        (default csv),
#      ONLY          (space-separated keys: run only these entries and skip the table, so
#                     several invocations with the same entries can share the GPU),
#      PARALLEL      (1: one process per entry on the shared GPU, then the table).
# Every entry gets the same pairs and noise. Each entry also gets a `matched` run, its own
# sketch at strength 2. A finished run (its metrics.csv exists) is not repeated.
#
# Writes OUTPUT_DIR/runs/<key>/{strength_<s>,matched}/ and, through
# scripts/steer_table.py, table.csv, table.md and examples/.
# Run from the repository root: render.plugin_state_path is relative to it.
set -euo pipefail

if (( $# < 2 )); then
  echo "usage: $0 DATASET_ROOT OUTPUT_DIR ['KEY;EXPERIMENT;CKPT;DISPLAY NAME[;OVERRIDES]' ...]" >&2
  exit 2
fi
dataset_root=$1
output_dir=$2
shift 2
if (( $# == 0 )); then
  music=${MUSIC_CKPT:?set MUSIC_CKPT, MEL_CKPT and JOINT_CKPT or pass entries}
  mel=${MEL_CKPT:?}
  joint=${JOINT_CKPT:?}
  set -- \
    "cond_music;sketch;$music;cond_music" \
    "cond_mel;sketch_mel;$mel;cond_mel (mel kept)"
  for t in 1 0.75 0.5 0.25; do
    set -- "$@" "joint_t${t/./};joint_mel;$joint;joint_mel (sketch t = $t);model.sample_sketch_time=$t"
  done
fi
if [[ ${PARALLEL:-} == 1 && -z ${ONLY:-} ]]; then
  for entry in "$@"; do
    key=${entry%%;*}
    mkdir -p "$output_dir"
    PARALLEL= ONLY=$key "$0" "$dataset_root" "$output_dir" "$@" > "$output_dir/$key.log" 2>&1 &
  done
  failed=0
  for job in $(jobs -p); do wait "$job" || failed=1; done
  if (( failed )); then
    echo "an entry failed; see $output_dir/<key>.log" >&2
    exit 1
  fi
  exec env PARALLEL= "$0" "$dataset_root" "$output_dir" "$@"
fi
read -ra strengths <<< "${STRENGTHS:-0 1 2 4 8}"
pairs=${PAIRS:-50}
batch=${BATCH:-25}
workers=${WORKERS:-16}
if (( pairs % batch )); then
  echo "PAIRS=$pairs is not a multiple of BATCH=$batch" >&2
  exit 2
fi

# Usage: run DIR OVERRIDE... — one synth-setter-eval predict run, skipped when finished.
run() {
  local dir=$1
  shift
  if [[ -f $dir/metrics/metrics.csv ]]; then
    return
  fi
  rm -rf "$dir"
  .venv/bin/synth-setter-eval mode=predict "datamodule.dataset_root=$dataset_root" \
    "seed=${SEED:-42}" "logger=${LOGGER:-csv}" \
    "datamodule.batch_size=$batch" "+trainer.limit_predict_batches=$(( pairs / batch ))" \
    evaluation.render_vst=true evaluation.compute_metrics=true \
    "evaluation.render_workers=$workers" "evaluation.num_workers=$workers" \
    "hydra.run.dir=$dir" "$@"
}

order=0
for entry in "$@"; do
  IFS=';' read -r key experiment ckpt display overrides <<< "$entry"
  read -ra extra <<< "${overrides:-}"
  constant=false
  entry_strengths=("${strengths[@]}")
  if [[ " ${overrides:-} " =~ \ model\.sample_sketch_time=0(\.0*)?\  ]]; then
    constant=true
    entry_strengths=("${strengths[0]}")
  fi
  mkdir -p "$output_dir/runs/$key"
  printf '{"order": %d, "key": "%s", "display_name": "%s", "strengths": [%s], "strength_constant": %s}\n' \
    "$order" "$key" "$display" "$(IFS=,; echo "${strengths[*]}")" "$constant" \
    > "$output_dir/runs/$key/entry.json"
  order=$(( order + 1 ))
  if [[ -n ${ONLY:-} && " $ONLY " != *" $key "* ]]; then
    continue
  fi
  common=("experiment=$experiment" "ckpt_path=$ckpt" "${extra[@]}")
  for strength in "${entry_strengths[@]}"; do
    # A float literal: the joint module records the override as given and samples with it.
    scale=$strength
    [[ $scale == *.* ]] || scale=$scale.0
    run "$output_dir/runs/$key/strength_$strength" "${common[@]}" \
      "datamodule.control_seed=${CONTROL_SEED:-0}" "model.test_sketch_cfg_strength=$scale"
  done
  run "$output_dir/runs/$key/matched" "${common[@]}" model.test_sketch_cfg_strength=2.0
done

if [[ -z ${ONLY:-} ]]; then
  .venv/bin/python scripts/steer_table.py "$output_dir" --workers "$workers"
fi
