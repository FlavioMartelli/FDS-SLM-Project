#!/usr/bin/env bash
# Full Track F evaluation of one checkpoint (base or adapted), written to OUT_DIR:
#   italian_dev_loss.json, italian_test_loss.json (only with SPLITS including test),
#   english_l2_loss.json (frozen course protocol, batch 20), english_benchmarks.json,
#   italian_benchmarks.json, evalita_mc.json.
# Use the test split only for the final comparison (SPLITS="dev test").
#
#   CHECKPOINT=runs/it_cpt_1b_A_it/final_italian.pt OUT_DIR=runs/it_cpt_1b_A_it/eval bash scripts/eval_track_f.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
ckpt="${CHECKPOINT:?Set CHECKPOINT}"
out="${OUT_DIR:?Set OUT_DIR}"
data_dir="${DATA_DIR:-data/italian_v1}"
splits="${SPLITS:-dev}"
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
run() { local name=$1; shift; [[ -f "$out/$name.json" ]] && { echo "skip $name"; return; }
        echo "$(date -Is) $name"; "$python_bin" "$@" > "$out/$name.log" 2>&1; }
for split in $splits; do
  run "italian_${split}_loss" scripts/evaluate_italian_loss.py --checkpoint "$ckpt" --data-dir "$data_dir" \
    --split "$split" --sequences 512 --batch-size 8 --out "$out/italian_${split}_loss.json"
done
run english_l2_loss scripts/evaluate_loss.py --checkpoint "$ckpt" --data-dir baselines/validation \
  --batch-size 20 --out "$out/english_l2_loss.json"
run english_benchmarks scripts/evaluate.py --checkpoint "$ckpt" --data-dir baselines/validation \
  --batch-size 8 --out "$out/english_benchmarks.json"
run italian_benchmarks scripts/evaluate_italian.py --checkpoint "$ckpt" --batch-size 8 \
  --out "$out/italian_benchmarks.json"
run evalita_mc scripts/evaluate_italian.py --checkpoint "$ckpt" --batch-size 8 --tasks evalita-mp_mc \
  --out "$out/evalita_mc.json"
echo "$(date -Is) done $ckpt"
