#!/usr/bin/env bash
# Track F arm C: 20% English replay (IIIIE) at 0.25x the pretraining peak LR
# (Muon 2e-4 / AdamW 1.5e-4). Everything else matches arm B (runs/it_cpt_1b_B_replay20):
# same base weights, data, order, token budget (6,103 updates = 999,915,520 tokens),
# warmup, decay, geometry and seed. Only the peak learning rate differs.
# Hypothesis: the lower peak reduces the English forgetting left by replay, at some
# Italian cost. Decided after seeing arms A/B dev curves (not part of the pilot rule).
#
#   DATA_DIR=data/italian_v1 bash scripts/run_arm_c.sh
# Data-order replicate (same settings, documents of it_train.bin permuted with seed 1338):
#   DATA_DIR=data/italian_v1_order1338 OUT_DIR=runs/it_cpt_1b_C2_replay20_lr0p25x_order1338 bash scripts/run_arm_c.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
data_dir="${DATA_DIR:?Set DATA_DIR to the prepared Italian corpus}"
out="${OUT_DIR:-runs/it_cpt_1b_C_replay20_lr0p25x}"
if [[ -f "$out/final_italian.pt" ]]; then echo "skip $out (complete)"; exit 0; fi
resume=()
if [[ -f "$out/latest.pt" ]]; then resume=(--resume "$out/latest.pt"); fi
echo "$(date -Is) start $out ${resume[*]}"
DATA_DIR="$data_dir" OUT_DIR="$out" TRAIN_TOKENS=1000000000 REPLAY_PATTERN=IIIIE \
  MUON_LR=2e-4 LR=1.5e-4 WARMUP_TOKENS=16384000 DECAY_FRACTION=0.2 \
  EVAL_INTERVAL=100 SAVE_INTERVAL=100 MICRO_BATCH=4 GRAD_ACCUM=20 \
  bash scripts/adapt_italian.sh "${resume[@]}"
echo "$(date -Is) done $out"
