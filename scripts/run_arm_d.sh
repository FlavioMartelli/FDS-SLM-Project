#!/usr/bin/env bash
# Track F arm D: Italian only (pattern I) at 0.25x the pretraining peak LR
# (Muon 2e-4 / AdamW 1.5e-4). Everything else matches arm A (runs/it_cpt_1b_A_it):
# same base weights, data, order, token budget (6,103 updates = 999,915,520 tokens),
# warmup, decay, geometry and seed. With A, B and C this completes a 2x2 design:
# peak LR {1x, 0.25x} x English replay {0%, 20%}. Added 2026-12-09 after arms A-C.
#
#   DATA_DIR=data/italian_v1 bash scripts/run_arm_d.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
data_dir="${DATA_DIR:?Set DATA_DIR to the prepared Italian corpus}"
out="runs/it_cpt_1b_D_it_lr0p25x"
if [[ -f "$out/final_italian.pt" ]]; then echo "skip $out (complete)"; exit 0; fi
resume=()
if [[ -f "$out/latest.pt" ]]; then resume=(--resume "$out/latest.pt"); fi
echo "$(date -Is) start $out ${resume[*]}"
DATA_DIR="$data_dir" OUT_DIR="$out" TRAIN_TOKENS=1000000000 REPLAY_PATTERN=I \
  MUON_LR=2e-4 LR=1.5e-4 WARMUP_TOKENS=16384000 DECAY_FRACTION=0.2 \
  EVAL_INTERVAL=100 SAVE_INTERVAL=100 MICRO_BATCH=4 GRAD_ACCUM=20 \
  bash scripts/adapt_italian.sh "${resume[@]}"
echo "$(date -Is) done $out"
