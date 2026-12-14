#!/usr/bin/env bash
# Track F learning-rate pilots: three short continued-pretraining runs from the 50B base,
# Italian only, 49,152,000 tokens (300 updates) each, with their own warmup (50 updates)
# and linear decay (last 20%). Only the peak learning rates differ:
#   0.25x, 0.5x and 1x the original pretraining peaks (Muon 8e-4 / AdamW 6e-4).
# Pre-declared decision rule: pick the lowest final Italian dev CE; if a lower peak is
# within 0.01 nats of it, prefer the lower peak (less expected forgetting). English L2 CE
# is recorded for every pilot. Short pilots can favour higher LRs; note this in the report.
#
#   DATA_DIR=data/italian_v1 bash scripts/run_lr_pilots.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
data_dir="${DATA_DIR:?Set DATA_DIR to the prepared Italian corpus}"
prefix="${PREFIX:-runs/it_pilot}"
for spec in "0p25x 2e-4 1.5e-4" "0p5x 4e-4 3e-4" "1x 8e-4 6e-4"; do
  read -r name muon adamw <<<"$spec"
  out="${prefix}_lr${name}"
  if [[ -f "$out/final_italian.pt" ]]; then echo "skip $out (complete)"; continue; fi
  echo "$(date -Is) start $out"
  DATA_DIR="$data_dir" OUT_DIR="$out" TRAIN_TOKENS=49152000 WARMUP_TOKENS=8192000 \
    DECAY_FRACTION=0.2 EVAL_INTERVAL=50 SAVE_INTERVAL=0 MUON_LR="$muon" LR="$adamw" \
    MICRO_BATCH="${MICRO_BATCH:-4}" GRAD_ACCUM="${GRAD_ACCUM:-20}" \
    bash scripts/adapt_italian.sh
  echo "$(date -Is) done $out"
done
