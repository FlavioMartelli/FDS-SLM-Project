#!/usr/bin/env bash
# Track F main comparison, run after scripts/run_lr_pilots.sh:
#   1. apply the pre-declared pilot rule (lowest final Italian dev CE; prefer a lower peak
#      within 0.01 nats) and record it in reports/track_f/lr_selection.json;
#   2. arm A: Italian only (I), 1,000,000,000 requested tokens -> 6,103 updates;
#   3. arm B: 20% English replay (IIIIE), same total tokens and schedule.
# Both start from the 50B base weights with a fresh optimizer; only the data mixture differs.
#
#   DATA_DIR=data/italian_v1 bash scripts/run_main_arms.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
data_dir="${DATA_DIR:?Set DATA_DIR to the prepared Italian corpus}"
tokens="${TRAIN_TOKENS:-1000000000}"

read -r muon adamw < <("$python_bin" - <<'EOF'
import json
from pathlib import Path
pilots = {"0p25x": (2e-4, 1.5e-4), "0p5x": (4e-4, 3e-4), "1x": (8e-4, 6e-4)}
results = {}
for name, (muon, adamw) in pilots.items():
    run = Path(f"runs/it_pilot_lr{name}")
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    if not any(r["event"] == "complete" for r in rows):
        raise SystemExit(f"pilot {run} is not complete")
    it = [r for r in rows if r["event"] == "validation_it"][-1]
    en = [r for r in rows if r["event"] == "validation"][-1]
    results[name] = {"muon_lr": muon, "adamw_lr": adamw, "italian_dev_ce": it["loss"],
                     "italian_dev_bpb": it["bits_per_byte"], "english_l2_ce": en["loss"], "tokens": it["tokens"]}
best = min(results, key=lambda k: results[k]["italian_dev_ce"])
chosen = best
for name in sorted(results, key=lambda k: results[k]["muon_lr"]):  # lowest peak first
    if results[name]["italian_dev_ce"] <= results[best]["italian_dev_ce"] + 0.01:
        chosen = name
        break
Path("reports/track_f").mkdir(parents=True, exist_ok=True)
Path("reports/track_f/lr_selection.json").write_text(json.dumps({
    "rule": "lowest final Italian dev CE; prefer the lowest peak within 0.01 nats of it",
    "pilots": results, "lowest_ce": best, "chosen": chosen}, indent=2) + "\n")
print(results[chosen]["muon_lr"], results[chosen]["adamw_lr"])
EOF
)
echo "$(date -Is) selected peak LR: muon=$muon adamw=$adamw (reports/track_f/lr_selection.json)"

for spec in "A_it I" "B_replay20 IIIIE"; do
  read -r name pattern <<<"$spec"
  out="runs/it_cpt_1b_${name}"
  if [[ -f "$out/final_italian.pt" ]]; then echo "skip $out (complete)"; continue; fi
  resume=()
  if [[ -f "$out/latest.pt" ]]; then resume=(--resume "$out/latest.pt"); fi
  echo "$(date -Is) start $out ${resume[*]}"
  DATA_DIR="$data_dir" OUT_DIR="$out" TRAIN_TOKENS="$tokens" REPLAY_PATTERN="$pattern" \
    MUON_LR="$muon" LR="$adamw" WARMUP_TOKENS=16384000 DECAY_FRACTION=0.2 \
    EVAL_INTERVAL=100 SAVE_INTERVAL=100 MICRO_BATCH=4 GRAD_ACCUM=20 \
    bash scripts/adapt_italian.sh "${resume[@]}"
  echo "$(date -Is) done $out"
done
