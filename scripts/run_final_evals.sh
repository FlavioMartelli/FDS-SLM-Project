#!/usr/bin/env bash
# Final Track F evaluation, run once the set of arms is final (after the C2 replicate):
#   1. paired per-sequence losses of every final checkpoint on the Italian dev split and the
#      frozen English L2 validation (scripts/paired_loss_noise.py)
#   2. fixed-prompt samples of every final checkpoint (scripts/sample_italian.py)
#   3. Italian TEST split loss of every final checkpoint (eval_track_f.sh with SPLITS=test;
#      the other evaluations already exist and are skipped)
#   4. paired per-sequence losses on the Italian test split
# The test split is used only here. Every step skips an output that already exists, so an
# interrupted run can be restarted without re-scoring anything.
#
#   bash scripts/run_final_evals.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
reports=reports/track_f
names=(base A B C D C2)
declare -A ckpt=(
  [base]=baselines/50b/final_l3_mix.pt
  [A]=runs/it_cpt_1b_A_it/final_italian.pt
  [B]=runs/it_cpt_1b_B_replay20/final_italian.pt
  [C]=runs/it_cpt_1b_C_replay20_lr0p25x/final_italian.pt
  [D]=runs/it_cpt_1b_D_it_lr0p25x/final_italian.pt
  [C2]=runs/it_cpt_1b_C2_replay20_lr0p25x_order1338/final_italian.pt
)
declare -A evaldir=(
  [base]=runs/base_50b_eval
  [A]=runs/it_cpt_1b_A_it/eval
  [B]=runs/it_cpt_1b_B_replay20/eval
  [C]=runs/it_cpt_1b_C_replay20_lr0p25x/eval
  [D]=runs/it_cpt_1b_D_it_lr0p25x/eval
  [C2]=runs/it_cpt_1b_C2_replay20_lr0p25x_order1338/eval
)
args=()
for n in "${names[@]}"; do
  [[ -f "${ckpt[$n]}" ]] || { echo "missing checkpoint ${ckpt[$n]}" >&2; exit 1; }
  args+=(--checkpoint "$n=${ckpt[$n]}")
done
step() { local out=$1; shift; [[ -f "$out" ]] && { echo "skip $out"; return; }
         echo "$(date -Is) $out"; "$@"; }

step "$reports/paired_loss_dev_final.json" "$python_bin" scripts/paired_loss_noise.py "${args[@]}" \
  --italian-split dev --out "$reports/paired_loss_dev_final.json"
step "$reports/samples_dev_final.json" "$python_bin" scripts/sample_italian.py "${args[@]}" \
  --out "$reports/samples_dev_final"
for n in "${names[@]}"; do
  CHECKPOINT="${ckpt[$n]}" OUT_DIR="${evaldir[$n]}" SPLITS=test bash scripts/eval_track_f.sh
done
step "$reports/paired_loss_test_final.json" "$python_bin" scripts/paired_loss_noise.py "${args[@]}" \
  --italian-split test --out "$reports/paired_loss_test_final.json"
echo "$(date -Is) final evaluations done"
