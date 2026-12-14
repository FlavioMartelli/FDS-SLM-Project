#!/usr/bin/env bash
# Track F launcher: continued pretraining of the 50B base model on Italian.
# Defaults target one 12 GB RTX 3060 (micro-batch 4 x accumulation 20 = 163,840 tokens/update,
# the course effective batch). Every setting below is recorded in metrics.jsonl.
# Liger and torch.compile need Triton, which needs a C compiler (apt install build-essential).
# Without one, LOSS_BACKEND=chunked COMPILE=0 runs the slower portable path (label it in the ledger).
#
#   GPU_ID=0 OUT_DIR=runs/it_cpt_pilot TRAIN_TOKENS=49152000 bash scripts/adapt_italian.sh
#   GPU_ID=0 OUT_DIR=runs/it_cpt_pilot TRAIN_TOKENS=49152000 bash scripts/adapt_italian.sh --resume runs/it_cpt_pilot/latest.pt
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out_dir="${OUT_DIR:?Set OUT_DIR to a fresh runs/<name> directory}"
train_tokens="${TRAIN_TOKENS:?Set TRAIN_TOKENS (adaptation budget, Italian + replay)}"
data_dir="${DATA_DIR:-data/italian_v1}"
base="${BASE_CHECKPOINT:-baselines/50b/final_l3_mix.pt}"
gpu_id="${GPU_ID:-0}"
replay_pattern="${REPLAY_PATTERN:-I}"
micro_batch="${MICRO_BATCH:-4}"
grad_accum="${GRAD_ACCUM:-20}"
loss_backend="${LOSS_BACKEND:-liger}"
compile="${COMPILE:-1}"
lr="${LR:-3e-4}"
muon_lr="${MUON_LR:-4e-4}"
warmup_tokens="${WARMUP_TOKENS:-16384000}"
decay_fraction="${DECAY_FRACTION:-0.2}"
eval_interval="${EVAL_INTERVAL:-100}"
save_interval="${SAVE_INTERVAL:-250}"
seed="${SEED:-1337}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || { echo "A job already owns $out_dir" >&2; exit 1; }
if (( $# > 0 )) && ! { (( $# == 2 )) && [[ "$1" == --resume && -f "$2" ]]; }; then
  echo "Usage: OUT_DIR=... TRAIN_TOKENS=... bash scripts/adapt_italian.sh [--resume CHECKPOINT]" >&2
  exit 2
fi
if (( $# == 0 )) && [[ -e "$out_dir/metrics.jsonl" ]]; then
  echo "Output directory already contains a run. Use a fresh OUT_DIR or --resume PATH." >&2
  exit 1
fi
compile_args=()
if [[ "$compile" == 1 ]]; then compile_args=(--compile --compile-mode max-autotune-no-cudagraphs); fi
if [[ "$loss_backend" == liger || "$compile" == 1 ]] && ! command -v "${CC:-cc}" >/dev/null; then
  echo "Triton (Liger/torch.compile) needs a C compiler: sudo apt install build-essential," >&2
  echo "or run the portable path with LOSS_BACKEND=chunked COMPILE=0." >&2
  exit 1
fi
trap 'code=$?; if (( code != 0 )); then printf "failed (exit %s)\n" "$code" >"$out_dir/status"; fi' EXIT

export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
printf '%s\n' waiting_for_gpu >"$out_dir/status"
while [[ -n "$(nvidia-smi -i "$gpu_id" --query-compute-apps=pid --format=csv,noheader)" ]]; do
  echo "$(date -Is) Waiting for GPU $gpu_id" >>"$out_dir/job.log"
  sleep 60
done
printf '%s\n' training >"$out_dir/status"
start=$(date +%s.%N)
"$python_bin" -u adapt_italian.py --base-checkpoint "$base" --data-dir "$data_dir" --out-dir "$out_dir" \
  --train-tokens "$train_tokens" --replay-pattern "$replay_pattern" \
  --micro-batch "$micro_batch" --grad-accum "$grad_accum" --seq-len 2048 \
  --lr "$lr" --muon-lr "$muon_lr" --warmup-tokens "$warmup_tokens" --decay-fraction "$decay_fraction" \
  --attn flash --loss-backend "$loss_backend" --dtype bf16 "${compile_args[@]}" \
  --log-interval 10 --eval-interval "$eval_interval" --save-interval "$save_interval" --seed "$seed" \
  "$@" 2>&1 | tee -a "$out_dir/train.log"
end=$(date +%s.%N)
printf '{"launcher_seconds": %s}\n' "$(awk "BEGIN{print $end - $start}")" >>"$out_dir/timing.jsonl"
printf '%s\n' complete >"$out_dir/status"
