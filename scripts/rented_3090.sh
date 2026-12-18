#!/usr/bin/env bash
# Repeat the five final Track F runs (A, B, C, D, C2) on a rented machine with RTX 3090s.
# Same weights, data, order, seed, 4 x 20 x 2048 geometry, token budget and schedule as the
# RTX 3060 runs; only the hardware changes. Outputs go to runs/r3090_<arm>, so the 3060 runs
# are never touched. Needs data/italian_v1 copied from the original machine first.
#
#   bash scripts/rented_3090.sh setup     # once: install, download, verify every hash, test
#   bash scripts/rented_3090.sh run       # all runs, one per GPU; run it inside tmux
#   ARMS="A B" GPUS="0 1" bash scripts/rented_3090.sh run      # a subset
#
# With fewer GPUs than runs, the remaining runs queue. Rerunning `run` after an interruption
# resumes from the last checkpoint and skips finished work.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # same GPU numbering as nvidia-smi

check_sha() { echo "$2  $1" | sha256sum --check -; }

setup() {
  if command -v apt-get >/dev/null; then
    apt-get update -qq && apt-get install -y -qq build-essential git curl rsync tmux
  fi
  if [[ ! -x .venv/bin/python ]]; then
    local py; py="$(command -v python3.12 || true)"
    if [[ -z "$py" ]] || ! "$py" -c 'import ensurepip' 2>/dev/null; then
      command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
      uv python install 3.12
      py="$(uv python find --managed-python 3.12)"
    fi
    PYTHON_BIN="$py" bash scripts/install.sh
  fi
  .venv/bin/python -m pip install -q -r requirements-eval.txt
  # tokenizers 1.0.0 removed Tokenizer.get_vocab_size; use the version of the original runs.
  .venv/bin/python -m pip install -q tokenizers==0.23.3

  check_sha data/italian_v1/it_train.bin 76915ef8871b3ab022327ddc18442d445d25ce1ab6208bd86be9b93a939f4b45
  check_sha data/italian_v1/it_dev.bin 9f4867605c1f05709bc15067a3de388d3963d7db137b7ea2c1314d36172c9f33
  check_sha data/italian_v1/it_test.bin 2ca88d50ddd25a95846e2508da95be110f70e0197aabd71dc735377df93ad48c
  if [[ ! -f data/italian_v1_order1338/metadata.json ]]; then
    .venv/bin/python scripts/permute_italian_train.py --source-dir data/italian_v1 \
      --out-dir data/italian_v1_order1338 --seed 1338
  fi
  check_sha data/italian_v1_order1338/it_train.bin 110aa33c80a3e65a5e23d06f97c2d78e1f70a1d0352a69d7a16a60152bbb2bd9

  [[ -f baselines/50b/final_l3_mix.pt ]] || .venv/bin/python scripts/download_checkpoints.py --checkpoint 50b
  .venv/bin/python scripts/verify_artifacts.py --checkpoints 50b
  [[ -f data/ultrafineweb_3b/metadata.json ]] || .venv/bin/python scripts/download_data.py
  check_sha data/ultrafineweb_3b/stage1_l2.bin 9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454

  .venv/bin/python -m unittest discover -s tests
  mkdir -p runs/r3090_env
  nvidia-smi -q >runs/r3090_env/nvidia-smi.txt
  .venv/bin/python -m pip freeze >runs/r3090_env/pip-freeze.txt
  { git rev-parse HEAD; git status --short; lscpu; free -h; } >runs/r3090_env/machine.txt
  echo "SETUP COMPLETE"
}

run_arm() {  # run_arm ARM GPU
  local arm=$1 gpu=$2 out="runs/r3090_$1" data=data/italian_v1 pattern muon adamw resume=()
  case "$arm" in
    A)  pattern=I;     muon=8e-4; adamw=6e-4 ;;
    B)  pattern=IIIIE; muon=8e-4; adamw=6e-4 ;;
    C)  pattern=IIIIE; muon=2e-4; adamw=1.5e-4 ;;
    C2) pattern=IIIIE; muon=2e-4; adamw=1.5e-4; data=data/italian_v1_order1338 ;;
    D)  pattern=I;     muon=2e-4; adamw=1.5e-4 ;;
    *)  echo "unknown arm $arm" >&2; return 1 ;;
  esac
  if [[ ! -f "$out/final_italian.pt" ]]; then
    [[ -f "$out/latest.pt" ]] && resume=(--resume "$out/latest.pt")
    echo "$(date -Is) GPU $gpu: train $arm ${resume[*]}"
    GPU_ID="$gpu" DATA_DIR="$data" OUT_DIR="$out" TRAIN_TOKENS=1000000000 REPLAY_PATTERN="$pattern" \
      MUON_LR="$muon" LR="$adamw" WARMUP_TOKENS=16384000 DECAY_FRACTION=0.2 SEED=1337 \
      EVAL_INTERVAL=100 SAVE_INTERVAL=100 MICRO_BATCH=4 GRAD_ACCUM=20 \
      bash scripts/adapt_italian.sh "${resume[@]}" >>"runs/r3090_$arm.log" 2>&1 || return 1
  fi
  echo "$(date -Is) GPU $gpu: evaluate $arm"
  CUDA_VISIBLE_DEVICES="$gpu" CHECKPOINT="$out/final_italian.pt" OUT_DIR="$out/eval" SPLITS="dev test" \
    bash scripts/eval_track_f.sh >>"runs/r3090_$arm.log" 2>&1 || return 1
  echo "$(date -Is) GPU $gpu: finished $arm"
}

run() {
  local gpus arms i g
  read -ra arms <<<"${ARMS:-A B C D C2}"
  read -ra gpus <<<"${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"
  mkdir -p runs
  for g in "${!gpus[@]}"; do
    (
      for ((i = g; i < ${#arms[@]}; i += ${#gpus[@]})); do
        run_arm "${arms[i]}" "${gpus[g]}" || echo "$(date -Is) GPU ${gpus[g]}: FAILED ${arms[i]}, see runs/r3090_${arms[i]}.log"
      done
    ) &
  done
  wait
  echo "$(date -Is) ALL DONE"
}

case "${1:-}" in
  setup) setup ;;
  run) run ;;
  *) echo "Usage: bash scripts/rented_3090.sh setup|run" >&2; exit 2 ;;
esac
