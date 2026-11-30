#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
trap 'touch runs/lora_sft_failed' ERR
for seed in 42 43 44; do
  if [[ -e "runs/lora_sft_seed${seed}" || -e "runs/lora_sft_seed${seed}.log" ]]; then
    echo "Existing SFT run for seed ${seed}; use scripts/train_lora_sft.py with a new --out" >&2
    exit 1
  fi
  python scripts/train_lora_sft.py --seed "${seed}" --out runs/lora_sft_seed${seed} > runs/lora_sft_seed${seed}.log 2>&1
done
touch runs/lora_sft_finished
