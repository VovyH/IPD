#!/usr/bin/env bash
# New early-stopping runs. Existing matched_seed* results remain historical.
set -euo pipefail
cd "$(dirname "$0")/.."
run_prefix="${1:-runs/ipd}"
if (( $# > 0 )); then shift; fi
mkdir -p "$(dirname "$run_prefix")"
for seed in 42 43 44; do
  run_out="${run_prefix}_seed${seed}"
  if [[ -e "$run_out" || -e "${run_out}.log" ]]; then
    echo "Output already exists: $run_out; choose a new run prefix" >&2
    exit 1
  fi
  python train.py --out="$run_out" --seed="$seed" \
    --user-error-examples=3 --system-error-examples=2 \
    --user-candidates=3 --system-candidates=9 --distill-steps=10 \
    "$@" > "${run_out}.log" 2>&1
done
