#!/bin/bash
set -eu
root=$(cd "$(dirname "$(realpath "$0")")/.." && pwd)
cd "$root"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$1"
shift
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="/opt/venv/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/compat:$CUDA_HOME/lib64:/opt/venv/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export PROMPT_DISTILL_MODEL_ROOT=/workspace/projects/models/backbone
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for job in "$@"; do
  domain=${job%_*}
  seed=${job##*_}
  if [[ $domain == review ]]; then
    work="$root/iterative-prompt-distillation"
    cmd=(python -u train.py --seed "$seed" --out "runs/matched_seed$seed" --no-early-stop)
  else
    work="$root/benchmark"
    cmd=(python -u run.py --domain "$domain" --method ipd --seed "$seed")
  fi
  (cd "$work" && "${cmd[@]}") >"$root/logs/$job.log" 2>&1
  date -Is >"$root/logs/$job.done"
done
