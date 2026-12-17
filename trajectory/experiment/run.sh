#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_HOME="$PWD/../../cache/huggingface" OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
date -Iseconds
for j in $(seq 1 800); do
  if grep -q "^FEATURES_OK 4500" logs/encode.log;then break;fi
  if grep -q Traceback logs/encode.log;then echo ENCODE_FAILED;exit 1;fi
  sleep 4
done
grep -q "^FEATURES_OK 4500" logs/encode.log
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,nounits -l 3 >"logs/gpu_$(date +%H%M%S).csv" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
../.venv/bin/python -u train.py
date -Iseconds
