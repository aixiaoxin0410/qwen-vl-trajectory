#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_HOME="$PWD/../../cache/huggingface" OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
date -Iseconds
for a in $(seq 1 500);do
  if test -s images.sha256 && test -s front4500.zip && sha256sum --status -c images.sha256;then break;fi
  sleep 3
done
sha256sum -c images.sha256
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,nounits -l 4 >logs/encode_gpu.csv &
p=$!
trap 'kill "$p" 2>/dev/null || true' EXIT
../.venv/bin/python -u extract.py --max-tokens 768 --batch 6
date -Iseconds
