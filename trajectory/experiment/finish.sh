#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_HOME="$PWD/../../cache/huggingface" OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
date -Iseconds
for j in $(seq 1 1400);do
 if grep -q "^TRAIN_OK" logs/train.log;then break;fi
 if grep -q Traceback logs/train.log;then echo TRAIN_FAILED;exit 1;fi
 sleep 4
done
grep -q "^TRAIN_OK" logs/train.log
../.venv/bin/python -u evaluate.py >logs/evaluate.log 2>&1
../.venv/bin/python -u bundle.py
date -Iseconds
