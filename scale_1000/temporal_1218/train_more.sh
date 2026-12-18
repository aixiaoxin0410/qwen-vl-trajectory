#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p logs data results
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
date -Iseconds
if ! test -s data/flow.npz;then ../../.venv/bin/python -u flow.py >logs/flow.log 2>&1;fi
if ! test -s data/reverse.npz;then ../../.venv/bin/python -u reverse.py >logs/reverse.log 2>&1;fi
../../.venv/bin/python -u motion.py
date -Iseconds
