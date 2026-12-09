#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=2
export PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256

BASE=/path/to/eda_synthesis_baselines
PY=/path/to/conda/envs/autograph/bin/python
OUT="${BASE}/results/source_net_v61/ablation_screening_pre_final/R2_basic_no_feasibility_n32"

mkdir -p "${OUT}/logs"
cd /path/to/ELDA

"${PY}" "${BASE}/scripts/run_sourcenet_v61_free_run_pilot.py" \
  --checkpoint /path/to/ELDA/logs/train/V61_R2_6000_SCREEN_CLEAN/llama-s/0/runs/2026-06-30_18-13-35/llama-s-last.ckpt \
  --config /path/to/ELDA/logs/train/V61_R2_6000_SCREEN_CLEAN/llama-s/0/runs/2026-06-30_18-13-35/csv_logs/version_0/hparams.yaml \
  --out-dir "${OUT}/free_run" \
  --samples 32 \
  --start-index 0 \
  --seed 20260629 \
  --device cuda \
  --top-k 20 \
  --temperature 1.0 \
  --max-length 24576 \
  --grammar-mode v61_r2_basic \
  --run-yosys \
  > "${OUT}/logs/free_run_n32.log" 2>&1

