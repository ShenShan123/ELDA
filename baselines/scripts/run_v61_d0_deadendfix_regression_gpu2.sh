#!/usr/bin/env bash
set -euo pipefail

BASE=/path/to/eda_synthesis_baselines
RUN=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_4epoch_scratch_adaptive_gc_bs1/llama-s/0/runs/2026-06-30_15-30-23
PY=/path/to/conda/envs/autograph/bin/python
OUT="${BASE}/results/source_net_v61/topology_safe_deadendfix_regression_8_best4epoch"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256

mkdir -p "${OUT}/logs"
cd /path/to/ELDA

"${PY}" "${BASE}/scripts/run_sourcenet_v61_free_run_pilot.py" \
  --checkpoint "${RUN}/llama-s.ckpt" \
  --config "${RUN}/.hydra/config.yaml" \
  --out-dir "${OUT}/free_run" \
  --attempt-indices 412,531,550,574,622,816,836,991 \
  --seed 20260629 \
  --device cuda \
  --top-k 20 \
  --temperature 1.0 \
  --max-length 24576 \
  --grammar-mode v61_d0_topology_safe \
  --run-yosys \
  > "${OUT}/logs/free_run.log" 2>&1

