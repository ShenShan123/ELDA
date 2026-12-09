#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/eda_synthesis_baselines
OUT="$ROOT/results/autograph_native/phase4_full_labeled_llama_s_max2048_bf16_nw8_cyfix_v4"
PY=/path/to/conda/envs/autograph/bin/python

export CUDA_VISIBLE_DEVICES="${AUTOGRAPH_CUDA_VISIBLE_DEVICES:-1}"
export PYTHONUNBUFFERED=1

mkdir -p "$OUT/logs"

exec "$PY" "$ROOT/scripts/run_phase4_autograph_full_baseline.py" \
  --output-dir "$OUT" \
  --max-epochs 20 \
  --batch-size 4 \
  --num-workers 8 \
  --train-truncation-length 2048 \
  --model-context-length 2048 \
  --model-name llama-s \
  --precision bf16 \
  --sample-max-length 2048 \
  --generated-samples 1024 \
  --sample-top-k 10 \
  --sample-temperature 1.0 \
  --labeled-graph \
  --resume \
  --no-update-final-tables \
  --no-run-side-tracks
