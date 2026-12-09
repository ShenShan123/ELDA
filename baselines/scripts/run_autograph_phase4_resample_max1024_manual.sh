#!/usr/bin/env bash
set -euo pipefail

BASE=/path/to/eda_synthesis_baselines
PY=/path/to/conda/envs/autograph/bin/python
OUT="$BASE/results/autograph_native/phase4_full_resample_max1024"

export CUDA_VISIBLE_DEVICES="${AUTOGRAPH_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-1}}"
export PYTHONUNBUFFERED=1

"$PY" "$BASE/scripts/resample_autograph_phase4_checkpoint.py" \
  --checkpoint "$BASE/results/autograph_native/phase4_full_max2048_nw0/checkpoints/best.pt" \
  --out-dir "$OUT" \
  --generated-samples "${AUTOGRAPH_RESAMPLE_COUNT:-1024}" \
  --sample-max-length 1024 \
  --top-k 10 \
  --temperature 1.0 \
  --seed 20260624 \
  --cuda-device "$CUDA_VISIBLE_DEVICES"
