#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/eda_synthesis_baselines
PY=/path/to/conda/envs/autograph/bin/python
SCRIPT="$ROOT/scripts/run_sourcenet_v61_free_run_pilot.py"
CKPT=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/llama-s.ckpt
CFG=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_V61_10epoch_selection/llama-s/0/runs/2026-07-03_10-17-05/.hydra/config.yaml
BASE_OUT="$ROOT/results/source_net_v61/d2_policy_main_n1024"
OUT="$BASE_OUT/field_frequency"
LOCK="$BASE_OUT/field_frequency_single.lock"

mkdir -p "$OUT" "$BASE_OUT/logs"

exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[$(date --iso-8601=seconds)] field_frequency already running; lock=$LOCK" >&2
  exit 75
fi

echo "[$(date --iso-8601=seconds)] START field_frequency single locked"
exec "$PY" "$SCRIPT" \
  --checkpoint "$CKPT" \
  --config "$CFG" \
  --out-dir "$OUT" \
  --samples 1024 \
  --start-index 0 \
  --seed 20260629 \
  --device cpu \
  --decode-policy field_frequency \
  --grammar-mode v61_d0_topology_safe \
  --max-length 24576 \
  --frequency-train-limit 20000
