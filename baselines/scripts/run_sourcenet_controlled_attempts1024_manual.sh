#!/usr/bin/env bash
set -euo pipefail

BASE=/path/to/eda_synthesis_baselines
PY=/path/to/conda/envs/autograph/bin/python
CKPT="${SOURCENET_CKPT:-/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW/llama-s/0/runs/2026-05-28_13-37-28/llama-s.ckpt}"
DATASET=/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW
GC_FULL=/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL
MAPPING=/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW/mapping_v5.txt
# Preserve the prior diagnostic run (which force-closed SOURCE_NET after one
# record) and write the raw, no-repair baseline to a separate directory.
OUT="${SOURCENET_CONTROLLED_OUT:-/path/to/eda_synthesis_baselines/results/source_net/controlled_attempts1024_raw_norepair}"
NUM_ATTEMPTS="${SOURCENET_CONTROLLED_ATTEMPTS:-1024}"
TIMEOUT_SEC="${SOURCENET_CONTROLLED_TIMEOUT_SEC:-600}"
MAX_LENGTH=12288

export CUDA_VISIBLE_DEVICES="${SOURCENET_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-1}}"
export PYTHONUNBUFFERED=1

mkdir -p "$OUT/logs" "$OUT/reports" "$OUT/metrics" "$OUT/attempts"

echo "hostname: $(hostname)"
echo "whoami: $(whoami)"
echo "pwd: $(pwd)"
echo "python path: $PY"
echo "checkpoint path: $CKPT"
echo "dataset root: $DATASET"
echo "output dir: $OUT"
echo "num_attempts: $NUM_ATTEMPTS"
echo "timeout_sec: $TIMEOUT_SEC"
echo "max_length: $MAX_LENGTH"
echo "source_net_policy: raw generation; no optional closure; no force close; no repair"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

cd "$BASE"
"$PY" "$BASE/eval_bridge/final_tables/run_sourcenet_controlled_attempts1024.py" \
  --ckpt "$CKPT" \
  --dataset-root "$DATASET" \
  --gc-full-root "$GC_FULL" \
  --mapping "$MAPPING" \
  --out-dir "$OUT" \
  --num-attempts "$NUM_ATTEMPTS" \
  --split test \
  --source-selection-seed 20260623 \
  --max-length "$MAX_LENGTH" \
  --timeout-sec "$TIMEOUT_SEC" \
  --top-k 10 \
  --top-p 0.95 \
  --temperature 1.0 \
  --source-net-record-budget 0 \
  --run-yosys \
  --yosys-bin /opt/OpenROAD/oss-cad-suite/bin/yosys \
  --reference-sample-count 2048 \
  --resume
