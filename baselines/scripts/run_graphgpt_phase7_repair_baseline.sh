#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
PHASE_DIR="$ROOT/results/graphgpt/phase7_repair"
MODEL_DIR="$PHASE_DIR/model"
RAW_DIR="$PHASE_DIR/raw_outputs"
DECODED_DIR="$PHASE_DIR/decoded_graphs"
EVAL_DIR="$PHASE_DIR/eval_inputs"
LOG_DIR="$PHASE_DIR/logs"
PY="/path/to/conda/envs/g2pt_env/bin/python"

TRAIN_GRAPHS="${TRAIN_GRAPHS:-173700}"
VAL_GRAPHS="${VAL_GRAPHS:-10054}"
GENERATED_SAMPLES="${GENERATED_SAMPLES:-1024}"

mkdir -p "$MODEL_DIR" "$RAW_DIR" "$DECODED_DIR" "$EVAL_DIR" "$LOG_DIR"

{
echo "===== GraphGPT Phase 7 repair baseline ====="
date
echo "python=$PY"
echo "train_graphs=$TRAIN_GRAPHS"
echo "val_graphs=$VAL_GRAPHS"
echo "generated_samples=$GENERATED_SAMPLES"

"$PY" "$ROOT/eval_bridge/graphgpt/train_graphgpt_statistical_baseline.py" \
  --dataset-dir /path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL \
  --out-dir "$MODEL_DIR" \
  --train-limit "$TRAIN_GRAPHS" \
  --val-limit "$VAL_GRAPHS" \
  --seed 1337

"$PY" "$ROOT/eval_bridge/graphgpt/sample_graphgpt_statistical_baseline.py" \
  --model "$MODEL_DIR/model.json" \
  --out-dir "$RAW_DIR" \
  --num-samples "$GENERATED_SAMPLES" \
  --seed 1337

"$PY" "$ROOT/eval_bridge/graphgpt/decode_graphgpt_sequences_to_graphs.py" \
  --sequences "$RAW_DIR/generated_sequences.txt" \
  --out-dir "$DECODED_DIR" \
  --min-edges 1

"$PY" "$ROOT/eval_bridge/graphgpt/convert_graphgpt_output_to_eval_format.py" \
  --raw-dir "$RAW_DIR" \
  --decoded-graph-dir "$DECODED_DIR" \
  --out-csv "$EVAL_DIR/phase7_eval_records.csv" \
  --generation-mode phase7_repair_graphgpt_compatible

"$PY" "$ROOT/eval_bridge/g2pt/compute_g2pt_phase_metrics.py" \
  --phase-name phase7_graphgpt_repair \
  --phase-dir "$PHASE_DIR" \
  --prepared-dir "$ROOT/results/g2pt/phase6_full/prepared_inputs" \
  --eval-csv "$EVAL_DIR/phase7_eval_records.csv" \
  --decoded-dir "$DECODED_DIR" \
  --train-graphs "$TRAIN_GRAPHS" \
  --val-graphs "$VAL_GRAPHS" \
  --test-graphs 11681 \
  --generated-target "$GENERATED_SAMPLES"

echo "status=graphgpt_phase7_repair_completed"
} 2>&1 | tee "$LOG_DIR/run.log"
