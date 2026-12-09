#!/usr/bin/env bash
set -euo pipefail

BASE=/path/to/eda_synthesis_baselines
PY=/path/to/conda/envs/autograph/bin/python
CKPT=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW/llama-s/0/runs/2026-05-28_13-37-28/llama-s.ckpt
DATASET=/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW
OUT=/path/to/eda_synthesis_baselines/results/source_net/phase10_4_correct_graph1024/pilot
NUM_SAMPLES=32
TIMEOUT_SEC=720
MAX_LENGTH=12288

export CUDA_VISIBLE_DEVICES="${SOURCENET_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}"
export PYTHONUNBUFFERED=1

mkdir -p "$OUT/graph_candidates" "$OUT/raw_outputs" "$OUT/reports" "$OUT/metrics"

echo "hostname: $(hostname)"
echo "whoami: $(whoami)"
echo "pwd: $(pwd)"
echo "python path: $PY"
echo "checkpoint path: $CKPT"
echo "output dir: $OUT"
echo "num_samples: $NUM_SAMPLES"
echo "pin_slot_mask enabled: true"
echo "pin_slot_mask_mode: source_net_v5_light"
echo "timeout_sec: $TIMEOUT_SEC"
echo "max_length: $MAX_LENGTH"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

cd "$BASE"
"$PY" "$BASE/eval_bridge/final_tables/export_sourcenet_v5_graph_candidates.py" \
  --ckpt "$CKPT" \
  --dataset-root "$DATASET" \
  --num-samples "$NUM_SAMPLES" \
  --start-index 0 \
  --candidate-id-offset 0 \
  --source-selection random_test \
  --source-selection-seed 20260623 \
  --max-length "$MAX_LENGTH" \
  --top-k 10 \
  --top-p 0.95 \
  --temperature 1.0 \
  --timeout-sec "$TIMEOUT_SEC" \
  --pin-slot-mask \
  --pin-slot-mask-mode source_net_v5_light \
  --hard-reference-mask-sections DEMAND,CELL,SINK_DEMAND \
  --prefix-through-sink-demand \
  --source-net-record-budget 1 \
  --source-net-force-close-diagnostic \
  --out-dir "$OUT" \
  --resume

"$PY" "$BASE/eval_bridge/final_tables/evaluate_sourcenet_phase10_4_candidates.py" \
  --candidate-dir "$OUT/graph_candidates" \
  --out-json "$OUT/metrics/pilot_candidate_metrics.json" \
  --out-md "$OUT/reports/pilot_quality_report.md" \
  --target-count "$NUM_SAMPLES" \
  --mode pilot \
  --accepted-filter strict

cp -f "$OUT/metrics/pilot_candidate_metrics.json" "$OUT/reports/pilot_quality_report.json"

"$PY" - <<'PY'
import json
from datetime import datetime
from pathlib import Path
manifest = Path("/path/to/eda_synthesis_baselines/baseline_workspace_manifest.json")
metrics = Path("/path/to/eda_synthesis_baselines/results/source_net/phase10_4_correct_graph1024/pilot/metrics/pilot_candidate_metrics.json")
data = json.loads(manifest.read_text())
m = json.loads(metrics.read_text())
data.update({
    "updated_at": datetime.now().replace(microsecond=0).isoformat(),
    "phase10_4_sourcenet1024_started": True,
    "phase10_4_sourcenet1024_completed": False,
    "sourcenet_phase10_4_pilot_status": m.get("pilot_status"),
    "sourcenet_phase10_4_pilot_timeout_rate": m.get("timeout_rate"),
    "sourcenet_phase10_4_pilot_zero_node_rate": m.get("zero_node_rate"),
    "sourcenet_phase10_4_pilot_accepted_count_strict": m.get("accepted_count_strict"),
    "sourcenet_phase10_4_pilot_accepted_count_relaxed": m.get("accepted_count_relaxed"),
    "sourcenet_1024_pin_slot_mask_enabled": True,
    "source_net_distribution_legality_two_level_protocol": True,
})
manifest.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
PY
