#!/usr/bin/env bash
set -euo pipefail

BASE=/path/to/eda_synthesis_baselines
PY=/path/to/conda/envs/autograph/bin/python
CKPT=/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW/llama-s/0/runs/2026-05-28_13-37-28/llama-s.ckpt
DATASET=/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW
GC_FULL=/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL
PILOT_JSON=/path/to/eda_synthesis_baselines/results/source_net/phase10_4_correct_graph1024/pilot/metrics/pilot_candidate_metrics.json
OUT=/path/to/eda_synthesis_baselines/results/source_net/phase10_4_correct_graph1024/full1024
ACCEPTED_TARGET=1024
BATCH_SIZE="${SOURCENET_PHASE10_4_BATCH_SIZE:-32}"
MAX_ATTEMPTS="${SOURCENET_PHASE10_4_MAX_ATTEMPTS:-16384}"
TIMEOUT_SEC=720
MAX_LENGTH=12288

export CUDA_VISIBLE_DEVICES="${SOURCENET_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}"
export PYTHONUNBUFFERED=1

mkdir -p "$OUT/graph_candidates" "$OUT/rejected_candidates" "$OUT/raw_outputs" "$OUT/reports" "$OUT/metrics"

echo "hostname: $(hostname)"
echo "whoami: $(whoami)"
echo "pwd: $(pwd)"
echo "python path: $PY"
echo "checkpoint path: $CKPT"
echo "output dir: $OUT"
echo "accepted_target: $ACCEPTED_TARGET"
echo "batch_size: $BATCH_SIZE"
echo "max_attempts: $MAX_ATTEMPTS"
echo "pin_slot_mask enabled: true"
echo "pin_slot_mask_mode: source_net_v5_light"
echo "timeout_sec: $TIMEOUT_SEC"
echo "max_length: $MAX_LENGTH"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

cd "$BASE"
"$PY" "$BASE/eval_bridge/final_tables/collect_sourcenet_phase10_4_full1024.py" \
  --ckpt "$CKPT" \
  --dataset-root "$DATASET" \
  --out-dir "$OUT" \
  --pilot-quality-json "$PILOT_JSON" \
  --accepted-target "$ACCEPTED_TARGET" \
  --batch-size "$BATCH_SIZE" \
  --max-attempts "$MAX_ATTEMPTS" \
  --source-selection-seed 20260623 \
  --max-length "$MAX_LENGTH" \
  --timeout-sec "$TIMEOUT_SEC" \
  --top-k 10 \
  --top-p 0.95 \
  --temperature 1.0 \
  --hard-reference-mask-sections DEMAND,CELL,SINK_DEMAND \
  --prefix-through-sink-demand \
  --source-net-record-budget 1 \
  --source-net-force-close-diagnostic

STATUS=$("$PY" - <<'PY'
import json
from pathlib import Path
p = Path("/path/to/eda_synthesis_baselines/results/source_net/phase10_4_correct_graph1024/full1024/reports/full1024_generation_report.json")
print(json.loads(p.read_text()).get("generation_quality_status", "missing") if p.exists() else "missing")
PY
)

if [ "$STATUS" = "valid_for_graph_distribution" ]; then
  "$PY" "$BASE/eval_bridge/final_tables/compute_common_graph_distribution_metrics.py" \
    --real-test-root "$GC_FULL" \
    --generated-dir "$OUT/graph_candidates" \
    --method-name Source-Net \
    --output-json "$OUT/metrics/common_metrics_sourcenet.json" \
    --reference-sample-count 2048 \
    --seed 20260623
  "$PY" - <<'PY'
import json
from datetime import datetime
from pathlib import Path
manifest = Path("/path/to/eda_synthesis_baselines/baseline_workspace_manifest.json")
report = Path("/path/to/eda_synthesis_baselines/results/source_net/phase10_4_correct_graph1024/full1024/reports/full1024_generation_report.json")
common = Path("/path/to/eda_synthesis_baselines/results/source_net/phase10_4_correct_graph1024/full1024/metrics/common_metrics_sourcenet.json")
data = json.loads(manifest.read_text())
r = json.loads(report.read_text())
completed = r.get("generation_quality_status") == "valid_for_graph_distribution" and common.exists()
data.update({
    "updated_at": datetime.now().replace(microsecond=0).isoformat(),
    "phase10_4_sourcenet1024_started": True,
    "phase10_4_sourcenet1024_completed": completed,
    "sourcenet_1024_attempt_count": r.get("attempt_count"),
    "sourcenet_1024_accepted_count": r.get("accepted_count"),
    "sourcenet_1024_acceptance_rate": r.get("acceptance_rate"),
    "sourcenet_1024_timeout_rate": r.get("timeout_rate"),
    "sourcenet_1024_zero_node_rate": r.get("zero_node_rate"),
    "sourcenet_1024_pin_slot_mask_enabled": True,
    "sourcenet_1024_generation_quality_status": r.get("generation_quality_status"),
    "sourcenet_1024_common_metrics_available": common.exists(),
    "source_net_distribution_legality_two_level_protocol": True,
    "final_main_graph_distribution_methods": ["Source-Net", "AutoGraph", "G2PT", "DiGress-full"] if completed else ["AutoGraph", "G2PT", "DiGress-full"],
})
manifest.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
PY
else
  "$PY" - <<'PY'
import json
from datetime import datetime
from pathlib import Path
manifest = Path("/path/to/eda_synthesis_baselines/baseline_workspace_manifest.json")
report = Path("/path/to/eda_synthesis_baselines/results/source_net/phase10_4_correct_graph1024/full1024/reports/full1024_generation_report.json")
data = json.loads(manifest.read_text())
r = json.loads(report.read_text()) if report.exists() else {}
data.update({
    "updated_at": datetime.now().replace(microsecond=0).isoformat(),
    "phase10_4_sourcenet1024_started": True,
    "phase10_4_sourcenet1024_completed": False,
    "sourcenet_1024_attempt_count": r.get("attempt_count"),
    "sourcenet_1024_accepted_count": r.get("accepted_count"),
    "sourcenet_1024_acceptance_rate": r.get("acceptance_rate"),
    "sourcenet_1024_timeout_rate": r.get("timeout_rate"),
    "sourcenet_1024_zero_node_rate": r.get("zero_node_rate"),
    "sourcenet_1024_pin_slot_mask_enabled": True,
    "sourcenet_1024_generation_quality_status": r.get("generation_quality_status", "incomplete"),
    "sourcenet_1024_common_metrics_available": False,
    "source_net_distribution_legality_two_level_protocol": True,
    "final_main_graph_distribution_methods": ["AutoGraph", "G2PT", "DiGress-full"],
})
manifest.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
PY
  echo "full1024 not completed; common metrics and final tables are not updated. status=$STATUS"
  exit 2
fi
