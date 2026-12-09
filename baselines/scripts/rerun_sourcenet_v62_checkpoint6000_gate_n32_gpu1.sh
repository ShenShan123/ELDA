#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/eda_synthesis_baselines
FREE_RUN=/path/to/ELDA/logs/train/V62_FREE_LM_6000_SCREEN/llama-s/0/runs/2026-07-12_11-53-10
PROFILE_RUN=/path/to/ELDA/logs/train/V62_PROFILE_LM_6000_SCREEN/llama-s/0/runs/2026-07-12_16-50-45
DEBUG_REPORT="$ROOT/results/source_net_v62/debug_full_panda_v2_20260713/full_panda/common/free_run/attempts/attempt_0000/report.json"
OUT_ROOT="$ROOT/results/source_net_v62/checkpoint6000_gate_n32_v2"
GPU="${V62_GPU:-1}"

while [[ ! -s "$DEBUG_REPORT" ]]; do
  if ! pgrep -f 'debug_full_panda_v2_20260713' >/dev/null; then
    echo "Full PANDA preflight exited without a report: $DEBUG_REPORT" >&2
    exit 2
  fi
  sleep 10
done

/path/to/conda/envs/autograph/bin/python -c '
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
required = (
    "token_decode_valid", "control_profile_adherent",
    "source_load_full_coverage", "demand_exactly_once",
    "verify_only_export_pass", "strict_pass", "yosys_valid",
)
failed = [key for key in required if not report.get(key)]
if failed:
    raise SystemExit(f"Full PANDA preflight failed: {failed}; report={sys.argv[1]}")
' "$DEBUG_REPORT"

run_eval() {
  local checkpoint_run="$1"
  local variant="$2"
  local stratum="$3"
  V62_CKPT="$checkpoint_run/llama-s.ckpt" \
  V62_CONFIG="$checkpoint_run/.hydra/config.yaml" \
  V62_VARIANT="$variant" \
  V62_STRATUM="$stratum" \
  V62_GPU="$GPU" \
  V62_SAMPLES=32 \
  V62_TIMEOUT_SEC=1800 \
  V62_OUT_ROOT="$OUT_ROOT" \
  bash "$ROOT/scripts/run_sourcenet_v62_frozen_eval.sh"
}

run_eval "$FREE_RUN" free_lm profile_free
run_eval "$PROFILE_RUN" profile_only common
run_eval "$PROFILE_RUN" profile_feasible common
run_eval "$PROFILE_RUN" full_panda common

echo "V6.2 checkpoint-6000 n=32 rerun complete: $OUT_ROOT"
