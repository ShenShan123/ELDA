#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/eda_synthesis_baselines
EXP="$ROOT/results/source_net_v61/full_design_stitch/random100_medium_n1900_3500_strict_20260724"
PY=/path/to/conda/envs/autograph/bin/python

summary_ready() {
  local file=$1
  [[ -f "$file" ]] &&
    [[ "$(jq -r '.job_count // 0' "$file")" == "400" ]] &&
    [[ "$(( $(jq -r '.complete_count // 0' "$file") + $(jq -r '.failed_count // 0' "$file") ))" == "400" ]]
}

while ! summary_ready "$EXP/openroad_queue_summary.json"; do
  sleep 60
done

while ! summary_ready "$EXP/survival_queue_summary.json"; do
  sleep 60
done

cd "$ROOT"
"$PY" scripts/summarize_random100_medium_scaffold_experiment.py

{
  printf 'finalized_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'openroad_complete=%s\n' "$(jq -r '.complete_count' "$EXP/openroad_queue_summary.json")"
  printf 'openroad_failed=%s\n' "$(jq -r '.failed_count' "$EXP/openroad_queue_summary.json")"
  printf 'survival_complete=%s\n' "$(jq -r '.complete_count' "$EXP/survival_queue_summary.json")"
  printf 'survival_failed=%s\n' "$(jq -r '.failed_count' "$EXP/survival_queue_summary.json")"
} > "$EXP/summary/finalization_status.txt"
