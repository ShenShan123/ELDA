#!/usr/bin/env bash
set -euo pipefail

GPU="${V62_GPU:-1}"
ROOT=/path/to/eda_synthesis_baselines
DESIGN=verilog_axis_axis_frame_length_adjust
OUT="$ROOT/results/source_net_v62/scaffold_coarse_range/$DESIGN"
CHECKPOINT=/path/to/ELDA/logs/train/V62_PROFILE_LM_6000_SCREEN/llama-s/0/runs/2026-07-12_16-50-45/llama-s.ckpt
CONFIG=/path/to/ELDA/logs/train/V62_PROFILE_LM_6000_SCREEN/llama-s/0/runs/2026-07-12_16-50-45/.hydra/config.yaml

cd "$ROOT"
mkdir -p "$OUT/logs_fixed64"
for pid in $(seq 0 15); do
  printf '[v62-fixed64] p%s fill attempts 0..63 on GPU %s\n' "$pid" "$GPU"
  CUDA_VISIBLE_DEVICES="$GPU" \
  /path/to/conda/envs/autograph/bin/python \
    scripts/run_sourcenet_v61_free_run_pilot.py \
    --checkpoint "$CHECKPOINT" \
    --config "$CONFIG" \
    --out-dir "$OUT/p${pid}/candidates" \
    --samples 64 \
    --start-index 0 \
    --seed $((20260713 + pid * 1000)) \
    --device cuda:0 \
    --top-k 7 \
    --temperature 1.0 \
    --max-length 24576 \
    --timeout-sec 1800 \
    --decode-policy panda \
    --grammar-mode v62_profile_full \
    --v62-profile-mode coarse \
    --v62-profile-json "$OUT/profiles/p${pid}.profile.json" \
    --run-yosys \
    > "$OUT/logs_fixed64/p${pid}.log" 2>&1
done

MANIFEST=/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/manifests/verilog_axis_axis_frame_length_adjust.pt
ASSEMBLY="$OUT/assembly_condition_only_fixed64"
/path/to/conda/envs/autograph/bin/python \
  scripts/assemble_v62_coarse_partitions_into_scaffold.py \
  --manifest "$MANIFEST" \
  --schedule "$OUT/strict_schedule.json" \
  --candidate-root "$OUT" \
  --selection-policy condition_only_fixed64 \
  --out-dir "$ASSEMBLY" \
  > "$OUT/logs_fixed64/assembly.log" 2>&1

MAPPING=/path/to/ELDA/mapping.txt
SOURCE_GRAPH=/path/to/elda_data/external_benchmarks_nangate45_expand/verilog_axis_axis_frame_length_adjust/verilog_axis_axis_frame_length_adjust_1_1_yosys.pt
DESIGN_OUT="$OUT/assembled_design_condition_only_fixed64"
/path/to/conda/envs/autograph/bin/python \
  scripts/export_v62_coarse_assembled_design.py \
  --graph "$ASSEMBLY/assembled_v62_coarse_scaffold.pt" \
  --source-graph "$SOURCE_GRAPH" \
  --assembly-report "$ASSEMBLY/assembly_report.json" \
  --mapping "$MAPPING" \
  --out-dir "$DESIGN_OUT" \
  --reference-export-report "$OUT/reference_export/assembled_practical_export_report.json" \
  > "$OUT/logs_fixed64/export.log" 2>&1

/path/to/conda/envs/autograph/bin/python \
  scripts/evaluate_v62_scaffold_breakdown.py \
  --manifest "$MANIFEST" \
  --assembly-report "$ASSEMBLY/assembly_report.json" \
  --assembled-report "$DESIGN_OUT/v62_coarse_assembled_design_report.json" \
  --candidate-root "$OUT" \
  --out-dir "$OUT/audit_condition_only_fixed64" \
  > "$OUT/logs_fixed64/audit.log" 2>&1

printf '[v62-fixed64] generation, selection, assembly, export, and audit complete: %s\n' "$DESIGN_OUT"
