#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
DIRECTO_REPO="$ROOT/DIRECTO"
OUT="$ROOT/results/directo/phase_tiny_rrwp"
INPUT="$ROOT/results/directo/prepared_inputs/tiny"
PREP_PY="${DIRECTO_PREP_PY:-/path/to/conda/envs/autograph/bin/python}"
mkdir -p "$OUT/logs" "$OUT/checkpoints" "$OUT/raw_outputs" "$OUT/decoded_graphs" "$OUT/eval_inputs"

if [[ ! -f "$INPUT/dataset_meta.json" ]]; then
  "$PREP_PY" "$ROOT/scripts/prepare_gc_full_for_directo.py" --tier tiny
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate directo || {
  echo "ERROR: directo env not found. Create it from $DIRECTO_REPO/environment.yaml or use an env with DIRECTO dependencies."
  exit 2
}

export CUDA_VISIBLE_DEVICES="${DIRECTO_CUDA_VISIBLE_DEVICES:-0}"
export DIRECTO_BASELINE_EXPORT_DIR="$OUT"
export WANDB_MODE=disabled
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export PYTHONPATH="$DIRECTO_REPO:${PYTHONPATH:-}"

cd "$DIRECTO_REPO/src"
python main.py \
  dataset=gc_full_tiny \
  general.name=phase_directo_tiny_rrwp \
  general.wandb=disabled \
  general.gpus=1 \
  general.check_val_every_n_epochs=1 \
  general.sample_every_val=9999 \
  general.samples_to_generate=0 \
  general.samples_to_save=0 \
  general.chains_to_save=0 \
  general.number_chain_steps=49 \
  general.final_model_samples_to_generate=128 \
  general.final_model_samples_to_save=0 \
  general.final_model_chains_to_save=0 \
  general.save_visualization=false \
  train.n_epochs=2 \
  train.batch_size=2 \
  train.num_workers=0 \
  train.save_model=true \
  model.backbone=flow \
  model.extra_features=rrwp \
  model.rrwp_steps=20 \
  model.restart_prob=0.1 \
  model.diffusion_steps=50 \
  model.n_layers=2 \
  model.hidden_mlp_dims.X=64 \
  model.hidden_mlp_dims.E=32 \
  model.hidden_mlp_dims.y=32 \
  model.hidden_dims.dx=64 \
  model.hidden_dims.de=32 \
  model.hidden_dims.dy=32 \
  model.hidden_dims.n_head=4 \
  model.hidden_dims.dim_ffX=64 \
  model.hidden_dims.dim_ffE=32 \
  model.hidden_dims.dim_ffy=32 \
  hydra.run.dir="$OUT/logs/hydra_tiny_rrwp"

python - <<'PY'
import json
from pathlib import Path

out = Path("/path/to/eda_synthesis_baselines/results/directo/phase_tiny_rrwp")
metrics = out / "candidate_metrics.json"
generated_count = 0
decoded_count = 0
if metrics.exists():
    data = json.loads(metrics.read_text())
    generated_count = int(data.get("generated_count", 0) or 0)
    decoded_count = int(data.get("decoded_graph_count", 0) or 0)

(out / "generation_report.json").write_text(json.dumps({
    "status": "completed" if metrics.exists() else "completed_training_sampling_metrics_missing",
    "candidate_metrics": str(metrics),
    "graph_candidate_level_only": True,
    "directed": True,
    "positional_encoding": "RRWP",
    "source_net_guidance_used": False,
    "repair_used": False,
    "verilog_used": False,
    "controlled_assembly_used": False,
}, indent=2) + "\n")
(out / "training_summary.json").write_text(json.dumps({
    "phase": "directo_tiny_rrwp",
    "status": "completed" if metrics.exists() else "completed_training_sampling_metrics_missing",
    "train_graphs": 512,
    "val_graphs": 128,
    "test_graphs": 128,
    "max_epochs_requested": 2,
    "generated_samples_requested": 128,
    "generated_count": generated_count,
    "decoded_graph_count": decoded_count,
    "directed": True,
    "node_labels_are_cell_labels": True,
    "edge_categories_include_absent_zero": True,
    "positional_encoding": "RRWP",
}, indent=2) + "\n")
(out / "distribution_metrics.json").write_text(json.dumps({
    "method_name": "DIRECTO",
    "phase": "directo_tiny_rrwp",
    "status": "completed_candidate_level_only" if metrics.exists() else "unavailable_no_generated_graphs",
    "reference_set": "GC_FULL test split sample",
    "reference_sample_count": 128,
    "generated_graph_count": generated_count,
    "distribution_interpretation": "Distribution-level metrics are computed by the common metric scripts; this run exports directed graph candidates.",
}, indent=2) + "\n")
PY
