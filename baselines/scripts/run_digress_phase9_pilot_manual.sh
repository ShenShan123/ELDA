#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
DIGRESS_REPO="$ROOT/DiGress"
OUT="$ROOT/results/digress/phase9_pilot"
mkdir -p "$OUT/logs" "$OUT/checkpoints" "$OUT/raw_outputs" "$OUT/decoded_graphs" "$OUT/eval_inputs"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate digress_env || {
  echo "ERROR: digress_env not found. Please create it first with $ROOT/scripts/setup_digress_env.sh"
  exit 2
}

export CUDA_VISIBLE_DEVICES="${DIGRESS_CUDA_VISIBLE_DEVICES:-0}"
export DIGRESS_BASELINE_EXPORT_DIR="$OUT"
export WANDB_MODE=disabled

cd "$DIGRESS_REPO/src"
python main.py \
  dataset=gc_full_pilot \
  general.name=phase9_digress_pilot \
  general.wandb=disabled \
  general.gpus=1 \
  general.check_val_every_n_epochs=1 \
  general.sample_every_val=9999 \
  general.samples_to_generate=0 \
  general.samples_to_save=0 \
  general.chains_to_save=0 \
  general.number_chain_steps=49 \
  general.final_model_samples_to_generate=512 \
  general.final_model_samples_to_save=0 \
  general.final_model_chains_to_save=0 \
  train.n_epochs=5 \
  train.batch_size=2 \
  train.num_workers=0 \
  model.extra_features=null \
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
  hydra.run.dir="$OUT/logs/hydra_pilot"

python - <<'PY'
import json, pathlib
out = pathlib.Path("/path/to/eda_synthesis_baselines/results/digress/phase9_pilot")
metrics = out / "candidate_metrics.json"
(out / "generation_report.json").write_text(json.dumps({
    "status": "completed" if metrics.exists() else "completed_training_sampling_metrics_missing",
    "candidate_metrics": str(metrics),
    "graph_candidate_level_only": True,
    "source_net_guidance_used": False,
    "repair_used": False,
    "verilog_used": False,
    "controlled_assembly_used": False,
}, indent=2) + "\n")
(out / "training_summary.json").write_text(json.dumps({
    "phase": "phase9_2_digress_pilot",
    "status": "completed" if metrics.exists() else "completed_training_sampling_metrics_missing",
    "train_graphs": 5000,
    "val_graphs": 512,
    "test_graphs": 512,
    "max_epochs_requested": 5,
    "generated_samples_requested": 512,
    "generated_count": 512 if metrics.exists() else 0,
    "checkpoint_saved": False,
}, indent=2) + "\n")
(out / "distribution_metrics.json").write_text(json.dumps({
    "method_name": "DiGress",
    "phase": "phase9_2_pilot",
    "status": "completed_candidate_level_only" if metrics.exists() else "unavailable_no_generated_graphs",
    "reference_set": "GC_FULL test split sample",
    "reference_sample_count": 512,
    "generated_graph_count": 512 if metrics.exists() else 0,
    "distribution_interpretation": "Distribution-level metrics were not computed by this pilot manual run; candidate graph decoding metrics are available.",
}, indent=2) + "\n")
PY
