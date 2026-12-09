#!/usr/bin/env bash
set -euo pipefail
ROOT="/path/to/eda_synthesis_baselines"
PHASE="$ROOT/results/graphgpt/phase8_2_candidate_export"
RECOVERY="$ROOT/results/graphgpt/phase8_official_recovery"
GRAPHGPT_DIR="$ROOT/graphgpt"
PYTHON_BIN="/path/to/conda/envs/g2pt_env/bin/python"
if [ -x "/path/to/conda/envs/graphgpt_env/bin/python" ]; then
  if /path/to/conda/envs/graphgpt_env/bin/python - <<'ENV_CHECK' >/dev/null 2>&1
import torch, transformers, deepspeed
ENV_CHECK
  then
    PYTHON_BIN="/path/to/conda/envs/graphgpt_env/bin/python"
  fi
fi
mkdir -p "$PHASE/raw_outputs" "$PHASE/reports" "$PHASE/reconstructed_graphs/tiny" "$PHASE/eval_inputs" "$PHASE/logs"
OUT_JSONL="$PHASE/raw_outputs/tiny_predictions.jsonl"
rm -f "$OUT_JSONL"
export GRAPHGPT_EXPORT_PREDICTIONS_JSONL="$OUT_JSONL"
export CUDA_VISIBLE_DEVICES="${GRAPHGPT_CUDA_VISIBLE_DEVICES:-1}"
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"
{
echo "===== GraphGPT Phase 8.2 token prediction export ====="
date
echo "$PYTHON_BIN"
"$PYTHON_BIN" - <<'INNER_PY'
import os, sys, torch
print('sys.executable:', sys.executable)
print('CUDA_VISIBLE_DEVICES:', os.environ.get('CUDA_VISIBLE_DEVICES'))
print('torch.__version__:', torch.__version__)
print('torch.version.cuda:', torch.version.cuda)
print('torch.cuda.is_available():', torch.cuda.is_available())
print('torch.cuda.device_count():', torch.cuda.device_count())
if torch.cuda.is_available():
    print('torch.cuda.get_device_name(0):', torch.cuda.get_device_name(0))
    x = torch.empty((1024, 1024), device='cuda')
    x.fill_(1.0)
    torch.cuda.synchronize()
    print('cuda_allocation_probe: ok')
INNER_PY
cd "$GRAPHGPT_DIR"
"$PYTHON_BIN" examples/train_pretrain.py   tokenization=graph_lvl/gc_full_tiny   training.output_dir="$RECOVERY/checkpoints/tiny"   training.batch_size=4   training.batch_size_eval=4   training.num_workers=1   training.num_workers_eval=1   training.valid_percent=0.2   training.do_valid=true   training.do_test=false   training.do_generation=true   training.pt_eval_only=true   training.pretrain_mlm.dlm_wgt=false   training.pretrain_mlm.num_gen_samples=16   training.schedule.total_tokens=200000   training.schedule.warmup_tokens=1000   training.schedule.logging_steps=10   training.schedule.steps_per_saving=50   model.hidden_size=64   model.intermediate_size=256   model.num_hidden_layers=1   model.num_attention_heads=1   model.head_dim=64   model.max_position_embeddings=1024   generation.parallel_gen=true   generation.steps=64   hydra.run.dir="$PHASE/logs/hydra_export_predictions"
wc -l "$OUT_JSONL"
} 2>&1 | tee "$PHASE/logs/export_predictions.log"
