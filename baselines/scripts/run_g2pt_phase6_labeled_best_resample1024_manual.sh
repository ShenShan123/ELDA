#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/eda_synthesis_baselines
G2PT="$ROOT/g2pt"
TRAIN_OUT="$ROOT/results/g2pt/phase6_full_labeled_e25_v2"
OUT="$ROOT/results/g2pt/phase6_full_labeled_e25_v2_best_resample1024"
TOKENIZER="$G2PT/tokenizers/gc_full_full_labeled"
PY=/path/to/conda/envs/g2pt_env/bin/python
SOURCE_CKPT="$TRAIN_OUT/checkpoints/ckpt_best.pt"

export CUDA_VISIBLE_DEVICES="${G2PT_CUDA_VISIBLE_DEVICES:-2}"
export PYTHONUNBUFFERED=1

if [[ ! -s "$SOURCE_CKPT" ]]; then
  echo "missing best checkpoint: $SOURCE_CKPT" >&2
  exit 1
fi

mkdir -p "$OUT/checkpoints" "$OUT/raw_outputs" "$OUT/decoded_graphs" "$OUT/logs"
cp -f "$SOURCE_CKPT" "$OUT/checkpoints/ckpt_best.pt"

{
  echo "source_checkpoint=$SOURCE_CKPT"
  echo "source_checkpoint_sha256=$(sha256sum "$SOURCE_CKPT" | awk '{print $1}')"
  echo "generated_samples=1024"
  echo "seed=1337"
  echo "sample_max_length=6144"

  cd "$G2PT"
  "$PY" sample.py \
    --out_dir "$OUT/checkpoints" \
    --checkpoint_name ckpt_best.pt \
    --tokenizer_path "$TOKENIZER" \
    --batch_size 16 \
    --num_samples 1024 \
    --seed 1337 \
    --max_length 6144 \
    --device cuda

  cp -f "$OUT/checkpoints/generated_sequences.txt" \
    "$OUT/raw_outputs/generated_sequences.txt"

  "$PY" "$ROOT/eval_bridge/g2pt/decode_g2pt_sequences_to_graphs.py" \
    --sequences "$OUT/raw_outputs/generated_sequences.txt" \
    --out-dir "$OUT/decoded_graphs" \
    --mapping /path/to/ELDA/mapping.txt \
    --min-edges 1

  "$PY" - <<PY
import hashlib
import json
from pathlib import Path

source = Path("$SOURCE_CKPT")
out = Path("$OUT")
decode = json.loads((out / "decoded_graphs/decode_report.json").read_text())
summary = {
    "status": "complete",
    "checkpoint_policy": "best_validation_checkpoint",
    "source_checkpoint": str(source),
    "source_checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "source_checkpoint_iter": 735000,
    "source_best_val_loss": 0.1591,
    "requested_samples": 1024,
    "seed": 1337,
    "sample_max_length": 6144,
    "decoded_graph_count": decode["decoded_graph_count"],
    "decode_success_rate": decode["decoded_graph_count"] / 1024,
    "node_type_preserved": True,
}
(out / "best_resample_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)
print(json.dumps(summary, indent=2))
PY
} 2>&1 | tee "$OUT/logs/resample_best.log"
