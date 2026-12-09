#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/eda_synthesis_baselines"
DIGRESS_REPO="$ROOT/DiGress"
OUT="$ROOT/results/digress/phase9_full_optional"
INPUT="$ROOT/results/digress/prepared_inputs/full_optional"
mkdir -p "$OUT/logs" "$OUT/checkpoints" "$OUT/raw_outputs" "$OUT/decoded_graphs" "$OUT/eval_inputs" "$INPUT/raw"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate digress_env || {
  echo "ERROR: digress_env not found. Please create it first with $ROOT/scripts/setup_digress_env.sh"
  exit 2
}

export CUDA_VISIBLE_DEVICES="${DIGRESS_CUDA_VISIBLE_DEVICES:-0}"
export DIGRESS_BASELINE_EXPORT_DIR="$OUT"
export WANDB_MODE=disabled
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

python - <<'PY'
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

root = Path("/path/to/eda_synthesis_baselines")
inp = root / "results/digress/prepared_inputs/full_optional"
raw = inp / "raw"
raw.mkdir(parents=True, exist_ok=True)
meta_path = inp / "dataset_meta.json"
meta = json.loads(meta_path.read_text())
node_classes = int(meta["node_classes"])
edge_classes = int(meta["edge_classes"])

def one_hot_data(src, original_graph_id: str):
    x_int = src.x.long().view(-1)
    if getattr(src, "edge_attr", None) is not None:
        e_int = src.edge_attr.long().view(-1)
    else:
        e_int = torch.zeros(src.edge_index.shape[1], dtype=torch.long)
    x = F.one_hot(x_int.clamp(min=0, max=node_classes - 1), num_classes=node_classes).float()
    edge_attr = F.one_hot((e_int + 1).clamp(min=1, max=edge_classes - 1), num_classes=edge_classes).float()
    return Data(
        x=x,
        edge_index=src.edge_index.long(),
        edge_attr=edge_attr,
        y=torch.zeros([1, 0]).float(),
        n_nodes=torch.tensor([int(src.num_nodes)], dtype=torch.long),
        original_graph_id=original_graph_id,
        source_path=str(getattr(src, "source_path", "")),
    )

changed = False
for split in ["train", "val", "test"]:
    out_pt = raw / f"{split}.pt"
    manifest = raw / f"{split}_paths.jsonl"
    if out_pt.exists():
        print(f"[materialize] {out_pt} exists; skipping", flush=True)
        continue
    print(f"[materialize] building {out_pt} from {manifest}", flush=True)
    data_list = []
    failures = []
    with manifest.open() as f:
        for idx, line in enumerate(f, 1):
            item = json.loads(line)
            try:
                src = torch.load(item["path"], map_location="cpu", weights_only=False)
                data_list.append(one_hot_data(src, item.get("original_graph_id") or Path(item["path"]).stem))
            except Exception as exc:
                failures.append({"path": item.get("path"), "error": repr(exc)})
            if idx % 10000 == 0:
                print(f"[materialize] {split}: {idx} rows read, {len(data_list)} converted, {len(failures)} failures", flush=True)
    if failures:
        fail_path = inp / f"{split}_materialization_failures.json"
        fail_path.write_text(json.dumps(failures, indent=2) + "\n")
        raise RuntimeError(f"{split} materialization had {len(failures)} failures; see {fail_path}")
    torch.save(data_list, out_pt)
    print(f"[materialize] wrote {out_pt} ({len(data_list)} graphs)", flush=True)
    changed = True

if changed or not meta.get("materialized_raw_pt"):
    meta["materialized_raw_pt"] = True
    meta["full_optional_materialized_for_training"] = True
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
PY

python - <<'PY'
import json
from pathlib import Path

import torch

root = Path("/path/to/eda_synthesis_baselines")
inp = root / "results/digress/prepared_inputs/full_optional"
stats_path = inp / "dataset_stats.pt"
meta = json.loads((inp / "dataset_meta.json").read_text())
node_classes = int(meta["node_classes"])
edge_classes = int(meta["edge_classes"])
max_nodes_possible = 512

if stats_path.exists():
    print(f"[stats] {stats_path} exists; skipping", flush=True)
else:
    n_nodes = torch.zeros(max_nodes_possible)
    node_types = torch.zeros(node_classes)
    edge_types = torch.zeros(edge_classes)

    def update_node_counts(split):
        manifest = inp / "raw" / f"{split}_paths.jsonl"
        with manifest.open() as f:
            for idx, line in enumerate(f, 1):
                item = json.loads(line)
                g = torch.load(item["path"], map_location="cpu", weights_only=False)
                count = int(g.num_nodes)
                if 0 <= count < max_nodes_possible:
                    n_nodes[count] += 1
                else:
                    raise RuntimeError(f"{item['path']} has {count} nodes, outside max_nodes_possible={max_nodes_possible}")
                if idx % 10000 == 0:
                    print(f"[stats] node_counts {split}: {idx}", flush=True)

    def update_train_types():
        manifest = inp / "raw/train_paths.jsonl"
        with manifest.open() as f:
            for idx, line in enumerate(f, 1):
                item = json.loads(line)
                g = torch.load(item["path"], map_location="cpu", weights_only=False)
                x = g.x.long().view(-1).clamp(min=0, max=node_classes - 1)
                node_types.add_(torch.bincount(x, minlength=node_classes).float())
                counts = int(g.num_nodes)
                edge_count = int(g.edge_index.shape[1])
                all_pairs = counts * (counts - 1)
                edge_types[0] += max(0, all_pairs - edge_count)
                if getattr(g, "edge_attr", None) is not None and g.edge_attr.numel():
                    e = (g.edge_attr.long().view(-1) + 1).clamp(min=1, max=edge_classes - 1)
                    edge_types.add_(torch.bincount(e, minlength=edge_classes).float())
                if idx % 10000 == 0:
                    print(f"[stats] train types/edges: {idx}", flush=True)

    update_node_counts("train")
    update_node_counts("val")
    update_train_types()

    n_nodes = n_nodes[: int(n_nodes.nonzero().max().item()) + 1]
    n_nodes = n_nodes / n_nodes.sum()
    node_types = node_types / node_types.sum()
    edge_types = edge_types / edge_types.sum()
    torch.save({"n_nodes": n_nodes, "node_types": node_types, "edge_types": edge_types}, stats_path)
    print(f"[stats] wrote {stats_path}", flush=True)
PY

cd "$DIGRESS_REPO/src"

RESUME_ARG=()
for candidate in \
  "$OUT/logs/hydra_full_optional/checkpoints/phase9_digress_full_optional/last.ckpt" \
  "$OUT/logs/hydra_full_optional/checkpoints/phase9_digress_full_optional/last-v1.ckpt" \
  "$OUT/logs/hydra_full_optional/checkpoints/phase9_digress_full_optional/last-v2.ckpt"; do
  if [[ -f "$candidate" ]]; then
    RESUME_ARG=(general.resume="$candidate")
  fi
done

python main.py \
  dataset=gc_full_full_optional \
  general.name=phase9_digress_full_optional \
  general.wandb=disabled \
  general.gpus=1 \
  general.check_val_every_n_epochs=1 \
  general.sample_every_val=9999 \
  general.samples_to_generate=0 \
  general.samples_to_save=0 \
  general.chains_to_save=0 \
  general.number_chain_steps=49 \
  general.final_model_samples_to_generate=1024 \
  general.final_model_samples_to_save=0 \
  general.final_model_chains_to_save=0 \
  "${RESUME_ARG[@]}" \
  train.n_epochs=2 \
  train.batch_size=1 \
  train.num_workers="${DIGRESS_NUM_WORKERS:-0}" \
  train.save_model=true \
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
  hydra.run.dir="$OUT/logs/hydra_full_optional"

python - <<'PY'
import json
from pathlib import Path

out = Path("/path/to/eda_synthesis_baselines/results/digress/phase9_full_optional")
metrics = out / "candidate_metrics.json"
ckpt_dir = out / "logs/hydra_full_optional/checkpoints/phase9_digress_full_optional"
ckpts = sorted(str(p) for p in ckpt_dir.glob("*.ckpt")) if ckpt_dir.exists() else []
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
    "source_net_guidance_used": False,
    "repair_used": False,
    "verilog_used": False,
    "controlled_assembly_used": False,
}, indent=2) + "\n")
(out / "training_summary.json").write_text(json.dumps({
    "phase": "phase9_3_digress_full_optional",
    "status": "completed" if metrics.exists() else "completed_training_sampling_metrics_missing",
    "train_graphs": 173700,
    "val_graphs": 10054,
    "test_graphs": 11681,
    "max_epochs_requested": 2,
    "batch_size": 1,
    "num_workers": int(__import__("os").environ.get("DIGRESS_NUM_WORKERS", "0")),
    "generated_samples_requested": 1024,
    "generated_count": generated_count,
    "decoded_graph_count": decoded_count,
    "checkpoint_saved": bool(ckpts),
    "checkpoint_paths": ckpts,
}, indent=2) + "\n")
(out / "distribution_metrics.json").write_text(json.dumps({
    "method_name": "DiGress",
    "phase": "phase9_3_full_optional",
    "status": "completed_candidate_level_only" if metrics.exists() else "unavailable_no_generated_graphs",
    "reference_set": "GC_FULL test split",
    "reference_sample_count": 11681,
    "generated_graph_count": generated_count,
    "distribution_interpretation": "Distribution-level metrics were not computed by this full optional manual run; candidate graph decoding metrics are available.",
}, indent=2) + "\n")
PY
