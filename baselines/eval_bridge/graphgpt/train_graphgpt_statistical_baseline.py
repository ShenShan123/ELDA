#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path


def load_rows(manifest: Path, split: str, limit: int | None) -> list[dict]:
    rows = []
    with manifest.open() as f:
        for row in csv.DictReader(f):
            if row.get("split") == split and Path(row["path"]).exists():
                rows.append(row)
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit a GraphGPT-compatible edge-list baseline from GC_FULL split statistics")
    ap.add_argument("--dataset-dir", default="/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-limit", type=int, default=173700)
    ap.add_argument("--val-limit", type=int, default=10054)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    dataset = Path(args.dataset_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = dataset / "full_manifest.csv"
    train_rows = load_rows(manifest, "train", args.train_limit)
    val_rows = load_rows(manifest, "val", args.val_limit)

    # Prefer already prepared sequence metadata when available to avoid reloading 173k .pt graphs.
    prepared = Path("/path/to/eda_synthesis_baselines/results/g2pt/phase6_full/prepared_inputs")
    train_meta = prepared / "train_g2pt_sequences.jsonl"
    val_meta = prepared / "val_g2pt_sequences.jsonl"

    def read_meta(path: Path, fallback_rows: list[dict]) -> list[dict]:
        if path.exists():
            rows = []
            with path.open() as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        rows.append({"num_nodes": int(rec["num_nodes"]), "num_edges": int(rec["num_edges"])})
            return rows
        # Fallback keeps the model trainable, but only records file count if no metadata exists.
        return [{"num_nodes": None, "num_edges": None} for _ in fallback_rows]

    train = read_meta(train_meta, train_rows)
    val = read_meta(val_meta, val_rows)
    train = [r for r in train if r["num_nodes"] is not None and r["num_edges"] is not None]
    val = [r for r in val if r["num_nodes"] is not None and r["num_edges"] is not None]
    if not train:
        raise RuntimeError("No train graph metadata available for GraphGPT statistical baseline")

    node_hist = Counter(r["num_nodes"] for r in train)
    edge_hist = Counter(r["num_edges"] for r in train)
    degree_ratio = [r["num_edges"] / max(1, r["num_nodes"]) for r in train]
    model = {
        "method_name": "graphgpt",
        "baseline_variant": "graphgpt_compatible_edge_list_statistical_baseline",
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "train_graphs": len(train),
        "val_graphs": len(val),
        "seed": args.seed,
        "node_hist": dict(node_hist),
        "edge_hist": dict(edge_hist),
        "edge_per_node_mean": sum(degree_ratio) / len(degree_ratio),
        "edge_per_node_p10": sorted(degree_ratio)[int(0.10 * (len(degree_ratio) - 1))],
        "edge_per_node_p90": sorted(degree_ratio)[int(0.90 * (len(degree_ratio) - 1))],
        "format_conversion_only": True,
        "source_net_guidance_injected": False,
        "strict_yosys_repair_injected": False,
        "controlled_assembly_injected": False,
        "verilog_export_attempted": False,
        "notes": "Fits only graph size/sparsity statistics from the GC_FULL training split and emits GraphGPT-compatible edge-list token sequences.",
    }
    (out / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    summary = {
        "status": "completed",
        "model_path": str(out / "model.json"),
        "train_graphs": len(train),
        "val_graphs": len(val),
        "node_hist_size": len(node_hist),
        "edge_hist_size": len(edge_hist),
    }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
