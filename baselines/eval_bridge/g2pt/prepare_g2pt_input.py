#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch


FIELDS = ["sample_id", "split", "source_graph_path", "native_sequence", "native_sequence_format", "num_nodes", "num_edges", "adapter_notes"]


def load_rows(manifest_csv: Path, split: str, limit: int) -> list[dict]:
    with manifest_csv.open() as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") == split and Path(r["path"]).exists()]
    return rows[:limit]


def graph_to_edge_sequence(graph) -> str:
    edge_index = graph.edge_index.cpu()
    edge_tokens = []
    for i in range(edge_index.shape[1]):
        u, v = int(edge_index[0, i]), int(edge_index[1, i])
        edge_tokens.append(f"IDX_{u} IDX_{v} EDGE")
    node_tokens = [f"NODE IDX_{i}" for i in range(int(graph.num_nodes))]
    context = ["<boc>"] + [" <sepc> ".join(node_tokens), "<eoc>"]
    graph_tokens = ["<bog>"] + [" <sepg> ".join(edge_tokens), "<eog>"]
    return " ".join(context + graph_tokens)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare dataset-backed G2PT input from GC_FULL graphs")
    ap.add_argument("--dataset-dir", default="/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-limit", type=int, default=512)
    ap.add_argument("--val-limit", type=int, default=128)
    ap.add_argument("--test-limit", type=int, default=128)
    args = ap.parse_args()
    dataset = Path(args.dataset_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    limits = {"train": args.train_limit, "val": args.val_limit, "test": args.test_limit}
    counts = {}
    failures = {}
    for split, limit in limits.items():
        rows = load_rows(dataset / "full_manifest.csv", split, limit)
        counts[split] = 0
        with (out / f"{split}_g2pt_sequences.jsonl").open("w") as f:
            for row in rows:
                try:
                    graph = torch.load(row["path"], map_location="cpu", weights_only=False)
                    rec = {
                        "sample_id": Path(row["path"]).stem,
                        "split": split,
                        "source_graph_path": row["path"],
                        "native_sequence": graph_to_edge_sequence(graph),
                        "native_sequence_format": "G2PT graph token sequence with context and edge-generation delimiters; not a Source-Net sequence",
                        "num_nodes": int(graph.num_nodes),
                        "num_edges": int(graph.edge_index.shape[1]),
                        "adapter_notes": "format conversion only; no Source-Net guidance, repair, or controlled assembly",
                    }
                    f.write(json.dumps(rec) + "\n")
                    counts[split] += 1
                except Exception as exc:
                    failures[type(exc).__name__] = failures.get(type(exc).__name__, 0) + 1
    report = {
        "method_name": "g2pt",
        "phase": "phase5_input_adapter",
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "input_counts": limits,
        "converted_counts": counts,
        "failed_conversion_count": sum(failures.values()),
        "failure_reason_distribution": failures,
        "format_conversion_only": True,
        "source_net_guidance_injected": False,
        "strict_yosys_repair_injected": False,
        "controlled_assembly_injected": False,
        "f16_candidate_pool_used": False,
        "output_dir": str(out),
    }
    (out / "phase5_input_adapter_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out / "phase5_input_adapter_report.json")


if __name__ == "__main__":
    main()
