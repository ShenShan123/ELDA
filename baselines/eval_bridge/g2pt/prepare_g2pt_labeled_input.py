#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path

import torch


def load_mapping(path: Path) -> dict[int, str]:
    _, rhs = path.read_text(encoding="utf-8").split("=", 1)
    mapping = ast.literal_eval(rhs.strip())
    return {int(label): str(cell) for cell, label in mapping.items()}


def load_rows(manifest: Path, split: str, limit: int) -> list[dict]:
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row.get("split") == split and Path(row["path"]).exists()
        ]
    return rows[:limit]


def type_name(label: int, mapping: dict[int, str], net_id: int, stub_id: int) -> str:
    if label == net_id:
        return "NET"
    if label == stub_id:
        return "BOUNDARY_STUB"
    if label not in mapping:
        raise ValueError(f"unmapped original x label: {label}")
    return mapping[label]


def graph_to_sequence(
    graph,
    mapping: dict[int, str],
    net_id: int,
    stub_id: int,
) -> str:
    labels = graph.x.reshape(-1).to(torch.long).tolist()
    node_tokens = [
        f"NODE IDX_{index} TYPE {type_name(int(label), mapping, net_id, stub_id)}"
        for index, label in enumerate(labels)
    ]
    edges = [
        f"IDX_{int(source)} IDX_{int(target)} EDGE"
        for source, target in graph.edge_index.t().tolist()
    ]
    return " ".join(
        ["<boc>", " <sepc> ".join(node_tokens), "<eoc>",
         "<bog>", " <sepg> ".join(edges), "<eog>"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare G2PT sequences with original GC_FULL node labels."
    )
    parser.add_argument(
        "--dataset-dir",
        default="/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
    )
    parser.add_argument(
        "--mapping",
        default="/path/to/ELDA/mapping.txt",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--train-limit", type=int, default=173700)
    parser.add_argument("--val-limit", type=int, default=10054)
    parser.add_argument("--test-limit", type=int, default=11681)
    args = parser.parse_args()

    dataset = Path(args.dataset_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mapping = load_mapping(Path(args.mapping))
    meta = torch.load(dataset / "meta.pt", map_location="cpu", weights_only=False)
    net_id = int(meta["net_id"])
    stub_id = int(meta["boundary_stub_id"])
    limits = {
        "train": args.train_limit,
        "val": args.val_limit,
        "test": args.test_limit,
    }
    counts = {}
    failures = {}
    observed_types = set()
    for split, limit in limits.items():
        rows = load_rows(dataset / "full_manifest.csv", split, limit)
        count = 0
        path = out / f"{split}_g2pt_sequences.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                try:
                    graph = torch.load(
                        row["path"], map_location="cpu", weights_only=False
                    )
                    labels = [
                        int(value) for value in graph.x.reshape(-1).tolist()
                    ]
                    observed_types.update(
                        type_name(label, mapping, net_id, stub_id)
                        for label in labels
                    )
                    record = {
                        "sample_id": Path(row["path"]).stem,
                        "split": split,
                        "source_graph_path": row["path"],
                        "native_sequence": graph_to_sequence(
                            graph, mapping, net_id, stub_id
                        ),
                        "native_sequence_format": (
                            "G2PT graph sequence with original x node type; "
                            "no pin, edge-role, Source-Net, or V6.1 fields"
                        ),
                        "num_nodes": int(graph.num_nodes),
                        "num_edges": int(graph.edge_index.size(1)),
                    }
                    handle.write(json.dumps(record) + "\n")
                    count += 1
                except Exception as error:
                    name = type(error).__name__
                    failures[name] = failures.get(name, 0) + 1
        counts[split] = count

    report = {
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "variant": "g2pt_labeled_original_x",
        "converted_counts": counts,
        "expected_counts": limits,
        "failed_conversion_count": sum(failures.values()),
        "failure_reason_distribution": failures,
        "node_type_preserved": True,
        "node_type_source": "original graph.x",
        "observed_node_types": sorted(observed_types),
        "pin_identity_added": False,
        "source_load_identity_added": False,
        "source_net_guidance_added": False,
    }
    (out / "g2pt_labeled_adapter_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if counts != limits or failures:
        raise RuntimeError(f"labeled adapter incomplete: {report}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
