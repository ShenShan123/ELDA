#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch_geometric.data import Data, InMemoryDataset


def load_rows(manifest: Path, split: str, limit: int) -> list[dict]:
    rows = []
    with manifest.open() as f:
        for row in csv.DictReader(f):
            if row.get("split") == split and Path(row["path"]).exists():
                rows.append(row)
                if len(rows) >= limit:
                    break
    return rows


def convert_graph(path: Path) -> Data:
    graph = torch.load(path, map_location="cpu", weights_only=False)
    num_nodes = int(graph.num_nodes)
    edge_index = graph.edge_index.cpu().to(torch.long)
    raw_x = getattr(graph, "x", None)
    if raw_x is None:
        x = torch.zeros((num_nodes, 1), dtype=torch.long)
    else:
        x = raw_x.cpu().to(torch.long)
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        elif x.ndim > 2:
            raise ValueError(f"unsupported node feature shape: {tuple(x.shape)}")
        if x.shape[0] != num_nodes:
            raise ValueError(
                f"node feature count {x.shape[0]} does not match num_nodes {num_nodes}"
            )
        # The GC_FULL adapter exposes one discrete node-type feature.
        x = x[:, :1]
    data = Data(x=x, edge_index=edge_index)
    data.num_nodes = num_nodes
    data.__num_nodes__ = num_nodes
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Build official GraphGPT PyG processed files for GC_FULL")
    ap.add_argument("--dataset-dir", default="/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--data-ver", choices=["tiny", "full"], required=True)
    ap.add_argument("--train-limit", type=int, required=True)
    ap.add_argument("--val-limit", type=int, required=True)
    ap.add_argument("--test-limit", type=int, required=True)
    args = ap.parse_args()

    dataset = Path(args.dataset_dir)
    out_root = Path(args.out_root)
    graphgpt_root = out_root / "gc_full"
    processed = graphgpt_root / "processed"
    raw = graphgpt_root / "raw"
    processed.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "dummy.csv").write_text("dummy\n")

    limits = {"train": args.train_limit, "valid": args.val_limit, "test": args.test_limit}
    source_split = {"train": "train", "valid": "val", "test": "test"}
    data_list = []
    split_idx = {}
    failures = {}
    max_nodes = 0
    max_edges = 0
    for split, limit in limits.items():
        rows = load_rows(dataset / "full_manifest.csv", source_split[split], limit)
        idxs = []
        for row in rows:
            try:
                data = convert_graph(Path(row["path"]))
                idxs.append(len(data_list))
                data_list.append(data)
                max_nodes = max(max_nodes, int(data.num_nodes))
                max_edges = max(max_edges, int(data.edge_index.shape[1]))
            except Exception as exc:
                failures[type(exc).__name__] = failures.get(type(exc).__name__, 0) + 1
        split_idx[split] = torch.tensor(idxs, dtype=torch.long)

    data, slices = InMemoryDataset.collate(data_list)
    torch.save((data, slices), processed / f"data_{args.data_ver}.pt")
    torch.save(split_idx, graphgpt_root / f"split_dict_{args.data_ver}.pt")
    report = {
        "method_name": "graphgpt",
        "phase": "phase8_official_recovery_input_adapter",
        "data_ver": args.data_ver,
        "graphgpt_expected_format": "official GraphGPT PyG InMemoryDataset processed tuple plus split_dict",
        "input_train_count": args.train_limit,
        "input_val_count": args.val_limit,
        "input_test_count": args.test_limit,
        "converted_train_count": int(split_idx["train"].numel()),
        "converted_val_count": int(split_idx["valid"].numel()),
        "converted_test_count": int(split_idx["test"].numel()),
        "failed_conversion_count": sum(failures.values()),
        "failure_reason_distribution": failures,
        "max_graph_nodes": max_nodes,
        "max_graph_edges": max_edges,
        "max_sequence_length_if_text": None,
        "source_net_guidance_used": False,
        "repair_used": False,
        "skeleton_used": False,
        "controlled_assembly_used": False,
        "output_root": str(out_root),
    }
    (out_root / f"graphgpt_input_adapter_report_{args.data_ver}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
