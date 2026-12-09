#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.data import Data, InMemoryDataset


ROOT = Path("/path/to/eda_synthesis_baselines")
DATASET = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
DEFAULT_COUNTS = {
    "tiny": {"train": 512, "val": 128, "test": 128},
    "pilot": {"train": 5000, "val": 512, "test": 512},
    "full_optional": {"train": None, "val": None, "test": None},
}


def read_manifest(dataset_dir: Path) -> dict[str, list[dict[str, str]]]:
    manifest = dataset_dir / "full_manifest.csv"
    rows = {"train": [], "val": [], "test": []}
    with manifest.open(newline="") as handle:
        for row in csv.DictReader(handle):
            split = row.get("split")
            if split in rows:
                rows[split].append(row)
    return rows


def infer_class_counts(paths: list[Path]) -> tuple[int, int]:
    max_node = 0
    max_edge = -1
    for path in paths:
        graph = torch.load(path, map_location="cpu", weights_only=False)
        x = graph.x.long().view(-1)
        if x.numel():
            max_node = max(max_node, int(x.max().item()))
        edge_attr = getattr(graph, "edge_attr", None)
        if edge_attr is not None and edge_attr.numel():
            e = edge_attr.long().view(-1)
            max_edge = max(max_edge, int(e.max().item()))
    return max_node + 1, max_edge + 2


def class_counts_from_meta(dataset_dir: Path) -> tuple[int | None, int | None]:
    meta_path = dataset_dir / "meta.pt"
    if not meta_path.exists():
        return None, None
    meta = torch.load(meta_path, map_location="cpu", weights_only=False)
    node_candidates = []
    for key in ("net_id", "boundary_stub_id"):
        if key in meta:
            node_candidates.append(int(meta[key]) + 1)
    if isinstance(meta.get("cell_type_vocab"), dict):
        node_candidates.append(len(meta["cell_type_vocab"]))

    edge_candidates = []
    typed = meta.get("typed_edge_enrichment")
    if isinstance(typed, dict):
        for key in ("edge_type_vocab", "edge_role_vocab", "edge_attr_vocab"):
            value = typed.get(key)
            if isinstance(value, dict):
                edge_candidates.append(len(value) + 1)
            elif isinstance(value, list):
                edge_candidates.append(len(value) + 1)
    return (max(node_candidates) if node_candidates else None, max(edge_candidates) if edge_candidates else None)


def convert_graph(src, node_classes: int, edge_classes: int, source_path: str, original_graph_id: str) -> Data:
    x_int = src.x.long().view(-1)
    x = F.one_hot(x_int.clamp(min=0, max=node_classes - 1), num_classes=node_classes).float()
    edge_index = src.edge_index.long()
    edge_attr = getattr(src, "edge_attr", None)
    if edge_attr is None or edge_attr.numel() == 0:
        edge_labels = torch.ones(edge_index.shape[1], dtype=torch.long)
    else:
        # DIRECTO reserves edge class 0 for absent directed edges in dense E[i,j].
        edge_labels = (edge_attr.long().view(-1) + 1).clamp(min=1, max=edge_classes - 1)
    edge_one_hot = F.one_hot(edge_labels, num_classes=edge_classes).float()
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_one_hot,
        y=torch.zeros([1, 0]).float(),
        n_nodes=torch.tensor([int(src.num_nodes)], dtype=torch.long),
        original_graph_id=original_graph_id,
        source_path=source_path,
        directed=True,
    )


def normalize(values: torch.Tensor) -> torch.Tensor:
    total = values.sum()
    if total <= 0:
        return values
    return values / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GC_FULL directed categorical graphs for DIRECTO.")
    parser.add_argument("--tier", choices=sorted(DEFAULT_COUNTS), default="tiny")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument("--max-nodes-possible", type=int, default=512)
    parser.add_argument("--node-classes", type=int, default=None)
    parser.add_argument("--edge-classes", type=int, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or ROOT / "results/directo/prepared_inputs" / args.tier
    raw_dir = out_dir / "raw"
    processed_dir = out_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    rows_by_split = read_manifest(args.dataset_dir)
    rng = random.Random(args.seed)
    selected: dict[str, list[dict[str, str]]] = {}
    for split, rows in rows_by_split.items():
        rows = list(rows)
        rng.shuffle(rows)
        requested = DEFAULT_COUNTS[args.tier][split]
        selected[split] = rows if requested is None else rows[:requested]

    meta_node_classes, meta_edge_classes = class_counts_from_meta(args.dataset_dir)
    class_probe_paths = [Path(item["path"]) for rows in selected.values() for item in rows[: min(len(rows), 2048)]]
    inferred_node_classes, inferred_edge_classes = infer_class_counts(class_probe_paths)
    node_classes = args.node_classes or max(inferred_node_classes, meta_node_classes or 0, 1)
    edge_classes = args.edge_classes or max(inferred_edge_classes, meta_edge_classes or 0, 2)

    split_summaries = {}
    n_nodes = torch.zeros(args.max_nodes_possible, dtype=torch.float)
    node_types = torch.zeros(node_classes, dtype=torch.float)
    edge_types = torch.zeros(edge_classes, dtype=torch.float)

    for split, rows in selected.items():
        data_list = []
        manifest_path = raw_dir / f"{split}_paths.jsonl"
        with manifest_path.open("w") as manifest_handle:
            for idx, item in enumerate(rows):
                path = Path(item["path"])
                graph = torch.load(path, map_location="cpu", weights_only=False)
                original_graph_id = item.get("graph_id") or item.get("partition_id") or path.stem
                data = convert_graph(graph, node_classes, edge_classes, str(path), original_graph_id)
                data_list.append(data)
                manifest_handle.write(json.dumps({"path": str(path), "original_graph_id": original_graph_id}) + "\n")

                count = int(data.num_nodes)
                if 0 <= count < args.max_nodes_possible:
                    n_nodes[count] += 1
                if split == "train":
                    x_labels = data.x.argmax(dim=-1).long()
                    node_types.add_(torch.bincount(x_labels, minlength=node_classes).float())
                    all_pairs = count * (count - 1)
                    edge_count = int(data.edge_index.shape[1])
                    edge_types[0] += max(0, all_pairs - edge_count)
                    edge_labels = data.edge_attr.argmax(dim=-1).long()
                    edge_types.add_(torch.bincount(edge_labels, minlength=edge_classes).float())

        torch.save(data_list, raw_dir / f"{split}.pt")
        # DIRECTO's InMemoryDataset expects processed files as (data, slices).
        torch.save(InMemoryDataset.collate(data_list), processed_dir / f"{split}.pt")
        split_summaries[split] = {
            "requested": DEFAULT_COUNTS[args.tier][split],
            "available": len(data_list),
            "path_manifest": str(manifest_path),
        }

    max_nonzero = int(n_nodes.nonzero().max().item()) if n_nodes.nonzero().numel() else 0
    stats = {
        "n_nodes": normalize(n_nodes[: max_nonzero + 1]),
        "node_types": normalize(node_types),
        "edge_types": normalize(edge_types),
    }
    torch.save(stats, out_dir / "dataset_stats.pt")

    meta = {
        "tier": args.tier,
        "dataset_name": f"gc_full_{args.tier}",
        "source_dataset": str(args.dataset_dir),
        "materialized_raw_pt": True,
        "splits": split_summaries,
        "node_classes": node_classes,
        "edge_classes": edge_classes,
        "directed": True,
        "node_semantics": "GC_FULL x categorical cell labels",
        "edge_semantics": "0=absent directed edge; positive classes are GC_FULL edge_attr categories offset by +1",
        "positional_encoding_for_runs": "RRWP",
        "source_net_guidance_used": False,
        "repair_used": False,
        "verilog_used": False,
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"status": "complete", "out_dir": str(out_dir), "splits": split_summaries}, indent=2))


if __name__ == "__main__":
    main()
