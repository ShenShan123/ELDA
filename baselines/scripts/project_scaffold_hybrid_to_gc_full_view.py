#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def edge_set(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    return {tuple(map(int, row)) for row in edge_index.t().tolist()}


def label_pair_hist(graph: Data) -> Counter[str]:
    labels = [int(value) for value in graph.x.reshape(-1).tolist()]
    hist: Counter[str] = Counter()
    for src, dst in graph.edge_index.t().tolist():
        hist[f"{labels[int(src)]}->{labels[int(dst)]}"] += 1
    return hist


def project_bidirectional_incidence(graph: Data, *, net_label: int) -> tuple[Data, dict[str, Any]]:
    labels = [int(value) for value in graph.x.reshape(-1).tolist()]
    original_edges = [tuple(map(int, row)) for row in graph.edge_index.t().tolist()]
    original_set = set(original_edges)
    projected_edges = list(original_edges)

    original_attr = getattr(graph, "edge_attr", None)
    if original_attr is not None and int(original_attr.numel()) == len(original_edges):
        attrs = [int(value) for value in original_attr.reshape(-1).tolist()]
    else:
        attrs = [0 for _ in original_edges]

    added_reverse = 0
    skipped_non_incidence = 0
    skipped_existing_reverse = 0
    for edge_id, (src, dst) in enumerate(original_edges):
        src_is_net = labels[src] == net_label
        dst_is_net = labels[dst] == net_label
        if src_is_net == dst_is_net:
            skipped_non_incidence += 1
            continue
        reverse = (dst, src)
        if reverse in original_set:
            skipped_existing_reverse += 1
            continue
        projected_edges.append(reverse)
        attrs.append(attrs[edge_id] if edge_id < len(attrs) else 0)
        added_reverse += 1

    edge_index = torch.tensor(projected_edges, dtype=torch.long).t().contiguous()
    projected = Data(
        x=graph.x.clone(),
        edge_index=edge_index,
        edge_attr=torch.tensor(attrs, dtype=torch.long),
        num_nodes=int(graph.num_nodes),
    )
    for key in graph.keys():
        if key in {"x", "edge_index", "edge_attr"}:
            continue
        try:
            setattr(projected, key, getattr(graph, key))
        except Exception:
            pass
    projected.projection_view = "gc_full_bidirectional_incidence"

    report = {
        "input_node_count": int(graph.num_nodes),
        "input_edge_count": len(original_edges),
        "projected_node_count": int(projected.num_nodes),
        "projected_edge_count": int(projected.edge_index.size(1)),
        "added_reverse_incidence_edges": int(added_reverse),
        "skipped_non_incidence_edges": int(skipped_non_incidence),
        "skipped_existing_reverse_edges": int(skipped_existing_reverse),
        "input_label_pairs_top20": label_pair_hist(graph).most_common(20),
        "projected_label_pairs_top20": label_pair_hist(projected).most_common(20),
    }
    return projected, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project a canonical scaffold hybrid graph to GC_FULL-style bidirectional incidence view."
    )
    parser.add_argument("--input-graph", required=True)
    parser.add_argument("--source-graph", default="")
    parser.add_argument("--out-graph", required=True)
    parser.add_argument("--out-report", required=True)
    parser.add_argument("--net-label", type=int, default=-1)
    args = parser.parse_args()

    graph = torch.load(args.input_graph, map_location="cpu", weights_only=False)
    projected, report = project_bidirectional_incidence(graph, net_label=int(args.net_label))

    if args.source_graph:
        source = torch.load(args.source_graph, map_location="cpu", weights_only=False)
        report.update(
            {
                "source_graph_path": str(args.source_graph),
                "source_node_count": int(source.num_nodes),
                "source_edge_count": int(source.edge_index.size(1)),
                "source_unique_edge_count": len(edge_set(source.edge_index)),
                "node_delta_vs_source": int(projected.num_nodes) - int(source.num_nodes),
                "edge_delta_vs_source": int(projected.edge_index.size(1)) - int(source.edge_index.size(1)),
                "source_label_pairs_top20": label_pair_hist(source).most_common(20),
            }
        )

    out_graph = Path(args.out_graph)
    out_graph.parent.mkdir(parents=True, exist_ok=True)
    torch.save(projected, out_graph)
    report["input_graph_path"] = str(args.input_graph)
    report["projected_graph_path"] = str(out_graph)
    write_json(Path(args.out_report), report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
