#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data


DEFAULT_MANIFEST = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
    "manifests/verilog_axi_axi_axil_adapter.pt"
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> dict[str, Any]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise TypeError(f"expected dict manifest: {path}")
    return obj


def edge_set(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    return {tuple(map(int, item)) for item in edge_index.t().tolist()}


def degree_map(edge_index: torch.Tensor, num_nodes: int) -> dict[int, int]:
    deg = Counter()
    for src, dst in edge_index.t().tolist():
        deg[int(src)] += 1
        deg[int(dst)] += 1
    return {idx: int(deg[idx]) for idx in range(num_nodes)}


def infer_scaffold_net_label(source_graph: Data, original_net_ids: list[int], fallback: int) -> int:
    labels = []
    x = source_graph.x.reshape(-1)
    for node_id in original_net_ids:
        if 0 <= int(node_id) < int(source_graph.num_nodes):
            labels.append(int(x[int(node_id)].item()))
    if labels:
        return Counter(labels).most_common(1)[0][0]
    return int(fallback)


def sorted_target_boundaries(record: dict[str, Any]) -> list[dict[str, Any]]:
    # Synthetic scaffold tables emit BOUNDARY_SOURCE records in manifest order.
    # Preserve that order so the canonical SOURCE pointer is the boundary
    # identity; role/fanout sorting destroys identity even when counts match.
    return list(record.get("boundary_records", []))


def sorted_generated_boundaries(replacement: Data, boundary_stub_id: int) -> list[int]:
    labels = replacement.x.reshape(-1).to(torch.long)
    boundary_nodes = [int(idx) for idx in torch.nonzero(labels == int(boundary_stub_id)).reshape(-1).tolist()]
    # decode_v61 appends source nodes in canonical SOURCE pointer order.
    return sorted(boundary_nodes)


def replace_partition_with_generated(
    manifest: dict[str, Any],
    *,
    partition_id: int,
    replacement_graph_path: Path,
    net_id: int,
    boundary_stub_id: int,
) -> tuple[Data, dict[str, Any]]:
    source_graph = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    replacement = torch.load(replacement_graph_path, map_location="cpu", weights_only=False)
    records = {int(row["partition_id"]): row for row in manifest["partition_records"]}
    record = records[int(partition_id)]

    remove_original = set(map(int, record["original_gate_node_ids"]))
    remove_original.update(map(int, record["internal_net_node_ids"]))
    scaffold_net_label = infer_scaffold_net_label(
        source_graph,
        list(map(int, record["internal_net_node_ids"])),
        fallback=net_id,
    )

    labels: list[float] = []
    old_to_new: dict[int, int] = {}
    new_origin: list[str] = []

    def add_node(label: float, origin: str) -> int:
        idx = len(labels)
        labels.append(float(label))
        new_origin.append(origin)
        return idx

    for old_idx, label in enumerate(source_graph.x.reshape(-1).tolist()):
        if int(old_idx) in remove_original:
            continue
        new_idx = add_node(float(label), f"source_keep:{old_idx}")
        old_to_new[int(old_idx)] = new_idx

    edges: list[tuple[int, int]] = []
    attrs: list[int] = []
    source_attr = getattr(source_graph, "edge_attr", None)
    if source_attr is not None and source_attr.numel() == source_graph.edge_index.size(1):
        source_attr = source_attr.reshape(-1).to(torch.long)
    else:
        source_attr = None

    for eidx, (src, dst) in enumerate(source_graph.edge_index.t().tolist()):
        src = int(src)
        dst = int(dst)
        if src in remove_original or dst in remove_original:
            continue
        edges.append((old_to_new[src], old_to_new[dst]))
        attrs.append(int(source_attr[eidx].item()) if source_attr is not None else 0)

    target_boundaries = sorted_target_boundaries(record)
    generated_boundaries = sorted_generated_boundaries(replacement, boundary_stub_id)
    mapped_count = min(len(target_boundaries), len(generated_boundaries))
    boundary_map: dict[int, int] = {}
    for generated_idx, boundary_record in zip(generated_boundaries[:mapped_count], target_boundaries[:mapped_count]):
        original_net_id = int(boundary_record["original_net_id"])
        if original_net_id in old_to_new:
            boundary_map[int(generated_idx)] = old_to_new[original_net_id]

    replacement_map: dict[int, int] = {}
    replacement_labels = replacement.x.reshape(-1).to(torch.long)
    for generated_idx, raw_label in enumerate(replacement_labels.tolist()):
        label = int(raw_label)
        if label == int(boundary_stub_id):
            if generated_idx in boundary_map:
                replacement_map[int(generated_idx)] = boundary_map[int(generated_idx)]
            continue
        if label == int(net_id):
            label = int(scaffold_net_label)
        replacement_map[int(generated_idx)] = add_node(
            float(label),
            f"generated_p{partition_id}:{replacement_graph_path.name}:node:{generated_idx}",
        )

    replacement_attr = getattr(replacement, "edge_attr", None)
    if replacement_attr is not None and replacement_attr.numel() == replacement.edge_index.size(1):
        replacement_attr = replacement_attr.reshape(-1).to(torch.long)
    else:
        replacement_attr = None
    dropped_edges = 0
    for eidx, (src, dst) in enumerate(replacement.edge_index.t().tolist()):
        src = int(src)
        dst = int(dst)
        if src not in replacement_map or dst not in replacement_map:
            dropped_edges += 1
            continue
        edges.append((replacement_map[src], replacement_map[dst]))
        attrs.append(int(replacement_attr[eidx].item()) if replacement_attr is not None else 0)

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    hybrid = Data(
        x=torch.tensor(labels, dtype=source_graph.x.dtype).reshape(-1, 1),
        edge_index=edge_index,
        edge_attr=torch.tensor(attrs, dtype=torch.long),
        scaffold_design_id=manifest["design_id"],
        scaffold_replaced_partition_ids=[int(partition_id)],
        scaffold_node_origin=new_origin,
        replacement_graph_path=str(replacement_graph_path),
    )

    report = {
        "design_id": manifest["design_id"],
        "partition_id": int(partition_id),
        "source_graph_path": str(manifest["source_graph_path"]),
        "replacement_graph_path": str(replacement_graph_path),
        "boundary_mapping_policy": "canonical_source_pointer_to_manifest_boundary_record_order",
        "target_boundary_count": len(target_boundaries),
        "generated_boundary_count": len(generated_boundaries),
        "mapped_boundary_count": int(mapped_count),
        "missing_target_boundary_count": max(0, len(target_boundaries) - len(generated_boundaries)),
        "extra_generated_boundary_count": max(0, len(generated_boundaries) - len(target_boundaries)),
        "removed_original_node_count": len(remove_original),
        "generated_inserted_node_count": int(len(replacement_map) - mapped_count),
        "dropped_generated_edge_count": int(dropped_edges),
        "source_num_nodes": int(source_graph.num_nodes),
        "source_edge_count": int(source_graph.edge_index.size(1)),
        "hybrid_num_nodes": int(hybrid.num_nodes),
        "hybrid_edge_count": int(hybrid.edge_index.size(1)),
        "node_count_delta_vs_source": int(hybrid.num_nodes) - int(source_graph.num_nodes),
        "edge_count_delta_vs_source": int(hybrid.edge_index.size(1)) - int(source_graph.edge_index.size(1)),
        "hybrid_unique_edge_count": len(edge_set(hybrid.edge_index)),
        "source_unique_edge_count": len(edge_set(source_graph.edge_index)),
        "scaffold_net_label_for_generated_nets": int(scaffold_net_label),
        "source_label_hist_top10": Counter(map(int, source_graph.x.reshape(-1).tolist())).most_common(10),
        "hybrid_label_hist_top10": Counter(map(int, hybrid.x.reshape(-1).tolist())).most_common(10),
    }
    return hybrid, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaffold replacement using a generated V6.1 partition graph.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--partition-id", type=int, required=True)
    parser.add_argument("--replacement-graph", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--net-id", type=int, default=139)
    parser.add_argument("--boundary-stub-id", type=int, default=140)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(Path(args.manifest))
    hybrid, report = replace_partition_with_generated(
        manifest,
        partition_id=int(args.partition_id),
        replacement_graph_path=Path(args.replacement_graph),
        net_id=int(args.net_id),
        boundary_stub_id=int(args.boundary_stub_id),
    )
    graph_path = out / f"hybrid_generated_replace_p{int(args.partition_id)}.pt"
    torch.save(hybrid, graph_path)
    report["hybrid_graph_path"] = str(graph_path)
    write_json(out / "scaffold_generated_replace_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
