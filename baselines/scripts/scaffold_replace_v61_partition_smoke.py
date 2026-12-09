#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data


DEFAULT_MANIFEST = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
    "manifests/verilog_axi_axi_axil_adapter.pt"
)
DEFAULT_PARTITION_ROOT = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/partitions/graphs"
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


def partition_path_from_record(record: dict[str, Any]) -> Path:
    return DEFAULT_PARTITION_ROOT / record["graph_rel_path"].split("partitions/graphs/")[-1]


def replace_partitions_with_oracle(manifest: dict[str, Any], partition_ids: list[int]) -> tuple[Data, dict[str, Any]]:
    source_graph = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    records = {int(row["partition_id"]): row for row in manifest["partition_records"]}

    remove_original: set[int] = set()
    for partition_id in partition_ids:
        record = records[partition_id]
        remove_original.update(map(int, record["original_gate_node_ids"]))
        remove_original.update(map(int, record["internal_net_node_ids"]))

    labels: list[float] = []
    old_to_new: dict[int, int] = {}
    original_to_new: dict[int, int] = {}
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
        original_to_new[int(old_idx)] = new_idx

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

    partition_reports = []
    total_replaced_core = 0
    total_reused_boundary = 0
    total_skipped_local = 0
    total_skipped_edges = 0
    for partition_id in partition_ids:
        record = records[partition_id]
        partition_path = partition_path_from_record(record)
        partition = torch.load(partition_path, map_location="cpu", weights_only=False)
        boundary_by_stub = {
            int(row["stub_local_idx"]): int(row["original_net_id"])
            for row in record.get("boundary_records", [])
        }
        local_to_original = [int(v) for v in record["local_to_original"]]
        part_to_new: dict[int, int] = {}
        replaced_core = 0
        reused_boundary = 0
        skipped_local = 0
        px = partition.x.reshape(-1).tolist()
        for local_idx, label in enumerate(px):
            original = local_to_original[local_idx] if local_idx < len(local_to_original) else -1
            if original >= 0 and original in remove_original:
                if original not in original_to_new:
                    source_label = float(source_graph.x.reshape(-1)[original].item())
                    original_to_new[original] = add_node(source_label, f"replacement_p{partition_id}:orig:{original}")
                part_to_new[local_idx] = original_to_new[original]
                replaced_core += 1
            elif local_idx in boundary_by_stub:
                original_net = boundary_by_stub[local_idx]
                if original_net in original_to_new:
                    part_to_new[local_idx] = original_to_new[original_net]
                    reused_boundary += 1
                else:
                    skipped_local += 1
            elif original >= 0 and original in original_to_new:
                part_to_new[local_idx] = original_to_new[original]
                reused_boundary += 1
            else:
                skipped_local += 1

        part_attr = getattr(partition, "edge_attr", None)
        if part_attr is not None and part_attr.numel() == partition.edge_index.size(1):
            part_attr = part_attr.reshape(-1).to(torch.long)
        else:
            part_attr = None
        skipped_edges = 0
        for eidx, (src, dst) in enumerate(partition.edge_index.t().tolist()):
            src = int(src)
            dst = int(dst)
            if src not in part_to_new or dst not in part_to_new:
                skipped_edges += 1
                continue
            edges.append((part_to_new[src], part_to_new[dst]))
            attrs.append(int(part_attr[eidx].item()) if part_attr is not None else 0)
        total_replaced_core += replaced_core
        total_reused_boundary += reused_boundary
        total_skipped_local += skipped_local
        total_skipped_edges += skipped_edges
        partition_reports.append({
            "partition_id": int(partition_id),
            "partition_path": str(partition_path),
            "replacement_core_node_count": replaced_core,
            "reused_boundary_node_count": reused_boundary,
            "skipped_local_node_count": skipped_local,
            "skipped_partition_edge_count": skipped_edges,
        })

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    hybrid = Data(
        x=torch.tensor(labels, dtype=source_graph.x.dtype).reshape(-1, 1),
        edge_index=edge_index,
        edge_attr=torch.tensor(attrs, dtype=torch.long),
        scaffold_design_id=manifest["design_id"],
        scaffold_replaced_partition_ids=list(map(int, partition_ids)),
        scaffold_node_origin=new_origin,
    )

    source_edges = edge_set(source_graph.edge_index)
    # Map hybrid edges back only for source_keep nodes when possible is not
    # meaningful after replacement; compare counts and local replacement stats.
    report = {
        "design_id": manifest["design_id"],
        "partition_ids": list(map(int, partition_ids)),
        "source_graph_path": str(manifest["source_graph_path"]),
        "source_num_nodes": int(source_graph.num_nodes),
        "source_edge_count": int(source_graph.edge_index.size(1)),
        "hybrid_num_nodes": int(hybrid.num_nodes),
        "hybrid_edge_count": int(hybrid.edge_index.size(1)),
        "removed_original_node_count": len(remove_original),
        "replacement_core_node_count": total_replaced_core,
        "reused_boundary_node_count": total_reused_boundary,
        "skipped_local_node_count": total_skipped_local,
        "skipped_partition_edge_count": total_skipped_edges,
        "source_unique_edge_count": len(source_edges),
        "hybrid_unique_edge_count": len(edge_set(hybrid.edge_index)),
        "partitions": partition_reports,
    }
    return hybrid, report


def replace_partition_with_oracle(manifest: dict[str, Any], partition_id: int) -> tuple[Data, dict[str, Any]]:
    return replace_partitions_with_oracle(manifest, [partition_id])


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaffold-conditioned partition replacement smoke.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--partition-id", type=int, default=0)
    parser.add_argument("--all-partitions", action="store_true")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(Path(args.manifest))
    if args.all_partitions:
        partition_ids = sorted(int(row["partition_id"]) for row in manifest["partition_records"])
    else:
        partition_ids = [int(args.partition_id)]
    hybrid, report = replace_partitions_with_oracle(manifest, partition_ids)
    suffix = "all" if args.all_partitions else f"p{args.partition_id}"
    graph_path = out / f"hybrid_oracle_replace_{suffix}.pt"
    torch.save(hybrid, graph_path)
    report["hybrid_graph_path"] = str(graph_path)
    write_json(out / "scaffold_replace_smoke_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
