#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch


DEFAULT_MANIFEST = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
    "manifests/verilog_axi_axi_axil_adapter.pt"
)


def load_pt(path: Path) -> Any:
    return torch.load(path, map_location="cpu", weights_only=False)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def top(counter: Counter[Any], n: int = 20) -> list[list[Any]]:
    return [[key, int(value)] for key, value in counter.most_common(n)]


def scalar_labels(graph: Any) -> list[int]:
    return [int(value) for value in graph.x.reshape(-1).tolist()]


def edge_role_hist(graph: Any) -> dict[str, int]:
    roles = getattr(graph, "edge_role", getattr(graph, "edge_attr", None))
    if roles is None or int(roles.numel()) != int(graph.edge_index.size(1)):
        return {}
    return {str(key): int(value) for key, value in Counter(map(int, roles.reshape(-1).tolist())).items()}


def label_pair_hist(graph: Any) -> Counter[str]:
    labels = scalar_labels(graph)
    hist: Counter[str] = Counter()
    for src, dst in graph.edge_index.t().tolist():
        hist[f"{labels[int(src)]}->{labels[int(dst)]}"] += 1
    return hist


def replacement_path(root: Path, pattern: str, partition_id: int) -> Path:
    return Path(str(root / pattern.format(partition_id=int(partition_id), pid=int(partition_id))))


def audit(
    manifest_path: Path,
    replacement_root: Path,
    replacement_pattern: str,
    hybrid_path: Path,
) -> dict[str, Any]:
    manifest = load_pt(manifest_path)
    source = load_pt(Path(manifest["source_graph_path"]))
    hybrid = load_pt(hybrid_path)
    records = {int(row["partition_id"]): row for row in manifest["partition_records"]}
    source_labels = scalar_labels(source)

    rows: list[dict[str, Any]] = []
    total_removed_edges = 0
    total_removed_internal_edges = 0
    total_removed_boundary_edges = 0
    total_inserted_edges = 0
    total_source_removed_nodes = 0
    total_generated_inserted_nodes = 0
    removed_label_pairs: Counter[str] = Counter()
    inserted_label_pairs: Counter[str] = Counter()
    inserted_roles: Counter[str] = Counter()

    for partition_id in sorted(records):
        record = records[partition_id]
        removed_nodes = set(map(int, record["original_gate_node_ids"]))
        removed_nodes.update(map(int, record["internal_net_node_ids"]))
        target_boundary_count = len(record.get("boundary_records", []))

        removed_internal_edges = 0
        removed_boundary_edges = 0
        removed_partition_label_pairs: Counter[str] = Counter()
        kept_boundary_touch_edges = 0
        for src, dst in source.edge_index.t().tolist():
            src = int(src)
            dst = int(dst)
            src_removed = src in removed_nodes
            dst_removed = dst in removed_nodes
            if not src_removed and not dst_removed:
                continue
            key = f"{source_labels[src]}->{source_labels[dst]}"
            removed_partition_label_pairs[key] += 1
            if src_removed and dst_removed:
                removed_internal_edges += 1
            else:
                removed_boundary_edges += 1
                kept_boundary_touch_edges += 1

        graph_path = replacement_path(replacement_root, replacement_pattern, partition_id)
        replacement = load_pt(graph_path)
        replacement_labels = scalar_labels(replacement)
        generated_boundary_nodes = [
            idx for idx, label in enumerate(replacement_labels) if int(label) == 140
        ]
        generated_inserted_nodes = int(replacement.num_nodes) - len(generated_boundary_nodes)
        generated_edges = int(replacement.edge_index.size(1))
        replacement_label_pairs = label_pair_hist(replacement)
        replacement_roles = Counter(edge_role_hist(replacement))

        removed_edges = removed_internal_edges + removed_boundary_edges
        rows.append(
            {
                "partition_id": int(partition_id),
                "target_removed_node_count": int(len(removed_nodes)),
                "target_boundary_count": int(target_boundary_count),
                "source_removed_edge_count": int(removed_edges),
                "source_removed_internal_edge_count": int(removed_internal_edges),
                "source_removed_boundary_edge_count": int(removed_boundary_edges),
                "generated_node_count": int(replacement.num_nodes),
                "generated_boundary_node_count": int(len(generated_boundary_nodes)),
                "generated_inserted_node_count": int(generated_inserted_nodes),
                "generated_edge_count": int(generated_edges),
                "edge_delta_generated_minus_removed": int(generated_edges - removed_edges),
                "inserted_edges_per_inserted_node": (
                    float(generated_edges / generated_inserted_nodes)
                    if generated_inserted_nodes
                    else None
                ),
                "removed_edges_per_removed_node": (
                    float(removed_edges / len(removed_nodes)) if removed_nodes else None
                ),
                "source_removed_label_pairs_top10": top(removed_partition_label_pairs, 10),
                "generated_label_pairs_top10": top(replacement_label_pairs, 10),
                "generated_edge_role_hist": edge_role_hist(replacement),
                "replacement_graph_path": str(graph_path),
            }
        )

        total_removed_edges += removed_edges
        total_removed_internal_edges += removed_internal_edges
        total_removed_boundary_edges += removed_boundary_edges
        total_inserted_edges += generated_edges
        total_source_removed_nodes += len(removed_nodes)
        total_generated_inserted_nodes += generated_inserted_nodes
        removed_label_pairs.update(removed_partition_label_pairs)
        inserted_label_pairs.update(replacement_label_pairs)
        inserted_roles.update(replacement_roles)

    source_edges = int(source.edge_index.size(1))
    hybrid_edges = int(hybrid.edge_index.size(1))
    expected_hybrid_edges = source_edges - total_removed_edges + total_inserted_edges
    summary = {
        "design_id": manifest.get("design_id"),
        "source_graph_path": str(manifest["source_graph_path"]),
        "hybrid_graph_path": str(hybrid_path),
        "source_node_count": int(source.num_nodes),
        "source_edge_count": source_edges,
        "hybrid_node_count": int(hybrid.num_nodes),
        "hybrid_edge_count": hybrid_edges,
        "source_removed_node_count": int(total_source_removed_nodes),
        "generated_inserted_node_count": int(total_generated_inserted_nodes),
        "source_removed_edge_count": int(total_removed_edges),
        "source_removed_internal_edge_count": int(total_removed_internal_edges),
        "source_removed_boundary_edge_count": int(total_removed_boundary_edges),
        "generated_inserted_edge_count": int(total_inserted_edges),
        "edge_delta_generated_minus_removed": int(total_inserted_edges - total_removed_edges),
        "expected_hybrid_edge_count": int(expected_hybrid_edges),
        "hybrid_edge_count_matches_accounting": bool(expected_hybrid_edges == hybrid_edges),
        "removed_edges_per_removed_node": float(total_removed_edges / total_source_removed_nodes),
        "inserted_edges_per_inserted_node": float(total_inserted_edges / total_generated_inserted_nodes),
        "source_removed_label_pairs_top20": top(removed_label_pairs, 20),
        "generated_label_pairs_top20": top(inserted_label_pairs, 20),
        "generated_edge_role_hist": dict(inserted_roles),
    }
    return {"summary": summary, "partitions": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit edge-count changes in scaffold replacement.")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--replacement-root", required=True)
    parser.add_argument(
        "--replacement-pattern",
        default="p{partition_id}/free_run/attempts/attempt_0000/decoded_graph.pt",
    )
    parser.add_argument("--hybrid-graph", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    report = audit(
        Path(args.manifest),
        Path(args.replacement_root),
        str(args.replacement_pattern),
        Path(args.hybrid_graph),
    )
    write_json(Path(args.out_json), report)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
