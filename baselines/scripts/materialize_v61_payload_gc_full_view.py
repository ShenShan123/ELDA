#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data


ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
DEFAULT_ATTEMPTS = ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts"
DEFAULT_OUT = ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/gc_full_semantic_materialized"


def load_mapping(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    _, rhs = text.split("=", 1)
    raw = ast.literal_eval(rhs.strip())
    return {str(cell): int(label) for cell, label in raw.items()}


def source_net_demand_ids(source_net: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for chunk in source_net.get("chunks", []) or []:
        for demand_id in chunk.get("demand_ids", []) or []:
            out.append(str(demand_id))
    if not out and isinstance(source_net.get("demand_ids"), list):
        out.extend(str(x) for x in source_net["demand_ids"])
    return out


def materialize_payload(
    payload: dict[str, Any],
    *,
    cell_to_label: dict[str, int],
    net_label: int = -1,
    include_empty_cell_outputs: bool = True,
) -> tuple[Data, dict[str, Any]]:
    cells = list(payload.get("cells", []))
    demands = {str(row["demand_id"]): row for row in payload.get("demands", [])}
    sources = {str(row["source_id"]): row for row in payload.get("sources", [])}
    source_nets = list(payload.get("source_nets", []))

    labels: list[int] = []
    cell_node: dict[str, int] = {}
    for cell in cells:
        cell_id = str(cell["cell_id"])
        cell_type = str(cell["cell_type"])
        cell_node[cell_id] = len(labels)
        labels.append(int(cell_to_label.get(cell_type, 0)))

    demand_ids_by_source: dict[str, list[str]] = {}
    for source_net in source_nets:
        source_id = str(source_net["source_id"])
        demand_ids_by_source[source_id] = source_net_demand_ids(source_net)

    edges: set[tuple[int, int]] = set()
    source_node: dict[str, int] = {}
    skipped_empty_boundary_sources = 0
    skipped_empty_other_sources = 0
    source_kind_counter: Counter[str] = Counter()

    for source_id, source in sources.items():
        kind = str(source.get("source_kind", "UNKNOWN"))
        demand_ids = demand_ids_by_source.get(source_id, [])
        has_load = bool(demand_ids)
        has_driver = kind == "CELL_OUTPUT" and source.get("source_cell_id") in cell_node
        include = has_load or has_driver or (include_empty_cell_outputs and kind == "CELL_OUTPUT")
        if not include:
            if kind == "BOUNDARY_SOURCE":
                skipped_empty_boundary_sources += 1
            else:
                skipped_empty_other_sources += 1
            continue
        node = len(labels)
        source_node[source_id] = node
        labels.append(int(net_label))
        source_kind_counter[kind] += 1
        if has_driver:
            driver = cell_node[str(source["source_cell_id"])]
            edges.add((driver, node))
            edges.add((node, driver))

    missing_source_for_demand = 0
    unknown_demand = 0
    missing_load_cell = 0
    for source_net in source_nets:
        source_id = str(source_net["source_id"])
        if source_id not in source_node:
            if demand_ids_by_source.get(source_id):
                missing_source_for_demand += len(demand_ids_by_source[source_id])
            continue
        src_node = source_node[source_id]
        for demand_id in demand_ids_by_source.get(source_id, []):
            demand = demands.get(str(demand_id))
            if demand is None:
                unknown_demand += 1
                continue
            load_cell = str(demand["load_cell_id"])
            if load_cell not in cell_node:
                missing_load_cell += 1
                continue
            load = cell_node[load_cell]
            edges.add((src_node, load))
            edges.add((load, src_node))

    edge_index = (
        torch.tensor(sorted(edges), dtype=torch.long).t().contiguous()
        if edges
        else torch.empty((2, 0), dtype=torch.long)
    )
    graph = Data(
        x=torch.tensor(labels, dtype=torch.long).reshape(-1, 1),
        edge_index=edge_index,
        edge_attr=torch.zeros(edge_index.size(1), dtype=torch.long),
        num_nodes=len(labels),
    )
    graph.projection_view = "v61_payload_semantic_gc_full_bidirectional"
    graph.source_net_v61_schema_version = payload.get("schema_version", "")
    report = {
        "cell_count": len(cells),
        "demand_count": len(demands),
        "source_count": len(sources),
        "materialized_source_net_node_count": len(source_node),
        "node_count": int(graph.num_nodes),
        "edge_count": int(graph.edge_index.size(1)),
        "source_kind_counter": dict(source_kind_counter),
        "skipped_empty_boundary_sources": int(skipped_empty_boundary_sources),
        "skipped_empty_other_sources": int(skipped_empty_other_sources),
        "missing_source_for_demand": int(missing_source_for_demand),
        "unknown_demand": int(unknown_demand),
        "missing_load_cell": int(missing_load_cell),
        "include_empty_cell_outputs": bool(include_empty_cell_outputs),
    }
    return graph, report


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize V6.1 payloads to GC_FULL-style bidirectional incidence graphs.")
    parser.add_argument("--attempt-root", default=str(DEFAULT_ATTEMPTS))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--mapping", default=str(AUTOGRAPH / "mapping.txt"))
    parser.add_argument("--net-label", type=int, default=-1)
    parser.add_argument("--drop-empty-cell-outputs", action="store_true")
    args = parser.parse_args()

    attempt_root = Path(args.attempt_root)
    out = Path(args.out_dir)
    graph_dir = out / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    cell_to_label = load_mapping(Path(args.mapping))

    rows = []
    payloads = sorted(attempt_root.glob("attempt_*/payload.json"))
    for index, payload_path in enumerate(payloads):
        attempt = payload_path.parent.name
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        graph, report = materialize_payload(
            payload,
            cell_to_label=cell_to_label,
            net_label=int(args.net_label),
            include_empty_cell_outputs=not bool(args.drop_empty_cell_outputs),
        )
        graph_path = graph_dir / f"{attempt}.pt"
        torch.save(graph, graph_path)
        report.update({
            "attempt": attempt,
            "payload_path": str(payload_path),
            "graph_path": str(graph_path),
        })
        rows.append(report)
        if (index + 1) % 100 == 0 or index + 1 == len(payloads):
            print(f"[materialize] {index + 1}/{len(payloads)}", flush=True)

    summary = {
        "attempt_root": str(attempt_root),
        "graph_dir": str(graph_dir),
        "attempt_count": len(payloads),
        "materialized_count": len(rows),
        "totals": {
            key: int(sum(int(row.get(key, 0)) for row in rows))
            for key in [
                "cell_count",
                "demand_count",
                "source_count",
                "materialized_source_net_node_count",
                "node_count",
                "edge_count",
                "skipped_empty_boundary_sources",
                "skipped_empty_other_sources",
                "missing_source_for_demand",
                "unknown_demand",
                "missing_load_cell",
            ]
        },
        "means": {
            key: (sum(float(row.get(key, 0)) for row in rows) / len(rows) if rows else None)
            for key in ["node_count", "edge_count", "cell_count", "demand_count", "materialized_source_net_node_count"]
        },
    }
    write_json(out / "materialization_summary.json", {"summary": summary, "attempts": rows})
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
