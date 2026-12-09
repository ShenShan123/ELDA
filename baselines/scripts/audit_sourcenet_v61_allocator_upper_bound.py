#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import networkx as nx


def allocate(payload: dict) -> dict:
    demands = {row["demand_id"]: row for row in payload["demands"]}
    sources = {row["source_id"]: row for row in payload["sources"]}
    graph = nx.DiGraph()
    graph.add_nodes_from(["__SOURCE__", "__SINK__"])

    for source_id, source in sources.items():
        source_node = f"S::{source_id}"
        graph.add_edge("__SOURCE__", source_node, capacity=int(source["max_fanout"]))
        load_cells = {
            demand["load_cell_id"]
            for demand in demands.values()
            if demand["load_cell_id"] != source.get("source_cell_id")
        }
        for load_cell in load_cells:
            pair_node = f"SC::{source_id}::{load_cell}"
            graph.add_edge(source_node, pair_node, capacity=1)
            for demand in demands.values():
                if demand["load_cell_id"] == load_cell:
                    graph.add_edge(pair_node, f"D::{demand['demand_id']}", capacity=1)
    for demand_id in demands:
        graph.add_edge(f"D::{demand_id}", "__SINK__", capacity=1)

    flow_value, flow = nx.maximum_flow(graph, "__SOURCE__", "__SINK__")
    assigned = []
    source_usage = {}
    same_cell_pairs = set()
    for source_id, source in sources.items():
        source_node = f"S::{source_id}"
        used = 0
        for pair_node, pair_flow in flow.get(source_node, {}).items():
            if pair_flow <= 0:
                continue
            for demand_node, demand_flow in flow.get(pair_node, {}).items():
                if demand_flow <= 0:
                    continue
                demand_id = demand_node[3:]
                demand = demands[demand_id]
                assigned.append({
                    "source_id": source_id,
                    "demand_id": demand_id,
                    "load_cell_id": demand["load_cell_id"],
                    "load_pin": demand["load_pin"],
                })
                used += 1
                same_cell_pairs.add((source_id, demand["load_cell_id"]))
        source_usage[source_id] = {
            "max_fanout": int(source["max_fanout"]),
            "allocated_fanout": used,
            "remaining_fanout": int(source["max_fanout"]) - used,
        }

    assigned_ids = {row["demand_id"] for row in assigned}
    success = int(flow_value) == len(demands)
    return {
        "required_demand_count": len(demands),
        "allocated_demand_count": int(flow_value),
        "unallocated_demand_count": len(demands) - int(flow_value),
        "allocation_success": success,
        "same_cell_net_reuse_count": len(assigned) - len(same_cell_pairs),
        "fanout_budget_violation_count": sum(
            row["allocated_fanout"] > row["max_fanout"] for row in source_usage.values()
        ),
        "duplicate_demand_count": len(assigned) - len(assigned_ids),
        "unallocated_demand_ids": sorted(set(demands) - assigned_ids),
        "assignments": sorted(assigned, key=lambda row: row["demand_id"]),
        "source_usage": source_usage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent V6.1 allocator upper-bound audit.")
    parser.add_argument("--oracle-dir", required=True)
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()
    oracle_dir = Path(args.oracle_dir)
    out = Path(args.out_dir) if args.out_dir else oracle_dir / "allocator_upper_bound"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for sample_dir in sorted(oracle_dir.glob("sample_*")):
        payload_path = sample_dir / "serialized_v61.json"
        if not payload_path.exists():
            continue
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        result = allocate(payload)
        report = {
            "sample": sample_dir.name,
            "schema_path": str(payload_path),
            "original_assignments_removed_before_allocation": True,
            "acyclicity_enforced": False,
            **result,
        }
        sample_out = out / sample_dir.name
        sample_out.mkdir(parents=True, exist_ok=True)
        assignments = report.pop("assignments")
        source_usage = report.pop("source_usage")
        (sample_out / "allocator_report.json").write_text(json.dumps(report, indent=2) + "\n")
        (sample_out / "source_assignment_ledger.json").write_text(json.dumps(assignments, indent=2) + "\n")
        (sample_out / "fanout_budget_ledger.json").write_text(json.dumps(source_usage, indent=2) + "\n")
        rows.append(report)

    with (out / "v61_allocator_samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["sample"])
        writer.writeheader()
        writer.writerows(rows)
    count = len(rows)
    summary = {
        "attempt_count": count,
        "allocation_success_count": sum(bool(row["allocation_success"]) for row in rows),
        "same_cell_net_reuse_zero_count": sum(int(row["same_cell_net_reuse_count"]) == 0 for row in rows),
        "full_load_coverage_count": sum(int(row["unallocated_demand_count"]) == 0 for row in rows),
        "fanout_budget_violation_attempt_count": sum(int(row["fanout_budget_violation_count"]) > 0 for row in rows),
        "repair_free_input_pass_count": sum(
            bool(row["allocation_success"])
            and int(row["same_cell_net_reuse_count"]) == 0
            and int(row["fanout_budget_violation_count"]) == 0
            and int(row["duplicate_demand_count"]) == 0
            for row in rows
        ),
        "diagnostic_scope": "V6.1 identity/budget feasibility after removing oracle source assignments; DAG and functional equivalence not enforced",
    }
    (out / "v61_allocator_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
