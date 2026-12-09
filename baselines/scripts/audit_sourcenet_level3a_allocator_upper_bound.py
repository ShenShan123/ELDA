#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import networkx as nx


BUCKET_CAPACITY = {
    "FANOUT_0": 0,
    "FANOUT_1": 1,
    "FANOUT_2_4": 4,
    "FANOUT_5_8": 8,
    "FANOUT_9_16": 16,
}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def distribution(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean": mean(values) if values else None,
        "median": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def section(tokens: list[str], begin: str, end: str) -> list[str]:
    try:
        start = tokens.index(begin) + 1
        stop = tokens.index(end, start)
    except ValueError:
        return []
    return tokens[start:stop]


def records(tokens: list[str], begin: str, end: str) -> list[list[str]]:
    out = []
    cursor = 0
    while cursor < len(tokens):
        try:
            start = tokens.index(begin, cursor)
            stop = tokens.index(end, start + 1)
        except ValueError:
            break
        out.append(tokens[start:stop + 1])
        cursor = stop + 1
    return out


def value(record: list[str], key: str, default: str = "") -> str:
    try:
        return str(record[record.index(key) + 1])
    except (ValueError, IndexError):
        return default


def parse_attempt(attempt_dir: Path) -> dict:
    tokens = [
        line.strip()
        for line in (attempt_dir / "raw_generated_sequence.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    demand_body = section(tokens, "DEMAND_SECTION_BEGIN", "DEMAND_SECTION_END")
    sink_body = section(tokens, "SINK_DEMAND_SECTION_BEGIN", "SINK_DEMAND_SECTION_END")
    source_net_body = section(tokens, "SOURCE_NET_SECTION_BEGIN", "SOURCE_NET_SECTION_END")
    budget_body = section(tokens, "SOURCE_BUDGET_SECTION_BEGIN", "SOURCE_BUDGET_SECTION_END")

    demands = {}
    for record in records(demand_body, "DEMAND_BEGIN", "DEMAND_END"):
        demand_id = value(record, "DEMAND_ID")
        if not demand_id:
            continue
        demands[demand_id] = {
            "demand_id": demand_id,
            "load_cell": value(record, "LOAD_CELL"),
            "load_pin": value(record, "LOAD_PIN"),
        }

    sink_assignments = []
    sources = {}
    observed_fanout: Counter = Counter()
    for record in records(sink_body, "DEMAND_BEGIN", "DEMAND_END"):
        demand_id = value(record, "DEMAND_ID")
        source_kind = value(record, "SOURCE_KIND")
        source_cell = value(record, "SOURCE_CELL")
        source_pin = value(record, "SOURCE_PIN")
        fanout_bucket = value(record, "SOURCE_FINAL_FANOUT_BUCKET")
        source_id = f"{source_kind}:{source_cell}:{source_pin}"
        assignment = {
            "demand_id": demand_id,
            "load_cell": value(record, "LOAD_CELL"),
            "load_pin": value(record, "LOAD_PIN"),
            "source_id": source_id,
            "source_kind": source_kind,
            "source_cell": source_cell,
            "source_pin": source_pin,
            "fanout_bucket": fanout_bucket,
        }
        sink_assignments.append(assignment)
        observed_fanout[source_id] += 1
        sources.setdefault(source_id, {
            "source_id": source_id,
            "source_kind": source_kind,
            "source_cell": source_cell,
            "source_pin": source_pin,
            "fanout_bucket": fanout_bucket,
        })

    for source_id, source in sources.items():
        bucket = source["fanout_bucket"]
        source["observed_fanout"] = int(observed_fanout[source_id])
        source["capacity"] = int(
            observed_fanout[source_id]
            if bucket == "FANOUT_17_PLUS"
            else BUCKET_CAPACITY.get(bucket, observed_fanout[source_id])
        )

    emitted_demands = []
    for record in records(source_net_body, "SOURCE_NET_BEGIN", "SOURCE_NET_END"):
        cursor = 0
        while cursor < len(record):
            if record[cursor] == "DEMAND_ID" and cursor + 1 < len(record):
                emitted_demands.append(record[cursor + 1])
                cursor += 2
            else:
                cursor += 1

    budget_schema = {
        "raw_tokens": budget_body,
        "per_source_identity_present": False,
        "per_source_max_fanout_present": False,
        "aggregate_only": True,
    }
    return {
        "demands": demands,
        "sink_assignments": sink_assignments,
        "sources": sources,
        "source_net_emitted_demands": emitted_demands,
        "source_budget_schema": budget_schema,
    }


def source_cell_gate(source: dict) -> str:
    cell = str(source.get("source_cell", ""))
    if cell.startswith("SRC_"):
        return "GATE_" + cell.split("_", 1)[1]
    return ""


def allocate(parsed: dict) -> dict:
    demands = parsed["demands"]
    sources = parsed["sources"]
    graph = nx.DiGraph()
    graph.add_node("__SOURCE__")
    graph.add_node("__SINK__")

    for source_id, source in sources.items():
        sid = f"S::{source_id}"
        graph.add_edge("__SOURCE__", sid, capacity=int(source["capacity"]))
        driving_gate = source_cell_gate(source)
        load_cells = {
            demand["load_cell"]
            for demand in demands.values()
            if demand["load_cell"] and demand["load_cell"] != driving_gate
        }
        for load_cell in load_cells:
            pair = f"SC::{source_id}::{load_cell}"
            graph.add_edge(sid, pair, capacity=1)
            for demand in demands.values():
                if demand["load_cell"] == load_cell:
                    graph.add_edge(pair, f"D::{demand['demand_id']}", capacity=1)

    for demand_id in demands:
        graph.add_edge(f"D::{demand_id}", "__SINK__", capacity=1)

    flow_value, flow = nx.maximum_flow(graph, "__SOURCE__", "__SINK__")
    assignments = []
    source_used: Counter = Counter()
    source_cell_used: Counter = Counter()
    for source_id, source in sources.items():
        sid = f"S::{source_id}"
        for pair, pair_flow in flow.get(sid, {}).items():
            if not pair.startswith("SC::") or pair_flow <= 0:
                continue
            for demand_node, assigned in flow.get(pair, {}).items():
                if assigned <= 0 or not demand_node.startswith("D::"):
                    continue
                demand_id = demand_node[3:]
                demand = demands[demand_id]
                assignments.append({
                    "source_id": source_id,
                    "source_kind": source["source_kind"],
                    "source_cell": source["source_cell"],
                    "source_pin": source["source_pin"],
                    "demand_id": demand_id,
                    "load_cell": demand["load_cell"],
                    "load_pin": demand["load_pin"],
                })
                source_used[source_id] += 1
                source_cell_used[(source_id, demand["load_cell"])] += 1

    assigned_ids = {assignment["demand_id"] for assignment in assignments}
    duplicate_demand_count = len(assignments) - len(assigned_ids)
    same_cell_net_reuse_count = sum(max(0, count - 1) for count in source_cell_used.values())
    fanout_budget_violations = sum(
        int(source_used[source_id] > int(source["capacity"]))
        for source_id, source in sources.items()
    )
    full = int(flow_value) == len(demands)
    return {
        "required_demand_count": len(demands),
        "allocated_demand_count": int(flow_value),
        "unallocated_demand_count": len(demands) - int(flow_value),
        "allocation_success": full,
        "assignments": sorted(assignments, key=lambda row: row["demand_id"]),
        "unallocated_demand_ids": sorted(set(demands) - assigned_ids),
        "duplicate_demand_count": duplicate_demand_count,
        "same_cell_net_reuse_count": same_cell_net_reuse_count,
        "same_cell_net_reuse_zero": same_cell_net_reuse_count == 0,
        "fanout_budget_violation_count": fanout_budget_violations,
        "source_net_full_load_coverage": full and duplicate_demand_count == 0,
        "source_usage": {
            source_id: {
                **source,
                "allocated_fanout": int(source_used[source_id]),
                "remaining_fanout": int(source["capacity"]) - int(source_used[source_id]),
            }
            for source_id, source in sources.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Level-3A demand-source allocator upper-bound audit.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out = Path(args.output_dir) if args.output_dir else run_dir / "level3a_allocator_upper_bound"
    out.mkdir(parents=True, exist_ok=True)
    attempts = sorted((run_dir / "attempts").glob("attempt_*"))
    if args.limit > 0:
        attempts = attempts[: args.limit]

    rows = []
    source_kind_budget_hist: Counter = Counter()
    for attempt_dir in attempts:
        attempt_out = out / attempt_dir.name
        report_path = attempt_out / "level3a_allocator_report.json"
        if report_path.exists() and not args.force:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        else:
            parsed = parse_attempt(attempt_dir)
            allocation = allocate(parsed)
            original_emitted = set(parsed["source_net_emitted_demands"])
            demand_ids = set(parsed["demands"])
            boundary_count = sum(
                source["source_kind"] == "BOUNDARY_SOURCE"
                for source in parsed["sources"].values()
            )
            for source in parsed["sources"].values():
                source_kind_budget_hist[(source["source_kind"], source["fanout_bucket"])] += 1
            report = {
                "attempt": attempt_dir.name,
                "input_representation": {
                    "demand_count": len(parsed["demands"]),
                    "sink_demand_assignment_count": len(parsed["sink_assignments"]),
                    "available_source_identity_count": len(parsed["sources"]),
                    "boundary_source_identity_count": boundary_count,
                    "source_budget_schema": parsed["source_budget_schema"],
                    "original_source_net_emitted_demand_count": len(original_emitted),
                    "original_source_net_non_emitted_demand_count": len(demand_ids - original_emitted),
                    "original_source_net_full_load_coverage": demand_ids == original_emitted,
                },
                "allocator_contract": {
                    "model_unchanged": True,
                    "uses_only_existing_generated_representation": True,
                    "same_source_to_multiple_pins_of_one_cell_allowed": False,
                    "source_fanout_budget_enforced": True,
                    "cell_self_drive_allowed": False,
                    "fanout_17_plus_capacity": "observed complete SINK_DEMAND load count",
                    "other_bucket_capacity": "bucket upper bound",
                    "acyclicity_enforced": False,
                },
                **allocation,
            }
            report["repair_free_input_pass"] = bool(
                report["allocation_success"]
                and report["same_cell_net_reuse_zero"]
                and report["duplicate_demand_count"] == 0
                and report["fanout_budget_violation_count"] == 0
                and report["source_net_full_load_coverage"]
            )
            write_json(attempt_out / "source_assignment_ledger.json", {
                "assignment_count": len(report["assignments"]),
                "assignments": report["assignments"],
                "unallocated_demand_ids": report["unallocated_demand_ids"],
            })
            write_json(attempt_out / "fanout_budget_ledger.json", report["source_usage"])
            report.pop("assignments")
            report.pop("source_usage")
            write_json(report_path, report)

        rows.append({
            "attempt": attempt_dir.name,
            "required_demand_count": report["required_demand_count"],
            "allocated_demand_count": report["allocated_demand_count"],
            "unallocated_demand_count": report["unallocated_demand_count"],
            "allocation_success": report["allocation_success"],
            "same_cell_net_reuse_zero": report["same_cell_net_reuse_zero"],
            "source_net_full_load_coverage": report["source_net_full_load_coverage"],
            "fanout_budget_violation_count": report["fanout_budget_violation_count"],
            "repair_free_input_pass": report["repair_free_input_pass"],
            "available_source_identity_count": report["input_representation"]["available_source_identity_count"],
            "boundary_source_identity_count": report["input_representation"]["boundary_source_identity_count"],
            "original_source_net_non_emitted_demand_count": report["input_representation"]["original_source_net_non_emitted_demand_count"],
        })

    with (out / "level3a_attempt_quality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["attempt"])
        writer.writeheader()
        writer.writerows(rows)

    count = len(rows)
    summary = {
        "audit": "Level-3A constrained demand-source allocator upper bound",
        "attempt_count": count,
        "allocation_success_count": sum(bool(row["allocation_success"]) for row in rows),
        "same_cell_net_reuse_zero_count": sum(bool(row["same_cell_net_reuse_zero"]) for row in rows),
        "source_net_full_load_coverage_count": sum(bool(row["source_net_full_load_coverage"]) for row in rows),
        "fanout_budget_violation_attempt_count": sum(row["fanout_budget_violation_count"] > 0 for row in rows),
        "repair_free_input_pass_count": sum(bool(row["repair_free_input_pass"]) for row in rows),
        "rates": {
            "allocation_success_rate": sum(bool(row["allocation_success"]) for row in rows) / count if count else None,
            "repair_free_input_pass_rate": sum(bool(row["repair_free_input_pass"]) for row in rows) / count if count else None,
        },
        "distributions": {
            key: distribution([float(row[key]) for row in rows])
            for key in (
                "required_demand_count",
                "allocated_demand_count",
                "unallocated_demand_count",
                "available_source_identity_count",
                "boundary_source_identity_count",
                "original_source_net_non_emitted_demand_count",
            )
        },
        "source_kind_fanout_budget_histogram": {
            kind: {
                bucket: int(source_kind_budget_hist[(kind, bucket)])
                for bucket in sorted({key[1] for key in source_kind_budget_hist if key[0] == kind})
            }
            for kind in sorted({key[0] for key in source_kind_budget_hist})
        },
        "representation_findings": {
            "source_budget_is_aggregate_only": True,
            "per_source_budget_absent": True,
            "boundary_source_identity_is_generic": True,
            "diagnostic_scope": "input-topology feasibility upper bound; does not enforce DAG/functional equivalence",
        },
    }
    write_json(out / "level3a_quality_breakdown.json", summary)
    lines = [
        "# Level-3A Constrained Allocator Upper Bound",
        "",
        f"- Attempts: `{count}`",
        f"- Allocation success: `{summary['allocation_success_count']}/{count}`",
        f"- Same-cell net reuse zero: `{summary['same_cell_net_reuse_zero_count']}/{count}`",
        f"- Full-load coverage after allocation: `{summary['source_net_full_load_coverage_count']}/{count}`",
        f"- Fanout budget violation attempts: `{summary['fanout_budget_violation_attempt_count']}/{count}`",
        f"- Repair-free input pass: `{summary['repair_free_input_pass_count']}/{count}`",
        "",
        "This is an upper-bound diagnostic using only existing generated identities and budget buckets.",
        "It does not claim acyclic or functionally equivalent netlists.",
        "",
    ]
    (out / "level3a_quality_breakdown.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
