#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import torch

BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_ROOT = Path("/path/to/ELDA")
for path in (BASE / "scripts", AUTOGRAPH_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from sourcenet_v61_oracle_schema import decode_v61, serialize_v61, tokenize_v61_payload  # noqa: E402
from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    parse_liberty_pin_specs,
    run_yosys_flow,
)
from tools.export_v2_pin_slot_strict import build_strict_records, emit_strict  # noqa: E402
from tools.v5_source_net_common import build_v5_tokenizer, iter_partition_paths  # noqa: E402
from tools.validate_exported_netlist_structure import validate_verilog  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def distribution(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values) if values else None,
        "over_8192": sum(value > 8192 for value in values),
        "over_12288": sum(value > 12288 for value in values),
        "over_16384": sum(value > 16384 for value in values),
    }


def topology_audit(payload: dict) -> dict:
    graph = nx.DiGraph()
    graph.add_nodes_from(cell["cell_id"] for cell in payload["cells"])
    source_by_id = {source["source_id"]: source for source in payload["sources"]}
    self_drive = 0
    forward_violations = 0
    edges = []
    for demand in payload["demands"]:
        source = source_by_id[demand["source_id"]]
        source_cell = source.get("source_cell_id")
        load_cell = demand["load_cell_id"]
        if not source_cell:
            continue
        if source_cell == load_cell:
            self_drive += 1
        source_dense = int(source_cell.rsplit("_", 1)[-1])
        load_dense = int(load_cell.rsplit("_", 1)[-1])
        if source_dense >= load_dense:
            forward_violations += 1
        graph.add_edge(source_cell, load_cell)
        edges.append((source_cell, load_cell))
    cyclic_components = [
        component for component in nx.strongly_connected_components(graph)
        if len(component) > 1 or any(graph.has_edge(node, node) for node in component)
    ]
    cyclic_nodes = set().union(*cyclic_components) if cyclic_components else set()
    cyclic_edges = sum(src in cyclic_nodes and dst in cyclic_nodes for src, dst in edges)
    return {
        "cycle_detected": bool(cyclic_components),
        "cyclic_scc_count": len(cyclic_components),
        "self_drive_count": self_drive,
        "forward_dependency_violation_count": forward_violations,
        "cell_output_to_ancestor_input_count": cyclic_edges,
    }


def tied_input_audit(payload: dict) -> dict:
    cell_type = {cell["cell_id"]: cell["cell_type"] for cell in payload["cells"]}
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for demand in payload["demands"]:
        grouped[(demand["load_cell_id"], demand["source_id"])].append(demand["load_pin"])
    tied_groups = {
        key: sorted(pins)
        for key, pins in grouped.items()
        if len(pins) > 1
    }
    by_cell_type: Counter = Counter()
    by_pin_pair: Counter = Counter()
    tied_input_count = 0
    for (cell_id, _source_id), pins in tied_groups.items():
        by_cell_type[cell_type[cell_id]] += 1
        tied_input_count += len(pins) - 1
        for left_index, left in enumerate(pins):
            for right in pins[left_index + 1:]:
                by_pin_pair[f"{left}|{right}"] += 1
    return {
        "real_same_cell_same_net_input_count": tied_input_count,
        "real_tied_input_cell_count": len({key[0] for key in tied_groups}),
        "by_cell_type": dict(by_cell_type),
        "by_pin_pair": dict(by_pin_pair),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Source-Net V6.1 oracle schema roundtrip gate.")
    parser.add_argument("--v5-root", default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW")
    parser.add_argument("--split", default="test")
    parser.add_argument("--sample-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-yosys", action="store_true")
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    parser.add_argument("--source-clean-manifest", default="")
    parser.add_argument("--source-clean-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = Path(args.v5_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer, _meta = build_v5_tokenizer(root, max_length=12288)
    label_to_cell = dict(tokenizer.label_to_cell)
    cell_to_label = {cell: int(label) for label, cell in label_to_cell.items()}
    liberty_path = default_nangate45_liberty()
    liberty = parse_liberty_pin_specs(liberty_path)

    source_clean_index = {}
    if args.source_clean_manifest:
        with Path(args.source_clean_manifest).open(newline="", encoding="utf-8") as handle:
            source_clean_index = {
                row["path"]: row for row in csv.DictReader(handle)
            }
    if args.source_clean_only and not source_clean_index:
        raise ValueError("--source-clean-only requires --source-clean-manifest")
    paths = list(iter_partition_paths(root, split=args.split))
    if args.source_clean_only:
        paths = [
            path for path in paths
            if source_clean_index.get(str(path), {}).get("source_clean") == "True"
        ]
    random.Random(args.seed).shuffle(paths)
    paths = paths[: args.sample_count]
    rows = []

    for index, graph_path in enumerate(paths):
        attempt = out / f"sample_{index:04d}"
        report_path = attempt / "v61_oracle_report.json"
        if report_path.exists() and not args.force:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            cached_row = dict(report["row"])
            eligibility = source_clean_index.get(cached_row["source_path"])
            cached_row["source_clean"] = (
                eligibility.get("source_clean") == "True" if eligibility else None
            )
            cached_row["source_invalid_reasons"] = (
                eligibility.get("invalid_reasons", "") if eligibility else ""
            )
            rows.append(cached_row)
            continue
        attempt.mkdir(parents=True, exist_ok=True)
        graph = torch.load(graph_path, map_location="cpu", weights_only=False)
        payload = serialize_v61(
            graph,
            net_id=int(tokenizer.net_id),
            boundary_stub_id=int(tokenizer.boundary_stub_id),
            label_to_cell=label_to_cell,
            pin_specs=tokenizer.pin_specs,
            chunk_size=args.chunk_size,
        )
        v5_length = int(tokenizer.tokenize(graph).numel())
        v61_tokens = tokenize_v61_payload(payload)
        v61_length = len(v61_tokens)
        topology = topology_audit(payload)
        tied_inputs = tied_input_audit(payload)
        source_net_load_record_count = sum(
            len(source_net["chunks"]) for source_net in payload["source_nets"]
        )
        max_chunk_count = max(
            (len(source_net["chunks"]) for source_net in payload["source_nets"]),
            default=0,
        )
        max_source_fanout = max(
            (int(source["used_fanout"]) for source in payload["sources"]),
            default=0,
        )
        decoded = decode_v61(
            payload,
            net_id=int(tokenizer.net_id),
            boundary_stub_id=int(tokenizer.boundary_stub_id),
            cell_to_label=cell_to_label,
        )
        torch.save(decoded, attempt / "decoded_v61.pt")
        write_json(attempt / "serialized_v61.json", payload)

        records, drivers, loads, strict_summary, multi = build_strict_records(
            decoded,
            net_id=int(tokenizer.net_id),
            boundary_stub_id=int(tokenizer.boundary_stub_id),
            label_to_cell=label_to_cell,
            liberty=liberty,
            multidriver_policy="error",
        )
        invariants = payload["invariants"]
        schema_checks = {
            "source_net_full_load_coverage": bool(invariants["source_net_full_load_coverage"]),
            "source_net_non_emitted_demand_zero": int(invariants["source_net_non_emitted_demand_count"]) == 0,
            "source_net_duplicate_demand_zero": int(invariants["source_net_duplicate_demand_count"]) == 0,
            "fanout_budget_violation_zero": int(invariants["fanout_budget_violation_count"]) == 0,
            "pin_slot_complete": len(invariants["missing_required_pin_slots"]) == 0,
            "duplicate_required_slot_zero": int(invariants["duplicate_required_slot_count"]) == 0,
            "duplicate_driver_endpoint_zero": int(invariants["duplicate_driver_endpoint_count"]) == 0,
            "strict_missing_required_input_zero": int(strict_summary.get("strict_missing_required_input_pins", 0)) == 0,
            "strict_missing_required_output_zero": int(strict_summary.get("strict_missing_min_output_count", 0)) == 0,
            "strict_multi_driver_zero": not multi,
            "synthetic_split_zero": int(strict_summary.get("deterministic_split_count", 0)) == 0,
        }

        verilog = attempt / "candidate.verify_only.v"
        emit_strict(
            records,
            drivers,
            loads,
            output_path=verilog,
            module_name=f"v61_oracle_{index:04d}",
            liberty=liberty,
            multidriver_policy="error",
        )
        structural = validate_verilog(
            verilog,
            module_name=f"v61_oracle_{index:04d}",
            liberty_path=liberty_path,
            generated_gate_count=len(records),
        )
        same_net_reuse = int(structural.get("same_net_reused_within_cell_count", 0))
        verify_only_export_pass = bool(
            all(schema_checks.values())
            and not structural.get("hard_failure", False)
            and same_net_reuse == 0
        )
        strict_pass = bool(all(schema_checks.values()) and not structural.get("hard_failure", False))
        yosys = {
            "skipped": True,
            "yosys_read_verilog_pass": False,
            "yosys_check_pass": False,
            "yosys_synth_pass": False,
        }
        if args.run_yosys and strict_pass:
            yosys = run_yosys_flow(
                verilog_path=verilog,
                module_name=f"v61_oracle_{index:04d}",
                output_dir=attempt,
                liberty_path=liberty_path,
                yosys_bin=args.yosys_bin,
            )
            yosys["skipped"] = False
        yosys_valid = bool(
            args.run_yosys
            and yosys.get("yosys_read_verilog_pass", False)
            and yosys.get("yosys_check_pass", False)
            and yosys.get("yosys_synth_pass", False)
        )
        failure_reasons = [key for key, passed in schema_checks.items() if not passed]
        if same_net_reuse:
            failure_reasons.append("same_net_reused_within_cell_nonzero")
        if structural.get("hard_failure", False):
            failure_reasons.extend(structural.get("hard_failure_reasons", []))

        row = {
            "sample": index,
            "source_path": str(graph_path),
            "cell_count": len(payload["cells"]),
            "demand_count": len(payload["demands"]),
            "source_count": len(payload["sources"]),
            "boundary_source_identity_count": invariants["boundary_source_identity_count"],
            "source_net_non_emitted_demand_count": invariants["source_net_non_emitted_demand_count"],
            "source_net_duplicate_demand_count": invariants["source_net_duplicate_demand_count"],
            "pin_slot_complete": schema_checks["pin_slot_complete"],
            "same_net_reused_within_cell_count": same_net_reuse,
            "verify_only_export_pass": verify_only_export_pass,
            "strict_pass": strict_pass,
            "yosys_valid": yosys_valid,
            "failure_reasons": ";".join(failure_reasons),
            "v5_sequence_length": v5_length,
            "v61_sequence_length": v61_length,
            "v61_to_v5_length_ratio": v61_length / v5_length if v5_length else None,
            "max_chunk_count": max_chunk_count,
            "max_source_fanout": max_source_fanout,
            "source_net_load_record_count": source_net_load_record_count,
            "cycle_detected": topology["cycle_detected"],
            "self_drive_count": topology["self_drive_count"],
            "forward_dependency_violation_count": topology["forward_dependency_violation_count"],
            "cell_output_to_ancestor_input_count": topology["cell_output_to_ancestor_input_count"],
            "real_same_cell_same_net_input_count": tied_inputs["real_same_cell_same_net_input_count"],
            "real_tied_input_cell_count": tied_inputs["real_tied_input_cell_count"],
            "source_clean": (
                source_clean_index.get(str(graph_path), {}).get("source_clean") == "True"
                if str(graph_path) in source_clean_index else None
            ),
            "source_invalid_reasons": source_clean_index.get(str(graph_path), {}).get("invalid_reasons", ""),
        }
        report = {
            "schema_version": payload["schema_version"],
            "source_path": str(graph_path),
            "schema_checks": schema_checks,
            "invariants": invariants,
            "strict_summary": strict_summary,
            "structural": structural,
            "verify_only_export_pass": verify_only_export_pass,
            "strict_pass": strict_pass,
            "yosys": yosys,
            "yosys_valid": yosys_valid,
            "failure_reasons": failure_reasons,
            "sequence_metrics": {
                "v5_sequence_length": v5_length,
                "v61_sequence_length": v61_length,
                "v61_to_v5_length_ratio": row["v61_to_v5_length_ratio"],
                "max_chunk_count": max_chunk_count,
                "max_source_fanout": max_source_fanout,
                "source_net_load_record_count": source_net_load_record_count,
            },
            "topology_audit": topology,
            "tied_input_audit": tied_inputs,
            "row": row,
        }
        write_json(report_path, report)
        rows.append(row)

    with (out / "v61_oracle_samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["sample"])
        writer.writeheader()
        writer.writerows(rows)

    count = len(rows)
    failures = Counter(
        reason
        for row in rows
        for reason in str(row["failure_reasons"]).split(";")
        if reason
    )
    budget_hist: Counter = Counter()
    tied_cell_hist: Counter = Counter()
    tied_pin_hist: Counter = Counter()
    for sample_dir in sorted(out.glob("sample_*")):
        payload_path = sample_dir / "serialized_v61.json"
        report_path = sample_dir / "v61_oracle_report.json"
        if not payload_path.exists() or not report_path.exists():
            continue
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for source in payload["sources"]:
            budget_hist[f"{source['source_kind']}:{source['fanout_bucket']}"] += 1
        tied_cell_hist.update(report.get("tied_input_audit", {}).get("by_cell_type", {}))
        tied_pin_hist.update(report.get("tied_input_audit", {}).get("by_pin_pair", {}))
    v5_lengths = [float(row["v5_sequence_length"]) for row in rows]
    v61_lengths = [float(row["v61_sequence_length"]) for row in rows]
    length_ratios = [float(row["v61_to_v5_length_ratio"]) for row in rows]
    summary = {
        "schema_version": "source_net_v6_1_full_load_per_source_budget_pin_slot_v1",
        "sample_count": count,
        "source_net_full_load_coverage_count": sum(row["source_net_non_emitted_demand_count"] == 0 and row["source_net_duplicate_demand_count"] == 0 for row in rows),
        "pin_slot_complete_count": sum(bool(row["pin_slot_complete"]) for row in rows),
        "same_net_reuse_zero_count": sum(int(row["same_net_reused_within_cell_count"]) == 0 for row in rows),
        "verify_only_export_pass_count": sum(bool(row["verify_only_export_pass"]) for row in rows),
        "strict_pass_count": sum(bool(row["strict_pass"]) for row in rows),
        "yosys_valid_count": sum(bool(row["yosys_valid"]) for row in rows),
        "failure_counts": dict(failures),
        "training_gate": "GO" if count and all(bool(row["verify_only_export_pass"]) and (bool(row["yosys_valid"]) if args.run_yosys else True) for row in rows) else "NO_GO",
        "run_yosys": bool(args.run_yosys),
        "chunk_size": int(args.chunk_size),
        "reference_split": args.split,
        "reference_seed": int(args.seed),
        "all_reference": {
            "count": count,
            "verify_only_export_pass_count": sum(bool(row["verify_only_export_pass"]) for row in rows),
            "strict_pass_count": sum(bool(row["strict_pass"]) for row in rows),
            "yosys_valid_count": sum(bool(row["yosys_valid"]) for row in rows),
        },
        "source_clean_reference": {
            "count": sum(row.get("source_clean") is True for row in rows),
            "verify_only_export_pass_count": sum(
                row.get("source_clean") is True and bool(row["verify_only_export_pass"]) for row in rows
            ),
            "strict_pass_count": sum(
                row.get("source_clean") is True and bool(row["strict_pass"]) for row in rows
            ),
            "yosys_valid_count": sum(
                row.get("source_clean") is True and bool(row["yosys_valid"]) for row in rows
            ),
        },
        "source_invalid_reference": {
            "count": sum(row.get("source_clean") is False for row in rows),
            "reason_counts": dict(Counter(
                reason
                for row in rows if row.get("source_clean") is False
                for reason in str(row.get("source_invalid_reasons", "")).split(";")
                if reason
            )),
        },
        "sequence_length": {
            "v5": distribution(v5_lengths),
            "v61": distribution(v61_lengths),
            "v61_to_v5_ratio": distribution(length_ratios),
        },
        "max_chunk_count": max((int(row["max_chunk_count"]) for row in rows), default=0),
        "max_source_fanout": max((int(row["max_source_fanout"]) for row in rows), default=0),
        "boundary_source_identity_count": distribution([
            float(row["boundary_source_identity_count"]) for row in rows
        ]),
        "source_net_load_record_count": distribution([
            float(row["source_net_load_record_count"]) for row in rows
        ]),
        "demand_count": distribution([float(row["demand_count"]) for row in rows]),
        "source_count": distribution([float(row["source_count"]) for row in rows]),
        "per_source_budget_histogram": dict(budget_hist),
        "topology_audit": {
            "cycle_detected_count": sum(bool(row["cycle_detected"]) for row in rows),
            "self_drive_count": sum(int(row["self_drive_count"]) for row in rows),
            "forward_dependency_violation_count": sum(int(row["forward_dependency_violation_count"]) for row in rows),
            "cell_output_to_ancestor_input_count": sum(int(row["cell_output_to_ancestor_input_count"]) for row in rows),
        },
        "tied_input_audit": {
            "real_same_cell_same_net_input_count": sum(int(row["real_same_cell_same_net_input_count"]) for row in rows),
            "real_tied_input_cell_count": sum(int(row["real_tied_input_cell_count"]) for row in rows),
            "by_cell_type": dict(tied_cell_hist),
            "by_pin_pair": dict(tied_pin_hist),
        },
    }
    write_json(out / "v61_oracle_roundtrip_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
