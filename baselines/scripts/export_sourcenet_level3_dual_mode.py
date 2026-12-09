#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch

AUTOGRAPH_ROOT = Path("/path/to/ELDA")
if str(AUTOGRAPH_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTOGRAPH_ROOT))

from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    load_mapping,
    parse_liberty_pin_specs,
    run_yosys_flow,
)
from tools.export_v2_pin_slot_strict import build_strict_records, emit_strict  # noqa: E402
from tools.validate_exported_netlist_structure import validate_verilog  # noqa: E402


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def as_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def as_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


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


def read_sample_index(run_dir: Path) -> dict[int, dict]:
    path = run_dir / "source_net_v5_generated_smoke_samples.csv"
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {as_int(row.get("sample")): row for row in csv.DictReader(handle)}


def pin_slot_ledgers(records: list[dict]) -> tuple[list[dict], list[dict], dict]:
    pin_slots: list[dict] = []
    assignments: list[dict] = []
    duplicate_pin_slot_count = 0
    same_net_reused_cell_count = 0
    same_net_reused_pin_count = 0
    required_count = 0
    covered_count = 0

    for record in records:
        required_inputs = list(record.get("spec", {}).get("inputs", []))
        pin_to_net = dict(record.get("pin_to_net", {}))
        events_by_pin: dict[str, list[dict]] = defaultdict(list)
        for event in record.get("pin_events", []):
            if int(event.get("role", 0)) == 1:
                events_by_pin[str(event.get("pin"))].append(event)

        used_nets: Counter = Counter()
        for pin in required_inputs:
            events = events_by_pin.get(str(pin), [])
            net = pin_to_net.get(str(pin))
            covered = bool(net)
            required_count += 1
            covered_count += int(covered)
            duplicate_pin_slot_count += max(0, len(events) - 1)
            if net:
                used_nets[str(net)] += 1
                assignments.append({
                    "gate_id": int(record["gate_idx"]),
                    "cell_type": str(record["cell_name"]),
                    "pin": str(pin),
                    "source_net": str(net),
                })
            pin_slots.append({
                "gate_id": int(record["gate_idx"]),
                "cell_type": str(record["cell_name"]),
                "pin": str(pin),
                "covered": covered,
                "source_net": str(net or ""),
                "assignment_event_count": len(events),
            })
        repeated = {net: count for net, count in used_nets.items() if count > 1}
        if repeated:
            same_net_reused_cell_count += 1
            same_net_reused_pin_count += sum(count - 1 for count in repeated.values())

    return pin_slots, assignments, {
        "required_pin_slot_count": required_count,
        "covered_pin_slot_count": covered_count,
        "missing_pin_slot_count": required_count - covered_count,
        "duplicate_pin_slot_count": duplicate_pin_slot_count,
        "same_net_reused_within_cell_count": same_net_reused_cell_count,
        "same_net_reused_extra_pin_count": same_net_reused_pin_count,
    }


def fanout_ledger(drivers: dict, loads: dict) -> tuple[list[dict], dict]:
    rows = []
    source_budget_violations = 0
    for net in sorted(set(drivers) | set(loads)):
        driver_count = len(drivers.get(net, []))
        load_count = len(loads.get(net, []))
        rows.append({
            "net": str(net),
            "driver_count": driver_count,
            "fanout": load_count,
        })
        if driver_count > 1:
            source_budget_violations += 1
    fanouts = [row["fanout"] for row in rows]
    return rows, {
        "net_count": len(rows),
        "max_fanout": max(fanouts, default=0),
        "fanout_p95": percentile([float(value) for value in fanouts], 0.95),
        "multi_driver_net_count": source_budget_violations,
    }


def practical_row(attempt_dir: Path) -> dict:
    strict = load_json(attempt_dir / "strict_export_report.json")
    yosys = load_json(attempt_dir / "yosys_report.json")
    export = strict.get("export", {})
    netlist = export.get("quality_metrics", {}).get("netlist", {})
    fanout_hist = netlist.get("fanout_histogram", {})
    reused_inputs = as_int(netlist.get("reused_inputs"))
    fallback_count = as_int(export.get("fallback_event_count"))
    topology_ratio = as_float(netlist.get("topology_repair_free_ratio"))
    return {
        "attempt": attempt_dir.name,
        "export_mode": "practical",
        "verify_only_export_pass": None,
        "pin_slot_complete": None,
        "repair_free": bool(
            reused_inputs == 0
            and fallback_count == 0
            and math.isclose(topology_ratio, 1.0, abs_tol=1e-12)
        ),
        "reused_inputs": reused_inputs,
        "fallback_event_count": fallback_count,
        "topology_repair_free_ratio": topology_ratio,
        "max_fanout": max((as_int(key) for key, value in fanout_hist.items() if as_int(value) > 0), default=0),
        "strict_pass": bool(strict.get("strict_export_pass", False)),
        "yosys_valid": bool(
            yosys.get("yosys_read_verilog_pass", False)
            and yosys.get("yosys_check_pass", False)
            and yosys.get("yosys_synth_pass", False)
        ),
        "failure_stage": "",
    }


def verify_attempt(
    attempt_dir: Path,
    sample_row: dict,
    output_root: Path,
    *,
    mapping: Path,
    net_id: int,
    boundary_stub_id: int,
    liberty_path: Path,
    liberty: dict,
    run_yosys: bool,
    yosys_bin: str,
    force: bool,
) -> dict:
    out = output_root / attempt_dir.name
    report_path = out / "level3_verify_report.json"
    if report_path.exists() and not force:
        return load_json(report_path)
    out.mkdir(parents=True, exist_ok=True)

    graph_path = attempt_dir / "decoded_graph_boundary_wrapper.pt"
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    label_to_cell = load_mapping(mapping)
    records, drivers, loads, strict_summary, multi = build_strict_records(
        graph,
        net_id=net_id,
        boundary_stub_id=boundary_stub_id,
        label_to_cell=label_to_cell,
        liberty=liberty,
        multidriver_policy="error",
    )
    pin_slots, assignments, slot_summary = pin_slot_ledgers(records)
    fanout_rows, fanout_summary = fanout_ledger(drivers, loads)

    practical = load_json(attempt_dir / "strict_export_report.json")
    completion_count = as_int(
        practical.get("output_completion", {}).get("materializer_created_output_nets")
    )
    source_net_complete = truthy(sample_row.get("source_net_complete"))
    source_net_completion_ratio = as_float(sample_row.get("source_net_completion_ratio"))
    source_net_non_emitted = as_int(sample_row.get("source_net_non_emitted_demand_count"))
    source_net_full_load_coverage = bool(
        source_net_complete
        and source_net_completion_ratio == 1.0
        and source_net_non_emitted == 0
    )

    checks = {
        "graph_exists": graph_path.exists(),
        "required_pin_slots_complete": slot_summary["missing_pin_slot_count"] == 0,
        "duplicate_pin_slots_zero": slot_summary["duplicate_pin_slot_count"] == 0,
        "same_net_reused_within_cell_zero": slot_summary["same_net_reused_within_cell_count"] == 0,
        "missing_required_outputs_zero": as_int(strict_summary.get("strict_missing_min_output_count")) == 0,
        "unsupported_endpoints_zero": as_int(strict_summary.get("unsupported_endpoint_count")) == 0,
        "multi_driver_zero": fanout_summary["multi_driver_net_count"] == 0 and not multi,
        "synthetic_split_zero": as_int(strict_summary.get("deterministic_split_count")) == 0,
        "fallback_completion_zero": completion_count == 0,
        "source_net_full_load_coverage": source_net_full_load_coverage,
    }
    failure_stage = next((name for name, passed in checks.items() if not passed), "")
    verify_pass = bool(all(checks.values()))

    write_json(out / "pin_slot_ledger.json", {
        "summary": slot_summary,
        "slots": pin_slots,
    })
    write_json(out / "source_assignment_ledger.json", {
        "assignment_count": len(assignments),
        "assignments": assignments,
    })
    write_json(out / "fanout_ledger.json", {
        "summary": fanout_summary,
        "nets": fanout_rows,
    })

    verilog_path = out / "candidate.verify_only.v"
    yosys = {
        "skipped": True,
        "reason": "verify-only structural checks failed",
        "yosys_read_verilog_pass": False,
        "yosys_check_pass": False,
        "yosys_synth_pass": False,
    }
    structural = {}
    if verify_pass:
        emit_strict(
            records,
            drivers,
            loads,
            output_path=verilog_path,
            module_name=f"level3_{attempt_dir.name}",
            liberty=liberty,
            multidriver_policy="error",
        )
        structural = validate_verilog(
            verilog_path,
            module_name=f"level3_{attempt_dir.name}",
            liberty_path=liberty_path,
            generated_gate_count=len(records),
        )
        if run_yosys:
            yosys = run_yosys_flow(
                verilog_path=verilog_path,
                module_name=f"level3_{attempt_dir.name}",
                output_dir=out,
                liberty_path=liberty_path,
                yosys_bin=yosys_bin,
            )
            yosys["skipped"] = False
    elif verilog_path.exists():
        verilog_path.unlink()

    strict_pass = bool(
        verify_pass
        and not structural.get("hard_failure", True)
        and as_int(structural.get("same_net_reused_within_cell_count")) == 0
    )
    yosys_valid = bool(
        verify_pass
        and run_yosys
        and yosys.get("yosys_read_verilog_pass", False)
        and yosys.get("yosys_check_pass", False)
        and yosys.get("yosys_synth_pass", False)
    )
    report = {
        "attempt": attempt_dir.name,
        "export_mode": "verify_only",
        "configuration": {
            "allow_reused_inputs": False,
            "allow_fallback_completion": False,
            "allow_pin_reuse_legalization": False,
            "allow_synthetic_split": False,
            "fail_on_missing_pin_slot": True,
        },
        "graph_path": str(graph_path),
        "candidate_verify_only_path": str(verilog_path) if verilog_path.exists() else "",
        "cell_count": len(records),
        **slot_summary,
        **fanout_summary,
        "source_net_complete": source_net_complete,
        "source_net_completion_ratio": source_net_completion_ratio,
        "source_net_non_emitted_demand_count": source_net_non_emitted,
        "source_net_full_load_coverage": source_net_full_load_coverage,
        "fallback_completion_count": completion_count,
        "reused_inputs": slot_summary["same_net_reused_extra_pin_count"],
        "fallback_event_count": (
            slot_summary["same_net_reused_extra_pin_count"] + completion_count
        ),
        "synthetic_split_count": as_int(strict_summary.get("deterministic_split_count")),
        "topology_repair_free_ratio": (
            (
                slot_summary["covered_pin_slot_count"]
                - slot_summary["same_net_reused_extra_pin_count"]
            ) / slot_summary["required_pin_slot_count"]
            if slot_summary["required_pin_slot_count"] else 1.0
        ),
        "checks": checks,
        "failure_stage": failure_stage,
        "pin_slot_complete": checks["required_pin_slots_complete"],
        "repair_free": verify_pass,
        "verify_only_export_pass": verify_pass,
        "strict_pass": strict_pass,
        "yosys_valid": yosys_valid,
        "strict_summary": strict_summary,
        "structural": structural,
        "yosys": yosys,
    }
    write_json(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-mode Source-Net export without changing practical defaults.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--export-mode", choices=["practical", "verify_only"], default="practical")
    parser.add_argument("--mapping", default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW/mapping_v5.txt")
    parser.add_argument("--net-id", type=int, default=0)
    parser.add_argument("--boundary-stub-id", type=int, default=0)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--run-yosys", action="store_true")
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    mapping = Path(args.mapping)
    labels = load_mapping(mapping)
    net_id = int(args.net_id) if int(args.net_id) > 0 else max(labels) + 1
    boundary_stub_id = int(args.boundary_stub_id) if int(args.boundary_stub_id) > 0 else net_id + 1
    output_root = (
        Path(args.output_dir)
        if args.output_dir
        else run_dir / ("level3_verify_only" if args.export_mode == "verify_only" else "level2_practical_view")
    )
    output_root.mkdir(parents=True, exist_ok=True)

    attempts = sorted((run_dir / "attempts").glob("attempt_*"))
    if args.limit > 0:
        attempts = attempts[: args.limit]
    sample_index = read_sample_index(run_dir)
    liberty_path = default_nangate45_liberty()
    liberty = parse_liberty_pin_specs(liberty_path)

    rows = []
    for attempt_dir in attempts:
        if args.export_mode == "practical":
            rows.append(practical_row(attempt_dir))
            continue
        sample = as_int(attempt_dir.name.rsplit("_", 1)[-1])
        rows.append(verify_attempt(
            attempt_dir,
            sample_index.get(sample, {}),
            output_root,
            mapping=mapping,
            net_id=net_id,
            boundary_stub_id=boundary_stub_id,
            liberty_path=liberty_path,
            liberty=liberty,
            run_yosys=bool(args.run_yosys),
            yosys_bin=str(args.yosys_bin),
            force=bool(args.force),
        ))

    csv_rows = []
    for row in rows:
        csv_rows.append({
            key: row.get(key)
            for key in (
                "attempt", "export_mode", "cell_count", "required_pin_slot_count",
                "covered_pin_slot_count", "missing_pin_slot_count", "duplicate_pin_slot_count",
                "same_net_reused_within_cell_count", "same_net_reused_extra_pin_count",
                "source_net_non_emitted_demand_count", "source_net_full_load_coverage",
                "fallback_completion_count", "reused_inputs", "fallback_event_count",
                "synthetic_split_count", "topology_repair_free_ratio", "max_fanout",
                "pin_slot_complete", "repair_free", "verify_only_export_pass",
                "strict_pass", "yosys_valid", "failure_stage",
            )
        })
    with (output_root / "level3_attempt_quality.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]) if csv_rows else ["attempt"])
        writer.writeheader()
        writer.writerows(csv_rows)

    failure_counts = Counter(str(row.get("failure_stage") or "pass") for row in rows)
    check_failure_counts: Counter = Counter()
    for row in rows:
        for check, passed in dict(row.get("checks") or {}).items():
            if not passed:
                check_failure_counts[str(check)] += 1
    count = len(rows)
    verify_mode = args.export_mode == "verify_only"
    summary = {
        "export_mode": args.export_mode,
        "configuration": {
            "practical_defaults_unchanged": True,
            "allow_reused_inputs": args.export_mode == "practical",
            "allow_fallback_completion": args.export_mode == "practical",
            "allow_pin_reuse_legalization": args.export_mode == "practical",
            "allow_synthetic_split": args.export_mode == "practical",
            "fail_on_missing_pin_slot": args.export_mode == "verify_only",
        },
        "attempt_count": count,
        "practical_strict_pass_count": sum(bool(row.get("strict_pass")) for row in rows) if not verify_mode else None,
        "practical_yosys_valid_count": sum(bool(row.get("yosys_valid")) for row in rows) if not verify_mode else None,
        "pin_slot_complete_count": sum(bool(row.get("pin_slot_complete")) for row in rows) if verify_mode else None,
        "pin_slot_complete_rate": (
            sum(bool(row.get("pin_slot_complete")) for row in rows) / count
            if verify_mode and count else None
        ),
        "verify_only_export_pass_count": sum(bool(row.get("verify_only_export_pass")) for row in rows) if verify_mode else None,
        "verify_only_export_pass_rate": (
            sum(bool(row.get("verify_only_export_pass")) for row in rows) / count
            if verify_mode and count else None
        ),
        "repair_free_strict_pass_count": sum(bool(row.get("strict_pass")) for row in rows) if verify_mode else None,
        "repair_free_strict_pass_rate": (
            sum(bool(row.get("strict_pass")) for row in rows) / count
            if verify_mode and count else None
        ),
        "repair_free_yosys_valid_count": sum(bool(row.get("yosys_valid")) for row in rows) if verify_mode else None,
        "repair_free_yosys_valid_rate": (
            sum(bool(row.get("yosys_valid")) for row in rows) / count
            if verify_mode and count else None
        ),
        "failure_stage_counts": dict(failure_counts),
        "check_failure_counts": dict(check_failure_counts),
        "distributions": {
            key: distribution([
                float(row[key]) for row in rows if row.get(key) is not None
            ])
            for key in (
                "reused_inputs", "fallback_event_count", "topology_repair_free_ratio",
                "max_fanout", "source_net_non_emitted_demand_count",
            )
        },
        "output_root": str(output_root),
    }
    write_json(output_root / "level3_quality_breakdown.json", summary)
    lines = [
        "# Source-Net Dual Export Summary",
        "",
        f"- Export mode: `{args.export_mode}`",
        f"- Attempts: `{count}`",
        f"- Practical strict pass: `{summary['practical_strict_pass_count']}/{count}`" if not verify_mode else f"- Pin-slot complete: `{summary['pin_slot_complete_count']}/{count}`",
        f"- Practical Yosys valid: `{summary['practical_yosys_valid_count']}/{count}`" if not verify_mode else f"- Verify-only export pass: `{summary['verify_only_export_pass_count']}/{count}`",
        f"- Repair-free strict pass: `{summary['repair_free_strict_pass_count']}/{count}`" if verify_mode else "- Repair-free strict pass: `not evaluated in practical mode`",
        f"- Repair-free Yosys valid: `{summary['repair_free_yosys_valid_count']}/{count}`" if verify_mode else "- Repair-free Yosys valid: `not evaluated in practical mode`",
        "",
        "## Failure Stages",
        "",
    ]
    lines.extend(f"- {key}: `{value}`" for key, value in sorted(failure_counts.items()))
    (output_root / "level3_quality_breakdown.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if verify_mode:
        practical_rows = [practical_row(attempt_dir) for attempt_dir in attempts]
        practical_count = len(practical_rows)
        comparison = [
            {
                "metric": "Attempts",
                "level2_practical": practical_count,
                "level3_verify_only": count,
            },
            {
                "metric": "Strict pass",
                "level2_practical": sum(bool(row["strict_pass"]) for row in practical_rows),
                "level3_verify_only": summary["repair_free_strict_pass_count"],
            },
            {
                "metric": "Yosys valid",
                "level2_practical": sum(bool(row["yosys_valid"]) for row in practical_rows),
                "level3_verify_only": summary["repair_free_yosys_valid_count"],
            },
            {
                "metric": "Repair-free",
                "level2_practical": sum(bool(row["repair_free"]) for row in practical_rows),
                "level3_verify_only": summary["verify_only_export_pass_count"],
            },
            {
                "metric": "Reused inputs mean",
                "level2_practical": mean(float(row["reused_inputs"]) for row in practical_rows),
                "level3_verify_only": summary["distributions"]["reused_inputs"]["mean"],
            },
            {
                "metric": "Fallback events mean",
                "level2_practical": mean(float(row["fallback_event_count"]) for row in practical_rows),
                "level3_verify_only": summary["distributions"]["fallback_event_count"]["mean"],
            },
            {
                "metric": "Max fanout p95",
                "level2_practical": percentile([float(row["max_fanout"]) for row in practical_rows], 0.95),
                "level3_verify_only": summary["distributions"]["max_fanout"]["p95"],
            },
        ]
        with (output_root / "level2_vs_level3_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["metric", "level2_practical", "level3_verify_only"])
            writer.writeheader()
            writer.writerows(comparison)
        comparison_lines = [
            "# Level-2 Practical vs Level-3 Verify-only",
            "",
            "| Metric | Level-2 practical | Level-3 verify-only |",
            "| --- | ---: | ---: |",
        ]
        comparison_lines.extend(
            f"| {row['metric']} | {row['level2_practical']} | {row['level3_verify_only']} |"
            for row in comparison
        )
        (output_root / "level2_vs_level3_comparison.md").write_text(
            "\n".join(comparison_lines) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
