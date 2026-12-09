#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch


BASE = Path(os.environ.get("ELDA_AUDIT_WORKDIR", "."))
AUTOGRAPH = Path(__file__).resolve().parents[1]
for root in (BASE, AUTOGRAPH):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    parse_liberty_pin_specs,
)
from tools.export_v2_pin_slot_strict import (  # noqa: E402
    build_strict_records,
    emit_strict,
)


AUTOGRAPH_RUN = BASE / "results/autograph_native/phase4_full_length_c2_1024_rerun2"
G2PT_RUN = BASE / "results/g2pt/phase6_full"
DIGRESS_RUN = BASE / "results/digress/phase9_full_optional_e20_epoch12"
V61_MERGED = BASE / "results/source_net_v61/checkpoint_6000_free_run_n128/merged"
REFERENCE_RUN = BASE / "results/source_net_v61/oracle_roundtrip_clean_n2048_strict"
MAPPING = AUTOGRAPH / "mapping.txt"
META = Path(os.environ.get("ELDA_DATA_ROOT", "data"), "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL/meta.pt")
DEFAULT_OUT = BASE / "reports/final_baseline/neutral_raw_netlist_audit_20260630"
PUBLICATION_REFERENCE = (
    BASE
    / "reports/final_baseline/deterministic_repair_burden_20260630"
    / "dedup11392_strict_pin_net_reference.json"
)


FAILURE_ORDER = [
    "graph_decode",
    "missing_cell_type",
    "missing_pin_identity",
    "missing_source_identity",
    "missing_load_pin_identity",
    "canonical_ir",
    "raw_materialization",
    "yosys_read",
    "yosys_check",
    "yosys_synth",
    "success",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repair-free neutral raw-netlist capability audit."
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-yosys", action="store_true")
    parser.add_argument(
        "--reference-json",
        default=str(PUBLICATION_REFERENCE),
        help="Frozen publication reference; must contain 11,392 samples.",
    )
    parser.add_argument("--autograph-run", default=str(AUTOGRAPH_RUN))
    parser.add_argument("--g2pt-run", default=str(G2PT_RUN))
    parser.add_argument(
        "--force-model",
        action="append",
        default=[],
        help="Recompute only the named model while retaining other cached rows.",
    )
    return parser.parse_args()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_mapping(path: Path) -> dict[int, str]:
    _, rhs = path.read_text(encoding="utf-8").split("=", 1)
    mapping = ast.literal_eval(rhs.strip())
    return {int(label): str(cell) for cell, label in mapping.items()}


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def hist_tv(left: Counter, right: Counter) -> float | None:
    if not left or not right:
        return None
    left_total, right_total = sum(left.values()), sum(right.values())
    keys = set(left) | set(right)
    return 0.5 * sum(
        abs(left[key] / left_total - right[key] / right_total) for key in keys
    )


def graph_capabilities(
    graph,
    *,
    label_to_cell: dict[int, str],
    liberty_cells: set[str],
    net_id: int,
    boundary_stub_id: int,
) -> dict:
    result = {
        "graph_decode_valid": False,
        "cell_type_present": False,
        "pin_identity_present": False,
        "source_identity_present": False,
        "load_pin_present": False,
    }
    if graph is None or not hasattr(graph, "edge_index"):
        return result
    edge_index = graph.edge_index
    if not isinstance(edge_index, torch.Tensor) or edge_index.ndim != 2:
        return result
    result["graph_decode_valid"] = True

    x = getattr(graph, "x", None)
    if not isinstance(x, torch.Tensor) or int(x.numel()) == 0:
        return result
    labels = [int(value) for value in x.reshape(-1).tolist()]
    gate_labels = [
        label for label in labels if label not in {net_id, boundary_stub_id}
    ]
    result["cell_type_present"] = bool(
        gate_labels
        and all(
            label in label_to_cell and label_to_cell[label] in liberty_cells
            for label in gate_labels
        )
    )

    edge_count = int(edge_index.size(1))
    edge_role = getattr(graph, "edge_role", getattr(graph, "edge_attr", None))
    roles = (
        [int(value) for value in edge_role.reshape(-1).tolist()]
        if isinstance(edge_role, torch.Tensor) and int(edge_role.numel()) == edge_count
        else []
    )
    edge_pin = getattr(graph, "edge_pin_id", None)
    pin_names = getattr(graph, "pin_id_to_name", None)
    pin_ids = (
        [int(value) for value in edge_pin.reshape(-1).tolist()]
        if isinstance(edge_pin, torch.Tensor) and int(edge_pin.numel()) == edge_count
        else []
    )
    pins_valid = bool(
        isinstance(pin_names, list)
        and pin_ids
        and all(0 <= pin < len(pin_names) for pin in pin_ids)
    )
    result["pin_identity_present"] = pins_valid
    result["source_identity_present"] = bool(roles and 2 in roles and pins_valid)
    result["load_pin_present"] = bool(roles and 1 in roles and pins_valid)
    return result


def json_graph_capabilities(
    payload: dict,
    *,
    label_to_cell: dict[int, str],
    liberty_cells: set[str],
    net_id: int,
    boundary_stub_id: int,
) -> dict:
    nodes = payload.get("nodes")
    edges = payload.get("edges")
    graph_valid = isinstance(nodes, list) and isinstance(edges, list)
    node_types = payload.get("node_types")
    cell_type_present = False
    if graph_valid and isinstance(node_types, list) and len(node_types) == len(nodes):
        gate_labels = [
            int(value)
            for value in node_types
            if int(value) not in {net_id, boundary_stub_id}
        ]
        cell_type_present = bool(
            gate_labels
            and all(
                label in label_to_cell and label_to_cell[label] in liberty_cells
                for label in gate_labels
            )
        )
    return {
        "graph_decode_valid": graph_valid,
        "cell_type_present": cell_type_present,
        "pin_identity_present": bool(payload.get("edge_pin_id")),
        "source_identity_present": bool(
            payload.get("edge_role") or payload.get("source_identities")
        ),
        "load_pin_present": bool(
            payload.get("load_pins") or payload.get("edge_pin_id")
        ),
    }


def first_capability_failure(capabilities: dict) -> str:
    checks = [
        ("graph_decode_valid", "graph_decode"),
        ("cell_type_present", "missing_cell_type"),
        ("pin_identity_present", "missing_pin_identity"),
        ("source_identity_present", "missing_source_identity"),
        ("load_pin_present", "missing_load_pin_identity"),
    ]
    return next(
        (failure for field, failure in checks if not capabilities[field]), ""
    )


def pin_quality(records: list[dict], drivers: dict, loads: dict) -> dict:
    missing_required = 0
    same_net_reuse = 0
    for record in records:
        missing_required += len(record.get("missing_inputs", []))
        used = Counter()
        required = set(record.get("spec", {}).get("inputs", []))
        for pin, net in record.get("pin_to_net", {}).items():
            if pin in required:
                used[str(net)] += 1
        same_net_reuse += sum(count - 1 for count in used.values() if count > 1)

    undriven = 0
    for net, net_loads in loads.items():
        if drivers.get(net):
            continue
        # A STUB load endpoint represents an explicit external/boundary source.
        if any(str(load.get("endpoint_type")) == "STUB" for load in net_loads):
            continue
        undriven += len(net_loads)

    multidriver = sum(
        len({row["gate_idx"] for row in net_drivers}) > 1
        for net_drivers in drivers.values()
    )
    fanouts = [
        len(loads.get(net, [])) for net in sorted(set(drivers) | set(loads))
    ]
    return {
        "missing_required_liberty_pin_count": missing_required,
        "undriven_load_pin_count": undriven,
        "multidriver_net_count": multidriver,
        "same_cell_same_net_reuse_count": same_net_reuse,
        "fanouts": fanouts,
        "fanout_histogram": Counter(fanouts),
    }


def canonical_payload(records: list[dict], drivers: dict, loads: dict) -> dict:
    return {
        "schema": "neutral_raw_pin_net_ir_v1",
        "repair_policy": {
            "repair": False,
            "fallback": False,
            "pin_completion": False,
            "synthetic_split": False,
            "candidate_filtering": False,
        },
        "cells": [
            {
                "cell_id": int(row["gate_idx"]),
                "cell_type": str(row["cell_name"]),
                "pin_to_net": {
                    str(pin): str(net)
                    for pin, net in sorted(row["pin_to_net"].items())
                },
                "missing_required_inputs": sorted(row.get("missing_inputs", [])),
            }
            for row in records
        ],
        "nets": [
            {
                "net_id": str(net),
                "drivers": drivers.get(net, []),
                "loads": loads.get(net, []),
            }
            for net in sorted(set(drivers) | set(loads))
        ],
    }


def netlist_signature(ir: dict, fanouts: list[int]) -> str:
    cell_hist = Counter(cell["cell_type"] for cell in ir["cells"])
    degree_hist = Counter(
        len(cell.get("pin_to_net", {})) for cell in ir["cells"]
    )
    boundary_inputs = sum(not net["drivers"] and bool(net["loads"]) for net in ir["nets"])
    boundary_outputs = sum(bool(net["drivers"]) and not net["loads"] for net in ir["nets"])
    value = {
        "cell_count": len(ir["cells"]),
        "net_count": len(ir["nets"]),
        "cell_type_histogram": sorted(cell_hist.items()),
        "net_fanout_histogram": sorted(Counter(fanouts).items()),
        "degree_histogram": sorted(degree_hist.items()),
        "boundary_input_count": boundary_inputs,
        "boundary_output_count": boundary_outputs,
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_yosys_stages(
    verilog: Path,
    *,
    module_name: str,
    output_dir: Path,
    liberty: Path,
    yosys_bin: str,
) -> dict:
    stages = {
        "read": [
            f"read_liberty -lib {liberty}",
            f"read_verilog {verilog}",
            f"hierarchy -check -top {module_name}",
        ],
        "check": [
            f"read_liberty -lib {liberty}",
            f"read_verilog {verilog}",
            f"hierarchy -check -top {module_name}",
            "proc",
            "check -assert",
        ],
        "synth": [
            f"read_liberty -lib {liberty}",
            f"read_verilog {verilog}",
            f"hierarchy -check -top {module_name}",
            f"synth -top {module_name}",
            "check -assert",
        ],
    }
    result = {}
    for stage, commands in stages.items():
        process = subprocess.run(
            [yosys_bin, "-p", "; ".join(commands)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        (output_dir / f"yosys_{stage}.log").write_text(
            process.stdout, encoding="utf-8", errors="ignore"
        )
        result[f"yosys_{stage}_pass"] = process.returncode == 0
        result[f"yosys_{stage}_returncode"] = int(process.returncode)
    return result


def base_row(model: str, sample_id: str, source_path: str) -> dict:
    return {
        "model": model,
        "sample_id": sample_id,
        "source_path": source_path,
        "graph_decode_valid": False,
        "cell_type_present": False,
        "pin_identity_present": False,
        "source_identity_present": False,
        "load_pin_present": False,
        "canonical_ir_success": False,
        "raw_netlist_materialized": False,
        "yosys_read_pass": False,
        "yosys_check_pass": False,
        "yosys_synth_pass": False,
        "failure_stage": "",
        "missing_required_liberty_pin_count": None,
        "undriven_load_pin_count": None,
        "multidriver_net_count": None,
        "same_cell_same_net_reuse_count": None,
        "max_net_fanout": None,
        "p95_net_fanout": None,
        "high_fanout_net_count": None,
        "netlist_signature": "",
        "fanouts": None,
    }


def discover_inputs(
    g2pt_run: Path = G2PT_RUN,
    autograph_run: Path = AUTOGRAPH_RUN,
) -> dict[str, list[dict]]:
    autograph_report = json.loads(
        (autograph_run / "phase4_generation_report.json").read_text(encoding="utf-8")
        if (autograph_run / "phase4_generation_report.json").exists()
        else (autograph_run / "generation_report.json").read_text(encoding="utf-8")
    )
    autograph = [
        {
            "sample_id": str(row["sample_id"]),
            "kind": "torch",
            "path": str(row["graph_path"]),
        }
        for row in autograph_report.get("records", autograph_report.get("samples", []))
    ]
    g2pt_report_path = g2pt_run / "decoded_graphs/decode_report.json"
    if g2pt_report_path.exists():
        g2pt_report = json.loads(g2pt_report_path.read_text(encoding="utf-8"))
        g2pt = []
        for row in g2pt_report.get("records", []):
            graph_path = str(row.get("graph_path") or "")
            g2pt.append({
                "sample_id": str(row.get("sample_id") or f"g2pt_{len(g2pt):04d}"),
                "kind": "json",
                "path": graph_path,
            })
    else:
        g2pt = [
            {"sample_id": path.stem, "kind": "json", "path": str(path)}
            for path in sorted(
                (g2pt_run / "decoded_graphs").glob("generated_sequence_*.json")
            )
        ]
    digress = [
        {"sample_id": path.stem, "kind": "json", "path": str(path)}
        for path in sorted((DIGRESS_RUN / "decoded_graphs").glob("*.json"))
    ]
    merged = json.loads(
        (V61_MERGED / "generation_report.json").read_text(encoding="utf-8")
    )
    v61 = []
    for index_text, report_path in sorted(
        merged["provenance"].items(), key=lambda item: int(item[0])
    ):
        attempt = Path(report_path).parent
        v61.append({
            "sample_id": f"attempt_{int(index_text):04d}",
            "kind": "torch",
            "path": str(attempt / "decoded_graph.pt"),
        })
    return {
        "AutoGraph": autograph,
        "G2PT": g2pt,
        "DiGress": digress,
        "Source-Net V6.1 (checkpoint-6000 interim)": v61,
    }


def build_reference(
    *,
    label_to_cell: dict[int, str],
    liberty: dict,
    net_id: int,
    boundary_stub_id: int,
    limit: int,
) -> dict:
    histogram = Counter()
    sample_count = 0
    for path in sorted(REFERENCE_RUN.glob("sample_*/decoded_v61.pt"))[:limit]:
        graph = torch.load(path, map_location="cpu", weights_only=False)
        records, drivers, loads, summary, _multi = build_strict_records(
            graph,
            net_id=net_id,
            boundary_stub_id=boundary_stub_id,
            label_to_cell=label_to_cell,
            liberty=liberty,
            multidriver_policy="error",
        )
        if int(summary.get("unsupported_endpoint_count", 0)):
            raise RuntimeError(f"reference has unsupported endpoints: {path}")
        histogram.update(pin_quality(records, drivers, loads)["fanout_histogram"])
        sample_count += 1
    expanded = [
        fanout for fanout, count in histogram.items() for _ in range(int(count))
    ]
    p95 = percentile(expanded, 0.95)
    p99 = percentile(expanded, 0.99)
    return {
        "reference_set": "source-clean GC_FULL test, V6.1 oracle projection",
        "sample_count": sample_count,
        "fanout_histogram": {str(k): v for k, v in sorted(histogram.items())},
        "net_count": sum(histogram.values()),
        "p95_net_fanout": p95,
        "p99_net_fanout": p99,
        "high_fanout_threshold": max(float(p95 or 0), 16.0),
    }


def evaluate_sample(
    item: dict,
    *,
    model: str,
    sample_out: Path,
    label_to_cell: dict[int, str],
    liberty: dict,
    liberty_path: Path,
    net_id: int,
    boundary_stub_id: int,
    high_fanout_threshold: float,
    yosys_bin: str,
    skip_yosys: bool,
) -> dict:
    row = base_row(model, item["sample_id"], item["path"])
    sample_out.mkdir(parents=True, exist_ok=True)
    graph = None
    try:
        if item["kind"] == "torch":
            graph = torch.load(item["path"], map_location="cpu", weights_only=False)
            capabilities = graph_capabilities(
                graph,
                label_to_cell=label_to_cell,
                liberty_cells=set(liberty),
                net_id=net_id,
                boundary_stub_id=boundary_stub_id,
            )
        else:
            payload = json.loads(Path(item["path"]).read_text(encoding="utf-8"))
            capabilities = json_graph_capabilities(
                payload,
                label_to_cell=label_to_cell,
                liberty_cells=set(liberty),
                net_id=net_id,
                boundary_stub_id=boundary_stub_id,
            )
        row.update(capabilities)
    except Exception as error:
        row["failure_stage"] = "graph_decode"
        row["error"] = repr(error)
        return row

    capability_failure = first_capability_failure(row)
    if capability_failure:
        row["failure_stage"] = capability_failure
        return row
    if graph is None:
        row["failure_stage"] = "canonical_ir"
        row["error"] = "JSON candidate has no lossless pin-net graph adapter"
        return row

    try:
        records, drivers, loads, strict_summary, _multi = build_strict_records(
            graph,
            net_id=net_id,
            boundary_stub_id=boundary_stub_id,
            label_to_cell=label_to_cell,
            liberty=liberty,
            multidriver_policy="error",
        )
        if int(strict_summary.get("unsupported_endpoint_count", 0)):
            raise ValueError(
                f"unsupported endpoints: "
                f"{strict_summary['unsupported_endpoint_count']}"
            )
        ir = canonical_payload(records, drivers, loads)
        write_json(sample_out / "canonical_raw_ir.json", ir)
        quality = pin_quality(records, drivers, loads)
        row["canonical_ir_success"] = True
        row["missing_required_liberty_pin_count"] = quality[
            "missing_required_liberty_pin_count"
        ]
        row["undriven_load_pin_count"] = quality["undriven_load_pin_count"]
        row["multidriver_net_count"] = quality["multidriver_net_count"]
        row["same_cell_same_net_reuse_count"] = quality[
            "same_cell_same_net_reuse_count"
        ]
        row["max_net_fanout"] = max(quality["fanouts"], default=0)
        row["p95_net_fanout"] = percentile(quality["fanouts"], 0.95)
        row["high_fanout_net_count"] = sum(
            value > high_fanout_threshold for value in quality["fanouts"]
        )
        row["fanouts"] = quality["fanouts"]
        row["netlist_signature"] = netlist_signature(ir, quality["fanouts"])
    except Exception as error:
        row["failure_stage"] = "canonical_ir"
        row["error"] = repr(error)
        return row

    verilog = sample_out / "candidate.raw.v"
    module_name = "neutral_" + "".join(
        character if character.isalnum() else "_"
        for character in item["sample_id"]
    )
    try:
        emit_strict(
            records,
            drivers,
            loads,
            output_path=verilog,
            module_name=module_name,
            liberty=liberty,
            multidriver_policy="error",
        )
        row["raw_netlist_materialized"] = verilog.exists()
    except Exception as error:
        row["failure_stage"] = "raw_materialization"
        row["error"] = repr(error)
        return row

    if skip_yosys:
        row["failure_stage"] = "success"
        return row
    yosys = run_yosys_stages(
        verilog,
        module_name=module_name,
        output_dir=sample_out,
        liberty=liberty_path,
        yosys_bin=yosys_bin,
    )
    row.update(yosys)
    if not row["yosys_read_pass"]:
        row["failure_stage"] = "yosys_read"
    elif not row["yosys_check_pass"]:
        row["failure_stage"] = "yosys_check"
    elif not row["yosys_synth_pass"]:
        row["failure_stage"] = "yosys_synth"
    else:
        row["failure_stage"] = "success"
    return row


def summarize_model(
    model: str,
    rows: list[dict],
    reference_histogram: Counter,
) -> dict:
    count = len(rows)
    rate_fields = [
        "graph_decode_valid",
        "cell_type_present",
        "pin_identity_present",
        "source_identity_present",
        "load_pin_present",
        "canonical_ir_success",
        "raw_netlist_materialized",
        "yosys_read_pass",
        "yosys_check_pass",
        "yosys_synth_pass",
    ]
    audited = [row for row in rows if row["canonical_ir_success"]]
    materialized = [row for row in rows if row["raw_netlist_materialized"]]
    generated_histogram = Counter()
    for row in audited:
        generated_histogram.update(row["fanouts"] or [])
    signatures = {
        row["netlist_signature"] for row in materialized if row["netlist_signature"]
    }
    failures = Counter(row["failure_stage"] for row in rows)

    def field_mean(field: str):
        values = [float(row[field]) for row in audited if row[field] is not None]
        return mean(values) if values else None

    return {
        "model": model,
        "attempt_count": count,
        **{
            f"{field}_rate": sum(bool(row[field]) for row in rows) / count
            if count else 0.0
            for field in rate_fields
        },
        "source_load_identity_present_rate": (
            sum(
                bool(row["source_identity_present"] and row["load_pin_present"])
                for row in rows
            ) / count if count else 0.0
        ),
        "audit_metric_coverage_rate": len(audited) / count if count else 0.0,
        "missing_required_liberty_pin_mean": field_mean(
            "missing_required_liberty_pin_count"
        ),
        "undriven_load_pin_mean": field_mean("undriven_load_pin_count"),
        "multidriver_net_mean": field_mean("multidriver_net_count"),
        "same_cell_same_net_reuse_mean": field_mean(
            "same_cell_same_net_reuse_count"
        ),
        "max_net_fanout": max(
            (row["max_net_fanout"] for row in audited), default=None
        ),
        "p95_net_fanout": percentile(
            [
                float(value)
                for row in audited
                for value in (row["fanouts"] or [])
            ],
            0.95,
        ),
        "net_fanout_hist_TV": hist_tv(
            generated_histogram, reference_histogram
        ),
        "high_fanout_net_mean": field_mean("high_fanout_net_count"),
        "unique_netlist_signature_ratio": (
            len(signatures) / len(materialized) if materialized else None
        ),
        "failure_stage_dominant": (
            failures.most_common(1)[0][0] if failures else ""
        ),
        "failure_stage_breakdown": {
            stage: {
                "count": failures.get(stage, 0),
                "rate": failures.get(stage, 0) / count if count else 0.0,
            }
            for stage in FAILURE_ORDER
            if failures.get(stage, 0)
        },
    }


def display(value, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_tables(out: Path, summaries: list[dict], reference: dict) -> None:
    columns = [
        ("Model", "model"),
        ("Attempts", "attempt_count"),
        ("Graph valid ↑", "graph_decode_valid_rate"),
        ("Cell type ↑", "cell_type_present_rate"),
        ("Pin identity ↑", "pin_identity_present_rate"),
        ("Source/load identity ↑", "source_load_identity_present_rate"),
        ("Raw IR ↑", "canonical_ir_success_rate"),
        ("Raw Verilog ↑", "raw_netlist_materialized_rate"),
        ("Yosys read ↑", "yosys_read_pass_rate"),
        ("Yosys check ↑", "yosys_check_pass_rate"),
        ("Yosys synth ↑", "yosys_synth_pass_rate"),
        ("Audit cov. ↑", "audit_metric_coverage_rate"),
        ("Missing pins ↓", "missing_required_liberty_pin_mean"),
        ("Multidriver ↓", "multidriver_net_mean"),
        ("Same-net reuse ↓", "same_cell_same_net_reuse_mean"),
        ("Fanout TV ↓", "net_fanout_hist_TV"),
        ("Unique ↑", "unique_netlist_signature_ratio"),
        ("Main failure", "failure_stage_dominant"),
    ]
    with (out / "neutral_raw_netlist_baseline_table.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=[name for name, _ in columns])
        writer.writeheader()
        for summary in summaries:
            writer.writerow({
                name: display(summary.get(field)) for name, field in columns
            })

    lines = [
        "# Neutral Raw-Netlist Baseline Audit",
        "",
        "| " + " | ".join(name for name, _ in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for summary in summaries:
        lines.append(
            "| "
            + " | ".join(display(summary.get(field)) for _, field in columns)
            + " |"
        )
    lines.extend([
        "",
        "All rates use every generated attempt as the denominator. Structural "
        "quality metrics are computed only for canonical raw-IR successes; "
        "`Audit cov.` reports that coverage. No repair, fallback, pin completion, "
        "synthetic split, or candidate filtering is permitted.",
        "",
        "## Audit Scope",
        "",
        f"- Fanout reference: `{reference['reference_set']}` "
        f"(`n={reference['sample_count']}`).",
        f"- Reference fanout p95/p99: `{reference['p95_net_fanout']}` / "
        f"`{reference['p99_net_fanout']}`.",
        f"- High-fanout threshold: `{reference['high_fanout_threshold']}`.",
        "- `N/A` means no candidate reached canonical raw IR; it does not mean zero defects.",
        "- Source-Net V6.1 remains an interim 128-attempt checkpoint-6000 row; "
        "the final 1024-attempt PANDA result is reported in the deterministic "
        "repair-burden and main graph-quality tables.",
        "",
        "## Failure Breakdown",
        "",
    ])
    for summary in summaries:
        breakdown = ", ".join(
            f"{stage}={entry['count']}/{summary['attempt_count']} "
            f"({entry['rate']:.4f})"
            for stage, entry in summary["failure_stage_breakdown"].items()
        )
        lines.append(f"- **{summary['model']}**: {breakdown}")
    (out / "neutral_raw_netlist_baseline_table.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = torch.load(META, map_location="cpu", weights_only=False)
    net_id = int(meta["net_id"])
    boundary_stub_id = int(meta["boundary_stub_id"])
    label_to_cell = load_mapping(MAPPING)
    liberty_path = Path(default_nangate45_liberty())
    liberty = parse_liberty_pin_specs(liberty_path)

    reference_path = Path(args.reference_json)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if int(reference.get("sample_count", 0)) != 11392:
        raise RuntimeError(
            f"publication reference must contain 11,392 samples: {reference_path}"
        )
    reference_histogram = Counter({
        int(key): int(value)
        for key, value in reference["fanout_histogram"].items()
    })

    all_rows = {}
    summaries = []
    force_models = set(args.force_model)
    for model, items in discover_inputs(
        Path(args.g2pt_run), Path(args.autograph_run)
    ).items():
        model_key = (
            model.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("(", "")
            .replace(")", "")
        )
        model_out = out / "models" / model_key
        rows_path = model_out / "attempts.json"
        if rows_path.exists() and not args.force and model not in force_models:
            rows = json.loads(rows_path.read_text(encoding="utf-8"))
        else:
            rows = []
            for index, item in enumerate(items):
                sample_out = model_out / "attempts" / f"attempt_{index:04d}"
                row = evaluate_sample(
                    item,
                    model=model,
                    sample_out=sample_out,
                    label_to_cell=label_to_cell,
                    liberty=liberty,
                    liberty_path=liberty_path,
                    net_id=net_id,
                    boundary_stub_id=boundary_stub_id,
                    high_fanout_threshold=float(
                        reference["high_fanout_threshold"]
                    ),
                    yosys_bin=args.yosys_bin,
                    skip_yosys=args.skip_yosys,
                )
                rows.append(row)
                if (index + 1) % 32 == 0 or index + 1 == len(items):
                    print(
                        f"[neutral-raw] {model}: {index + 1}/{len(items)}",
                        flush=True,
                    )
            write_json(rows_path, rows)
        summary = summarize_model(model, rows, reference_histogram)
        write_json(model_out / "summary.json", summary)
        all_rows[model] = rows
        summaries.append(summary)

    write_json(out / "neutral_raw_netlist_baseline_summary.json", {
        "protocol": {
            "version": "neutral_raw_pin_net_ir_v1",
            "attempt_denominator": "all generated candidates",
            "repair": False,
            "fallback": False,
            "pin_completion": False,
            "synthetic_split": False,
            "candidate_filtering": False,
            "quality_metric_population": "canonical IR successes only",
            "reference_artifact": str(reference_path),
        },
        "input_overrides": {
            "AutoGraph": str(Path(args.autograph_run).resolve()),
            "G2PT": str(Path(args.g2pt_run).resolve()),
        },
        "reference": reference,
        "models": summaries,
    })
    write_tables(out, summaries, reference)
    print(out / "neutral_raw_netlist_baseline_table.md")


if __name__ == "__main__":
    main()
