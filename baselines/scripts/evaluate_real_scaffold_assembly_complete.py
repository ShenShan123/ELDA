#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Any

import torch

ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
for path in (ROOT, AUTOGRAPH):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tools.export_assembled_graph_netlist import (  # noqa: E402
    choose_gate_nets,
    default_nangate45_liberty,
    emit_verilog,
    load_mapping,
    parse_liberty_pin_specs,
    run_yosys_flow,
)
from repair_operation_accounting import (  # noqa: E402
    POST_STITCH_ACCOUNTING_PROTOCOL,
    post_stitch_operation_breakdown,
)


DEFAULT_SOURCE = Path(
    "/path/to/elda_data/external_benchmarks_nangate45_expand/"
    "verilog_axi_axi_axil_adapter/verilog_axi_axi_axil_adapter_1_1_yosys.pt"
)
DEFAULT_V61 = ROOT / (
    "results/source_net_v61/scaffold_reuse_tables_verilog_axi_axi_axil_adapter_"
    "all16_best7_multioutput"
)
DEFAULT_BASELINE = ROOT / (
    "results/source_net_v61/full_design_stitch/verilog_axi_axi_axil_adapter/"
    "baseline_repaired_scaffold_all16_tableaware"
)
DEFAULT_MAPPING = Path(
    "/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/"
    "mapping_v61.txt"
)
DEFAULT_MANIFEST = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
    "manifests/verilog_axi_axi_axil_adapter.pt"
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def scalar_labels(graph: Any) -> list[int]:
    return [int(value) for value in graph.x.reshape(-1).tolist()]


def adjacency(graph: Any, net_label: int = -1) -> tuple[list[int], list[set[int]]]:
    labels = [net_label if int(v) in {-1, 139, 140} else int(v) for v in scalar_labels(graph)]
    adj = [set() for _ in labels]
    for src, dst in graph.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if 0 <= src < len(adj) and 0 <= dst < len(adj) and src != dst:
            adj[src].add(dst)
            adj[dst].add(src)
    return labels, adj


def component_summary(adj: list[set[int]]) -> tuple[int, float]:
    if not adj:
        return 0, 0.0
    seen: set[int] = set()
    sizes = []
    for start in range(len(adj)):
        if start in seen:
            continue
        q = deque([start])
        seen.add(start)
        size = 0
        while q:
            node = q.popleft()
            size += 1
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        sizes.append(size)
    return len(sizes), max(sizes) / len(adj)


def normalized_tv(left: Counter, right: Counter) -> float:
    lsum = sum(left.values()) or 1
    rsum = sum(right.values()) or 1
    return 0.5 * sum(
        abs(left[key] / lsum - right[key] / rsum)
        for key in set(left) | set(right)
    )


def graph_features(graph: Any) -> dict[str, Any]:
    labels, adj = adjacency(graph)
    components, lcc = component_summary(adj)
    degree_hist = Counter(len(nbrs) for nbrs in adj)
    fanout_hist = Counter(
        len(adj[idx]) for idx, label in enumerate(labels) if label == -1
    )
    return {
        "node_count": len(labels),
        "cell_count": sum(label != -1 for label in labels),
        "net_count": sum(label == -1 for label in labels),
        "degree_hist": degree_hist,
        "fanout_hist": fanout_hist,
        "component_count": components,
        "lcc_ratio": lcc,
    }


def audit_v61_role_identity(manifest_path: Path, v61_root: Path) -> dict[str, int]:
    manifest = torch.load(manifest_path, map_location="cpu", weights_only=False)
    totals = Counter()
    for record in manifest["partition_records"]:
        partition_id = int(record["partition_id"])
        graph = torch.load(
            v61_root / f"p{partition_id}/free_run/attempts/attempt_0000/decoded_graph.pt",
            map_location="cpu",
            weights_only=False,
        )
        labels = scalar_labels(graph)
        generated = [idx for idx, label in enumerate(labels) if label == 140]
        roles = getattr(graph, "edge_role", graph.edge_attr).reshape(-1)
        for target, node in zip(record["boundary_records"], generated):
            got = Counter(
                int(roles[edge_id])
                for edge_id, (src, dst) in enumerate(graph.edge_index.t().tolist())
                if int(src) == node or int(dst) == node
            )
            expected_load = int(target.get("netlist_local_load_gate_count", 0) or 0)
            expected_driver = int(target.get("netlist_local_driver_gate_count", 0) or 0)
            mismatch = abs(got[1] - expected_load) + abs(got[2] - expected_driver)
            totals["endpoint_count"] += 1
            totals["expected_load_incidence"] += expected_load
            totals["expected_driver_incidence"] += expected_driver
            totals["generated_load_incidence"] += got[1]
            totals["generated_driver_incidence"] += got[2]
            totals["role_incidence_abs_mismatch"] += mismatch
            totals["endpoint_role_mismatch_count"] += int(mismatch > 0)
    return {str(key): int(value) for key, value in totals.items()}


def interface_summary(
    method: str,
    report: dict[str, Any],
    *,
    v61_role_audit: dict[str, int] | None = None,
) -> dict[str, Any]:
    if method == "V6.1":
        target = int(report["total_target_boundary_count"])
        mapped = int(report["total_mapped_boundary_count"])
        missing = int(report["total_missing_target_boundary_count"])
        extra = int(report["total_extra_generated_boundary_count"])
        dropped = int(report["total_dropped_generated_edge_count"])
        return {
            "target_boundary_count": target,
            "native_mapped_boundary_count": mapped,
            "native_missing_boundary_count": missing,
            "native_extra_boundary_count": extra,
            "native_boundary_count_mismatch": missing + extra,
            "native_identity_transport": "canonical_source_pointer_to_manifest_record_order",
            "native_role_identity_available": True,
            "native_role_identity_mismatch": int((v61_role_audit or {}).get("endpoint_role_mismatch_count", 0)),
            "role_identity_audit": v61_role_audit,
            "post_repair_boundary_complete": mapped == target and missing == 0 and extra == 0,
            "role_identity_adapter_ops": int((v61_role_audit or {}).get("role_incidence_abs_mismatch", 0)),
            "repair_ops": int((v61_role_audit or {}).get("role_incidence_abs_mismatch", 0)),
            "dropped_incidence": dropped,
        }
    totals = Counter(report.get("repair_totals", {}))
    target = sum(int(row["target_boundary_count"]) for row in report["partitions"])
    mapped = sum(int(row["mapped_boundary_count"]) for row in report["partitions"])
    synthetic = int(totals.get("synthetic_boundary_edges", 0))
    missing = int(totals.get("missing_boundary_slots", 0))
    extra = int(totals.get("extra_boundary_stubs", 0))
    role_identity_adapter_ops = target
    return {
        "target_boundary_count": target,
        "native_mapped_boundary_count": mapped,
        "native_missing_boundary_count": missing,
        "native_extra_boundary_count": extra,
        "native_boundary_count_mismatch": missing + extra,
        "native_role_identity_available": False,
        "native_role_identity_mismatch": None,
        "native_identity_transport": "unavailable_in_generic_candidate; adapter_assigned_by_canonical_boundary_order",
        "post_repair_boundary_complete": mapped + synthetic == target,
        "role_identity_adapter_ops": role_identity_adapter_ops,
        "structural_adapter_repair_ops": int(report.get("repair_ops_total", 0)),
        "repair_ops": int(report.get("repair_ops_total", 0)) + role_identity_adapter_ops,
        "dropped_incidence": int(totals.get("dropped_incidence", 0)),
    }


def practical_export(
    method: str,
    graph: Any,
    out: Path,
    *,
    label_to_cell: dict[int, str],
    liberty: dict[str, Any],
    liberty_path: Path,
    yosys_bin: str,
    use_edge_roles: bool | None = None,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    fallback_events: list[dict[str, Any]] = []
    records, drivers, loads, warnings, used_specs, issues, cell_summary = choose_gate_nets(
        graph=graph,
        net_id=-1,
        label_to_cell=label_to_cell,
        liberty_specs=liberty,
        # Consume native role/pin metadata when V6.1 produced it. Generic
        # baselines do not carry native identity/role, so their common adapter
        # burden is reported separately and the materializer remains role-blind.
        use_edge_roles=(method == "V6.1") if use_edge_roles is None else use_edge_roles,
        strict_mode=False,
        split_multi_driver_nets=True,
        input_pool_enabled=True,
        enable_helper_input_stages=True,
        allow_input_reuse=True,
        fallback_events=fallback_events,
        fallback_event_context={"method": method},
    )
    module = "assembled_" + method.lower().replace(".", "").replace("-", "_")
    verilog = out / "assembled.practical.v"
    meta = emit_verilog(
        graph,
        records,
        drivers,
        loads,
        used_specs,
        verilog,
        module,
        -1,
        keep_debug=True,
        export_synthetic_outputs_as_ports=True,
        exporter_name="common_scaffold_practical_materializer_v1",
        exporter_header_note="Identical practical materializer for V6.1 and generic baselines.",
    )
    yosys = run_yosys_flow(
        verilog,
        module,
        out,
        liberty_path=liberty_path,
        yosys_bin=yosys_bin,
    )
    repair_breakdown = post_stitch_operation_breakdown(
        issues,
        meta,
        explicit_pin_overlay_complete=(method == "V6.1"),
    )
    result = {
        "method": method,
        "verilog_path": str(verilog),
        "verilog_emitted": verilog.exists(),
        "verilog_metadata": jsonable(meta),
        "exported_cell_count": int(meta.get("cell_count", len(records))),
        "materializer_repair_ops": repair_breakdown["total_ops"],
        "materializer_repair_breakdown": repair_breakdown,
        "materializer_repair_accounting_protocol": (
            POST_STITCH_ACCOUNTING_PROTOCOL
        ),
        "materializer_issue_counter": jsonable(issues),
        "fallback_event_count": len(fallback_events),
        "warnings": warnings[:20],
        "cell_summary": jsonable(cell_summary),
        "yosys": yosys,
    }
    write_json(out / "assembled_practical_export_report.json", result)
    write_json(out / "fallback_events.json", fallback_events)
    return result


def display(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete real-scaffold assembly audit.")
    parser.add_argument("--source-graph", default=str(DEFAULT_SOURCE))
    parser.add_argument("--v61-root", default=str(DEFAULT_V61))
    parser.add_argument("--baseline-root", default=str(DEFAULT_BASELINE))
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-verilog", action="store_true")
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    args = parser.parse_args()

    source = torch.load(args.source_graph, map_location="cpu", weights_only=False)
    v61_root = Path(args.v61_root)
    baseline_root = Path(args.baseline_root)
    methods = {
        "V6.1": {
            "graph": v61_root / "scaffold_replace_all16/hybrid_generated_replace_all_gc_full_projected.pt",
            "export_graph": v61_root / "scaffold_replace_all16/hybrid_generated_replace_all.pt",
            "report": v61_root / "scaffold_replace_all16/scaffold_generated_replace_all_report.json",
        },
        "AutoGraph": {
            "graph": baseline_root / "autograph/hybrid_repaired_scaffold_all_gc_full_projected.pt",
            "export_graph": baseline_root / "autograph/hybrid_repaired_scaffold_all.pt",
            "report": baseline_root / "autograph/baseline_repaired_scaffold_report.json",
        },
        "G2PT": {
            "graph": baseline_root / "g2pt/hybrid_repaired_scaffold_all_gc_full_projected.pt",
            "export_graph": baseline_root / "g2pt/hybrid_repaired_scaffold_all.pt",
            "report": baseline_root / "g2pt/baseline_repaired_scaffold_report.json",
        },
        "DiGress": {
            "graph": baseline_root / "digress/hybrid_repaired_scaffold_all_gc_full_projected.pt",
            "export_graph": baseline_root / "digress/hybrid_repaired_scaffold_all.pt",
            "report": baseline_root / "digress/baseline_repaired_scaffold_report.json",
        },
    }
    ref = graph_features(source)
    out = Path(args.out_dir)
    label_to_cell = load_mapping(args.mapping)
    liberty_path = default_nangate45_liberty()
    liberty = parse_liberty_pin_specs(liberty_path)
    rows = []
    v61_role_audit = audit_v61_role_identity(Path(args.manifest), v61_root)
    for method, paths in methods.items():
        graph = torch.load(paths["graph"], map_location="cpu", weights_only=False)
        features = graph_features(graph)
        interface = interface_summary(
            method,
            json.loads(paths["report"].read_text(encoding="utf-8")),
            v61_role_audit=v61_role_audit if method == "V6.1" else None,
        )
        export = None
        if args.run_verilog:
            export_graph = torch.load(paths["export_graph"], map_location="cpu", weights_only=False)
            export = practical_export(
                method, export_graph, out / "verilog" / method.lower().replace(".", ""),
                label_to_cell=label_to_cell,
                liberty=liberty,
                liberty_path=Path(liberty_path),
                yosys_bin=args.yosys_bin,
            )
        row = {
            "method": method,
            "graph_assembly_success": int(
                interface["post_repair_boundary_complete"]
                and features["node_count"] > 0
            ),
            "boundary_count_mismatch": interface["native_boundary_count_mismatch"],
            "repair_ops": interface["repair_ops"],
            "cell_count": features["cell_count"],
            "reference_cell_count": ref["cell_count"],
            "cell_count_relative_error": abs(features["cell_count"] - ref["cell_count"]) / max(ref["cell_count"], 1),
            "degree_TV": normalized_tv(features["degree_hist"], ref["degree_hist"]),
            "fanout_TV": normalized_tv(features["fanout_hist"], ref["fanout_hist"]),
            "lcc_abs_distance": abs(features["lcc_ratio"] - ref["lcc_ratio"]),
            "relative_components_distance": abs(features["component_count"] - ref["component_count"]) / max(ref["component_count"], 1),
            "component_count": features["component_count"],
            "reference_component_count": ref["component_count"],
            "lcc_ratio": features["lcc_ratio"],
            "reference_lcc_ratio": ref["lcc_ratio"],
            "interface_audit": interface,
            "assembled_verilog": int(bool(export and export["verilog_emitted"])),
            "yosys_check": int(bool(export and export["yosys"].get("yosys_check_pass"))),
            "materializer_repair_ops": export["materializer_repair_ops"] if export else None,
            "export_report": export,
        }
        rows.append(row)

    payload = {
        "version": "real_scaffold_assembly_complete_v1",
        "reference_graph": str(args.source_graph),
        "metric_view": "GC_FULL bidirectional unique-neighbor incidence",
        "fanout_definition": "net-node unique cell-neighbor degree; identical proxy for all methods",
        "verilog_policy": (
            "same practical materializer and Liberty; consume native role/pin metadata when a method "
            "produces it, otherwise use the common role-blind path and count visible-table adapter work"
        ),
        "rows": rows,
    }
    write_json(out / "real_scaffold_assembly_complete.json", payload)
    columns = [
        ("Method", "method"), ("Graph assembly ↑", "graph_assembly_success"),
        ("Boundary count mismatch ↓", "boundary_count_mismatch"),
        ("Repair ops ↓", "repair_ops"), ("Cell count err ↓", "cell_count_relative_error"),
        ("Degree TV ↓", "degree_TV"), ("Fanout TV ↓", "fanout_TV"),
        ("LCC abs. distance ↓", "lcc_abs_distance"),
        ("Rel. components distance ↓", "relative_components_distance"),
        ("Assembled Verilog ↑", "assembled_verilog"), ("Yosys check ↑", "yosys_check"),
        ("Exporter repair ops ↓", "materializer_repair_ops"),
    ]
    lines = [
        "| " + " | ".join(name for name, _ in columns) + " |",
        "|" + "|".join("---" if key == "method" else "---:" for _, key in columns) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(display(row.get(key)) for _, key in columns) + " |")
    (out / "real_scaffold_assembly_complete.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
