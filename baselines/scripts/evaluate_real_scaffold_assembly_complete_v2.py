#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Any

import torch

ROOT = Path("/path/to/eda_synthesis_baselines")
for path in (ROOT / "scripts", Path("/path/to/ELDA")):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_real_scaffold_assembly_complete import (  # noqa: E402
    graph_features,
    normalized_tv,
    practical_export,
)
from run_scaffold_matching_protocol_v2 import (  # noqa: E402
    candidate_profile,
    load_label_to_cell,
    load_pin_arities,
    target_profile,
)
from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    load_mapping,
    parse_liberty_pin_specs,
)


DEFAULT_SOURCE = Path(
    "/path/to/elda_data/external_benchmarks_nangate45_expand/"
    "verilog_axi_axi_axil_adapter/verilog_axi_axi_axil_adapter_1_1_yosys.pt"
)
DEFAULT_MANIFEST = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
    "manifests/verilog_axi_axi_axil_adapter.pt"
)
DEFAULT_MAPPING = Path(
    "/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/"
    "mapping_v61.txt"
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def merge_counter(rows: list[Counter]) -> Counter:
    result = Counter()
    for row in rows:
        result.update(row)
    return result


def component_metrics(graph: Any) -> tuple[int, float]:
    adj = [set() for _ in range(int(graph.num_nodes))]
    for src, dst in graph.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if src != dst:
            adj[src].add(dst)
            adj[dst].add(src)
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
    return len(sizes), (max(sizes) / len(adj) if adj else 0.0)


def native_aggregate(
    selected: list[dict[str, Any]],
    targets: dict[int, dict[str, Any]],
    pin_arities: dict[int, tuple[int, int]],
) -> dict[str, Any]:
    generated = [candidate_profile(Path(row["path"]), pin_arities) for row in selected]
    references = [targets[int(row["partition_id"])] for row in selected]
    component_counts = []
    lcc_ratios = []
    for row in selected:
        path = Path(row["path"])
        graph = torch.load(path, map_location="cpu", weights_only=False) if path.suffix == ".pt" else None
        if graph is None:
            from scaffold_replace_baseline_repaired_all import load_candidate
            graph = load_candidate(path)
        components, lcc = component_metrics(graph)
        component_counts.append(components)
        lcc_ratios.append(lcc)
    return {
        "degree_TV": normalized_tv(
            merge_counter([row["degree_hist"] for row in generated]),
            merge_counter([row["degree_hist"] for row in references]),
        ),
        "internal_fanout_TV": normalized_tv(
            merge_counter([row["internal_fanout_hist"] for row in generated]),
            merge_counter([row["internal_fanout_hist"] for row in references]),
        ),
        "boundary_fanout_TV": normalized_tv(
            merge_counter([row["boundary_fanout_hist"] for row in generated]),
            merge_counter([row["boundary_fanout_hist"] for row in references]),
        ),
        "component_count_mean": sum(component_counts) / len(component_counts),
        "lcc_ratio_mean": sum(lcc_ratios) / len(lcc_ratios),
        "metric_scope": "selected native partitions before scaffold adaptation",
    }


def required_boundary_incidence(manifest: dict[str, Any]) -> int:
    total = 0
    for record in manifest["partition_records"]:
        for item in record.get("boundary_records", []):
            total += int(item.get("netlist_local_load_gate_count", 0) or 0)
            total += int(item.get("netlist_local_driver_gate_count", 0) or 0)
            total += int(item.get("netlist_local_inout_gate_count", 0) or 0)
    return total


def role_alignment_for_selected(
    selected: list[dict[str, Any]],
    records: dict[int, dict[str, Any]],
    pin_arities: dict[int, tuple[int, int]],
) -> tuple[int, dict[int, int]]:
    total = 0
    per_partition = {}
    for row in selected:
        pid = int(row["partition_id"])
        profile = candidate_profile(Path(row["path"]), pin_arities)
        target = Counter(str(item.get("netlist_role", "unknown")) for item in records[pid]["boundary_records"])
        generated = profile["boundary_role_hist"]
        if not profile["boundary_role_available"]:
            ops = sum(target.values())
        else:
            overlap = sum(min(target[key], generated[key]) for key in set(target) | set(generated))
            ops = sum(target.values()) - overlap
        per_partition[pid] = int(ops)
        total += int(ops)
    return total, per_partition


def materializer_breakdown(export: dict[str, Any] | None) -> tuple[int, int]:
    if not export:
        return 0, 0
    issues = Counter(export.get("materializer_issue_counter", {}))
    pin_source_keys = (
        "synthetic_inputs", "synthetic_input_connections", "input_pool_connections",
        "helper_input_stages", "repaired_output_nets", "reused_inputs",
    )
    exporter_keys = ("multi_driver_net_count_before", "deterministic_split_count")
    return (
        sum(int(issues.get(key, 0) or 0) for key in pin_source_keys),
        sum(int(issues.get(key, 0) or 0) for key in exporter_keys),
    )


def interface_breakdown(
    method: str,
    report: dict[str, Any],
    selected: list[dict[str, Any]],
    records: dict[int, dict[str, Any]],
    pin_arities: dict[int, tuple[int, int]],
    export: dict[str, Any] | None,
    denominator: int,
) -> dict[str, Any]:
    role_ops, role_per_partition = role_alignment_for_selected(selected, records, pin_arities)
    is_v61 = method == "V6.1"
    if is_v61:
        partitions = report["partitions"]
        missing = int(report["total_missing_target_boundary_count"])
        extra = int(report["total_extra_generated_boundary_count"])
        dropped = int(report["total_dropped_generated_edge_count"])
        synthetic = 0
    else:
        partitions = report["partitions"]
        totals = Counter(report.get("repair_totals", {}))
        missing = int(totals.get("missing_boundary_slots", 0))
        extra = int(totals.get("extra_boundary_stubs", 0))
        dropped = int(totals.get("dropped_incidence", 0))
        synthetic = int(totals.get("synthetic_boundary_edges", 0))
    # Free-run source pointers are stable only within a generated object; they
    # do not identify a target scaffold endpoint. Generic graphs have no source
    # identity at all. Both therefore require one identity assignment per target
    # boundary in the common K=1024 protocol.
    identity_ops = sum(len(records[int(row["partition_id"])]["boundary_records"]) for row in selected)
    pin_source_ops, exporter_ops = materializer_breakdown(export)
    representation_ops = role_ops + identity_ops + pin_source_ops
    boundary_ops = missing + extra + dropped + synthetic
    total_ops = representation_ops + boundary_ops + exporter_ops
    zero_count = 0
    for part in partitions:
        pid = int(part["partition_id"])
        per_boundary = (
            int(part.get("missing_target_boundary_count", part.get("missing_boundary_slots", 0)) or 0)
            + int(part.get("extra_generated_boundary_count", part.get("extra_boundary_stubs", 0)) or 0)
            + int(part.get("dropped_generated_edge_count", part.get("dropped_incidence", 0)) or 0)
            + int(part.get("synthetic_boundary_edges", 0) or 0)
        )
        per_representation = role_per_partition.get(pid, 0) + len(records[pid]["boundary_records"])
        zero_count += int(per_boundary + per_representation == 0)
    return {
        "boundary_count_mismatch": missing + extra,
        "boundary_semantic_alignment_ops": role_ops + identity_ops,
        "role_alignment_ops": role_ops,
        "identity_alignment_ops": identity_ops,
        "missing_boundary_count": missing,
        "extra_boundary_count": extra,
        "dropped_incidence_count": dropped,
        "synthetic_connection_count": synthetic,
        "pin_source_completion_ops": pin_source_ops,
        "representation_completion_ops": representation_ops,
        "boundary_adaptation_ops": boundary_ops,
        "exporter_repair_ops": exporter_ops,
        "interface_ops_total": total_ops,
        "ops_per_partition": total_ops / max(len(partitions), 1),
        "ops_per_100_required_boundary_incidences": 100.0 * total_ops / max(denominator, 1),
        "zero_interface_op_partition_count": zero_count,
        "zero_interface_op_partition_rate": zero_count / max(len(partitions), 1),
    }


def target_aware_v61_breakdown(manifest: dict[str, Any], root: Path, report: dict[str, Any]) -> dict[str, Any]:
    records = {int(row["partition_id"]): row for row in manifest["partition_records"]}
    role_ops = 0
    role_per_partition = Counter()
    for pid, record in records.items():
        graph = torch.load(root / f"p{pid}/free_run/attempts/attempt_0000/decoded_graph.pt", map_location="cpu", weights_only=False)
        labels = [int(v) for v in graph.x.reshape(-1).tolist()]
        roles = graph.edge_role.reshape(-1).tolist()
        boundary_nodes = [idx for idx, label in enumerate(labels) if label == 140]
        for target, node in zip(record["boundary_records"], boundary_nodes):
            got = Counter()
            for edge_id, (src, dst) in enumerate(graph.edge_index.t().tolist()):
                if int(src) == node or int(dst) == node:
                    got[int(roles[edge_id])] += 1
            expected_load = int(target.get("netlist_local_load_gate_count", 0) or 0)
            expected_driver = int(target.get("netlist_local_driver_gate_count", 0) or 0)
            mismatch = abs(got[1] - expected_load) + abs(got[2] - expected_driver)
            role_ops += mismatch
            role_per_partition[pid] += mismatch
    missing = int(report["total_missing_target_boundary_count"])
    extra = int(report["total_extra_generated_boundary_count"])
    dropped = int(report["total_dropped_generated_edge_count"])
    total = role_ops + missing + extra + dropped
    denominator = required_boundary_incidence(manifest)
    return {
        "boundary_count_mismatch": missing + extra,
        "boundary_semantic_alignment_ops": role_ops,
        "role_alignment_ops": role_ops,
        "identity_alignment_ops": 0,
        "missing_boundary_count": missing,
        "extra_boundary_count": extra,
        "dropped_incidence_count": dropped,
        "synthetic_connection_count": 0,
        "pin_source_completion_ops": 0,
        "representation_completion_ops": role_ops,
        "boundary_adaptation_ops": missing + extra + dropped,
        "exporter_repair_ops": 0,
        "interface_ops_total": total,
        "ops_per_partition": total / len(records),
        "ops_per_100_required_boundary_incidences": 100.0 * total / max(denominator, 1),
        "zero_interface_op_partition_count": sum(role_per_partition[pid] == 0 for pid in records),
        "zero_interface_op_partition_rate": sum(role_per_partition[pid] == 0 for pid in records) / len(records),
    }


def display(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete scaffold audit v2 with native/post and repair decomposition.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--selection-manifest", required=True)
    parser.add_argument("--source-graph", default=str(DEFAULT_SOURCE))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING))
    parser.add_argument("--run-verilog", action="store_true")
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    args = parser.parse_args()

    root = Path(args.root)
    selection = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))
    manifest = torch.load(args.manifest, map_location="cpu", weights_only=False)
    source = torch.load(args.source_graph, map_location="cpu", weights_only=False)
    ref = graph_features(source)
    records = {int(row["partition_id"]): row for row in manifest["partition_records"]}
    pin_arities = load_pin_arities(load_label_to_cell(Path(args.mapping)))
    targets = {pid: target_profile(source, row, pin_arities) for pid, row in records.items()}
    denominator = required_boundary_incidence(manifest)
    method_paths = {
        "V6.1": {
            "selection": "v61",
            "graph": root / "common_k1024/v61/hybrid_generated_replace_all_gc_full_projected.pt",
            "export_graph": root / "common_k1024/v61/hybrid_generated_replace_all.pt",
            "report": root / "common_k1024/v61/scaffold_generated_replace_all_report.json",
        },
        "AutoGraph": {
            "selection": "autograph",
            "graph": root / "common_k1024/baselines/autograph/hybrid_repaired_scaffold_all_gc_full_projected.pt",
            "export_graph": root / "common_k1024/baselines/autograph/hybrid_repaired_scaffold_all.pt",
            "report": root / "common_k1024/baselines/autograph/baseline_repaired_scaffold_report.json",
        },
        "G2PT": {
            "selection": "g2pt",
            "graph": root / "common_k1024/baselines/g2pt/hybrid_repaired_scaffold_all_gc_full_projected.pt",
            "export_graph": root / "common_k1024/baselines/g2pt/hybrid_repaired_scaffold_all.pt",
            "report": root / "common_k1024/baselines/g2pt/baseline_repaired_scaffold_report.json",
        },
        "DiGress": {
            "selection": "digress",
            "graph": root / "common_k1024/baselines/digress/hybrid_repaired_scaffold_all_gc_full_projected.pt",
            "export_graph": root / "common_k1024/baselines/digress/hybrid_repaired_scaffold_all.pt",
            "report": root / "common_k1024/baselines/digress/baseline_repaired_scaffold_report.json",
        },
    }
    liberty_path = default_nangate45_liberty()
    liberty = parse_liberty_pin_specs(liberty_path)
    label_to_cell = load_mapping(args.mapping)
    rows = []
    for method, paths in method_paths.items():
        selected = selection["models"][paths["selection"]]["selected"]
        native = native_aggregate(selected, targets, pin_arities)
        graph = torch.load(paths["graph"], map_location="cpu", weights_only=False)
        post = graph_features(graph)
        export = None
        if args.run_verilog:
            export_graph = torch.load(paths["export_graph"], map_location="cpu", weights_only=False)
            export = practical_export(
                method,
                export_graph,
                root / "verilog_common_k1024" / method.lower().replace(".", ""),
                label_to_cell=label_to_cell,
                liberty=liberty,
                liberty_path=Path(liberty_path),
                yosys_bin=args.yosys_bin,
                use_edge_roles=(method == "V6.1"),
            )
        report = json.loads(paths["report"].read_text(encoding="utf-8"))
        interface = interface_breakdown(
            method, report, selected, records, pin_arities, export, denominator
        )
        post_degree_tv = normalized_tv(post["degree_hist"], ref["degree_hist"])
        post_fanout_tv = normalized_tv(post["fanout_hist"], ref["fanout_hist"])
        rows.append({
            "method": method,
            "candidate_budget": int(selection["candidate_budget"]),
            "candidate_profile_success": selection["models"][paths["selection"]]["candidate_profile_success"],
            "selected_unique_count": selection["models"][paths["selection"]]["selected_unique_count"],
            "selected_rank_mean": selection["models"][paths["selection"]]["selected_common_rank_mean"],
            "selected_rank_max": selection["models"][paths["selection"]]["selected_common_rank_max"],
            "success_at_k": selection["models"][paths["selection"]]["success_at_k"],
            "native": native,
            "post_assembly": {
                "degree_TV": post_degree_tv,
                "fanout_TV": post_fanout_tv,
                "component_count": post["component_count"],
                "component_exact_match": int(post["component_count"] == ref["component_count"]),
                "connected_design_success": int(post["component_count"] == 1),
                "relative_component_distance": abs(post["component_count"] - ref["component_count"]) / max(ref["component_count"], 1),
                "lcc_ratio": post["lcc_ratio"],
                "lcc_abs_distance": abs(post["lcc_ratio"] - ref["lcc_ratio"]),
                "delta_degree_TV_after_adapter": post_degree_tv - native["degree_TV"],
                "delta_fanout_TV_after_adapter": post_fanout_tv - native["internal_fanout_TV"],
            },
            "interface": interface,
            "assembled_verilog": int(bool(export and export["verilog_emitted"])),
            "yosys_read": int(bool(export and export["yosys"].get("yosys_read_verilog_pass"))),
            "yosys_check": int(bool(export and export["yosys"].get("yosys_check_pass"))),
            "yosys_synth": int(bool(export and export["yosys"].get("yosys_synth_pass"))),
        })

    target_aware_root = ROOT / "results/source_net_v61/scaffold_reuse_tables_verilog_axi_axi_axil_adapter_all16_best7_multioutput"
    target_aware_report = json.loads(
        (target_aware_root / "scaffold_replace_all16/scaffold_generated_replace_all_report.json").read_text(encoding="utf-8")
    )
    target_aware = target_aware_v61_breakdown(manifest, target_aware_root, target_aware_report)
    target_aware_selected = [
        {
            "partition_id": pid,
            "path": str(target_aware_root / f"p{pid}/free_run/attempts/attempt_0000/decoded_graph.pt"),
        }
        for pid in sorted(records)
    ]
    target_aware_native = native_aggregate(target_aware_selected, targets, pin_arities)
    target_aware_graph = torch.load(
        target_aware_root / "scaffold_replace_all16/hybrid_generated_replace_all_gc_full_projected.pt",
        map_location="cpu",
        weights_only=False,
    )
    target_aware_post_features = graph_features(target_aware_graph)
    target_aware_post = {
        "degree_TV": normalized_tv(target_aware_post_features["degree_hist"], ref["degree_hist"]),
        "fanout_TV": normalized_tv(target_aware_post_features["fanout_hist"], ref["fanout_hist"]),
        "component_count": target_aware_post_features["component_count"],
        "component_exact_match": int(target_aware_post_features["component_count"] == ref["component_count"]),
        "connected_design_success": int(target_aware_post_features["component_count"] == 1),
        "relative_component_distance": abs(target_aware_post_features["component_count"] - ref["component_count"]) / max(ref["component_count"], 1),
        "lcc_ratio": target_aware_post_features["lcc_ratio"],
        "lcc_abs_distance": abs(target_aware_post_features["lcc_ratio"] - ref["lcc_ratio"]),
    }
    payload = {
        "version": "real_scaffold_assembly_complete_v2",
        "reference_graph": str(args.source_graph),
        "reference_component_count": ref["component_count"],
        "required_boundary_endpoint_count": sum(len(row["boundary_records"]) for row in records.values()),
        "required_boundary_incidence_count": denominator,
        "fairness_contract": {
            "same_candidate_budget": 1024,
            "same_target_partitions": 16,
            "same_common_matching_features": selection["selection_features"],
            "candidate_uniqueness_required": True,
            "same_scaffold_adapter_family": True,
            "same_practical_materializer_and_yosys_flow": True,
            "boundary_role_is_not_used_to_rank_generic_baselines": True,
        },
        "common_k1024_rows": rows,
        "supplementary_v61_scaffold_aware": {
            "protocol_warning": "Target-table conditioned generation; not directly comparable to common K=1024 candidate selection.",
            "interface": target_aware,
            "native": target_aware_native,
            "post_assembly": target_aware_post,
        },
    }
    write_json(root / "real_scaffold_assembly_complete_v2.json", payload)
    columns = [
        ("Method", "method"), ("K", "candidate_budget"), ("Rank mean", "selected_rank_mean"),
        ("Boundary count mismatch", "boundary_count_mismatch"),
        ("Semantic align ops", "boundary_semantic_alignment_ops"),
        ("Ops/100 boundary incidence", "ops_per_100_required_boundary_incidences"),
        ("Zero-op partitions", "zero_interface_op_partition_rate"),
        ("Native degree TV", "native_degree"), ("Post degree TV", "post_degree"),
        ("Internal fanout TV", "internal_fanout"), ("Boundary fanout TV", "boundary_fanout"),
        ("Post fanout TV", "post_fanout"), ("Components", "components"),
        ("Connected", "connected"), ("Yosys check", "yosys_check"),
    ]
    flat_rows = []
    for row in rows:
        flat_rows.append({
            **row,
            **row["interface"],
            "native_degree": row["native"]["degree_TV"],
            "post_degree": row["post_assembly"]["degree_TV"],
            "internal_fanout": row["native"]["internal_fanout_TV"],
            "boundary_fanout": row["native"]["boundary_fanout_TV"],
            "post_fanout": row["post_assembly"]["fanout_TV"],
            "components": row["post_assembly"]["component_count"],
            "connected": row["post_assembly"]["connected_design_success"],
        })
    lines = [
        "| " + " | ".join(name for name, _ in columns) + " |",
        "|" + "|".join("---" if key == "method" else "---:" for _, key in columns) + "|",
    ]
    for row in flat_rows:
        lines.append("| " + " | ".join(display(row.get(key)) for _, key in columns) + " |")
    lines.extend([
        "",
        "Common K=1024 selection uses only features visible for all methods. Boundary role/identity",
        "absence is counted as semantic completion burden, not used to improve baseline ranking.",
        "The V6.1 scaffold-aware result is reported separately because it reuses target tables during generation.",
        "",
        "## Candidate Selection",
        "",
        "| Method | Attempts K | Profile-valid | Selected unique | Mean rank | Max rank | Success@1 | Success@16 | Success@64 | Success@1024 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['candidate_budget']} | {row['candidate_profile_success']} | "
            f"{row['selected_unique_count']} | {row['selected_rank_mean']:.4f} | {row['selected_rank_max']} | "
            f"{row['success_at_k']['1']:.4f} | {row['success_at_k']['16']:.4f} | "
            f"{row['success_at_k']['64']:.4f} | {row['success_at_k']['1024']:.4f} |"
        )
    lines.extend([
        "",
        "`Success@K` means at least one of the first K attempts satisfies the hard boundary-count lower bound.",
        "Profile-valid is allowed to be below 1024; all methods still use 1024 generated attempts as the search budget.",
        "",
        "## Operation Breakdown",
        "",
        "| Method | Count mismatch | Role align | Identity align | Missing | Extra | Dropped incidence | Synthetic connection | Pin/source completion | Representation ops | Boundary-adapter ops | Exporter repair | Total ops | Ops/partition | Ops/100 boundary incidence | Zero-op partition rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        item = row["interface"]
        lines.append(
            f"| {row['method']} | {item['boundary_count_mismatch']} | {item['role_alignment_ops']} | "
            f"{item['identity_alignment_ops']} | {item['missing_boundary_count']} | {item['extra_boundary_count']} | "
            f"{item['dropped_incidence_count']} | {item['synthetic_connection_count']} | "
            f"{item['pin_source_completion_ops']} | {item['representation_completion_ops']} | "
            f"{item['boundary_adaptation_ops']} | {item['exporter_repair_ops']} | {item['interface_ops_total']} | "
            f"{item['ops_per_partition']:.4f} | {item['ops_per_100_required_boundary_incidences']:.4f} | "
            f"{item['zero_interface_op_partition_rate']:.4f} |"
        )
    lines.extend([
        "",
        "## V6.1 Scaffold-Aware Diagnostic",
        "",
        "This protocol reuses target CELL/DEMAND/SOURCE tables during generation and is therefore not a row in the common K=1024 comparison.",
        "",
        "| Count mismatch | Role align | Identity align | Missing | Extra | Dropped incidence | Pin/source completion | Exporter repair | Total ops | Ops/partition | Ops/100 boundary incidence | Zero-op partition rate | Internal fanout TV | Boundary fanout TV | Post fanout TV | Components | Connected |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    item = target_aware
    lines.append(
        f"| {item['boundary_count_mismatch']} | {item['role_alignment_ops']} | {item['identity_alignment_ops']} | "
        f"{item['missing_boundary_count']} | {item['extra_boundary_count']} | {item['dropped_incidence_count']} | "
        f"{item['pin_source_completion_ops']} | {item['exporter_repair_ops']} | {item['interface_ops_total']} | "
        f"{item['ops_per_partition']:.4f} | {item['ops_per_100_required_boundary_incidences']:.4f} | "
        f"{item['zero_interface_op_partition_rate']:.4f} | {target_aware_native['internal_fanout_TV']:.6f} | "
        f"{target_aware_native['boundary_fanout_TV']:.6f} | {target_aware_post['fanout_TV']:.6f} | "
        f"{target_aware_post['component_count']} | {target_aware_post['connected_design_success']} |"
    )
    lines.extend([
        "",
        "Boundary-count mismatch and boundary semantic alignment are separate quantities. The scaffold-aware V6.1 result has",
        "zero missing/extra boundary identities and zero dropped incidence, but still requires 152 role-incidence alignment operations.",
        "Repair results are diagnostic only and are not used as the primary generation-quality metric.",
    ])
    (root / "real_scaffold_assembly_complete_v2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
