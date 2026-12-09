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

from evaluate_real_scaffold_assembly_complete import normalized_tv, practical_export  # noqa: E402
from evaluate_real_scaffold_assembly_complete_v2 import (  # noqa: E402
    materializer_breakdown,
    native_aggregate,
    required_boundary_incidence,
)
from run_scaffold_matching_protocol_v2 import (  # noqa: E402
    load_label_to_cell,
    load_pin_arities,
    target_profile,
)
from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    load_mapping,
    parse_liberty_pin_specs,
)
from scaffold_replace_baseline_repaired_all import load_candidate  # noqa: E402


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def incidence_features(graph: Any) -> dict[str, Any]:
    labels = [-1 if int(v) in {-1, 139, 140} else int(v) for v in graph.x.reshape(-1).tolist()]
    incidence: set[tuple[int, int]] = set()
    for src, dst in graph.edge_index.t().tolist():
        src, dst = int(src), int(dst)
        if src == dst or not (0 <= src < len(labels) and 0 <= dst < len(labels)):
            continue
        if (labels[src] == -1) == (labels[dst] == -1):
            continue
        incidence.add(tuple(sorted((src, dst))))
    adj = [set() for _ in labels]
    for left, right in incidence:
        adj[left].add(right)
        adj[right].add(left)
    seen: set[int] = set()
    sizes = []
    for start in range(len(adj)):
        if start in seen:
            continue
        queue = deque([start])
        seen.add(start)
        size = 0
        while queue:
            node = queue.popleft()
            size += 1
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        sizes.append(size)
    degree = Counter(len(nbrs) for nbrs in adj)
    # The source full graph has no trustworthy source/load roles. This is
    # therefore total net incidence degree, not load-only fanout.
    net_incidence_degree = Counter(len(adj[idx]) for idx, label in enumerate(labels) if label == -1)
    node_count = len(labels)
    edge_count = len(incidence)
    return {
        "node_count": node_count,
        "cell_count": sum(label != -1 for label in labels),
        "net_count": sum(label == -1 for label in labels),
        "incidence_edge_count": edge_count,
        "density": 2.0 * edge_count / max(node_count * (node_count - 1), 1),
        "average_degree": 2.0 * edge_count / max(node_count, 1),
        "degree_hist": degree,
        "net_incidence_degree_hist": net_incidence_degree,
        "component_count": len(sizes),
        "isolated_node_count": sum(size == 1 for size in sizes),
        "nonisolated_component_count": sum(size > 1 for size in sizes),
        "lcc_ratio": max(sizes) / max(node_count, 1) if sizes else 0.0,
    }


def interface_breakdown(
    method: str,
    report: dict[str, Any],
    export: dict[str, Any],
    *,
    target_endpoint_count: int,
    required_incidence: int,
    native_semantic: dict[str, Any],
) -> dict[str, Any]:
    pin_source, exporter = materializer_breakdown(export)
    if method == "V6.1":
        missing = int(report["total_missing_target_boundary_count"])
        extra = int(report["total_extra_generated_boundary_count"])
        dropped = int(report["total_dropped_generated_edge_count"])
        role_incidence = int(report.get("total_role_alignment_ops", 0))
        role = sum(
            int(int(pair.get("role_alignment_ops", 0)) > 0)
            for row in report.get("partitions", [])
            for pair in row.get("boundary_endpoint_assignment", {}).get("pairs", [])
        )
        identity = target_endpoint_count
        synthetic = 0
        incidence_alignment = int(report.get("total_incidence_alignment_ops", 0))
    else:
        totals = Counter(report.get("repair_totals", {}))
        missing = int(totals.get("missing_boundary_slots", 0))
        extra = int(totals.get("extra_boundary_stubs", 0))
        dropped = int(totals.get("dropped_incidence", 0))
        synthetic = int(totals.get("synthetic_boundary_edges", 0))
        role = target_endpoint_count
        role_incidence = required_incidence
        identity = target_endpoint_count
        incidence_alignment = sum(
            int(row.get("incidence_alignment_ops", 0)) for row in report.get("partitions", [])
        )
    scaffold_semantic = role + identity
    native_completion = int(native_semantic["native_semantic_completion_ops"])
    representation = native_completion + scaffold_semantic
    boundary = missing + extra + dropped + synthetic
    total = representation + boundary + pin_source + exporter
    return {
        "boundary_count_mismatch": missing + extra,
        "role_alignment_ops": role,
        "role_incidence_alignment_diagnostic": role_incidence,
        "identity_alignment_ops": identity,
        "incidence_alignment_diagnostic": incidence_alignment,
        "missing_boundary_count": missing,
        "extra_boundary_count": extra,
        "dropped_incidence_count": dropped,
        "synthetic_connection_count": synthetic,
        "pin_source_completion_ops": pin_source,
        "post_stitch_pin_source_completion_ops": pin_source,
        "native_semantic_completion_ops": native_completion,
        "scaffold_semantic_alignment_ops": scaffold_semantic,
        "representation_completion_ops": representation,
        "boundary_adaptation_ops": boundary,
        "exporter_repair_ops": exporter,
        "repair_ops_total": total,
        "repair_ops_per_partition": total / 16.0,
        "repair_ops_per_100_required_boundary_incidences": 100.0 * total / max(required_incidence, 1),
    }


def native_semantic_burden(
    method: str,
    selected: list[dict[str, Any]],
    pin_arities: dict[int, tuple[int, int]],
) -> dict[str, Any]:
    cells = required_inputs = output_sources = graph_edges = 0
    strict_pass = 0
    for row in selected:
        path = Path(row["path"])
        graph = (
            torch.load(path, map_location="cpu", weights_only=False)
            if path.suffix == ".pt" and method == "V6.1"
            else load_candidate(path)
        )
        labels = [int(value) for value in graph.x.reshape(-1).tolist()]
        cell_labels = [label for label in labels if label in pin_arities]
        cells += len(cell_labels)
        required_inputs += sum(pin_arities[label][0] for label in cell_labels)
        output_sources += sum(pin_arities[label][1] for label in cell_labels)
        graph_edges += int(graph.edge_index.size(1))
        if method == "V6.1":
            report_path = path.parent / "report.json"
            if report_path.exists():
                strict_pass += int(bool(json.loads(report_path.read_text(encoding="utf-8")).get("strict_pass")))
    if method == "V6.1":
        pin_imputation = source_imputation = assignment_imputation = 0
    else:
        # Generic graphs carry typed nodes and adjacency, but no Liberty pin
        # identity, output-source identity, or source-to-load assignment.
        pin_imputation = required_inputs
        source_imputation = output_sources
        assignment_imputation = required_inputs
    total = pin_imputation + source_imputation + assignment_imputation
    return {
        "selected_partition_count": len(selected),
        "native_strict_pass_count": strict_pass if method == "V6.1" else None,
        "cell_count": cells,
        "required_input_pin_slot_count": required_inputs,
        "output_source_slot_count": output_sources,
        "native_graph_edge_count": graph_edges,
        "pin_identity_imputation_ops": pin_imputation,
        "source_identity_imputation_ops": source_imputation,
        "source_load_assignment_imputation_ops": assignment_imputation,
        "native_semantic_completion_ops": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--selection-manifest", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-graph", required=True)
    parser.add_argument(
        "--mapping",
        default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt",
    )
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    args = parser.parse_args()

    root = Path(args.root)
    selection = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))
    manifest = torch.load(args.manifest, map_location="cpu", weights_only=False)
    source = torch.load(args.source_graph, map_location="cpu", weights_only=False)
    reference = incidence_features(source)
    pin_arities = load_pin_arities(load_label_to_cell(Path(args.mapping)))
    records = {int(row["partition_id"]): row for row in manifest["partition_records"]}
    targets = {pid: target_profile(source, row, pin_arities) for pid, row in records.items()}
    target_endpoint_count = sum(len(row.get("boundary_records", [])) for row in records.values())
    required_incidence = required_boundary_incidence(manifest)
    liberty_path = default_nangate45_liberty()
    liberty = parse_liberty_pin_specs(liberty_path)
    label_to_cell = load_mapping(args.mapping)

    methods = {
        "V6.1": ("v61", root / "common_k1024/v61/hybrid_generated_replace_all.pt", root / "common_k1024/v61/hybrid_generated_replace_all_gc_full_projected.pt", root / "common_k1024/v61/scaffold_generated_replace_all_report.json"),
        "AutoGraph": ("autograph", root / "common_k1024/baselines/autograph/hybrid_repaired_scaffold_all.pt", root / "common_k1024/baselines/autograph/hybrid_repaired_scaffold_all_gc_full_projected.pt", root / "common_k1024/baselines/autograph/baseline_repaired_scaffold_report.json"),
        "G2PT": ("g2pt", root / "common_k1024/baselines/g2pt/hybrid_repaired_scaffold_all.pt", root / "common_k1024/baselines/g2pt/hybrid_repaired_scaffold_all_gc_full_projected.pt", root / "common_k1024/baselines/g2pt/baseline_repaired_scaffold_report.json"),
        "DiGress": ("digress", root / "common_k1024/baselines/digress/hybrid_repaired_scaffold_all.pt", root / "common_k1024/baselines/digress/hybrid_repaired_scaffold_all_gc_full_projected.pt", root / "common_k1024/baselines/digress/baseline_repaired_scaffold_report.json"),
    }
    rows = []
    for method, (selection_key, raw_path, projected_path, report_path) in methods.items():
        selected = selection["models"][selection_key]["selected"]
        native = native_aggregate(selected, targets, pin_arities)
        native_semantic = native_semantic_burden(method, selected, pin_arities)
        raw_graph = torch.load(raw_path, map_location="cpu", weights_only=False)
        projected = torch.load(projected_path, map_location="cpu", weights_only=False)
        post = incidence_features(projected)
        export = practical_export(
            method,
            raw_graph,
            root / "verilog_common_k1024" / method.lower().replace(".", ""),
            label_to_cell=label_to_cell,
            liberty=liberty,
            liberty_path=Path(liberty_path),
            yosys_bin=args.yosys_bin,
            use_edge_roles=(method == "V6.1"),
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        repair = interface_breakdown(
            method, report, export,
            target_endpoint_count=target_endpoint_count,
            required_incidence=required_incidence,
            native_semantic=native_semantic,
        )
        model_selection = selection["models"][selection_key]
        rows.append({
            "method": method,
            "attempt_budget": int(selection["candidate_budget"]),
            "profile_valid_count": int(model_selection["candidate_profile_success"]),
            "selected_unique_count": int(model_selection["selected_unique_count"]),
            "selected_rank_mean": float(model_selection["selected_common_rank_mean"]),
            "native": native,
            "native_semantic": native_semantic,
            "repair": repair,
            "v5_compatible_post": {
                "node_count": post["node_count"],
                "cell_count": post["cell_count"],
                "net_count": post["net_count"],
                "incidence_edge_count": post["incidence_edge_count"],
                "density_abs_distance": abs(post["density"] - reference["density"]),
                "average_degree_abs_distance": abs(post["average_degree"] - reference["average_degree"]),
                "degree_TV": normalized_tv(post["degree_hist"], reference["degree_hist"]),
                "net_incidence_degree_TV": normalized_tv(
                    post["net_incidence_degree_hist"],
                    reference["net_incidence_degree_hist"],
                ),
                "component_count": post["component_count"],
                "isolated_node_count": post["isolated_node_count"],
                "nonisolated_component_count": post["nonisolated_component_count"],
                "relative_component_distance": abs(post["component_count"] - reference["component_count"]) / max(reference["component_count"], 1),
                "lcc_ratio": post["lcc_ratio"],
                "lcc_W1": abs(post["lcc_ratio"] - reference["lcc_ratio"]),
            },
            "verilog": int(export["verilog_emitted"]),
            "yosys_read": int(export["yosys"].get("yosys_read_verilog_pass", False)),
            "yosys_check": int(export["yosys"].get("yosys_check_pass", False)),
            "yosys_synth": int(export["yosys"].get("yosys_synth_pass", False)),
            "materializer": export,
        })

    payload = {
        "version": "axis_scaffold_fixed_k1024_endpoint_aware_v1",
        "design_id": manifest["design_id"],
        "reference": {key: value for key, value in reference.items() if not key.endswith("_hist")},
        "target_partition_count": len(records),
        "required_boundary_endpoint_count": target_endpoint_count,
        "required_boundary_incidence_count": required_incidence,
        "metric_view": {
            "name": "V5-compatible canonical cell-net incidence",
            "definition": "Normalize {-1,139,140} as net/source; retain unique undirected cell-net incidence only.",
            "exact_v5_codec": False,
            "reason": "The original full graph and generic baselines lack V5-required edge_role and edge_pin_id metadata.",
            "single_design_W1_note": "For scalar full-design quantities, W1 between one generated and one reference design equals absolute distance.",
        },
        "fairness": {
            "same_attempt_budget": 1024,
            "same_target_design": True,
            "same_16_target_partitions": True,
            "same_common_candidate_matcher": True,
            "same_unique_selection_constraint": True,
            "same_endpoint_assignment_family": True,
            "same_practical_materializer_and_yosys": True,
        },
        "rows": rows,
    }
    write_json(root / "axis_scaffold_final_table.json", payload)

    lines = [
        "# Fixed-budget full-design scaffold assembly",
        "",
        "Primary post-assembly graph metrics use the same V5-compatible canonical cell-net incidence view for the source design and every method.",
        "This is not called exact V5 tokenize/decode because the original full graph and generic baselines do not contain V5 pin/role metadata.",
        "",
        "## Final Table",
        "",
        "| Method | K | Profile valid | Selected unique | Native semantic repair | Scaffold/boundary repair | Post-stitch completion | Total diagnostic ops | Density W1 | Avg-degree W1 | Degree TV | Net-incidence degree TV | Components | Isolated | LCC W1 | Yosys check |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        r, q = row["repair"], row["v5_compatible_post"]
        lines.append(
            f"| {row['method']} | {row['attempt_budget']} | {row['profile_valid_count']} | {row['selected_unique_count']} | "
            f"{r['native_semantic_completion_ops']} | "
            f"{r['scaffold_semantic_alignment_ops'] + r['boundary_adaptation_ops']} | "
            f"{r['post_stitch_pin_source_completion_ops'] + r['exporter_repair_ops']} | "
            f"{r['repair_ops_total']} | {q['density_abs_distance']:.6f} | "
            f"{q['average_degree_abs_distance']:.6f} | {q['degree_TV']:.6f} | "
            f"{q['net_incidence_degree_TV']:.6f} | {q['component_count']} | "
            f"{q['isolated_node_count']} | "
            f"{q['lcc_W1']:.6f} | {row['yosys_check']} |"
        )
    lines.extend([
        "",
        "## Native Semantic Completion",
        "",
        "| Method | Native strict pass | Cells | Required input slots | Output source slots | Pin identity imputation | Source identity imputation | Source-load assignment imputation | Native semantic ops |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        n = row["native_semantic"]
        strict = "N/A" if n["native_strict_pass_count"] is None else n["native_strict_pass_count"]
        lines.append(
            f"| {row['method']} | {strict} | {n['cell_count']} | {n['required_input_pin_slot_count']} | "
            f"{n['output_source_slot_count']} | {n['pin_identity_imputation_ops']} | "
            f"{n['source_identity_imputation_ops']} | {n['source_load_assignment_imputation_ops']} | "
            f"{n['native_semantic_completion_ops']} |"
        )
    lines.extend([
        "",
        "## Repair Breakdown",
        "",
        "| Method | Native semantic | Count mismatch | Role endpoints | Identity align | Missing | Extra | Dropped | Synthetic | Scaffold semantic | Boundary adaptation | Post-stitch pin/source | Exporter repair | Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        r = row["repair"]
        lines.append(
            f"| {row['method']} | {r['native_semantic_completion_ops']} | {r['boundary_count_mismatch']} | "
            f"{r['role_alignment_ops']} | {r['identity_alignment_ops']} | {r['missing_boundary_count']} | "
            f"{r['extra_boundary_count']} | {r['dropped_incidence_count']} | {r['synthetic_connection_count']} | "
            f"{r['scaffold_semantic_alignment_ops']} | {r['boundary_adaptation_ops']} | "
            f"{r['post_stitch_pin_source_completion_ops']} | {r['exporter_repair_ops']} | {r['repair_ops_total']} |"
        )
    lines.extend([
        "",
        "Repair results are diagnostic only. Role endpoint operations and role-incidence diagnostics are reported separately so unlike units are not mixed in the total.",
        "Generic graph candidates lack native pin/source/role identity; their deterministic completion is counted, not credited as generation success.",
    ])
    (root / "axis_scaffold_final_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(root / "axis_scaffold_final_table.md")


if __name__ == "__main__":
    main()
