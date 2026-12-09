#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT = Path("/path/to/eda_synthesis_baselines")
for path in (ROOT / "scripts", Path("/path/to/ELDA")):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_axis_scaffold_assembly_final import (  # noqa: E402
    incidence_features,
    native_semantic_burden,
)
from evaluate_real_scaffold_assembly_complete import normalized_tv, practical_export  # noqa: E402
from evaluate_real_scaffold_assembly_complete_v2 import native_aggregate  # noqa: E402
from run_scaffold_matching_protocol_v2 import (  # noqa: E402
    load_label_to_cell,
    load_pin_arities,
    target_profile,
)
from repair_operation_accounting import (  # noqa: E402
    POST_STITCH_ACCOUNTING_PROTOCOL,
)
from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    load_mapping,
    parse_liberty_pin_specs,
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def boundary_diagnostics(method: str, report: dict[str, Any]) -> dict[str, int]:
    if method == "V6.1":
        role_mismatch_pairs = sum(
            int(int(pair.get("role_alignment_ops", 0)) > 0)
            for row in report.get("partitions", [])
            for pair in row.get("boundary_endpoint_assignment", {}).get("pairs", [])
        )
        return {
            "missing_boundary_count": int(report.get("total_missing_target_boundary_count", 0)),
            "extra_boundary_count": int(report.get("total_extra_generated_boundary_count", 0)),
            "many_to_one_boundary_merge_count": int(report.get("total_many_to_one_boundary_merge_count", 0)),
            "one_to_many_boundary_split_count": int(report.get("total_one_to_many_boundary_split_count", 0)),
            "dropped_incidence_count": int(report.get("total_dropped_generated_edge_count", 0)),
            "role_mismatch_pair_count": int(role_mismatch_pairs),
            "allocator_violation_count": int(report.get("total_primary_fanout_capacity_violation_count", 0))
            + int(report.get("total_extra_boundary_fanout_violation_count", 0))
            + int(report.get("total_extra_boundary_same_cell_collision_violation_count", 0))
            + int(report.get("total_extra_boundary_scaffold_component_violation_count", 0)),
            "allocator_fallback_count": int(report.get("total_extra_boundary_fallback_count", 0)),
        }
    totals = Counter(report.get("repair_totals", {}))
    return {
        "missing_boundary_count": int(totals.get("missing_boundary_slots", 0)),
        "extra_boundary_count": int(totals.get("extra_boundary_stubs", 0)),
        "many_to_one_boundary_merge_count": int(totals.get("many_to_one_boundary_merges", 0)),
        "one_to_many_boundary_split_count": int(totals.get("one_to_many_boundary_splits", 0)),
        "dropped_incidence_count": int(totals.get("dropped_incidence", 0)),
        "role_mismatch_pair_count": int(sum(row.get("target_boundary_count", 0) for row in report.get("partitions", []))),
        "allocator_violation_count": int(totals.get("primary_fanout_capacity_violations", 0))
        + int(totals.get("fanout_limit_violations", 0))
        + int(totals.get("same_cell_collision_violations", 0))
        + int(totals.get("scaffold_component_violations", 0)),
        "allocator_fallback_count": int(totals.get("constrained_merge_fallbacks", 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--selection-manifest", required=True)
    parser.add_argument("--v61-root", required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--mapping",
        default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt",
    )
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    args = parser.parse_args()

    out = Path(args.out_dir)
    manifest = torch.load(args.manifest, map_location="cpu", weights_only=False)
    source = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    selection = json.loads(Path(args.selection_manifest).read_text(encoding="utf-8"))
    label_to_cell_names = load_label_to_cell(Path(args.mapping))
    pin_arities = load_pin_arities(label_to_cell_names)
    targets = {
        int(row["partition_id"]): target_profile(source, row, pin_arities)
        for row in manifest["partition_records"]
    }
    reference = incidence_features(source)
    liberty_path = default_nangate45_liberty()
    liberty = parse_liberty_pin_specs(liberty_path)
    export_mapping = load_mapping(args.mapping)

    v61_root = Path(args.v61_root)
    baseline_root = Path(args.baseline_root)
    methods = {
        "V6.1": (
            "v61",
            v61_root / "hybrid_generated_replace_all.pt",
            v61_root / "scaffold_generated_replace_all_report.json",
            True,
        ),
        "AutoGraph": (
            "autograph",
            baseline_root / "autograph/hybrid_repaired_scaffold_all.pt",
            baseline_root / "autograph/baseline_repaired_scaffold_report.json",
            True,
        ),
        "G2PT": (
            "g2pt",
            baseline_root / "g2pt/hybrid_repaired_scaffold_all.pt",
            baseline_root / "g2pt/baseline_repaired_scaffold_report.json",
            True,
        ),
        "DiGress": (
            "digress",
            baseline_root / "digress/hybrid_repaired_scaffold_all.pt",
            baseline_root / "digress/baseline_repaired_scaffold_report.json",
            True,
        ),
    }
    rows = []
    for method, (selection_key, graph_path, report_path, use_roles) in methods.items():
        graph = torch.load(graph_path, map_location="cpu", weights_only=False)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        selected = selection["models"][selection_key]["selected"]
        native = native_aggregate(selected, targets, pin_arities)
        semantic = native_semantic_burden(method, selected, pin_arities)
        boundary = boundary_diagnostics(method, report)
        post = incidence_features(graph)
        export = practical_export(
            method,
            graph,
            out / "verilog" / method.lower().replace(".", ""),
            label_to_cell=export_mapping,
            liberty=liberty,
            liberty_path=Path(liberty_path),
            yosys_bin=args.yosys_bin,
            use_edge_roles=use_roles,
        )
        boundary_adapter_ops = (
            boundary["many_to_one_boundary_merge_count"]
            + boundary["one_to_many_boundary_split_count"]
            + boundary["dropped_incidence_count"]
        )
        materializer_ops = int(export.get("materializer_repair_ops", 0))
        total_ops = (
            int(semantic["native_semantic_completion_ops"])
            + boundary_adapter_ops
            + materializer_ops
        )
        rows.append({
            "method": method,
            "native": native,
            "native_semantic": semantic,
            "boundary": boundary,
            "post_assembly": {
                "node_count": post["node_count"],
                "cell_count": post["cell_count"],
                "incidence_edge_count": post["incidence_edge_count"],
                "degree_TV": normalized_tv(post["degree_hist"], reference["degree_hist"]),
                "net_incidence_degree_TV": normalized_tv(
                    post["net_incidence_degree_hist"], reference["net_incidence_degree_hist"]
                ),
                "component_count": post["component_count"],
                "isolated_node_count": post["isolated_node_count"],
                "nonisolated_component_count": post["nonisolated_component_count"],
                "relative_component_distance": abs(post["component_count"] - reference["component_count"])
                / max(reference["component_count"], 1),
                "lcc_ratio": post["lcc_ratio"],
                "lcc_W1": abs(post["lcc_ratio"] - reference["lcc_ratio"]),
            },
            "representation_completion_ops": int(semantic["native_semantic_completion_ops"]),
            "boundary_adapter_ops": int(boundary_adapter_ops),
            "materializer_repair_ops": materializer_ops,
            "repair_ops_total": int(total_ops),
            "yosys_read": int(export["yosys"].get("yosys_read_verilog_pass", False)),
            "yosys_check": int(export["yosys"].get("yosys_check_pass", False)),
            "yosys_synth": int(export["yosys"].get("yosys_synth_pass", False)),
            "export": export,
        })

    payload = {
        "version": "constrained_component_aware_scaffold_adapter_v1",
        "post_stitch_accounting_protocol": POST_STITCH_ACCOUNTING_PROTOCOL,
        "design_id": manifest["design_id"],
        "reference": {key: value for key, value in reference.items() if not key.endswith("_hist")},
        "metric_view": {
            "name": "common canonical undirected cell-net incidence",
            "reciprocal_edges_deduplicated": True,
            "same_view_for_all_methods": True,
            "exact_v5_codec": False,
            "reason": "The source full graph and generic baselines do not carry lossless V5 edge role/pin metadata.",
        },
        "metadata_policy": {
            "retained_scaffold": "exact Yosys-JSON/Liberty contract after graph label+edge-count match",
            "generated_v61": "native edge role and pin identity",
            "generated_generic_baselines": "unknown role/pin; counted as representation completion burden",
            "mixed_metadata_consumed_by_common_materializer": True,
        },
        "selection_note": "Fixed K=1024 selection supplied by selection_manifest; no post-assembly metric affects this table.",
        "rows": rows,
    }
    write_json(out / "constrained_scaffold_comparison.json", payload)

    lines = [
        "# Constrained scaffold adapter comparison",
        "",
        "Reciprocal GC_FULL edges are deduplicated for every method. Repair results are diagnostic and are not native generation-quality metrics.",
        "",
        "| Method | Native degree TV | Native boundary fanout TV | Post degree TV | Post net-incidence TV | Components | Isolated | LCC W1 | Representation completion | Boundary mismatch (diag.) | Many-to-one | One-to-many | Dropped incidence | Allocator violations | Materializer repair | Total repair ops | Yosys check |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        native, post, boundary = row["native"], row["post_assembly"], row["boundary"]
        mismatch = boundary["missing_boundary_count"] + boundary["extra_boundary_count"]
        lines.append(
            f"| {row['method']} | {native['degree_TV']:.6f} | {native['boundary_fanout_TV']:.6f} | "
            f"{post['degree_TV']:.6f} | {post['net_incidence_degree_TV']:.6f} | "
            f"{post['component_count']} | {post['isolated_node_count']} | {post['lcc_W1']:.6f} | "
            f"{row['representation_completion_ops']} | {mismatch} | "
            f"{boundary['many_to_one_boundary_merge_count']} | {boundary['one_to_many_boundary_split_count']} | "
            f"{boundary['dropped_incidence_count']} | {boundary['allocator_violation_count']} | "
            f"{row['materializer_repair_ops']} | {row['repair_ops_total']} | {row['yosys_check']} |"
        )
    (out / "constrained_scaffold_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out / "constrained_scaffold_comparison.md")


if __name__ == "__main__":
    main()
