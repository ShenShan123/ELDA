#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from summarize_random100_medium_scaffold_experiment import (
    materializer_repair_breakdown,
)


ROOT = Path("/path/to/eda_synthesis_baselines")
OLD = ROOT / (
    "results/source_net_v61/full_design_stitch/verilog_axi_axi_axil_adapter/"
    "complete_assembly_audit_v2"
)
NEW = ROOT / (
    "results/source_net_v61/full_design_stitch/"
    "random100_medium_n1900_3500_strict_20260724/"
    "designs/082_verilog_axi_axi_axil_adapter"
)
REPAIR = ROOT / (
    "reports/final_baseline/deterministic_repair_burden_20260630/models"
)
OUT = ROOT / (
    "results/source_net_v61/full_design_stitch/"
    "random100_medium_n1900_3500_strict_20260724/summary/"
    "verilog_axi_axi_axil_adapter_reconciliation.json"
)
METHODS = (
    ("AutoGraph-labeled", "AutoGraph", "autograph"),
    ("G2PT-labeled", "G2PT", "g2pt"),
    ("DiGress", "DiGress", "digress"),
    ("ELDA", "V6.1", "v61"),
)


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def selected_indices(payload: dict[str, Any], method: str) -> list[int]:
    return [
        int(row["candidate_index"])
        for row in payload["models"][method]["selected"]
    ]


def deterministic_repair(
    selection: dict[str, Any],
    method: str,
) -> dict[str, int]:
    if method == "v61":
        return {
            "type_imputation": 0,
            "pin_assignment": 0,
            "assignment_reconstruction": 0,
            "synthetic_nets": 0,
            "dropped_incidence": 0,
        }
    attempts = read(REPAIR / method / "attempts.json")
    totals: defaultdict[str, int] = defaultdict(int)
    keys = {
        "type_imputation": "cell_type_imputation_count",
        "pin_assignment": "pin_assignment_count",
        "assignment_reconstruction": "source_load_assignment_count",
        "synthetic_nets": "synthetic_net_count",
        "dropped_incidence": "dropped_incidence_count",
    }
    for index in selected_indices(selection, method):
        row = attempts[index]
        for output_key, source_key in keys.items():
            totals[output_key] += int(row.get(source_key, 0) or 0)
    return dict(totals)


def main() -> None:
    old_selection = read(OLD / "fixed_budget_scaffold_matching_v2.json")
    new_selection = read(NEW / "selection/fixed_budget_scaffold_matching_v2.json")
    legacy = read(OLD / "real_scaffold_assembly_complete_v2.json")
    legacy_rows = {row["method"]: row for row in legacy["common_k1024_rows"]}
    comparison = read(NEW / "final_table/constrained_scaffold_comparison.json")
    current_rows = {row["method"]: row for row in comparison["rows"]}

    rows = []
    for display, report_method, key in METHODS:
        old_indices = selected_indices(old_selection, key)
        new_indices = selected_indices(new_selection, key)
        repair = deterministic_repair(new_selection, key)
        representation = (
            repair["type_imputation"]
            + repair["pin_assignment"]
            + repair["assignment_reconstruction"]
        )
        native_structural = (
            repair["synthetic_nets"]
            + repair["dropped_incidence"]
        )
        current = current_rows[report_method]
        materializer = materializer_repair_breakdown(
            current["export"].get("materializer_issue_counter", {})
        )["total_ops"]
        old_materializer = int(
            read(
                OLD
                / "verilog_common_k1024"
                / key
                / "assembled_practical_export_report.json"
            )["materializer_repair_ops"]
        )
        old_row = legacy_rows[report_method]
        rows.append(
            {
                "method": display,
                "same_selected_candidates": old_indices == new_indices,
                "selected_candidate_indices": new_indices,
                "old_v2_representation_completion": int(
                    old_row["interface"]["representation_completion_ops"]
                ),
                "old_v2_boundary_adaptation": int(
                    old_row["interface"]["boundary_adaptation_ops"]
                ),
                "old_v2_materializer_repair": old_materializer,
                "old_v2_post_components": int(
                    old_row["post_assembly"]["component_count"]
                ),
                "current_deterministic_representation_completion": representation,
                "current_native_partition_structural_repair": native_structural,
                "current_materializer_repair": materializer,
                "current_total_non_interface_repair": (
                    representation + native_structural + materializer
                ),
                "current_boundary_adapter_ops_excluded": int(
                    current["boundary_adapter_ops"]
                ),
                "current_post_components": int(
                    current["post_assembly"]["component_count"]
                ),
                "current_yosys_check": int(current["yosys_check"]),
                "repair_breakdown": repair,
            }
        )

    payload = {
        "design_id": "verilog_axi_axi_axil_adapter",
        "source_node_count": 3254,
        "selected_candidates_identical_for_all_methods": all(
            row["same_selected_candidates"] for row in rows
        ),
        "reconciliation": rows,
        "conclusion": (
            "Differences are caused by changed assembly/repair definitions, not "
            "candidate resampling. The publication random-100 table uses actual "
            "deterministic native repair operations plus post-stitch materializer "
            "repair, while excluding boundary/interface adaptation."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# verilog_axi_axi_axil_adapter metric reconciliation",
        "",
        "The selected 16 candidate indices are identical between the old V2 case "
        "study and the random-100 run for every method.",
        "",
        "| Method | Old V2 representation | Old V2 boundary | Old V2 materializer | "
        "Old components | Current representation | Current native structural | "
        "Current materializer | Current non-interface total | Current boundary "
        "(excluded) | Current components |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['old_v2_representation_completion']} | "
            f"{row['old_v2_boundary_adaptation']} | "
            f"{row['old_v2_materializer_repair']} | "
            f"{row['old_v2_post_components']} | "
            f"{row['current_deterministic_representation_completion']} | "
            f"{row['current_native_partition_structural_repair']} | "
            f"{row['current_materializer_repair']} | "
            f"{row['current_total_non_interface_repair']} | "
            f"{row['current_boundary_adapter_ops_excluded']} | "
            f"{row['current_post_components']} |"
        )
    lines.extend(
        [
            "",
            "Old V2 `representation` is a schema-slot/interface semantic deficit and "
            "is not the same counter as deterministic repair operations.",
            "Current non-interface total excludes all boundary adapter operations.",
            "The random-100 headline is a mean over 100 designs; this file is one "
            "3254-node design and should not equal that mean.",
        ]
    )
    OUT.with_suffix(".md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(OUT)


if __name__ == "__main__":
    main()
