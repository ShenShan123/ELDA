#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch

from audit_full_design_logic_survival import (
    build_flow,
    generated_instances,
    output_cone,
    yosys_json,
    yosys_no_keep_opt_clean_json,
)


ROOT = Path("/path/to/eda_synthesis_baselines")
REPORT_ROOT = ROOT / (
    "reports/final_baseline/phase10_9_scaffold_generalization_tight_backend"
)
ORFS_RESULTS = Path(
    "/path/to/openroad/OpenROAD-flow-scripts/flow/results/nangate45"
)

CASES = {
    "small": {
        "design_id": "verilog_ethernet_eth_axis_tx",
        "comparison": ROOT / (
            "results/source_net_v61/full_design_stitch/generalization_small_medium_large/"
            "verilog_ethernet_eth_axis_tx/final_table/constrained_scaffold_comparison.json"
        ),
        "graph": ROOT / (
            "results/source_net_v61/full_design_stitch/generalization_small_medium_large/"
            "verilog_ethernet_eth_axis_tx/v61/hybrid_generated_replace_all.pt"
        ),
        "top": "scaffold_small_v61_tight",
    },
    "medium": {
        "design_id": "verilog_ethernet_udp_ip_rx_64__area1",
        "comparison": ROOT / (
            "results/source_net_v61/full_design_stitch/"
            "verilog_ethernet_udp_ip_rx_64__area1/post_metric_selected_comparison/"
            "final_table/constrained_scaffold_comparison.json"
        ),
        "graph": ROOT / (
            "results/source_net_v61/full_design_stitch/"
            "verilog_ethernet_udp_ip_rx_64__area1/post_metric_selected_comparison/"
            "v61/hybrid_generated_replace_all.pt"
        ),
        "top": "scaffold_medium_v61_tight",
    },
    "large": {
        "design_id": "iccad2017_unit6_F",
        "comparison": ROOT / (
            "results/source_net_v61/full_design_stitch/generalization_small_medium_large/"
            "iccad2017_unit6_F/final_table/constrained_scaffold_comparison.json"
        ),
        "graph": ROOT / (
            "results/source_net_v61/full_design_stitch/generalization_small_medium_large/"
            "iccad2017_unit6_F/v61/hybrid_generated_replace_all.pt"
        ),
        "top": "scaffold_large_v61_tight",
    },
}


def panda_row(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return next(
        row
        for row in payload["rows"]
        if row["method"].lower() in {"v6.1", "panda", "panda (v6.1)"}
    )


def fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    audit_dir = REPORT_ROOT / "panda_semantic_survival"
    audit_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    backend_summary = json.loads(
        (REPORT_ROOT / "scaffold_generalization_backend_summary.json").read_text(
            encoding="utf-8"
        )
    )
    backend_by_scale = {
        row["scale"]: row
        for row in backend_summary["rows"]
        if row["method"] == "PANDA (V6.1)"
    }

    for scale, cfg in CASES.items():
        comparison = panda_row(cfg["comparison"])
        backend = backend_by_scale[scale]
        top = cfg["top"]
        pre_path = REPORT_ROOT / scale / "v61/assembled.backend.v"
        post_path = ORFS_RESULTS / top / "tight/1_synth.v"
        gds_path = ORFS_RESULTS / top / "tight/6_final.gds"

        pre = yosys_json(
            pre_path, top, audit_dir / "yosys_json" / f"{scale}.pre.json"
        )
        no_keep = yosys_no_keep_opt_clean_json(
            pre_path,
            top,
            audit_dir / "yosys_json" / f"{scale}.no_keep_opt_clean.json",
        )
        graph = torch.load(cfg["graph"], map_location="cpu", weights_only=False)
        generated_pre, _ = generated_instances(graph, pre)
        generated_no_keep, _ = generated_instances(graph, no_keep)
        retained = generated_pre & generated_no_keep

        # These top-level outputs are inferred materialization ports, not proven
        # descendants of the source design's natural primary outputs.
        flow = build_flow(no_keep)
        inferred_cone, _, _ = output_cone(flow)
        generated_seq = generated_pre & flow["sequential"]
        inferred_observable_seq = generated_seq & inferred_cone

        representation = int(comparison["representation_completion_ops"])
        materializer = int(comparison["materializer_repair_ops"])
        rows.append(
            {
                "scale": scale,
                "design_id": cfg["design_id"],
                "representation_completion_ops": representation,
                "materializer_repair_ops": materializer,
                "total_non_interface_repair_ops": representation + materializer,
                "boundary_adapter_ops_excluded": int(
                    comparison["boundary_adapter_ops"]
                ),
                "yosys_read": int(comparison["yosys_read"]),
                "yosys_check": int(comparison["yosys_check"]),
                "routed_gds_flow": int(
                    gds_path.is_file()
                    and backend["gds_success"] == 1
                    and backend["detailed_route_violations"] == 0
                ),
                "assembled_components": int(
                    comparison["post_assembly"]["component_count"]
                ),
                "assembled_lcc_ratio": float(
                    comparison["post_assembly"]["lcc_ratio"]
                ),
                "generated_cells_inserted": len(generated_pre),
                "no_keep_exact_instances_retained": len(retained),
                "no_keep_exact_instance_retention": len(retained)
                / max(len(generated_pre), 1),
                "generated_state_cells": len(generated_seq),
                "observable_state_rate": None,
                "inferred_port_observable_state_rate_diagnostic": (
                    len(inferred_observable_seq) / len(generated_seq)
                    if generated_seq
                    else None
                ),
                "natural_output_lineage_available": False,
                "paths": {
                    "graph": str(cfg["graph"]),
                    "backend_input": str(pre_path),
                    "orfs_synth": str(post_path),
                    "gds": str(gds_path),
                },
            }
        )

    payload = {
        "protocol": "panda_scaffold_generalization_semantic_survival_v1",
        "definitions": {
            "total_non_interface_repair_ops": (
                "representation_completion_ops + materializer_repair_ops; "
                "boundary/interface adapter operations are excluded"
            ),
            "no_keep_exact_instance_retention": (
                "exact generated u_<node-id> names retained after stripping "
                "(* keep *) and running Yosys opt_clean -purge"
            ),
            "observable_state_rate": (
                "generated sequential cells structurally reaching natural source-design "
                "outputs; N/A because the current stitched artifacts do not retain "
                "natural-output lineage"
            ),
        },
        "rows": rows,
    }
    (audit_dir / "panda_generalization_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    columns = [
        "scale",
        "design_id",
        "representation_completion_ops",
        "materializer_repair_ops",
        "total_non_interface_repair_ops",
        "yosys_read",
        "yosys_check",
        "routed_gds_flow",
        "assembled_components",
        "assembled_lcc_ratio",
        "no_keep_exact_instance_retention",
        "observable_state_rate",
    ]
    with (audit_dir / "panda_generalization_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)

    lines = [
        "# PANDA scaffold generalization: semantic repair and survival",
        "",
        "| Scale / design | Representation-completion ops ↓ | Materializer-repair ops ↓ | Total non-interface repair ops ↓ | Yosys read/check ↑ | Routed-GDS flow ↑ | Assembled components ↓ | Assembled LCC ratio ↑ | No-keep exact-instance retention ↑ | Observable-state rate ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['scale']} / `{row['design_id']}` | "
            f"{row['representation_completion_ops']} | "
            f"{row['materializer_repair_ops']} | "
            f"{row['total_non_interface_repair_ops']} | "
            f"{row['yosys_read']}/{row['yosys_check']} | "
            f"{row['routed_gds_flow']} | "
            f"{row['assembled_components']} | "
            f"{row['assembled_lcc_ratio']:.4f} | "
            f"{row['no_keep_exact_instance_retention']:.4f} | "
            f"{fmt(row['observable_state_rate'])} |"
        )
    lines += [
        "",
        "`Total non-interface repair ops` excludes boundary/interface adaptation. "
        "The excluded boundary-adapter counts are 259, 1286, and 2037 for small, "
        "medium, and large, respectively.",
        "",
        "No-keep retention strips `(* keep *)` and runs Yosys `opt_clean -purge`; "
        "it is exact instance-name survival, not functional equivalence after remapping.",
        "",
        "`Observable-state rate` is N/A because these stitched artifacts expose inferred "
        "materialization ports and do not retain a proven mapping to the source design's "
        "natural primary outputs. Inferred-port diagnostics are retained only in JSON.",
    ]
    (audit_dir / "panda_generalization_metrics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(audit_dir / "panda_generalization_metrics.md")


if __name__ == "__main__":
    main()
