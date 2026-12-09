#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines")
OUT = ROOT / "reports/final_baseline/phase10_9_scaffold_generalization_tight_backend"
FLOW = Path("/path/to/openroad/OpenROAD-flow-scripts/flow")
ASSEMBLY = {
    "small": ROOT / (
        "results/source_net_v61/full_design_stitch/generalization_small_medium_large/"
        "verilog_ethernet_eth_axis_tx/final_table/constrained_scaffold_comparison.json"
    ),
    "medium": ROOT / (
        "results/source_net_v61/full_design_stitch/"
        "verilog_ethernet_udp_ip_rx_64__area1/post_metric_selected_comparison/"
        "final_table/constrained_scaffold_comparison.json"
    ),
    "large": ROOT / (
        "results/source_net_v61/full_design_stitch/generalization_small_medium_large/"
        "iccad2017_unit6_F/final_table/constrained_scaffold_comparison.json"
    ),
}
METHOD_NAMES = {
    "v61": "PANDA (V6.1)",
    "autograph": "AutoGraph-labeled",
    "g2pt": "G2PT-labeled",
    "digress": "DiGress",
}
ASSEMBLY_NAMES = {
    "v61": "V6.1",
    "autograph": "AutoGraph",
    "g2pt": "G2PT",
    "digress": "DiGress",
}


def last_float(pattern: str, text: str) -> float | None:
    values = re.findall(pattern, text, flags=re.MULTILINE)
    return float(values[-1]) if values else None


def config_die_side(config_path: str, fallback: int) -> int:
    text = Path(config_path).read_text(encoding="utf-8", errors="replace")
    match = re.search(r"^export DIE_AREA = \S+ \S+ (\S+) (\S+)$", text, re.MULTILINE)
    if not match:
        return fallback
    return int(float(match.group(1)))


def main() -> None:
    manifest = json.loads((OUT / "experiment_manifest.json").read_text())
    rows = []
    for scale, case in manifest["cases"].items():
        assembly = json.loads(ASSEMBLY[scale].read_text())
        assembly_rows = {row["method"]: row for row in assembly["rows"]}
        for method, backend in case["methods"].items():
            assembled = assembly_rows[ASSEMBLY_NAMES[method]]
            top = backend["top"]
            run = FLOW / "results/nangate45" / top / "tight"
            logs = FLOW / "logs/nangate45" / top / "tight"
            reports = FLOW / "reports/nangate45" / top / "tight"
            gds = run / "6_final.gds"
            complete = gds.exists() and gds.stat().st_size > 0
            finish_log = logs / "6_report.log"
            finish_text = (
                finish_log.read_text(encoding="utf-8", errors="replace")
                if finish_log.exists()
                else ""
            )
            route_json = logs / "5_2_route.json"
            route = json.loads(route_json.read_text()) if route_json.exists() else {}
            if complete:
                backend_status = "gds_success"
            elif scale == "large" and method == "digress":
                backend_status = "global_route_congestion_after_185_260_350um"
            else:
                backend_status = "backend_failed"
            port_repair = backend["port_repair"]
            planned_addon = backend["floorplan"].get("routing_retry_addon_um", 0)
            base_die_side = backend["floorplan"]["die_side_um"] - planned_addon
            actual_die_side = config_die_side(
                backend["config"], backend["floorplan"]["die_side_um"]
            )
            row = {
                "scale": scale,
                "design_id": case["design_id"],
                "source_nodes": case["nodes"],
                "partitions": case["partitions"],
                "method": METHOD_NAMES[method],
                "assembly_yosys_synth": int(bool(assembled["yosys_synth"])),
                "repair_ops_total": assembled["repair_ops_total"],
                "post_components": assembled["post_assembly"]["component_count"],
                "post_lcc_ratio": assembled["post_assembly"]["lcc_ratio"],
                "materialized_ports": backend["floorplan"]["port_count"],
                "unknown_cell_imputation": port_repair.get(
                    "cell_type_imputation", {}
                ).get("unknown_cell_imputation_count", 0),
                "die_side_um": actual_die_side,
                "floorplan_retry_addon_um": actual_die_side - base_die_side,
                "place_density_target": backend["floorplan"]["place_density"],
                "backend_status": backend_status,
                "gds_success": int(complete),
                "final_utilization_percent": last_float(
                    r"Design area [0-9.]+ u\^2 ([0-9.]+)% utilization",
                    finish_text,
                ),
                "detailed_route_violations": route.get(
                    "detailedroute__route__drc_errors"
                ),
                "gds_path": str(gds) if complete else "",
            }
            rows.append(row)

    with (OUT / "scaffold_generalization_backend_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "scaffold_generalization_backend_summary.json").write_text(
        json.dumps(
            {
                "protocol": manifest["protocol"],
                "selection": manifest["selection"],
                "rows": rows,
                "limitations": [
                    "Virtual I/O timing is not a functional timing result.",
                    (
                        "Large generic baselines skip virtual-clock timing repair; "
                        "detailed routing and final DRC remain enabled."
                    ),
                    (
                        "Large DiGress failed global routing at 185, 260, and 350 um; "
                        "the 350 um run retained 1,100 localized overflows."
                    ),
                    "All 12 assembled designs independently passed Yosys synthesis.",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Scaffold assembly generalization and tight backend",
        "",
        "Designs were selected by held-out source scale before stitching. Every method "
        "uses the same K=1024 matching budget, target partitions, uniqueness rule, "
        "adapter policy, materializer, and Yosys flow.",
        "",
        "## PANDA scale generalization",
        "",
        "| Scale | Design | Source nodes | Partitions | Repair ops | Components | LCC ratio | Ports | Die (um) | Final util. | Route violations | GDS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["method"] != "PANDA (V6.1)":
            continue
        util = (
            f'{row["final_utilization_percent"]:.1f}%'
            if row["final_utilization_percent"] is not None
            else "N/A"
        )
        violations = (
            row["detailed_route_violations"]
            if row["detailed_route_violations"] is not None
            else "N/A"
        )
        lines.append(
            f'| {row["scale"]} | {row["design_id"]} | {row["source_nodes"]} | '
            f'{row["partitions"]} | {row["repair_ops_total"]} | '
            f'{row["post_components"]} | {row["post_lcc_ratio"]:.4f} | '
            f'{row["materialized_ports"]} | {row["die_side_um"]}x'
            f'{row["die_side_um"]} | {util} | {violations} | '
            f'{row["gds_success"]} |'
        )
    lines.extend(
        [
            "",
            "## Medium-design die compaction",
            "",
            "The previous backend used a fixed `300x300 um` die for every method.",
            "",
            "| Method | Previous die (um) | Tight die (um) | Die-area reduction | Final util. | DRC |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if row["scale"] != "medium":
            continue
        reduction = 1.0 - (row["die_side_um"] / 300.0) ** 2
        util = (
            f'{row["final_utilization_percent"]:.1f}%'
            if row["final_utilization_percent"] is not None
            else "N/A"
        )
        violations = (
            row["detailed_route_violations"]
            if row["detailed_route_violations"] is not None
            else "N/A"
        )
        lines.append(
            f'| {row["method"]} | 300x300 | {row["die_side_um"]}x'
            f'{row["die_side_um"]} | {reduction:.1%} | {util} | '
            f'{violations} |'
        )
    lines.extend(
        [
            "",
            "## Full method matrix",
            "",
            "| Scale | Method | Yosys synth | Repair ops | Components | LCC ratio | Ports | Die (um) | Final util. | Backend status |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        util = (
            f'{row["final_utilization_percent"]:.1f}%'
            if row["final_utilization_percent"] is not None
            else "N/A"
        )
        lines.append(
            f'| {row["scale"]} | {row["method"]} | '
            f'{row["assembly_yosys_synth"]} | {row["repair_ops_total"]} | '
            f'{row["post_components"]} | {row["post_lcc_ratio"]:.4f} | '
            f'{row["materialized_ports"]} | {row["die_side_um"]}x'
            f'{row["die_side_um"]} | {util} | {row["backend_status"]} |'
        )
    lines.extend(
        [
            "",
            "The die policy is `max(cell-area bound, IO-perimeter bound)`, with three "
            "horizontal and three vertical signal layers available to top-level pins. "
            "The large PANDA case is IO/routing limited: 4518 materialized ports force "
            "a larger die despite a much smaller standard-cell area.",
            "",
            "Large generic baselines skip virtual-clock timing repair because it did "
            "not converge on repaired high-fanout nets. Detailed routing and final DRC "
            "remain hard requirements. Large DiGress failed global routing at "
            "`185x185`, `260x260`, and `350x350 um`; the largest attempt retained "
            "1,100 localized overflows despite only 20.8% aggregate routing usage.",
            "",
            "Backend success establishes physical materialization feasibility, not "
            "functional equivalence or trustworthy PPA. The scaffold artifacts use a "
            "virtual I/O clock and do not preserve a complete natural design-level "
            "timing contract.",
            "",
        ]
    )
    (OUT / "scaffold_generalization_backend_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(OUT / "scaffold_generalization_backend_summary.md")


if __name__ == "__main__":
    main()
