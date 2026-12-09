#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
import re
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines")
OUT = ROOT / (
    "reports/final_baseline/phase10_9_scaffold_generalization_tight_backend"
)
PREPARE = ROOT / (
    "reports/final_baseline/phase10_7_full_design_case_study/"
    "openroad_nangate45/prepare_backend_netlist.py"
)
PYTHON = Path("/path/to/conda/envs/autograph/bin/python")

CASES = {
    "small": {
        "design_id": "verilog_ethernet_eth_axis_tx",
        "nodes": 1639,
        "partitions": 8,
        "root": ROOT / (
            "results/source_net_v61/full_design_stitch/generalization_small_medium_large/"
            "verilog_ethernet_eth_axis_tx/final_table/verilog"
        ),
    },
    "medium": {
        "design_id": "verilog_ethernet_udp_ip_rx_64__area1",
        "nodes": 5025,
        "partitions": 23,
        "root": ROOT / (
            "results/source_net_v61/full_design_stitch/"
            "verilog_ethernet_udp_ip_rx_64__area1/"
            "post_metric_selected_comparison/final_table/verilog"
        ),
    },
    "large": {
        "design_id": "iccad2017_unit6_F",
        "nodes": 9946,
        "partitions": 62,
        "root": ROOT / (
            "results/source_net_v61/full_design_stitch/generalization_small_medium_large/"
            "iccad2017_unit6_F/final_table/verilog"
        ),
    },
}

METHODS = {
    "v61": "assembled_v61",
    "autograph": "assembled_autograph",
    "g2pt": "assembled_g2pt",
    "digress": "assembled_digress",
}

UNKNOWN_INSTANCE_RE = re.compile(
    r"^(\s*)UNKNOWN\s+([A-Za-z_\\][A-Za-z0-9_$\\.]*)\s*\((.*)\);\s*$"
)
CONNECTION_RE = re.compile(r"\.([A-Za-z][A-Za-z0-9_]*)\s*\(\s*([^()\s,]*)\s*\)")
PORT_DECLARATION_RE = re.compile(
    r"^\s*(?:\(\*.*?\*\)\s*)?(?:input|output|inout)\b", re.MULTILINE
)
UNKNOWN_IMPUTATION = {
    1: ("INV_X1", ["A"], ["ZN"]),
    2: ("NAND2_X1", ["A1", "A2"], ["ZN"]),
    3: ("NAND3_X1", ["A1", "A2", "A3"], ["ZN"]),
    4: ("NAND4_X1", ["A1", "A2", "A3", "A4"], ["ZN"]),
    5: ("AOI221_X1", ["A", "B1", "B2", "C1", "C2"], ["ZN"]),
    6: ("AOI222_X1", ["A1", "A2", "B1", "B2", "C1", "C2"], ["ZN"]),
}

IO_LAYERS_PER_ORIENTATION = 3
IO_TRACK_CAPACITY_PER_UM_PER_LAYER = 1.75
IO_PERIMETER_SAFETY_FACTOR = 1.15
ESTIMATED_CELL_AREA_UM2 = 1.5
TARGET_CELL_UTILIZATION = 0.45
CORE_MARGIN_UM = 5
FLOORPLAN_RETRY_ADDON_UM = {
    ("medium", "digress"): 10,
    ("large", "digress"): 165,
    ("large", "v61"): 75,
}
PLACE_DENSITY_OVERRIDE = {
    ("large", "v61"): 0.25,
}


def derive_floorplan(port_count: int, instance_count: int) -> dict[str, float | int]:
    cell_limited_side = (
        math.sqrt(
            instance_count
            * ESTIMATED_CELL_AREA_UM2
            / TARGET_CELL_UTILIZATION
        )
        + 2 * CORE_MARGIN_UM
    )
    io_limited_side = (
        port_count
        / (
            4
            * IO_TRACK_CAPACITY_PER_UM_PER_LAYER
            * IO_LAYERS_PER_ORIENTATION
        )
        * IO_PERIMETER_SAFETY_FACTOR
    )
    die_side = int(math.ceil(max(cell_limited_side, io_limited_side) / 5.0) * 5)
    return {
        "port_count": port_count,
        "instance_count": instance_count,
        "cell_limited_die_side_um": round(cell_limited_side, 4),
        "io_limited_die_side_um": round(io_limited_side, 4),
        "die_side_um": die_side,
        "core_margin_um": CORE_MARGIN_UM,
        "io_layers_per_orientation": IO_LAYERS_PER_ORIENTATION,
        "io_track_capacity_per_um_per_layer": IO_TRACK_CAPACITY_PER_UM_PER_LAYER,
        "io_perimeter_safety_factor": IO_PERIMETER_SAFETY_FACTOR,
    }


def impute_unknown_cells(source: Path, destination: Path) -> dict[str, object]:
    counts: Counter[str] = Counter()
    rewritten = []
    for line in source.read_text(encoding="utf-8").splitlines():
        match = UNKNOWN_INSTANCE_RE.match(line)
        if match is None:
            rewritten.append(line)
            continue
        indent, instance, body = match.groups()
        connections = CONNECTION_RE.findall(body)
        input_nets = [net for pin, net in connections if pin.startswith("IN")]
        output_nets = [net for pin, net in connections if pin.startswith("OUT")]
        if len(output_nets) != 1 or len(input_nets) not in UNKNOWN_IMPUTATION:
            raise RuntimeError(
                f"unsupported UNKNOWN arity instance={instance} "
                f"inputs={len(input_nets)} outputs={len(output_nets)}"
            )
        cell, input_pins, output_pins = UNKNOWN_IMPUTATION[len(input_nets)]
        ports = [
            *(f".{pin}({net})" for pin, net in zip(input_pins, input_nets)),
            *(f".{pin}({net})" for pin, net in zip(output_pins, output_nets)),
        ]
        rewritten.append(f"{indent}{cell} {instance}({', '.join(ports)});")
        counts[cell] += 1
    destination.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    return {
        "unknown_cell_imputation_count": int(sum(counts.values())),
        "unknown_cell_imputation_by_replacement": dict(sorted(counts.items())),
        "policy": "exact input/output arity deterministic Nangate45 replacement",
    }


def main() -> None:
    manifest = {
        "protocol": "scaffold_generalization_tight_backend_v1",
        "selection": (
            "fixed K=1024 pre-stitch matching; small/large selected by scale, "
            "medium reuses the disclosed existing case"
        ),
        "floorplan": {
            "policy": "max(cell-area bound, IO-perimeter bound)",
            "target_core_utilization_percent": 45,
            "place_density": 0.65,
            "core_aspect_ratio": 1.0,
            "core_margin_um": 5,
            "io_horizontal_layers": ["metal3", "metal5", "metal7"],
            "io_vertical_layers": ["metal4", "metal6", "metal8"],
            "fixed_die_area": "derived per materialized method",
        },
        "cases": {},
    }
    for scale, case in CASES.items():
        manifest["cases"][scale] = {
            key: value for key, value in case.items() if key != "root"
        }
        manifest["cases"][scale]["methods"] = {}
        for method, old_top in METHODS.items():
            method_out = OUT / scale / method
            method_out.mkdir(parents=True, exist_ok=True)
            source = case["root"] / method / "assembled.practical.v"
            backend = method_out / "assembled.backend.v"
            report = method_out / "backend_port_direction_repair.json"
            new_top = f"scaffold_{scale}_{method}_tight"
            if not backend.exists() or not report.exists():
                imputed = method_out / "assembled.imputed.v"
                imputation_report = impute_unknown_cells(source, imputed)
                subprocess.run(
                    [
                        str(PYTHON),
                        str(PREPARE),
                        "--source",
                        str(imputed),
                        "--destination",
                        str(backend),
                        "--report",
                        str(report),
                    ],
                    check=True,
                    cwd=ROOT,
                    env={**os.environ, "PYTHONPATH": "/path/to/ELDA"},
                )
                report_payload = json.loads(report.read_text(encoding="utf-8"))
                report_payload["original_source"] = str(source)
                report_payload["cell_type_imputation"] = imputation_report
                report.write_text(
                    json.dumps(report_payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            else:
                report_payload = json.loads(report.read_text(encoding="utf-8"))
                if "cell_type_imputation" not in report_payload:
                    imputed = method_out / "assembled.imputed.v"
                    imputation_report = impute_unknown_cells(source, imputed)
                    report_payload["original_source"] = str(source)
                    report_payload["cell_type_imputation"] = imputation_report
                    report.write_text(
                        json.dumps(report_payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
            text = backend.read_text(encoding="utf-8")
            if re.search(rf"\bmodule\s+{re.escape(old_top)}\b", text):
                text = re.sub(
                    rf"\bmodule\s+{re.escape(old_top)}\b",
                    f"module {new_top}",
                    text,
                    count=1,
                )
            elif not re.search(rf"\bmodule\s+{re.escape(new_top)}\b", text):
                raise RuntimeError(
                    f"top rename failed: {backend} old_top={old_top} new_top={new_top}"
                )
            backend.write_text(text, encoding="utf-8")
            report_payload = json.loads(report.read_text(encoding="utf-8"))
            floorplan = derive_floorplan(
                len(PORT_DECLARATION_RE.findall(text)),
                int(report_payload["instance_count"]),
            )
            retry_addon = FLOORPLAN_RETRY_ADDON_UM.get((scale, method), 0)
            floorplan["routing_retry_addon_um"] = retry_addon
            floorplan["die_side_um"] += retry_addon
            die_side = floorplan["die_side_um"]
            place_density = PLACE_DENSITY_OVERRIDE.get((scale, method), 0.65)
            floorplan["place_density"] = place_density

            sdc = method_out / "constraint.sdc"
            sdc.write_text(
                "\n".join(
                    [
                        f"current_design {new_top}",
                        "set_units -time ns",
                        "create_clock -name virtual_io_clock -period 10.0",
                        "set_input_delay -clock virtual_io_clock -max 2.0 [all_inputs]",
                        "set_input_delay -clock virtual_io_clock -min 0.0 [all_inputs]",
                        "set_output_delay -clock virtual_io_clock -max 2.0 [all_outputs]",
                        "set_output_delay -clock virtual_io_clock -min 0.0 [all_outputs]",
                        "set_max_transition 1.0 [current_design]",
                        "set_max_fanout 64 [current_design]",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            config = method_out / "config.mk"
            config.write_text(
                "\n".join(
                    [
                        f"export DESIGN_NAME = {new_top}",
                        "export PLATFORM = nangate45",
                        f"export VERILOG_FILES = {backend}",
                        f"export SDC_FILE = {sdc}",
                        f"export DIE_AREA = 0 0 {die_side} {die_side}",
                        (
                            "export CORE_AREA = "
                            f"{CORE_MARGIN_UM} {CORE_MARGIN_UM} "
                            f"{die_side - CORE_MARGIN_UM} "
                            f"{die_side - CORE_MARGIN_UM}"
                        ),
                        f"export PLACE_DENSITY = {place_density}",
                        "export IO_PLACER_H = metal3 metal5 metal7",
                        "export IO_PLACER_V = metal4 metal6 metal8",
                        "export ABC_AREA = 1",
                        "export ADDER_MAP_FILE :=",
                        "export REMOVE_CELLS_FOR_EQY = TAPCELL*",
                        "export TNS_END_PERCENT = 100",
                        "export SKIP_CTS_REPAIR_TIMING = 1",
                        *(
                            [
                                "export REMOVE_ABC_BUFFERS = 1",
                                "export SKIP_INCREMENTAL_REPAIR = 1",
                                *(
                                    ["export GENERATE_ARTIFACTS_ON_FAILURE = 1"]
                                    if method == "digress"
                                    else []
                                ),
                            ]
                            if scale == "large" and method != "v61"
                            else []
                        ),
                        "export SKIP_ANTENNA_REPAIR_POST_DRT = 1",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            manifest["cases"][scale]["methods"][method] = {
                "source": str(source),
                "backend": str(backend),
                "top": new_top,
                "config": str(config),
                "sdc": str(sdc),
                "floorplan": floorplan,
                "port_repair": json.loads(report.read_text(encoding="utf-8")),
            }
    (OUT / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(OUT / "experiment_manifest.json")


if __name__ == "__main__":
    main()
