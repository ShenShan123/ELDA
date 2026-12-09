#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from prepare_scaffold_generalization_tight_backend import impute_unknown_cells


ROOT = Path("/path/to/eda_synthesis_baselines")
DEFAULT_EXPERIMENT = ROOT / (
    "results/source_net_v61/full_design_stitch/"
    "random100_medium_n1900_3500_strict_20260724"
)
PYTHON = Path("/path/to/conda/envs/autograph/bin/python")
PREPARE = ROOT / (
    "reports/final_baseline/phase10_7_full_design_case_study/"
    "openroad_nangate45/prepare_backend_netlist.py"
)
METHODS = ("autograph", "g2pt", "digress", "v61")
MODULE_RE = re.compile(r"\bmodule\s+([A-Za-z_\\][A-Za-z0-9_$\\.]*)")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def select_design_module(text: str, source: Path) -> re.Match[str]:
    matches = list(MODULE_RE.finditer(text))
    if not matches:
        raise RuntimeError(f"module declaration not found: {source}")
    for match in matches:
        if match.group(1).startswith("assembled_"):
            return match
    for match in reversed(matches):
        if match.group(1) != "UNKNOWN":
            return match
    raise RuntimeError(f"design module not found after excluding UNKNOWN: {source}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--utilization-ladder", default="50,40,30")
    parser.add_argument("--place-density", type=float, default=0.65)
    parser.add_argument("--num-cores", type=int, default=32)
    parser.add_argument("--top-prefix", default="sc100c32")
    parser.add_argument("--reuse-prepared-netlist", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=100)
    args = parser.parse_args()
    if args.num_cores < 1:
        raise ValueError("num-cores must be positive")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.top_prefix):
        raise ValueError("top-prefix must be a valid unescaped Verilog identifier")
    utilizations = [
        int(value) for value in args.utilization_ladder.split(",") if value.strip()
    ]
    if not utilizations:
        raise ValueError("utilization ladder must not be empty")

    experiment = json.loads(
        (args.experiment_root / "experiment_manifest.json").read_text(encoding="utf-8")
    )
    jobs = []
    for design in experiment["designs"]:
        if not (
            args.start_index
            <= int(design["sample_index"])
            < args.end_index
        ):
            continue
        design_dir = Path(design["design_dir"])
        for method in METHODS:
            method_dir = design_dir / "openroad" / method
            method_dir.mkdir(parents=True, exist_ok=True)
            source = design_dir / "final_table/verilog" / method / "assembled.practical.v"
            if not source.is_file():
                continue
            imputed = method_dir / "assembled.imputed.v"
            port_fixed = method_dir / "assembled.port_fixed.v"
            port_report = method_dir / "backend_port_direction_repair.json"
            reuse_prepared = False
            if args.reuse_prepared_netlist and port_fixed.is_file() and port_report.is_file():
                try:
                    cached_port_payload = json.loads(
                        port_report.read_text(encoding="utf-8")
                    )
                    reuse_prepared = bool(cached_port_payload.get("old_top"))
                except (OSError, json.JSONDecodeError):
                    reuse_prepared = False
            if not reuse_prepared:
                imputation = impute_unknown_cells(source, imputed)
                subprocess.run(
                    [
                        str(PYTHON),
                        str(PREPARE),
                        "--source",
                        str(imputed),
                        "--destination",
                        str(port_fixed),
                        "--report",
                        str(port_report),
                    ],
                    check=True,
                    cwd=ROOT,
                    env={
                        **os.environ,
                        "PYTHONPATH": f"/path/to/ELDA:{ROOT / 'scripts'}",
                    },
                )
            text = port_fixed.read_text(encoding="utf-8")
            match = select_design_module(text, port_fixed)
            old_top = match.group(1)
            attempts = []
            for utilization in utilizations:
                attempt_dir = method_dir / f"u{utilization}"
                attempt_dir.mkdir(parents=True, exist_ok=True)
                new_top = (
                    f"{args.top_prefix}_"
                    f"{int(design['sample_index']):03d}_{method}_u{utilization}"
                )
                backend = attempt_dir / "assembled.backend.v"
                backend.write_text(
                    text[: match.start(1)] + new_top + text[match.end(1) :],
                    encoding="utf-8",
                )
                sdc = attempt_dir / "constraint.sdc"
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
                config = attempt_dir / "config.mk"
                config.write_text(
                    "\n".join(
                        [
                            f"export DESIGN_NAME = {new_top}",
                            "export PLATFORM = nangate45",
                            f"export NUM_CORES = {args.num_cores}",
                            f"export VERILOG_FILES = {backend}",
                            f"export SDC_FILE = {sdc}",
                            f"export CORE_UTILIZATION = {utilization}",
                            "export CORE_ASPECT_RATIO = 1",
                            "export CORE_MARGIN = 3",
                            f"export PLACE_DENSITY = {args.place_density}",
                            "export IO_PLACER_H = metal3 metal5 metal7 metal9",
                            "export IO_PLACER_V = metal2 metal4 metal6 metal8 metal10",
                            "export ABC_AREA = 1",
                            "export ADDER_MAP_FILE :=",
                            "export REMOVE_CELLS_FOR_EQY = TAPCELL*",
                            "export TNS_END_PERCENT = 100",
                            "export SKIP_CTS_REPAIR_TIMING = 1",
                            "export SKIP_ANTENNA_REPAIR_POST_DRT = 1",
                            "",
                        ]
                    ),
                    encoding="utf-8",
                )
                attempts.append(
                    {
                        "top": new_top,
                        "config": str(config),
                        "backend_verilog": str(backend),
                        "flow_variant": "sc100",
                        "core_utilization": utilization,
                        "place_density": args.place_density,
                        "num_cores": args.num_cores,
                    }
                )
            port_payload = json.loads(port_report.read_text(encoding="utf-8"))
            if not reuse_prepared:
                port_payload["cell_type_imputation"] = imputation
            port_payload["old_top"] = old_top
            port_payload["generated_tops"] = [row["top"] for row in attempts]
            write_json(port_report, port_payload)
            jobs.append(
                {
                    "sample_index": int(design["sample_index"]),
                    "design_id": design["design_id"],
                    "method": method,
                    "port_report": str(port_report),
                    "attempts": attempts,
                }
            )
    write_json(
        args.experiment_root / "openroad_jobs.json",
        {
            "job_count": len(jobs),
            "floorplan_policy": (
                "ORFS synthesized-area automatic sizing with CORE_UTILIZATION; "
                "no fixed oversized DIE_AREA; deterministic highest-utilization-first "
                f"retry ladder {utilizations}"
            ),
            "num_cores_per_job": args.num_cores,
            "top_prefix": args.top_prefix,
            "jobs": jobs,
        },
    )
    print(f"prepared {len(jobs)} OpenROAD jobs")


if __name__ == "__main__":
    main()
