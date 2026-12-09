#!/usr/bin/env python3
"""Evaluate D2 tied-input outputs with Yosys without the PANDA same-cell gate.

The normal V6.1 free-run evaluator treats same source/net feeding multiple
input pins of one cell as a PANDA matching-prior violation and stops before
Yosys.  This diagnostic keeps the generated objects unchanged, exports the raw
pin-net IR, and measures whether external Verilog/Yosys tools accept it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
for path in (BASE, BASE / "scripts", AUTOGRAPH, AUTOGRAPH / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from autograph.datamodules.data.circuit_source_net_v61_schema import decode_v61  # noqa: E402
from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    parse_liberty_pin_specs,
    run_yosys_flow,
)
from tools.export_v2_pin_slot_strict import build_strict_records, emit_strict  # noqa: E402
from tools.validate_exported_netlist_structure import validate_verilog  # noqa: E402


DEFAULT_ROOT = (
    BASE
    / "results/source_net_v61/decoder_ablation_best7epoch_final_20260706"
    / "D2_v61_d2_no_same_cell_exclusion/free_run"
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_tokenizer(root: Path):
    run_config = read_json(root / "run_config.json")
    config = Path(run_config["config"])
    loaded = OmegaConf.load(config)
    cfg = loaded.cfg if "cfg" in loaded else loaded
    datamodule = instantiate(cfg.datamodule)
    datamodule.prepare_data()
    datamodule.setup("fit")
    return datamodule.tokenizer


def bool_rate(rows: list[dict[str, Any]], field: str) -> float:
    return sum(bool(row.get(field)) for row in rows) / len(rows) if rows else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--yosys-bin", default="yosys")
    args = parser.parse_args()

    root = args.root
    out = args.out_dir or (root / "tied_input_yosys_diagnostic")
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(root)
    liberty_path = Path(default_nangate45_liberty())
    liberty = parse_liberty_pin_specs(liberty_path)

    rows: list[dict[str, Any]] = []
    for attempt in sorted((root / "attempts").glob("attempt_*")):
        report_path = attempt / "report.json"
        tokens_path = attempt / "tokens.pt"
        if not report_path.exists():
            continue
        report = read_json(report_path)
        index = int(report.get("attempt", attempt.name.split("_")[-1]))
        row: dict[str, Any] = {
            "attempt": index,
            "source_report": str(report_path),
            "token_decode_valid": bool(report.get("token_decode_valid")),
            "source_load_full_coverage": bool(report.get("source_load_full_coverage")),
            "demand_exactly_once": bool(report.get("demand_exactly_once")),
            "source_budget_violation": int(report.get("source_budget_violation") or 0),
            "same_cell_same_net_reuse": int(report.get("same_cell_same_net_reuse") or 0),
            "export_attempted": False,
            "export_pass_ignore_tied_inputs": False,
            "yosys_attempted": False,
            "yosys_read_verilog_pass": False,
            "yosys_check_pass": False,
            "yosys_synth_pass": False,
            "yosys_accept_read_check": False,
            "error": "",
        }
        if not tokens_path.exists() or not row["token_decode_valid"]:
            row["error"] = "missing tokens or token decode invalid"
            rows.append(row)
            continue
        if not row["source_load_full_coverage"] or row["source_budget_violation"]:
            row["error"] = "not exportable without changing non-D2 constraints"
            rows.append(row)
            continue
        attempt_out = out / "attempts" / f"attempt_{index:04d}"
        attempt_out.mkdir(parents=True, exist_ok=True)
        try:
            sequence = torch.load(tokens_path, map_location="cpu", weights_only=False)
            payload, _audit = tokenizer.parse_tokens(sequence)
            graph = decode_v61(
                payload,
                net_id=int(tokenizer.net_id),
                boundary_stub_id=int(tokenizer.boundary_stub_id),
                cell_to_label=tokenizer.cell_to_label,
            )
            write_json(attempt_out / "payload.json", payload)
            torch.save(graph, attempt_out / "decoded_graph.pt")
            records, drivers, loads, strict_summary, multi = build_strict_records(
                graph,
                net_id=int(tokenizer.net_id),
                boundary_stub_id=int(tokenizer.boundary_stub_id),
                label_to_cell=tokenizer.label_to_cell,
                liberty=liberty,
                multidriver_policy="error",
            )
            verilog = attempt_out / "candidate.allow_tied_inputs.v"
            module_name = f"v61_d2_tied_{index:04d}"
            emit_strict(
                records,
                drivers,
                loads,
                output_path=verilog,
                module_name=module_name,
                liberty=liberty,
                multidriver_policy="error",
            )
            structural = validate_verilog(
                verilog,
                module_name=module_name,
                liberty_path=liberty_path,
                generated_gate_count=len(records),
            )
            row["export_attempted"] = True
            row["strict_missing_required_input_pins"] = int(
                strict_summary.get("strict_missing_required_input_pins", 0)
            )
            row["strict_missing_min_output_count"] = int(
                strict_summary.get("strict_missing_min_output_count", 0)
            )
            row["deterministic_split_count"] = int(
                strict_summary.get("deterministic_split_count", 0)
            )
            row["multidriver"] = bool(multi)
            row["structural_hard_failure"] = bool(structural.get("hard_failure", False))
            row["same_net_reused_within_cell_count"] = int(
                structural.get("same_net_reused_within_cell_count", 0) or 0
            )
            row["same_net_reused_extra_pin_count"] = int(
                structural.get("same_net_reused_extra_pin_count", 0) or 0
            )
            export_pass_ignore_tied = bool(
                not multi
                and row["strict_missing_required_input_pins"] == 0
                and row["strict_missing_min_output_count"] == 0
                and row["deterministic_split_count"] == 0
                and not row["structural_hard_failure"]
            )
            row["export_pass_ignore_tied_inputs"] = export_pass_ignore_tied
            if export_pass_ignore_tied:
                yosys = run_yosys_flow(
                    verilog_path=verilog,
                    module_name=module_name,
                    output_dir=attempt_out,
                    liberty_path=liberty_path,
                    yosys_bin=args.yosys_bin,
                )
                row["yosys_attempted"] = True
                row["yosys_read_verilog_pass"] = bool(yosys.get("yosys_read_verilog_pass"))
                row["yosys_check_pass"] = bool(yosys.get("yosys_check_pass"))
                row["yosys_synth_pass"] = bool(yosys.get("yosys_synth_pass"))
                row["yosys_accept_read_check"] = bool(
                    row["yosys_read_verilog_pass"] and row["yosys_check_pass"]
                )
                write_json(attempt_out / "yosys_summary.json", yosys)
            write_json(attempt_out / "report.json", row)
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
            write_json(attempt_out / "report.json", row)
        rows.append(row)
        if len(rows) % 100 == 0 or len(rows) == 1:
            print(f"[tied-input-yosys] {len(rows)} rows", flush=True)

    fields = sorted({key for row in rows for key in row})
    with (out / "attempts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "schema_version": "v61_d2_tied_input_yosys_diagnostic_v1",
        "source_root": str(root),
        "out_dir": str(out),
        "attempts": len(rows),
        "token_decode_valid": bool_rate(rows, "token_decode_valid"),
        "source_load_full_coverage": bool_rate(rows, "source_load_full_coverage"),
        "same_cell_same_net_reuse_attempt_rate": sum(
            int(row.get("same_cell_same_net_reuse") or 0) > 0 for row in rows
        ) / len(rows),
        "same_cell_same_net_reuse_total": sum(
            int(row.get("same_cell_same_net_reuse") or 0) for row in rows
        ),
        "export_attempted": bool_rate(rows, "export_attempted"),
        "export_pass_ignore_tied_inputs": bool_rate(rows, "export_pass_ignore_tied_inputs"),
        "yosys_attempted": bool_rate(rows, "yosys_attempted"),
        "yosys_read_verilog_pass": bool_rate(rows, "yosys_read_verilog_pass"),
        "yosys_check_pass": bool_rate(rows, "yosys_check_pass"),
        "yosys_synth_pass": bool_rate(rows, "yosys_synth_pass"),
        "yosys_accept_read_check": bool_rate(rows, "yosys_accept_read_check"),
        "note": (
            "This diagnostic does not repair or modify generated assignments. "
            "It only removes the PANDA same-source-per-cell pre-Yosys gate."
        ),
    }
    write_json(out / "tied_input_yosys_summary.json", summary)

    md = [
        "# D2 tied-input Yosys diagnostic",
        "",
        "This diagnostic allows one generated source/net to feed multiple input pins "
        "of the same cell for export/Yosys. It does not repair objects and does not "
        "change demand assignment, source budgets, or topology.",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in [
        "attempts",
        "token_decode_valid",
        "source_load_full_coverage",
        "same_cell_same_net_reuse_attempt_rate",
        "same_cell_same_net_reuse_total",
        "export_pass_ignore_tied_inputs",
        "yosys_read_verilog_pass",
        "yosys_check_pass",
        "yosys_synth_pass",
        "yosys_accept_read_check",
    ]:
        value = summary[key]
        md.append(f"| {key} | {value:.4f} |" if isinstance(value, float) else f"| {key} | {value} |")
    (out / "tied_input_yosys_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(out / "tied_input_yosys_summary.md")


if __name__ == "__main__":
    main()
