#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from repair_operation_accounting import (
    POST_STITCH_ACCOUNTING_PROTOCOL,
    post_stitch_operation_breakdown,
)


DEFAULT_ROOT = Path(
    "/path/to/eda_synthesis_baselines/results/source_net_v61/"
    "full_design_stitch/random100_medium_n1900_3500_strict_20260724"
)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def update_export(export: dict[str, Any], *, explicit: bool) -> int:
    breakdown = post_stitch_operation_breakdown(
        export.get("materializer_issue_counter", {}),
        export.get("verilog_metadata", {}),
        explicit_pin_overlay_complete=explicit,
    )
    if (
        export.get("materializer_repair_accounting_protocol")
        != POST_STITCH_ACCOUNTING_PROTOCOL
    ):
        export.setdefault(
            "legacy_materializer_repair_ops",
            export.get("materializer_repair_ops"),
        )
        export.setdefault(
            "legacy_materializer_repair_breakdown",
            export.get("materializer_repair_breakdown"),
        )
    export["materializer_repair_ops"] = int(breakdown["total_ops"])
    export["materializer_repair_breakdown"] = breakdown
    export["materializer_repair_accounting_protocol"] = (
        POST_STITCH_ACCOUNTING_PROTOCOL
    )
    return int(breakdown["total_ops"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()

    comparison_paths = sorted(
        args.experiment_root.glob(
            "designs/*/final_table/constrained_scaffold_comparison.json"
        )
    )
    row_count = report_count = 0
    for comparison_path in comparison_paths:
        payload = json.loads(comparison_path.read_text(encoding="utf-8"))
        payload["post_stitch_accounting_protocol"] = (
            POST_STITCH_ACCOUNTING_PROTOCOL
        )
        for row in payload.get("rows", []):
            explicit = str(row.get("method")) == "V6.1"
            if (
                row.get("materializer_repair_accounting_protocol")
                != POST_STITCH_ACCOUNTING_PROTOCOL
            ):
                row.setdefault(
                    "legacy_materializer_repair_ops",
                    row.get("materializer_repair_ops"),
                )
                row.setdefault(
                    "legacy_repair_ops_total",
                    row.get("repair_ops_total"),
                )
            materializer_ops = update_export(
                row["export"],
                explicit=explicit,
            )
            row["materializer_repair_ops"] = materializer_ops
            row["materializer_repair_accounting_protocol"] = (
                POST_STITCH_ACCOUNTING_PROTOCOL
            )
            row["repair_ops_total"] = int(
                row.get("representation_completion_ops", 0)
                + row.get("boundary_adapter_ops", 0)
                + materializer_ops
            )
            report_path = (
                Path(row["export"]["verilog_path"]).parent
                / "assembled_practical_export_report.json"
            )
            if report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                update_export(report, explicit=explicit)
                write_json(report_path, report)
                report_count += 1
            row_count += 1
        write_json(comparison_path, payload)

    audit = {
        "protocol": POST_STITCH_ACCOUNTING_PROTOCOL,
        "comparison_file_count": len(comparison_paths),
        "row_count": row_count,
        "standalone_export_report_count": report_count,
        "netlists_or_tool_results_modified": False,
    }
    output = args.experiment_root / "summary/accounting_backfill_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, audit)
    print(output)


if __name__ == "__main__":
    main()
