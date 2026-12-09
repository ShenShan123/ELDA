#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(
    "/path/to/eda_synthesis_baselines/results/source_net_v61/"
    "decoder_ablation_checkpoint6000_preliminary"
)
MODES = [
    "v61_d0_full",
    "v61_d1_no_gale_ryser",
    "v61_d2_no_same_cell_exclusion",
    "v61_d3_no_source_budget_mask",
    "v61_d4_no_demand_exactly_once_mask",
    "v61_d5_no_completion_eos_gate",
    "v61_d6_no_output_source_coverage",
    "v61_d7_no_pointer_mask",
]
FIELDS = [
    "token_decode_valid", "section_complete", "source_load_full_coverage",
    "demand_exactly_once", "EOS_validity", "verify_only_export_pass",
    "strict_pass", "yosys_valid",
]


def main() -> None:
    rows = []
    for mode in MODES:
        path = ROOT / mode / "free_run/generation_report.json"
        report = json.loads(path.read_text()) if path.is_file() else {}
        row = {
            "grammar_mode": mode,
            "attempt_count": report.get("completed_samples"),
            "status": report.get("status", "missing"),
            "source_budget_violation_count": report.get(
                "source_budget_violation_count"
            ),
            "same_cell_same_net_reuse_count": report.get(
                "same_cell_same_net_reuse_count"
            ),
            "failure_classes": json.dumps(
                report.get("failure_classes", {}), sort_keys=True
            ),
        }
        for field in FIELDS:
            row[f"{field}_rate"] = (report.get("rates") or {}).get(field)
        rows.append(row)
    complete = all(
        row["status"] == "complete" and row["attempt_count"] == 128
        for row in rows
    )
    payload = {
        "status": "complete" if complete else "incomplete",
        "checkpoint_role": "checkpoint6000_preliminary_not_final_main_table",
        "attempt_indices": [0, 127],
        "failed_attempts_in_denominator": True,
        "rows": rows,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "decoder_ablation_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    with (ROOT / "decoder_ablation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
