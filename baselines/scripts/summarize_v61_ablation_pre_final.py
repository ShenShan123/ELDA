#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(
    "/path/to/eda_synthesis_baselines/results/source_net_v61/"
    "ablation_screening_pre_final"
)


def read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def main() -> None:
    rows = []
    for variant in ("R1", "R2", "R3", "R4"):
        val_path = ROOT / variant / "full_val/full_val_audit.json"
        gen_path = ROOT / variant / "free_run/generation_report.json"
        val = read_json(val_path)
        gen = read_json(gen_path)
        row = {
            "variant": variant,
            "full_val_complete": bool(val and val.get("status") == "complete"),
            "full_val_samples": val.get("audited_samples") if val else None,
            "full_val_loss": val.get("full_val_token_weighted_loss") if val else None,
            "token_accuracy": val.get("teacher_forced_token_accuracy") if val else None,
            "eos_accuracy": val.get("teacher_forced_EOS_accuracy") if val else None,
            "free_run_complete": bool(
                gen
                and gen.get("status") == "complete"
                and gen.get("completed_samples") == 128
            ),
            "attempt_count": gen.get("completed_samples") if gen else None,
        }
        for field in (
            "token_decode_valid", "section_complete",
            "source_load_full_coverage", "demand_exactly_once",
            "EOS_validity", "verify_only_export_pass", "strict_pass",
            "yosys_valid",
        ):
            row[f"{field}_rate"] = (
                (gen.get("rates") or {}).get(field) if gen else None
            )
        row["source_budget_violation_count"] = (
            gen.get("source_budget_violation_count") if gen else None
        )
        row["same_cell_same_net_reuse_count"] = (
            gen.get("same_cell_same_net_reuse_count") if gen else None
        )
        row["failure_classes"] = (
            json.dumps(gen.get("failure_classes", {}), sort_keys=True)
            if gen else None
        )
        rows.append(row)

    complete = all(
        row["full_val_complete"] and row["free_run_complete"] for row in rows
    )
    payload = {
        "status": "complete" if complete else "incomplete",
        "protocol": {
            "attempt_count": 128,
            "indices": [0, 127],
            "failed_attempts_in_denominator": True,
            "repair": False,
        },
        "rows": rows,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "pre_final_gate_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    with (ROOT / "pre_final_gate_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(payload["status"])
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
