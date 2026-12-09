#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


BOOL_FIELDS = [
    "token_decode_valid", "section_complete", "cell_table_valid",
    "demand_table_valid", "source_table_valid", "source_load_full_coverage",
    "demand_exactly_once", "EOS_validity", "verify_only_export_pass",
    "strict_pass", "yosys_valid",
]


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * q
    lower = int(position)
    upper = min(len(values) - 1, lower + 1)
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--shard", action="append", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    by_attempt = {}
    provenance = {}
    for shard_name in args.shard:
        shard = Path(shard_name)
        for report_path in sorted(shard.glob("attempts/attempt_*/report.json")):
            row = json.loads(report_path.read_text(encoding="utf-8"))
            attempt = int(row["attempt"])
            if attempt in by_attempt:
                raise RuntimeError(f"duplicate attempt {attempt}")
            by_attempt[attempt] = row
            provenance[attempt] = str(report_path)
    expected = set(range(args.expected_count))
    actual = set(by_attempt)
    if actual != expected:
        raise RuntimeError(
            f"attempt coverage mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    rows = [by_attempt[index] for index in range(args.expected_count)]
    lengths = [float(row["sequence_length"]) for row in rows]
    summary = {
        "status": "complete",
        "attempt_count": len(rows),
        "attempt_index_min": min(actual),
        "attempt_index_max": max(actual),
        "attempt_indices_unique": len(actual) == len(rows),
        "counts": {
            field: sum(bool(row.get(field)) for row in rows) for field in BOOL_FIELDS
        },
        "rates": {
            field: sum(bool(row.get(field)) for row in rows) / len(rows)
            for field in BOOL_FIELDS
        },
        "source_budget_violation_count": sum(
            int(row.get("source_budget_violation") or 0) for row in rows
        ),
        "same_cell_same_net_reuse_count": sum(
            int(row.get("same_cell_same_net_reuse") or 0) for row in rows
        ),
        "self_drive_count": sum(
            int((row.get("topology") or {}).get("self_drive_count", 0))
            for row in rows
        ),
        "combinational_cyclic_scc_count": sum(
            int(
                (row.get("topology") or {}).get(
                    "combinational_cyclic_scc_count", 0
                )
            )
            for row in rows
        ),
        "combinational_cycle_free_count": sum(
            bool(
                (row.get("topology") or {}).get(
                    "combinational_cycle_free", False
                )
            )
            for row in rows
        ),
        "failure_classes": dict(Counter(
            row.get("failure_stage", "unknown") for row in rows if not row.get("strict_pass")
        )),
        "sequence_length": {
            "mean": sum(lengths) / len(lengths),
            "p95": percentile(lengths, 0.95),
            "p99": percentile(lengths, 0.99),
            "max": max(lengths),
            "over_12288": sum(value > 12288 for value in lengths),
            "over_16384": sum(value > 16384 for value in lengths),
            "over_24576": sum(value > 24576 for value in lengths),
        },
        "generation_seconds_total": sum(
            float(row.get("generation_seconds", 0.0)) for row in rows
        ),
        "shards": list(args.shard),
        "provenance": {str(index): provenance[index] for index in range(args.expected_count)},
    }
    (out / "generation_report.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fields = sorted({
        key for row in rows for key, value in row.items()
        if not isinstance(value, (dict, list))
    })
    with (out / "attempts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


if __name__ == "__main__":
    main()
