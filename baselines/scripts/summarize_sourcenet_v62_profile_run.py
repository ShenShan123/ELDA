#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sourcenet_v62_object_fingerprint import canonical_object_hash


PROFILE_FIELDS = (
    "cell_count_bin", "demand_count_bin", "source_count_bin", "seq_ratio_bin",
    "pin_complexity_bin", "rare_cell_enriched", "has_mux", "has_aoi_oai",
    "has_multi_output_cell",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--train-object-fingerprints", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    schedule = {}
    with args.schedule.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                schedule[int(row["attempt"])] = row
    train_hashes = set()
    if args.train_object_fingerprints:
        train_hashes = {
            line.strip() for line in args.train_object_fingerprints.read_text().splitlines()
            if line.strip()
        }

    reports = {}
    object_hashes = {}
    for attempt in sorted(schedule):
        attempt_dir = args.run_dir / "attempts" / f"attempt_{attempt:04d}"
        report_path = attempt_dir / "report.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        reports[attempt] = report
        payload_path = attempt_dir / "payload.json"
        if payload_path.exists():
            object_hashes[attempt] = canonical_object_hash(
                json.loads(payload_path.read_text(encoding="utf-8"))
            )

    attempts = len(schedule)
    profile_conditioned = sum(
        row["requested_profile"].get("profile_mode") == "PROFILE_COARSE"
        for row in schedule.values()
    )
    request_mismatch = []
    for attempt, report in reports.items():
        if report.get("requested_profile") != schedule[attempt]["requested_profile"]:
            request_mismatch.append(attempt)
    field_counts = {
        field: sum(
            bool((reports.get(attempt, {}).get("profile_field_adherence") or {}).get(field))
            for attempt in schedule
        )
        for field in PROFILE_FIELDS
    }
    valid_hashes = list(object_hashes.values())
    novel_count = (
        sum(value not in train_hashes for value in valid_hashes)
        if train_hashes else None
    )
    bool_fields = (
        "token_decode_valid", "section_complete", "source_load_full_coverage",
        "demand_exactly_once", "EOS_validity", "control_profile_adherent",
        "verify_only_export_pass", "strict_pass", "yosys_valid",
    )
    counts = {
        field: sum(bool(reports.get(attempt, {}).get(field)) for attempt in schedule)
        for field in bool_fields
    }
    realized_positive = {
        field: sum(
            bool((reports.get(attempt, {}).get("realized_profile") or {}).get(field))
            for attempt in schedule
        )
        for field in ("rare_cell_enriched", "has_mux", "has_aoi_oai", "has_multi_output_cell")
    }
    result = {
        "run_dir": str(args.run_dir),
        "schedule": str(args.schedule),
        "attempt_count": attempts,
        "completed_report_count": len(reports),
        "missing_report_count": attempts - len(reports),
        "requested_profile_mismatch_count": len(request_mismatch),
        "requested_profile_mismatch_examples": request_mismatch[:20],
        "counts_all_attempts": counts,
        "rates_all_attempts": {
            key: value / attempts if attempts else None for key, value in counts.items()
        },
        "profile_conditioned_attempt_count": profile_conditioned,
        "profile_field_adherence_counts_all_attempts": field_counts,
        "profile_field_adherence_rates_all_conditioned_attempts": {
            key: value / profile_conditioned if profile_conditioned else None
            for key, value in field_counts.items()
        },
        "realized_positive_semantic_counts_all_attempts": realized_positive,
        "mask_failure_count": sum(
            reports.get(attempt, {}).get("failure_stage") == "mask_failure"
            for attempt in schedule
        ),
        "timeout_count": sum(
            reports.get(attempt, {}).get("failure_stage") == "timeout"
            for attempt in schedule
        ),
        "failure_stage_breakdown": dict(Counter(
            reports.get(attempt, {}).get("failure_stage") or "success"
            if attempt in reports else "missing_report"
            for attempt in schedule
        )),
        "canonical_object_coverage_count": len(valid_hashes),
        "canonical_object_unique_count": len(set(valid_hashes)),
        "canonical_object_unique_ratio_all_attempts": (
            len(set(valid_hashes)) / attempts if attempts else None
        ),
        "train_exact_copy_count": (
            len(valid_hashes) - novel_count if novel_count is not None else None
        ),
        "novel_object_count": novel_count,
        "novel_object_ratio_all_attempts": (
            novel_count / attempts if novel_count is not None and attempts else None
        ),
        "repair_used": False,
        "retry_used": False,
        "post_selection_used": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
