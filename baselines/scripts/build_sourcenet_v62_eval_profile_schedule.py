#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


PROFILE_FIELDS = (
    "cell_count_bin", "demand_count_bin", "source_count_bin", "seq_ratio_bin",
    "pin_complexity_bin", "rare_cell_enriched", "has_mux", "has_aoi_oai",
    "has_multi_output_cell",
)
BOOL_FIELDS = {
    "rare_cell_enriched", "has_mux", "has_aoi_oai", "has_multi_output_cell"
}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def profile(row: dict) -> dict:
    result = {"profile_mode": "PROFILE_COARSE"}
    for field in PROFILE_FIELDS:
        result[field] = bool(int(row[field])) if field in BOOL_FIELDS else row[field]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--samples-per-stratum", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260712)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train = read_rows(args.profile_root / "v62_profile_rows_train.csv")
    test = read_rows(args.profile_root / "v62_profile_rows_test.csv")
    train_combos = {row["profile_combination"] for row in train}
    test_by_combo: dict[str, list[dict]] = defaultdict(list)
    train_by_combo: dict[str, list[dict]] = defaultdict(list)
    for row in train:
        train_by_combo[row["profile_combination"]].append(row)
    for row in test:
        test_by_combo[row["profile_combination"]].append(row)

    strata = {
        "common": {
            row["profile_combination"] for row in train
            if row["sampler_category"] == "normal"
        },
        "rare_cell": {
            row["profile_combination"] for row in train
            if row["rare_cell_enriched"] == "1"
        },
        "mux": {
            row["profile_combination"] for row in train if row["has_mux"] == "1"
        },
        "aoi_oai": {
            row["profile_combination"] for row in train if row["has_aoi_oai"] == "1"
        },
        "high_pin": {
            row["profile_combination"] for row in train
            if row["pin_complexity_bin"] == "PROFILE_BIN_3"
        },
        "heldout_combination": set(test_by_combo) - train_combos,
    }
    rng = random.Random(args.seed)
    summary = {
        "seed": args.seed,
        "samples_per_stratum": args.samples_per_stratum,
        "test_graph_paired_or_exposed_during_generation": False,
        "matched_reference_used_only_after_generation": True,
        "exact_graph_metrics_in_schedule": False,
        "strata": {},
    }
    for stratum, combinations in strata.items():
        candidates = sorted(set(combinations) & set(test_by_combo))
        if not candidates:
            raise RuntimeError(f"empty V6.2 evaluation stratum: {stratum}")
        schedule = []
        reference_schedule = []
        for attempt in range(args.samples_per_stratum):
            combo = candidates[rng.randrange(len(candidates))]
            source_rows = train_by_combo.get(combo) or test_by_combo[combo]
            schedule.append({
                "attempt": attempt,
                "seed": args.seed + attempt,
                "stratum": stratum,
                "profile_combination": combo,
                "requested_profile": profile(source_rows[0]),
            })
            references = test_by_combo[combo]
            reference = references[rng.randrange(len(references))]
            reference_schedule.append({
                "attempt": attempt,
                "stratum": stratum,
                "profile_combination": combo,
                "reference_path": reference["path"],
            })
        output = args.out_dir / f"v62_eval_schedule_{stratum}.jsonl"
        with output.open("w", encoding="utf-8") as handle:
            for row in schedule:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        reference_output = args.out_dir / f"v62_eval_reference_{stratum}.jsonl"
        with reference_output.open("w", encoding="utf-8") as handle:
            for row in reference_schedule:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        reference_count = sum(len(test_by_combo.get(combo, [])) for combo in candidates)
        summary["strata"][stratum] = {
            "schedule_path": str(output),
            "matched_reference_schedule_path": str(reference_output),
            "profile_combination_count": len(candidates),
            "train_partition_count": sum(len(train_by_combo.get(combo, [])) for combo in candidates),
            "test_reference_partition_count": reference_count,
            "scheduled_profile_combination_count": len(Counter(
                row["profile_combination"] for row in schedule
            )),
        }

    free_path = args.out_dir / "v62_eval_schedule_profile_free.jsonl"
    with free_path.open("w", encoding="utf-8") as handle:
        for attempt in range(args.samples_per_stratum):
            handle.write(json.dumps({
                "attempt": attempt,
                "seed": args.seed + attempt,
                "stratum": "profile_free",
                "requested_profile": {"profile_mode": "PROFILE_FREE"},
            }, sort_keys=True) + "\n")
    free_reference_path = args.out_dir / "v62_eval_reference_profile_free.jsonl"
    with free_reference_path.open("w", encoding="utf-8") as handle:
        for attempt in range(args.samples_per_stratum):
            reference = test[rng.randrange(len(test))]
            handle.write(json.dumps({
                "attempt": attempt,
                "stratum": "profile_free",
                "reference_path": reference["path"],
            }, sort_keys=True) + "\n")
    summary["strata"]["profile_free"] = {
        "schedule_path": str(free_path),
        "matched_reference_schedule_path": str(free_reference_path),
        "test_profile_read_for_generation": False,
    }
    (args.out_dir / "v62_eval_profile_schedule_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
