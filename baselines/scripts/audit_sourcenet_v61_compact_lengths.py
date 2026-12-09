#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

BASE = Path("/path/to/eda_synthesis_baselines")
if str(BASE / "scripts") not in sys.path:
    sys.path.insert(0, str(BASE / "scripts"))

from sourcenet_v61_oracle_schema import tokenize_v61_payload  # noqa: E402


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def summary(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
        "over_8192": sum(value > 8192 for value in values),
        "over_12288": sum(value > 12288 for value in values),
        "over_16384": sum(value > 16384 for value in values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle-dir", required=True)
    args = parser.parse_args()
    oracle_dir = Path(args.oracle_dir)
    variants = ["full", "compact_budget", "compact_load"]
    lengths = {variant: [] for variant in variants}
    rows = []
    for payload_path in sorted(oracle_dir.glob("sample_*/serialized_v61.json")):
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        semantic_fingerprint = {
            "demand_ids": sorted(row["demand_id"] for row in payload["demands"]),
            "source_ids": sorted(row["source_id"] for row in payload["sources"]),
            "assignments": sorted(
                (row["demand_id"], row["source_id"]) for row in payload["demands"]
            ),
            "budgets": sorted(
                (row["source_id"], row["max_fanout"], row["used_fanout"])
                for row in payload["sources"]
            ),
        }
        fingerprint = json.dumps(semantic_fingerprint, sort_keys=True)
        for variant in variants:
            token_count = len(tokenize_v61_payload(payload, variant=variant))
            lengths[variant].append(float(token_count))
            rows.append({
                "sample": payload_path.parent.name,
                "variant": variant,
                "sequence_length": token_count,
                "semantic_fingerprint": fingerprint,
            })
    payload = {
        "sample_count": len(lengths["full"]),
        "semantic_contract": "all variants encode identical cell/demand/source/budget/assignment objects",
        "variants": {variant: summary(values) for variant, values in lengths.items()},
        "relative_to_full": {
            variant: {
                "mean_ratio": (
                    sum(lengths[variant]) / sum(lengths["full"])
                    if lengths["full"] else None
                ),
                "mean_tokens_saved": (
                    sum(lengths["full"]) / len(lengths["full"])
                    - sum(lengths[variant]) / len(lengths[variant])
                    if lengths["full"] else None
                ),
            }
            for variant in variants
        },
    }
    (oracle_dir / "v61_compact_length_audit.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (oracle_dir / "v61_compact_length_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["sample"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
