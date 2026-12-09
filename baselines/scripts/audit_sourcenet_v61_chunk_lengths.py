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


def rechunk(payload: dict, chunk_size: int) -> dict:
    demand_source = {row["demand_id"]: row["source_id"] for row in payload["demands"]}
    by_source = {source["source_id"]: [] for source in payload["sources"]}
    for demand_id, source_id in demand_source.items():
        by_source[source_id].append(demand_id)
    for source_net in payload["source_nets"]:
        demand_ids = sorted(by_source[source_net["source_id"]])
        source_net["chunks"] = [
            {
                "source_id": source_net["source_id"],
                "chunk_id": index,
                "demand_ids": demand_ids[start:start + chunk_size],
            }
            for index, start in enumerate(range(0, len(demand_ids), chunk_size))
        ]
    return payload


def summarize(values: list[float]) -> dict:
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
    parser.add_argument("--chunk-sizes", default="16,32,64")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()
    oracle_dir = Path(args.oracle_dir)
    chunk_sizes = [int(value) for value in args.chunk_sizes.split(",")]
    payload_paths = sorted(oracle_dir.glob("sample_*/serialized_v61.json"))
    rows = []
    lengths = {size: [] for size in chunk_sizes}
    records = {size: [] for size in chunk_sizes}
    max_chunks = {size: [] for size in chunk_sizes}

    for payload_path in payload_paths:
        original = json.loads(payload_path.read_text(encoding="utf-8"))
        for size in chunk_sizes:
            payload = rechunk(json.loads(json.dumps(original)), size)
            length = len(tokenize_v61_payload(payload))
            load_records = sum(len(row["chunks"]) for row in payload["source_nets"])
            max_chunk_count = max((len(row["chunks"]) for row in payload["source_nets"]), default=0)
            lengths[size].append(float(length))
            records[size].append(float(load_records))
            max_chunks[size].append(float(max_chunk_count))
            rows.append({
                "sample": payload_path.parent.name,
                "chunk_size": size,
                "sequence_length": length,
                "source_net_load_record_count": load_records,
                "max_chunk_count_per_source": max_chunk_count,
            })

    output = Path(args.output_json) if args.output_json else oracle_dir / "v61_chunk_length_audit.json"
    summary = {
        "sample_count": len(payload_paths),
        "chunk_sizes": {
            str(size): {
                "sequence_length": summarize(lengths[size]),
                "source_net_load_record_count": summarize(records[size]),
                "max_chunk_count_per_source": max(max_chunks[size], default=0),
            }
            for size in chunk_sizes
        },
    }
    output.write_text(json.dumps(summary, indent=2) + "\n")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["sample"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
