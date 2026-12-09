#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_ROOT = Path("/path/to/ELDA")
for import_path in (BASE / "scripts", AUTOGRAPH_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from sourcenet_v61_oracle_schema import serialize_v61, tokenize_v61_payload  # noqa: E402
from tools.v5_source_net_common import build_v5_tokenizer  # noqa: E402

_TOKENIZER = None


def tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER, _ = build_v5_tokenizer(
            Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW"),
            max_length=24576,
        )
    return _TOKENIZER


def inspect(item: tuple[str, str]) -> dict:
    path_text, split = item
    path = Path(path_text)
    try:
        tok = tokenizer()
        graph = torch.load(path, map_location="cpu", weights_only=False)
        payload = serialize_v61(
            graph,
            net_id=int(tok.net_id),
            boundary_stub_id=int(tok.boundary_stub_id),
            label_to_cell=dict(tok.label_to_cell),
            pin_specs=tok.pin_specs,
            chunk_size=32,
        )
        tokens = tokenize_v61_payload(payload, variant="compact_load")
        return {
            "path": path_text,
            "split": split,
            "sequence_length": len(tokens),
            "source_count": len(payload["sources"]),
            "demand_count": len(payload["demands"]),
            "boundary_source_count": int(payload["invariants"]["boundary_source_identity_count"]),
            "full_load_coverage": bool(payload["invariants"]["source_net_full_load_coverage"]),
            "pin_slot_complete": len(payload["invariants"]["missing_required_pin_slots"]) == 0,
            "error": "",
        }
    except Exception as exc:
        return {
            "path": path_text,
            "split": split,
            "sequence_length": -1,
            "source_count": -1,
            "demand_count": -1,
            "boundary_source_count": -1,
            "full_load_coverage": False,
            "pin_slot_complete": False,
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
        }


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def summarize(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values) if values else None,
        "over_12288": sum(value > 12288 for value in values),
        "over_16384": sum(value > 16384 for value in values),
        "over_24576": sum(value > 24576 for value in values),
    }


def bucket(value: int) -> str:
    for upper in (31, 63, 95, 127, 191, 255, 383, 511):
        if value <= upper:
            return f"000-{upper:03d}"
    return "512+"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = []
    with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["source_clean"] == "True" and row["split"] in {"train", "val", "test"}:
                items.append((row["path"], row["split"]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(inspect, items, chunksize=64))

    with (out / "v61_clean_compact_load_lengths.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["path"])
        writer.writeheader()
        writer.writerows(rows)

    split_summary = {}
    grouped: dict[str, dict[str, list[float]]] = {
        "source_count": defaultdict(list),
        "demand_count": defaultdict(list),
        "boundary_source_count": defaultdict(list),
    }
    for split in ("train", "val", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        valid = [row for row in split_rows if not row["error"]]
        lengths = [float(row["sequence_length"]) for row in valid]
        split_summary[split] = {
            "requested_count": len(split_rows),
            "audited_count": len(valid),
            "error_count": len(split_rows) - len(valid),
            "full_load_coverage_count": sum(bool(row["full_load_coverage"]) for row in valid),
            "pin_slot_complete_count": sum(bool(row["pin_slot_complete"]) for row in valid),
            "sequence_length": summarize(lengths),
        }
    for row in rows:
        if row["error"]:
            continue
        for key in grouped:
            grouped[key][bucket(int(row[key]))].append(float(row["sequence_length"]))
    by_structure = {
        key: {
            group: summarize(values)
            for group, values in sorted(groups.items())
        }
        for key, groups in grouped.items()
    }
    summary = {
        "tokenization": "V6.1 compact-load",
        "source_clean_only": True,
        "workers": args.workers,
        "split_summary": split_summary,
        "length_by_structure_bucket": by_structure,
        "errors": [row for row in rows if row["error"]][:100],
    }
    (out / "v61_clean_compact_load_length_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in summary.items() if key not in {"length_by_structure_bucket", "errors"}}, indent=2))


if __name__ == "__main__":
    main()
