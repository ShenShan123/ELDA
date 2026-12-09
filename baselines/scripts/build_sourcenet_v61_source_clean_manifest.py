#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_ROOT = Path("/path/to/ELDA")
for import_path in (BASE / "scripts", AUTOGRAPH_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from sourcenet_v61_oracle_schema import serialize_v61  # noqa: E402
from tools.v5_source_net_common import build_v5_tokenizer  # noqa: E402

_TOKENIZER = None


def tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER, _ = build_v5_tokenizer(
            Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW"),
            max_length=12288,
        )
    return _TOKENIZER


def scalar(graph, name: str, default: int = 0) -> int:
    value = getattr(graph, name, default)
    if isinstance(value, torch.Tensor):
        return int(value.reshape(-1)[0].item()) if value.numel() else default
    return int(value or 0)


def inspect(path_text: str) -> dict:
    path = Path(path_text)
    try:
        graph = torch.load(path, map_location="cpu", weights_only=False)
        tok = tokenizer()
        edge_index = graph.edge_index.to(torch.long)
        roles = getattr(graph, "edge_role", getattr(graph, "edge_attr", None))
        pins = getattr(graph, "edge_pin_id", None)
        pin_names = list(getattr(graph, "pin_id_to_name", []))
        metadata_complete = bool(
            isinstance(roles, torch.Tensor)
            and isinstance(pins, torch.Tensor)
            and int(roles.numel()) == int(edge_index.size(1))
            and int(pins.numel()) == int(edge_index.size(1))
            and pin_names
        )
        payload = serialize_v61(
            graph,
            net_id=int(tok.net_id),
            boundary_stub_id=int(tok.boundary_stub_id),
            label_to_cell=dict(tok.label_to_cell),
            pin_specs=tok.pin_specs,
            chunk_size=32,
        )
        invariants = payload["invariants"]
        duplicate_slots = int(invariants["duplicate_required_slot_count"])
        missing = len(invariants["missing_required_pin_slots"])
        multidriver = int(invariants["duplicate_driver_endpoint_count"])
        cell_type_by_id = {cell["cell_id"]: cell["cell_type"] for cell in payload["cells"]}
        undriven = sum(
            source["source_kind"] == "CELL_OUTPUT"
            and cell_type_by_id.get(source.get("source_cell_id")) == "UNKNOWN"
            and int(source["used_fanout"]) > 0
            for source in payload["sources"]
        )
        unknown_cells = sum(cell["cell_type"] == "UNKNOWN" for cell in payload["cells"])
        unsupported = (
            int(scalar(graph, "schema_excess_unknown_endpoint_count"))
            + unknown_cells
            + len(invariants["extra_or_nonrequired_pin_slots"])
        )
        reasons = []
        if missing:
            reasons.append("missing_required_input_pin")
        if undriven:
            reasons.append("undriven_load_net")
        if duplicate_slots:
            reasons.append("duplicate_required_pin_slot")
        if multidriver:
            reasons.append("multi_driver")
        if unsupported:
            reasons.append("unsupported_endpoint")
        if not metadata_complete:
            reasons.append("incomplete_pin_slot_metadata")
        source_clean = not reasons
        return {
            "path": str(path),
            "split": str(getattr(graph, "split", "unknown")),
            "design_id": str(getattr(graph, "design_id", "")),
            "partition_id": int(getattr(graph, "partition_id", -1)),
            "source_clean": source_clean,
            "invalid_reasons": ";".join(reasons),
            "missing_required_input_pin_count": missing,
            "undriven_load_net_count": undriven,
            "duplicate_required_pin_slot_count": duplicate_slots,
            "multi_driver_count": multidriver,
            "unsupported_endpoint_count": unsupported,
            "unknown_cell_count": unknown_cells,
            "pin_slot_metadata_complete": metadata_complete,
            "schema_can_build_complete_pin_slot_ledger": bool(metadata_complete and missing == 0 and duplicate_slots == 0),
            "error": "",
        }
    except Exception as exc:
        return {
            "path": str(path),
            "split": "unknown",
            "design_id": "",
            "partition_id": -1,
            "source_clean": False,
            "invalid_reasons": "load_or_schema_error",
            "missing_required_input_pin_count": 0,
            "undriven_load_net_count": 0,
            "duplicate_required_pin_slot_count": 0,
            "multi_driver_count": 0,
            "unsupported_endpoint_count": 0,
            "unknown_cell_count": 0,
            "pin_slot_metadata_complete": False,
            "schema_can_build_complete_pin_slot_ledger": False,
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V4_1_ROLE3FIX")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    paths = sorted((Path(args.source_root) / "partitions" / "graphs").glob("*.pt"))
    if args.limit > 0:
        paths = paths[: args.limit]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(inspect, map(str, paths), chunksize=64))

    fields = list(rows[0]) if rows else ["path"]
    with (out / "source_clean_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    split_summary = {}
    reason_counts: Counter = Counter()
    invalid_examples = []
    for row in rows:
        split = row["split"]
        split_summary.setdefault(split, {"total": 0, "source_clean": 0, "source_invalid": 0})
        split_summary[split]["total"] += 1
        split_summary[split]["source_clean" if row["source_clean"] else "source_invalid"] += 1
        if not row["source_clean"]:
            if len(invalid_examples) < 100:
                invalid_examples.append(row)
            reason_counts.update(reason for reason in row["invalid_reasons"].split(";") if reason)
    for values in split_summary.values():
        values["clean_coverage_ratio"] = values["source_clean"] / values["total"] if values["total"] else None
    summary = {
        "definition": {
            "missing_required_input_pin_count": 0,
            "undriven_load_net_count": 0,
            "duplicate_required_pin_slot_count": 0,
            "multi_driver_count": 0,
            "unsupported_endpoint_count": 0,
            "schema_can_build_complete_pin_slot_ledger": True,
        },
        "source_root": args.source_root,
        "graph_count": len(rows),
        "workers": args.workers,
        "split_summary": split_summary,
        "invalid_reason_counts": dict(reason_counts),
        "invalid_examples": invalid_examples,
    }
    (out / "source_clean_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "invalid_examples"}, indent=2))


if __name__ == "__main__":
    main()
