#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

import torch

AUTOGRAPH = Path("/path/to/ELDA")
sys.path.insert(0, str(AUTOGRAPH))
sys.path.insert(0, "/path/to/elda_data/tools")

from autograph.datamodules.data.circuit_source_net_v61_schema import serialize_v61  # noqa: E402
from circuit_kahypar.pin_spec_table import CellPinSpecTable  # noqa: E402
from sourcenet_v62_object_fingerprint import canonical_object_hash  # noqa: E402

STATE = {}


def load_mapping(path: Path) -> dict[int, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "COMPLETE_CELL_TYPE_MAPPING"
            for target in node.targets
        ):
            raw = ast.literal_eval(node.value)
            return {int(label): str(cell) for cell, label in raw.items()}
    raise ValueError(f"mapping missing: {path}")


def init_worker(root_text: str) -> None:
    root = Path(root_text)
    meta = torch.load(root / "meta.pt", map_location="cpu", weights_only=False)
    mapping = load_mapping(root / "mapping_v61.txt")
    table = CellPinSpecTable(allow_fallback=True)
    table.pre_register_cells(mapping.values())
    STATE.update({
        "net_id": int(meta["net_id"]),
        "boundary_stub_id": int(meta["boundary_stub_id"]),
        "mapping": mapping,
        "pin_specs": {cell: table.get_cell_pin_spec(cell) for cell in mapping.values()},
    })


def inspect(path_text: str) -> dict:
    try:
        graph = torch.load(path_text, map_location="cpu", weights_only=False)
        payload = serialize_v61(
            graph,
            net_id=STATE["net_id"],
            boundary_stub_id=STATE["boundary_stub_id"],
            label_to_cell=STATE["mapping"],
            pin_specs=STATE["pin_specs"],
            chunk_size=8192,
        )
        digest = canonical_object_hash(payload)
        return {"path": path_text, "fingerprint": digest, "error": ""}
    except Exception as exc:
        return {"path": path_text, "fingerprint": "", "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v61-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        line.strip()
        for line in (args.v61_root / "train_source_clean.txt").read_text().splitlines()
        if line.strip()
    ]
    with mp.get_context("fork").Pool(
        args.workers, initializer=init_worker, initargs=(str(args.v61_root),)
    ) as pool:
        rows = []
        for index, row in enumerate(pool.imap(inspect, paths, chunksize=32), start=1):
            rows.append(row)
            if index % 5000 == 0:
                print(f"[v61-object-fingerprint] {index}/{len(paths)}", flush=True)
    with (args.out_dir / "v61_train_object_fingerprints.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "fingerprint", "error"))
        writer.writeheader()
        writer.writerows(rows)
    fingerprints = sorted({row["fingerprint"] for row in rows if row["fingerprint"]})
    (args.out_dir / "v61_train_object_fingerprints.txt").write_text(
        "\n".join(fingerprints) + "\n", encoding="utf-8"
    )
    summary = {
        "train_attempt_count": len(paths),
        "fingerprinted_count": sum(not row["error"] for row in rows),
        "error_count": sum(bool(row["error"]) for row in rows),
        "unique_fingerprint_count": len(fingerprints),
        "definition": "generation-observable canonical V6.1 object SHA-256",
    }
    (args.out_dir / "v61_train_object_fingerprints_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
