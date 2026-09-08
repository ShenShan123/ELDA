#!/usr/bin/env python3
"""Verify structure, counts, paths, and loadability of an ELDA dataset bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from elda.datamodules.circuit_meta_dataset import CircuitPartitionDataset


EXPECTED = {"train": 170_940, "validation": 9_396, "test_full": 11_574, "test_reference": 11_390}
DATASET_SPLITS = {"train": 170_940, "val": 9_396, "test": 11_574}
LINEAGE_SPLITS = {"train": 171_192, "val": 9_639, "test": 11_574}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--check-all-files", action="store_true")
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    meta = torch.load(root / "meta.pt", map_location="cpu", weights_only=False)
    links = list(root.rglob("*"))
    assert not any(path.is_symlink() for path in links), "portable bundle contains a symbolic link"

    for name, expected in EXPECTED.items():
        split_file = root / "splits" / f"{name}.txt"
        entries = [line.strip() for line in split_file.open(encoding="utf-8") if line.strip()]
        assert len(entries) == expected, (name, len(entries), expected)
        assert all(not Path(entry).is_absolute() for entry in entries), name
        selected = entries if args.check_all_files else entries[:10]
        missing = [entry for entry in selected if not (root / entry).is_file()]
        assert not missing, missing[:1]

    assert not Path(meta["cell_mapping"]).is_absolute()
    assert all(not Path(value).is_absolute() for value in meta["split_file_lists"].values())
    for split, expected in DATASET_SPLITS.items():
        dataset = CircuitPartitionDataset(root=str(root), split=split)
        assert len(dataset) == expected
        sample = dataset[0]
        assert int(sample.num_nodes) > 0

    for name in ("R1", "R2", "R3", "R4"):
        view_root = root / "ablations" / name
        for split, expected in DATASET_SPLITS.items():
            dataset = CircuitPartitionDataset(root=str(view_root), split=split)
            assert len(dataset) == expected, (name, split, len(dataset), expected)
            assert int(dataset[0].num_nodes) > 0

    lineage_root = root / "checkpoint_lineage"
    expected_graphs: set[str] = set()
    for split_file in (root / "splits").glob("*.txt"):
        expected_graphs.update(
            Path(line.strip()).name
            for line in split_file.open(encoding="utf-8")
            if line.strip()
        )
    for split_file in (lineage_root / "splits").glob("*.txt"):
        expected_graphs.update(
            Path(line.strip()).name
            for line in split_file.open(encoding="utf-8")
            if line.strip()
        )
    actual_graphs = {path.name for path in (root / "partitions" / "graphs").glob("*.pt")}
    assert actual_graphs == expected_graphs, (
        "graph store mismatch",
        len(actual_graphs),
        len(expected_graphs),
        sorted(actual_graphs - expected_graphs)[:1],
        sorted(expected_graphs - actual_graphs)[:1],
    )
    for split, expected in LINEAGE_SPLITS.items():
        dataset = CircuitPartitionDataset(root=str(lineage_root), split=split)
        assert len(dataset) == expected, ("checkpoint_lineage", split, len(dataset), expected)
        assert int(dataset[0].num_nodes) > 0

    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["graph_objects"] == 192_405
    assert manifest["final_audited_corpus_objects"] == 191_910
    print(
        json.dumps(
            {
                "ok": True,
                "root": str(root),
                "checked": "all" if args.check_all_files else "samples",
                "audited_split_counts": DATASET_SPLITS,
                "test_reference_count": 11_390,
                "checkpoint_lineage_counts": LINEAGE_SPLITS,
                "representation_views": ["R1", "R2", "R3", "R4"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
