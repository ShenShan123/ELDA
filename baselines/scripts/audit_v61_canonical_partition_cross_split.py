#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines")
DEFAULT_DATASET = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD")
DEFAULT_OUTPUT = (
    ROOT
    / "results/source_net_v61/phase4g_source_clean_manifest/strict_no_cross_duplicate_splits"
    / "canonical_partition_cross_split_audit.json"
)
SPLITS = ("train", "val", "test")

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from compute_table1_canonical_novelty import canonical_signature_from_pt  # noqa: E402


def fingerprint(item: tuple[str, str]) -> tuple[str, str, str, str]:
    split, path_text = item
    path = Path(path_text)
    try:
        return canonical_signature_from_pt(path), split, path_text, ""
    except Exception as exc:
        return "", split, path_text, f"{type(exc).__name__}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    items: list[tuple[str, str]] = []
    split_counts = {}
    for split in SPLITS:
        split_path = args.dataset_root / f"{split}_source_clean.txt"
        paths = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        split_counts[split] = len(paths)
        items.extend((split, path) for path in paths)

    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (signature, split, path, error) in enumerate(
            pool.map(fingerprint, items, chunksize=128), start=1
        ):
            if error:
                failures.append({"split": split, "path": path, "error": error})
            else:
                groups[signature][split].append(path)
            if index % 20000 == 0:
                print(
                    f"[canonical-partition-audit] {index}/{len(items)} "
                    f"unique={len(groups)} failures={len(failures)}",
                    flush=True,
                )

    crossing = []
    crossing_partition_paths = set()
    for signature, by_split in groups.items():
        nonempty_splits = sorted(split for split, paths in by_split.items() if paths)
        if len(nonempty_splits) < 2:
            continue
        paths_by_split = {split: sorted(by_split[split]) for split in nonempty_splits}
        crossing.append(
            {
                "signature": signature,
                "splits": nonempty_splits,
                "partition_count": sum(len(paths) for paths in paths_by_split.values()),
                "paths_by_split": paths_by_split,
            }
        )
        for paths in paths_by_split.values():
            crossing_partition_paths.update(paths)
    crossing.sort(key=lambda row: row["signature"])

    duplicate_groups_total = sum(
        1 for by_split in groups.values() if sum(len(paths) for paths in by_split.values()) > 1
    )
    report = {
        "status": "complete" if not failures else "complete_with_load_failures",
        "dataset_root": str(args.dataset_root),
        "split_file_lists": {
            split: str(args.dataset_root / f"{split}_source_clean.txt") for split in SPLITS
        },
        "split_counts": split_counts,
        "partition_count": len(items),
        "loaded_partition_count": len(items) - len(failures),
        "load_failure_count": len(failures),
        "unique_canonical_partition_signatures": len(groups),
        "exact_canonical_duplicate_groups_total": duplicate_groups_total,
        "exact_canonical_partition_groups_crossing_splits": len(crossing),
        "partitions_in_cross_split_exact_canonical_groups": len(crossing_partition_paths),
        "definition": (
            "Same canonical exact-copy fingerprint used by compute_table1_canonical_novelty.py: "
            "SHA-256 of node_count, scalar/argmax node-type labels in stored node order, and the "
            "sorted unique undirected non-self-loop edge set. This canonicalizes edge direction and "
            "duplicate edges but is not a full graph-isomorphism canonical labeling."
        ),
        "cross_split_groups": crossing,
        "load_failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps({key: value for key, value in report.items() if key not in {"cross_split_groups", "load_failures"}}, indent=2))


if __name__ == "__main__":
    main()
