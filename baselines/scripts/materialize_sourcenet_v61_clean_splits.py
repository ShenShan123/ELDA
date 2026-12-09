#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_split = {"train": [], "val": [], "test": []}
    with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["source_clean"] != "True" or row["split"] not in by_split:
                continue
            by_split[row["split"]].append(row["path"])
    summary = {}
    for split, paths in by_split.items():
        paths = sorted(paths)
        (out / f"{split}_source_clean.txt").write_text(
            "".join(f"{path}\n" for path in paths),
            encoding="utf-8",
        )
        (out / f"v61_{split}_clean_indices.json").write_text(
            json.dumps({
                "split": split,
                "count": len(paths),
                "paths": paths,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        summary[split] = {
            "count": len(paths),
            "txt": str(out / f"{split}_source_clean.txt"),
            "json": str(out / f"v61_{split}_clean_indices.json"),
        }
    (out / "v61_clean_splits_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
