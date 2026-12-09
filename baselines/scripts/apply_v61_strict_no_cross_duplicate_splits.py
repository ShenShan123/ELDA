#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import torch


DEFAULT_FILTER_ROOT = Path(
    "/path/to/eda_synthesis_baselines/results/source_net_v61/"
    "phase4g_source_clean_manifest/strict_no_cross_duplicate_splits"
)
DEFAULT_DATA_ROOT = Path("/path/to/elda_data")
DATASET_GLOB = "CIRCUIT_SOURCE_NET_PARTITION_V6_1*"
SPLITS = ("train", "val", "test")
BACKUP_TAG = "pre_strict_no_cross_duplicate"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_torch_save(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def backup_once(path: Path) -> Path:
    backup = path.with_name(f"{path.stem}.{BACKUP_TAG}{path.suffix}")
    if not backup.exists():
        shutil.copy2(path, backup)
    return backup


def load_filtered_view(filter_root: Path) -> tuple[dict, dict[str, list[str]], set[str]]:
    audit_path = filter_root / "strict_no_cross_duplicate_split_audit.json"
    manifest_path = filter_root / "source_clean_manifest.strict_no_cross_duplicates.csv"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    rows = []
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Filtered manifest is empty: {manifest_path}")

    manifest_counts = Counter(row["split"] for row in rows)
    expected_counts = {split: int(audit["after"]["split_counts"][split]) for split in SPLITS}
    if dict(manifest_counts) != expected_counts:
        raise RuntimeError(
            f"Filtered manifest counts disagree with audit: {dict(manifest_counts)} != {expected_counts}"
        )

    split_paths: dict[str, list[str]] = {}
    for split in SPLITS:
        source = filter_root / f"{split}_source_clean.strict_no_cross_duplicates.txt"
        paths = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(paths) != expected_counts[split]:
            raise RuntimeError(f"{source} has {len(paths)} entries; expected {expected_counts[split]}")
        manifest_path_set = {row["path"] for row in rows if row["split"] == split}
        if set(paths) != manifest_path_set:
            raise RuntimeError(f"{source} and filtered manifest disagree for split={split}")
        missing = [path for path in paths if not Path(path).is_file()]
        if missing:
            raise RuntimeError(f"Filtered {split} split has missing partition files; first={missing[0]}")
        split_paths[split] = paths

    allowed_design_ids = {row["design_id"] for row in rows}
    if len(allowed_design_ids) != int(audit["after"]["unique_design_ids"]):
        raise RuntimeError("Filtered manifest design count disagrees with audit")
    return audit, split_paths, allowed_design_ids


def write_split(path: Path, entries: list[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(f"{entry}\n" for entry in entries), encoding="utf-8")
    tmp.replace(path)


def update_meta(
    root: Path,
    audit: dict,
    split_paths: dict[str, list[str]],
    allowed_design_ids: set[str],
) -> dict:
    meta_path = root / "meta.pt"
    backup_once(meta_path)
    meta = torch.load(meta_path, map_location="cpu", weights_only=False)
    counts = {split: len(split_paths[split]) for split in SPLITS}

    splits = dict(meta.get("splits") or {})
    design_to_split = dict(splits.get("design_to_split") or {})
    splits["design_to_split"] = {
        design_id: split
        for design_id, split in design_to_split.items()
        if design_id in allowed_design_ids
    }
    if set(splits["design_to_split"]) != allowed_design_ids:
        absent = sorted(allowed_design_ids - set(splits["design_to_split"]))
        extra = sorted(set(splits["design_to_split"]) - allowed_design_ids)
        raise RuntimeError(
            f"meta.pt design map mismatch for {root}: absent={absent[:3]} extra={extra[:3]}"
        )
    splits["clean_partition_file_counts"] = counts
    splits["strict_no_cross_duplicate_policy"] = "exclude_risk_family_from_all_splits"

    meta["splits"] = splits
    meta["split_file_lists"] = {
        split: str(root / f"{split}_source_clean.txt") for split in SPLITS
    }
    meta["clean_split_counts"] = counts
    meta["strict_no_cross_duplicate_filter"] = {
        "enabled": True,
        "removed_base_families": list(audit["removed_base_families"]),
        "removed_partition_count": int(audit["removed_partition_count"]),
        "visible_partition_count": sum(counts.values()),
        "visible_design_id_count": len(allowed_design_ids),
        "cross_split_exact_duplicate_groups": int(
            audit["after_exact_duplicate_groups_crossing_splits"]
        ),
        "cross_split_near_duplicate_pairs": int(audit["after_near_duplicate_pairs_crossing_splits"]),
    }
    atomic_torch_save(meta_path, meta)
    return meta


def update_json_manifest(root: Path, name: str, audit: dict, split_paths: dict[str, list[str]]) -> None:
    path = root / name
    if not path.exists():
        return
    backup_once(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    counts = {split: len(split_paths[split]) for split in SPLITS}
    payload["counts"] = counts
    payload["visible_partition_count"] = sum(counts.values())
    payload["visible_design_id_count"] = int(audit["after"]["unique_design_ids"])
    payload["split_file_lists"] = {
        split: str(root / f"{split}_source_clean.txt") for split in SPLITS
    }
    payload["split_sha256"] = {
        split: sha256(root / f"{split}_source_clean.txt") for split in SPLITS
    }
    payload["strict_no_cross_duplicate_filter"] = {
        "enabled": True,
        "filter_rule": audit["filter_rule"],
        "removed_base_families": audit["removed_base_families"],
        "removed_partition_count": audit["removed_partition_count"],
        "cross_split_exact_duplicate_groups_after_filter": audit[
            "after_exact_duplicate_groups_crossing_splits"
        ],
        "cross_split_near_duplicate_pairs_after_filter": audit[
            "after_near_duplicate_pairs_crossing_splits"
        ],
    }
    atomic_json(path, payload)


def apply_to_root(
    root: Path,
    audit: dict,
    split_paths: dict[str, list[str]],
    allowed_design_ids: set[str],
) -> dict:
    for required in ("meta.pt", "train_source_clean.txt", "val_source_clean.txt", "test_source_clean.txt"):
        if not (root / required).exists():
            raise RuntimeError(f"Dataset root is incomplete: missing {root / required}")

    for split in SPLITS:
        target = root / f"{split}_source_clean.txt"
        backup_once(target)
        write_split(target, split_paths[split])

    meta = update_meta(root, audit, split_paths, allowed_design_ids)
    update_json_manifest(root, "v61_dataset_manifest.json", audit, split_paths)
    update_json_manifest(root, "v61_ablation_dataset_manifest.json", audit, split_paths)

    report = {
        "dataset_root": str(root),
        "dataset_name": str(meta.get("dataset_name", root.name)),
        "split_counts": {split: len(split_paths[split]) for split in SPLITS},
        "visible_partition_count": sum(len(split_paths[split]) for split in SPLITS),
        "visible_design_id_count": len(allowed_design_ids),
        "bottom_level_partition_files_deleted": 0,
        "dataset_directory_renamed": False,
        "split_files_sha256": {
            split: sha256(root / f"{split}_source_clean.txt") for split in SPLITS
        },
        "meta_split_file_lists": meta["split_file_lists"],
    }
    atomic_json(root / "strict_no_cross_duplicate_dataset_view.json", report)
    return report


def verify_root(root: Path, expected_counts: dict[str, int], allowed_design_ids: set[str]) -> None:
    meta = torch.load(root / "meta.pt", map_location="cpu", weights_only=False)
    if dict(meta.get("clean_split_counts") or {}) != expected_counts:
        raise RuntimeError(f"Updated clean_split_counts mismatch in {root}")
    if set((meta.get("splits") or {}).get("design_to_split", {})) != allowed_design_ids:
        raise RuntimeError(f"Updated design_to_split mismatch in {root}")
    for split in SPLITS:
        canonical = root / f"{split}_source_clean.txt"
        entries = [line for line in canonical.read_text(encoding="utf-8").splitlines() if line]
        if len(entries) != expected_counts[split]:
            raise RuntimeError(f"Post-write count mismatch: {canonical}")
        if str(canonical) != str(meta["split_file_lists"][split]):
            raise RuntimeError(f"meta.pt does not point to canonical split file: {canonical}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish the audited V6.1 no-cross-duplicate split without renaming datasets or deleting graphs."
    )
    parser.add_argument("--filter-root", type=Path, default=DEFAULT_FILTER_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--dataset-glob", default=DATASET_GLOB)
    args = parser.parse_args()

    audit, split_paths, allowed_design_ids = load_filtered_view(args.filter_root)
    roots = sorted(path for path in args.data_root.glob(args.dataset_glob) if path.is_dir())
    if not roots:
        raise RuntimeError(f"No dataset roots matched {args.data_root / args.dataset_glob}")

    reports = [apply_to_root(root, audit, split_paths, allowed_design_ids) for root in roots]
    expected_counts = {split: len(split_paths[split]) for split in SPLITS}
    for root in roots:
        verify_root(root, expected_counts, allowed_design_ids)

    summary = {
        "status": "complete",
        "filter_root": str(args.filter_root),
        "dataset_roots_updated": len(reports),
        "split_counts": expected_counts,
        "visible_partition_count": sum(expected_counts.values()),
        "visible_design_id_count": len(allowed_design_ids),
        "removed_partition_count": int(audit["removed_partition_count"]),
        "removed_base_families": audit["removed_base_families"],
        "cross_split_exact_duplicate_groups_after_filter": int(
            audit["after_exact_duplicate_groups_crossing_splits"]
        ),
        "cross_split_near_duplicate_pairs_after_filter": int(
            audit["after_near_duplicate_pairs_crossing_splits"]
        ),
        "bottom_level_partition_files_deleted": 0,
        "dataset_directory_renamed": False,
        "datasets": reports,
    }
    output = args.filter_root / "strict_no_cross_duplicate_dataset_publish_report.json"
    atomic_json(output, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
