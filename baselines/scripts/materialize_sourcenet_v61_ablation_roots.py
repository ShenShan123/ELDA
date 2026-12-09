#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


SOURCE = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD")
DATA = Path("/path/to/elda_data")
VARIANTS = {
    "R1": (
        "CIRCUIT_SOURCE_NET_PARTITION_V6_1_R1_NO_BOUNDARY_IDENTITY",
        "source_net_v6_1_r1_no_boundary_identity_v1",
        "all boundary sources collapsed into one generic boundary source",
    ),
    "R2": (
        "CIRCUIT_SOURCE_NET_PARTITION_V6_1_R2_NO_PER_SOURCE_BUDGET",
        "source_net_v6_1_r2_no_per_source_budget_v1",
        "per-source fanout bucket/max/used/remaining omitted",
    ),
    "R3": (
        "CIRCUIT_SOURCE_NET_PARTITION_V6_1_R3_NO_FULL_LOAD_ASSIGNMENT",
        "source_net_v6_1_r3_no_full_load_assignment_v1",
        "SOURCE_NET section carries no demand assignment",
    ),
    "R4": (
        "CIRCUIT_SOURCE_NET_PARTITION_V6_1_R4_CELL_LEVEL_DEMAND",
        "source_net_v6_1_r4_cell_level_demand_v1",
        "demand carries load-cell identity but no Liberty input pin",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    source_manifest = json.loads((SOURCE / "v61_dataset_manifest.json").read_text())
    shared_files = [
        "train_source_clean.txt", "val_source_clean.txt", "test_source_clean.txt",
        "meta.pt", "mapping_v61.txt",
    ]
    for variant, (dataset_name, version, omitted) in VARIANTS.items():
        root = DATA / dataset_name
        root.mkdir(parents=True, exist_ok=True)
        (root / "partitions").mkdir(exist_ok=True)
        for name in shared_files:
            shutil.copy2(SOURCE / name, root / name)
        version_payload = {
            "variant": variant,
            "serializer_version": version,
            "tokenizer_version": version,
            "derived_from_dataset": source_manifest["dataset_name"],
            "omitted_information": omitted,
            "runtime_field_deletion_forbidden": True,
        }
        (root / "serializer_version.json").write_text(
            json.dumps(version_payload, indent=2, sort_keys=True) + "\n"
        )
        (root / "tokenizer_version.json").write_text(
            json.dumps(version_payload, indent=2, sort_keys=True) + "\n"
        )
        manifest = {
            **source_manifest,
            "dataset_name": dataset_name,
            "representation_variant": variant,
            "serializer_version": version,
            "tokenizer_version": version,
            "derived_from_dataset": source_manifest["dataset_name"],
            "omitted_information": omitted,
            "split_file_lists": {
                split: str(root / f"{split}_source_clean.txt")
                for split in ("train", "val", "test")
            },
            "split_sha256": {
                split: sha256(root / f"{split}_source_clean.txt")
                for split in ("train", "val", "test")
            },
            "mapping_sha256": sha256(root / "mapping_v61.txt"),
            "meta_sha256": sha256(root / "meta.pt"),
        }
        (root / "v61_ablation_dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        print(f"{variant}: {root}")


if __name__ == "__main__":
    main()
