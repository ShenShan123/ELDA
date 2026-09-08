#!/usr/bin/env python3
"""Build a relocatable ELDA dataset bundle from the frozen local corpus.

The source corpus uses legacy absolute file lists and a shared graph store.
This command emits one self-contained graph store, relative split lists, a
sanitized ``meta.pt``, lightweight representation-ablation views, and an audit
manifest.  It never modifies the source corpus.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch


SPLITS = {
    "train": "train_source_clean.txt",
    "val": "val_source_clean.txt",
    "test": "test_source_clean.txt",
}
EXPECTED_COUNTS = {"train": 170_940, "val": 9_396, "test": 11_574}
LINEAGE_COUNTS = {"train": 171_192, "val": 9_639, "test": 11_574}
ABLATIONS = {
    "R1": ("ELDA_R1_NO_BOUNDARY_IDENTITY", "elda_r1_no_boundary_identity_v1"),
    "R2": ("ELDA_R2_NO_PER_SOURCE_BUDGET", "elda_r2_no_per_source_budget_v1"),
    "R3": ("ELDA_R3_NO_FULL_LOAD_ASSIGNMENT", "elda_r3_no_full_load_assignment_v1"),
    "R4": ("ELDA_R4_CELL_LEVEL_DEMAND", "elda_r4_cell_level_demand_v1"),
}
DROP_HOST_FIELDS = {
    "dataset_root",
    "source_root",
    "manifest_csv",
    "raw_full_graph_root",
    "kahypar_bin",
    "kahypar_preset",
    "source_dataset_root",
    "source_dataset_path",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--reference-jsonl", type=Path, required=True)
    parser.add_argument("--mapping-file", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--materialization",
        choices=("hardlink", "copy"),
        default="hardlink",
        help="Hardlinks save local staging space; transfer tools still emit ordinary files.",
    )
    return parser.parse_args()


def read_source_split(path: Path) -> list[Path]:
    return [Path(line.strip()) for line in path.open(encoding="utf-8") if line.strip()]


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def materialize(source: Path, destination: Path, mode: str) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def portable_meta(source_meta: dict, *, dataset_name: str, serializer: str, prefix: str = "") -> dict:
    meta = {key: value for key, value in source_meta.items() if key not in DROP_HOST_FIELDS}
    meta.update(
        {
            "dataset_name": dataset_name,
            "dataset_root": ".",
            "cell_mapping": f"{prefix}mapping.txt",
            "split_file_lists": {
                "train": f"{prefix}splits/train.txt",
                "val": f"{prefix}splits/validation.txt",
                "test": f"{prefix}splits/test_full.txt",
            },
            "tokenizer_type": "elda" if dataset_name == "ELDA_REFERENCE" else dataset_name.lower(),
            "serializer_version": serializer,
            "tokenizer_version": serializer,
            "file_backed_partitions": True,
            "portable_bundle": True,
        }
    )
    return meta


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    graph_root = args.graph_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    source_meta = torch.load(source_root / "meta.pt", map_location="cpu", weights_only=False)
    split_names: dict[str, list[str]] = {}
    seen: set[str] = set()
    for split, filename in SPLITS.items():
        paths = read_source_split(source_root / filename)
        if len(paths) != EXPECTED_COUNTS[split]:
            raise RuntimeError(f"{split}: expected {EXPECTED_COUNTS[split]}, found {len(paths)}")
        names = [path.name for path in paths]
        if len(names) != len(set(names)):
            raise RuntimeError(f"{split}: duplicate graph basename")
        overlap = seen.intersection(names)
        if overlap:
            raise RuntimeError(f"cross-split graph overlap: {next(iter(overlap))}")
        seen.update(names)
        split_names[split] = names
        public_name = "validation" if split == "val" else ("test_full" if split == "test" else split)
        write_lines(output_root / "splits" / f"{public_name}.txt", [f"partitions/graphs/{n}" for n in names])

    lineage_names: dict[str, list[str]] = {}
    lineage_seen: set[str] = set()
    for split, filename in SPLITS.items():
        path = source_root / filename.replace(".txt", ".pre_strict_no_cross_duplicate.txt")
        paths = read_source_split(path)
        if len(paths) != LINEAGE_COUNTS[split]:
            raise RuntimeError(f"checkpoint lineage {split}: expected {LINEAGE_COUNTS[split]}, found {len(paths)}")
        names = [item.name for item in paths]
        overlap = lineage_seen.intersection(names)
        if overlap:
            raise RuntimeError(f"checkpoint-lineage cross-split overlap: {next(iter(overlap))}")
        lineage_seen.update(names)
        lineage_names[split] = names
        public_name = "validation" if split == "val" else ("test_full" if split == "test" else split)
        write_lines(
            output_root / "checkpoint_lineage" / "splits" / f"{public_name}.txt",
            [f"../partitions/graphs/{name}" for name in names],
        )

    reference_rows = [json.loads(line) for line in args.reference_jsonl.open(encoding="utf-8") if line.strip()]
    reference_names = [Path(row["path"]).name for row in reference_rows]
    if len(reference_names) != 11_390 or len(set(reference_names)) != 11_390:
        raise RuntimeError("expected 11,390 unique reference objects")
    if not set(reference_names).issubset(set(split_names["test"])):
        raise RuntimeError("deduplicated reference is not a subset of the frozen test split")
    write_lines(
        output_root / "splits" / "test_reference.txt",
        [f"partitions/graphs/{name}" for name in reference_names],
    )

    graph_out = output_root / "partitions" / "graphs"
    graph_out.mkdir(parents=True, exist_ok=True)
    stored_names = seen.union(lineage_seen)
    for index, name in enumerate(sorted(stored_names), start=1):
        source = graph_root / name
        if not source.is_file():
            raise FileNotFoundError(source)
        materialize(source, graph_out / name, args.materialization)
        if index % 10_000 == 0:
            print(f"materialized {index}/{len(stored_names)} graphs", flush=True)

    shutil.copy2(args.mapping_file, output_root / "mapping.txt")
    (output_root / "serializer_version.json").write_text(
        json.dumps({"serializer_version": "elda_source_demand_v1"}, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_root / "tokenizer_version.json").write_text(
        json.dumps({"tokenizer_version": "elda_source_demand_v1"}, indent=2) + "\n",
        encoding="utf-8",
    )

    main_meta = portable_meta(
        source_meta,
        dataset_name="ELDA_REFERENCE",
        serializer="elda_source_demand_v1",
    )
    main_meta["evaluation_reference_file"] = "splits/test_reference.txt"
    main_meta["evaluation_reference_count"] = 11_390
    torch.save(main_meta, output_root / "meta.pt")

    lineage_root = output_root / "checkpoint_lineage"
    shutil.copy2(output_root / "mapping.txt", lineage_root / "mapping.txt")
    lineage_meta = portable_meta(
        source_meta,
        dataset_name="ELDA_REFERENCE",
        serializer="elda_source_demand_v1",
    )
    lineage_meta["cell_mapping"] = "mapping.txt"
    lineage_meta["split_file_lists"] = {
        "train": "splits/train.txt",
        "val": "splits/validation.txt",
        "test": "splits/test_full.txt",
    }
    lineage_meta["clean_split_counts"] = LINEAGE_COUNTS
    lineage_meta["checkpoint_training_lineage"] = True
    lineage_meta["strict_no_cross_duplicate_filter"] = {
        "enabled": False,
        "reason": "frozen selected-checkpoint training lineage predates the final family audit",
    }
    torch.save(lineage_meta, lineage_root / "meta.pt")

    for short_name, (dataset_name, serializer) in ABLATIONS.items():
        view = output_root / "ablations" / short_name
        view.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_root / "mapping.txt", view / "mapping.txt")
        for split_file in ("train.txt", "validation.txt", "test_full.txt", "test_reference.txt"):
            source_lines = [line.strip() for line in (output_root / "splits" / split_file).open() if line.strip()]
            write_lines(view / "splits" / split_file, [f"../../{line}" for line in source_lines])
        view_meta = portable_meta(source_meta, dataset_name=dataset_name, serializer=serializer)
        view_meta["cell_mapping"] = "mapping.txt"
        view_meta["split_file_lists"] = {
            "train": "splits/train.txt",
            "val": "splits/validation.txt",
            "test": "splits/test_full.txt",
        }
        view_meta["evaluation_reference_file"] = "splits/test_reference.txt"
        view_meta["evaluation_reference_count"] = 11_390
        torch.save(view_meta, view / "meta.pt")

    manifest = {
        "schema": "elda_portable_dataset_v1",
        "graph_objects": len(stored_names),
        "final_audited_corpus_objects": len(seen),
        "split_counts": EXPECTED_COUNTS,
        "selected_checkpoint_lineage_counts": LINEAGE_COUNTS,
        "test_reference_count": len(reference_names),
        "test_reference_policy": "exclude 182 train matches and 2 validation-only matches",
        "graph_storage": "one shared store; R1-R4 and checkpoint lineage are metadata views",
        "materialization": args.materialization,
        "contains_raw_rtl": False,
        "contains_pdk_or_liberty": False,
        "redistribution_status": "internal controlled transfer pending complete upstream license audit",
    }
    (output_root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    dataset_view = {
        "dataset_name": "ELDA_REFERENCE",
        "split_file_lists": {
            "train": "splits/train.txt",
            "val": "splits/validation.txt",
            "test": "splits/test_full.txt",
        },
        "split_counts": EXPECTED_COUNTS,
        "evaluation_reference_file": "splits/test_reference.txt",
        "evaluation_reference_count": 11_390,
        "visible_design_id_count": 1_003,
        "visible_partition_count": 191_910,
    }
    (output_root / "dataset_view.json").write_text(
        json.dumps(dataset_view, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
