#!/usr/bin/env python3
"""Build a leakage-audited scaffold-conditioned generation schedule.

The public schedule contains only train-frozen coarse size ranges and boundary
facts observable from the retained scaffold.  Exact target partition contents
are used privately to choose a bucket and are never serialized.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch


DEFAULT_PROFILE_ROOT = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_2_PROFILE")
DEFAULT_MANIFEST = Path(
    "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
    "manifests/verilog_axi_axi_axil_adapter.pt"
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def canonical_family(design_id: str) -> str:
    """Conservative family key used only for held-out leakage warnings."""
    value = re.sub(r"__(?:area\d+|p\d+)$", "", str(design_id))
    value = re.sub(r"_(?:rd|wr)$", "", value)
    return value


def load_train_bucket_ranges(
    rows_path: Path,
) -> tuple[
    dict[str, dict[str, list[float]]], set[str], dict[str, Any], dict[tuple[str, str, str], dict[str, Any]]
]:
    values: dict[str, dict[str, list[float]]] = {
        field: defaultdict(list) for field in ("cell_count", "demand_count", "source_count")
    }
    train_designs: set[str] = set()
    nuisance = {
        field: Counter()
        for field in (
            "seq_ratio_bin", "pin_complexity_bin", "rare_cell_enriched",
            "has_mux", "has_aoi_oai", "has_multi_output_cell",
        )
    }
    nuisance_fields = tuple(nuisance)
    nuisance_by_size: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    with rows_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            train_designs.add(str(row["design_id"]))
            for field in nuisance:
                nuisance[field][str(row[field])] += 1
            size_key = tuple(str(row[f"{field}_bin"]) for field in (
                "cell_count", "demand_count", "source_count"
            ))
            nuisance_by_size[size_key][tuple(str(row[field]) for field in nuisance_fields)] += 1
            for field in values:
                values[field][str(row[f"{field}_bin"])].append(float(row[field]))
    ranges = {
        field: {
            bucket: [min(items), max(items)]
            for bucket, items in sorted(by_bucket.items())
        }
        for field, by_bucket in values.items()
    }
    frozen_nuisance = {}
    for field, counts in nuisance.items():
        value = counts.most_common(1)[0][0]
        frozen_nuisance[field] = bool(int(value)) if field not in {
            "seq_ratio_bin", "pin_complexity_bin"
        } else value
    frozen_by_size = {}
    for size_key, counts in nuisance_by_size.items():
        values = counts.most_common(1)[0][0]
        frozen_by_size[size_key] = {
            field: (
                bool(int(value)) if field not in {"seq_ratio_bin", "pin_complexity_bin"}
                else value
            )
            for field, value in zip(nuisance_fields, values)
        }
    return ranges, train_designs, frozen_nuisance, frozen_by_size


def load_test_profiles(rows_path: Path, design_id: str) -> dict[int, dict[str, str]]:
    profiles: dict[int, dict[str, str]] = {}
    with rows_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if str(row["design_id"]) != str(design_id):
                continue
            partition_id = int(row["partition_id"])
            public = {
                f"{field}_bin": str(row[f"{field}_bin"])
                for field in ("cell_count", "demand_count", "source_count")
            }
            previous = profiles.setdefault(partition_id, public)
            if previous != public:
                raise ValueError(f"inconsistent coarse profile for {design_id} p{partition_id}")
    return profiles


def boundary_contract(record: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for ordinal, boundary in enumerate(record.get("boundary_records", [])):
        local_drivers = int(boundary.get("netlist_local_driver_gate_count", 0) or 0)
        local_loads = int(boundary.get("netlist_local_load_gate_count", 0) or 0)
        total_drivers = int(boundary.get("netlist_total_driver_count", 0) or 0)
        total_loads = int(boundary.get("netlist_total_load_count", 0) or 0)
        if local_drivers and local_loads:
            direction = "BIDIRECTIONAL"
        elif local_drivers:
            direction = "EXPORT"
        elif local_loads:
            direction = "IMPORT"
        else:
            direction = "UNUSED"
        result.append({
            "boundary_ordinal": ordinal,
            "scaffold_net_id": int(boundary["original_net_id"]),
            "direction": direction,
            # Only retained-scaffold incidence counts are public.
            "outside_driver_count": max(0, total_drivers - local_drivers),
            "outside_load_count": max(0, total_loads - local_loads),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-root", default=str(DEFAULT_PROFILE_ROOT))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--allow-train-family-collision", action="store_true")
    args = parser.parse_args()

    root = Path(args.profile_root)
    manifest = torch.load(args.manifest, map_location="cpu", weights_only=False)
    design_id = str(manifest["design_id"])
    ranges, train_designs, frozen_nuisance, frozen_nuisance_by_size = load_train_bucket_ranges(
        root / "v62_profile_rows_train.csv"
    )
    test_profiles = load_test_profiles(root / "v62_profile_rows_test.csv", design_id)
    exact_train_collision = design_id in train_designs
    family = canonical_family(design_id)
    family_collisions = sorted(name for name in train_designs if canonical_family(name) == family)

    if exact_train_collision:
        raise SystemExit(f"refusing schedule: exact design appears in train: {design_id}")
    if family_collisions and not args.allow_train_family_collision:
        raise SystemExit(
            "refusing strict-heldout schedule: train family collisions: " + ", ".join(family_collisions[:20])
        )

    partitions = []
    for record in sorted(manifest["partition_records"], key=lambda row: int(row["partition_id"])):
        partition_id = int(record["partition_id"])
        if partition_id not in test_profiles:
            raise ValueError(f"missing test coarse profile for {design_id} p{partition_id}")
        bins = test_profiles[partition_id]
        size_condition = {}
        for field in ("cell_count", "demand_count", "source_count"):
            bucket = bins[f"{field}_bin"]
            size_condition[field] = {"bucket": bucket, "train_frozen_range": ranges[field][bucket]}
        size_key = tuple(bins[f"{field}_bin"] for field in (
            "cell_count", "demand_count", "source_count"
        ))
        nuisance_for_size = frozen_nuisance_by_size.get(size_key, frozen_nuisance)
        requested_profile = {
            "profile_mode": "PROFILE_COARSE",
            **{f"{field}_bin": bins[f"{field}_bin"] for field in (
                "cell_count", "demand_count", "source_count"
            )},
            **nuisance_for_size,
        }
        contract = boundary_contract(record)
        partitions.append({
            "partition_id": partition_id,
            "size_condition": size_condition,
            "requested_profile": requested_profile,
            "boundary_contract": contract,
            "boundary_count": len(contract),
            "candidate_budget": 64,
        })

    payload = {
        "version": "scaffold_coarse_range_schedule_v1",
        "design_id": design_id,
        "heldout_audit": {
            "exact_design_in_train": exact_train_collision,
            "canonical_family": family,
            "train_family_collisions": family_collisions,
            "strict_design_family_heldout": not family_collisions,
        },
        "condition_policy": {
            "allowed": [
                "train-frozen cell/demand/source coarse ranges",
                "boundary net identity and direction",
                "retained-scaffold outside driver/load counts",
            ],
            "forbidden": [
                "exact target cell inventory or histogram",
                "exact target cell/demand/source counts",
                "internal pin/source identity",
                "internal source-to-demand or source-to-export assignment",
                "exact target degree/fanout/components/LCC/edge count",
            ],
            "selection": "contract legality only; no matched-reference ranking",
        },
        "profile_config_version": json.loads(
            (root / "v62_profile_config.json").read_text(encoding="utf-8")
        )["version"],
        "train_frozen_global_nuisance_fallback": frozen_nuisance,
        "nuisance_policy": "train-modal tuple conditioned only on the three public size bins",
        "candidate_budget_per_partition": 64,
        "partitions": partitions,
    }
    output_path = Path(args.out_json)
    write_json(output_path, payload)
    profile_dir = output_path.parent / "profiles"
    for row in partitions:
        write_json(
            profile_dir / f"p{int(row['partition_id'])}.profile.json",
            row["requested_profile"],
        )
    print(json.dumps({
        "out_json": args.out_json,
        "design_id": design_id,
        "partition_count": len(partitions),
        "strict_design_family_heldout": not family_collisions,
        "train_family_collision_count": len(family_collisions),
    }, indent=2))


if __name__ == "__main__":
    main()
