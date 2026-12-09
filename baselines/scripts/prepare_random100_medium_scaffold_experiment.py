#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from run_scaffold_matching_protocol_v2 import (
    candidate_paths,
    candidate_profile,
    greedy_unique,
    load_label_to_cell,
    load_pin_arities,
    score,
    target_profile,
)


ROOT = Path("/path/to/eda_synthesis_baselines")
MANIFEST_ROOT = Path(
    "/path/to/elda_data/"
    "circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/manifests"
)
MAPPING = Path(
    "/path/to/elda_data/"
    "CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt"
)
V61_ROOT = ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts"
SPLIT_CSV = ROOT / (
    "results/source_net_v61/phase4g_source_clean_manifest/"
    "strict_no_cross_duplicate_splits/"
    "source_clean_manifest.strict_no_cross_duplicates.csv"
)
SOURCE_CLEAN_CSV = ROOT / (
    "results/source_net_v61/phase4g_source_clean_manifest/"
    "source_clean_manifest.csv"
)
DEFAULT_OUT = ROOT / (
    "results/source_net_v61/full_design_stitch/"
    "random100_medium_n1900_3500_strict_20260724"
)
MODELS = ("v61", "autograph", "g2pt", "digress")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def split_by_design() -> dict[str, str]:
    values: dict[str, set[str]] = defaultdict(set)
    with SPLIT_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            values[str(row["design_id"])].add(str(row["split"]))
    return {
        design: next(iter(splits)) if len(splits) == 1 else "mixed"
        for design, splits in values.items()
    }


def design_eligibility(inventory_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    audited: dict[str, list[dict[str, str]]] = defaultdict(list)
    strict: dict[str, list[dict[str, str]]] = defaultdict(list)
    with SOURCE_CLEAN_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            audited[str(row["design_id"])].append(row)
    with SPLIT_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            strict[str(row["design_id"])].append(row)

    result = {}
    for item in inventory_rows:
        design_id = str(item["design_id"])
        expected = int(item["partitions"])
        audited_rows = audited.get(design_id, [])
        strict_rows = strict.get(design_id, [])
        clean_rows = [
            row for row in audited_rows if str(row["source_clean"]).lower() == "true"
        ]
        splits = sorted({str(row["split"]) for row in strict_rows})
        result[design_id] = {
            "manifest_partition_count": expected,
            "audited_partition_count": len(audited_rows),
            "source_clean_partition_count": len(clean_rows),
            "strict_partition_count": len(strict_rows),
            "strict_splits": splits,
            "whole_design_strict_eligible": (
                len(audited_rows) == expected
                and len(clean_rows) == expected
                and len(strict_rows) == expected
                and len(splits) == 1
            ),
        }
    return result


def inventory(cache: Path) -> list[dict[str, Any]]:
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    rows = []
    for manifest_path in sorted(MANIFEST_ROOT.glob("*.pt")):
        manifest = torch.load(manifest_path, map_location="cpu", weights_only=False)
        graph = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
        rows.append(
            {
                "manifest": str(manifest_path),
                "design_id": str(manifest.get("design_id", manifest_path.stem)),
                "nodes": int(graph.num_nodes),
                "edges": int(graph.edge_index.size(1)),
                "partitions": len(manifest["partition_records"]),
                "source_graph_path": str(manifest["source_graph_path"]),
            }
        )
    write_json(cache, rows)
    return rows


def candidate_profile_cache(path: Path, pin_arities: dict[int, tuple[int, int]]) -> dict[str, Any]:
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    payload: dict[str, Any] = {}
    for model in MODELS:
        profiles = []
        failures = []
        paths = candidate_paths(model, V61_ROOT)[:1024]
        for candidate_index, candidate_path in enumerate(paths):
            try:
                item = candidate_profile(candidate_path, pin_arities)
                item["candidate_index"] = candidate_index
                profiles.append(item)
            except Exception as exc:
                failures.append(
                    {
                        "candidate_index": candidate_index,
                        "path": str(candidate_path),
                        "error": repr(exc),
                    }
                )
        payload[model] = {
            "paths_seen": len(paths),
            "profiles": profiles,
            "failures": failures,
        }
        print(
            f"[profile-cache] model={model} valid={len(profiles)} failures={len(failures)}",
            flush=True,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload


def select_for_design(
    manifest_path: Path,
    profile_cache: dict[str, Any],
    pin_arities: dict[int, tuple[int, int]],
) -> dict[str, Any]:
    manifest = torch.load(manifest_path, map_location="cpu", weights_only=False)
    source = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    targets = sorted(
        [target_profile(source, row, pin_arities) for row in manifest["partition_records"]],
        key=lambda row: row["partition_id"],
    )
    output: dict[str, Any] = {
        "version": "fixed_budget_scaffold_matching_v2_cached",
        "candidate_budget": 1024,
        "target_partition_count": len(targets),
        "models": {},
    }
    for model in MODELS:
        profiles = profile_cache[model]["profiles"]
        per_target = []
        for target in targets:
            ranked = []
            for profile in profiles:
                common, semantic, terms = score(profile, target)
                ranked.append(
                    {
                        "candidate_index": int(profile["candidate_index"]),
                        "path": str(profile["path"]),
                        "attempt": str(profile["attempt"]),
                        "common_score": common,
                        "semantic_score": semantic,
                        "score_terms": terms,
                        "boundary_count": int(profile["boundary_count"]),
                        "boundary_role_available": bool(profile["boundary_role_available"]),
                        "boundary_feasible": int(profile["boundary_count"])
                        >= int(target["boundary_count"]),
                    }
                )
            per_target.append(ranked)
        selected = greedy_unique(per_target, "common_score")
        selected_rows = []
        for target, ranked, chosen in zip(targets, per_target, selected):
            feasible = [row for row in ranked if row["boundary_feasible"]] or ranked
            ordered = sorted(
                feasible, key=lambda row: (row["common_score"], row["candidate_index"])
            )
            selected_rows.append(
                {
                    "partition_id": int(target["partition_id"]),
                    "target_boundary_count": int(target["boundary_count"]),
                    **chosen,
                    "common_rank": next(
                        idx + 1
                        for idx, row in enumerate(ordered)
                        if row["path"] == chosen["path"]
                    ),
                    "boundary_feasible_candidate_count": sum(
                        int(row["boundary_feasible"]) for row in ranked
                    ),
                }
            )
        output["models"][model] = {
            "candidate_paths_seen": int(profile_cache[model]["paths_seen"]),
            "candidate_profile_success": len(profiles),
            "candidate_profile_failure_count": len(profile_cache[model]["failures"]),
            "selected_count": len(selected_rows),
            "selected_unique_count": len({row["path"] for row in selected_rows}),
            "selected_common_score_mean": sum(
                row["common_score"] for row in selected_rows
            )
            / max(len(selected_rows), 1),
            "selected": selected_rows,
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--min-nodes", type=int, default=1900)
    parser.add_argument("--max-nodes", type=int, default=3500)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument(
        "--allow-nearest-outside-range",
        action="store_true",
        help="Fill a strict-clean shortfall by nearest node count, then design_id.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    inventory_rows = inventory(
        ROOT / "results/source_net_v61/scaffold_random100_medium_inventory.json"
    )
    eligibility = design_eligibility(inventory_rows)
    in_range = sorted(
        [row for row in inventory_rows if args.min_nodes <= int(row["nodes"]) <= args.max_nodes],
        key=lambda row: row["design_id"],
    )
    excluded = [
        {**row, **eligibility[row["design_id"]]}
        for row in in_range
        if not eligibility[row["design_id"]]["whole_design_strict_eligible"]
    ]
    eligible = [
        row
        for row in in_range
        if eligibility[row["design_id"]]["whole_design_strict_eligible"]
    ]
    replacements: list[dict[str, Any]] = []
    if len(eligible) < args.samples and args.allow_nearest_outside_range:
        outside = [
            row
            for row in inventory_rows
            if not args.min_nodes <= int(row["nodes"]) <= args.max_nodes
            and eligibility[row["design_id"]]["whole_design_strict_eligible"]
        ]
        outside.sort(
            key=lambda row: (
                args.min_nodes - int(row["nodes"])
                if int(row["nodes"]) < args.min_nodes
                else int(row["nodes"]) - args.max_nodes,
                row["design_id"],
            )
        )
        replacements = outside[: args.samples - len(eligible)]
        eligible.extend(replacements)

    audit = {
        "policy": (
            "Every manifest partition must be source-clean and present in exactly one "
            "strict no-cross-duplicate split."
        ),
        "requested_node_range": [args.min_nodes, args.max_nodes],
        "requested_sample_count": args.samples,
        "in_range_design_count": len(in_range),
        "in_range_whole_design_strict_eligible_count": len(eligible) - len(replacements),
        "excluded_in_range": excluded,
        "nearest_outside_range_replacements": [
            {**row, **eligibility[row["design_id"]]} for row in replacements
        ],
        "final_eligible_count": len(eligible),
    }
    write_json(args.out_dir / "source_strict_eligibility_audit.json", audit)
    if args.audit_only:
        print(args.out_dir / "source_strict_eligibility_audit.json")
        return
    if len(eligible) < args.samples:
        raise RuntimeError(
            f"only {len(eligible)} whole-design strict-clean designs for "
            f"{args.samples} samples; inspect source_strict_eligibility_audit.json or "
            "explicitly pass --allow-nearest-outside-range"
        )
    selected = random.Random(args.seed).sample(eligible, args.samples)
    split_map = split_by_design()
    for index, row in enumerate(selected):
        row["sample_index"] = index
        row["split"] = split_map.get(row["design_id"], "absent")

    pin_arities = load_pin_arities(load_label_to_cell(MAPPING))
    profiles = candidate_profile_cache(args.out_dir / "cache/candidate_profiles.pt", pin_arities)

    for row in selected:
        design_dir = args.out_dir / "designs" / f"{row['sample_index']:03d}_{row['design_id']}"
        selection_path = design_dir / "selection/fixed_budget_scaffold_matching_v2.json"
        if not selection_path.exists():
            selection = select_for_design(Path(row["manifest"]), profiles, pin_arities)
            write_json(selection_path, selection)
        row["design_dir"] = str(design_dir)
        row["selection_manifest"] = str(selection_path)
        print(
            f"[selection] {row['sample_index'] + 1}/{len(selected)} "
            f"design={row['design_id']} partitions={row['partitions']}",
            flush=True,
        )

    experiment = {
        "protocol": "random100_medium_scaffold_assembly_v1",
        "seed": args.seed,
        "sample_count": args.samples,
        "eligible_design_count": len(eligible),
        "size_definition": {
            "source_graph_node_count_min_inclusive": args.min_nodes,
            "source_graph_node_count_max_inclusive": args.max_nodes,
        },
        "sampling": "uniform without replacement over eligible manifests",
        "candidate_budget_per_method": 1024,
        "selection": "fixed common target-aware score; unique candidate per partition",
        "split_counts": dict(Counter(row["split"] for row in selected)),
        "repair_policy": {
            "main_total": (
                "representation_completion_ops + structural/materializer_repair_ops"
            ),
            "interface_adaptation_excluded": True,
            "interface_metrics_retained_separately": True,
        },
        "graph_metric_view": {
            "name": "common canonical undirected cell-net incidence",
            "reciprocal_edges_deduplicated": True,
            "same_projection_for_reference_and_all_methods": True,
        },
        "designs": selected,
    }
    write_json(args.out_dir / "experiment_manifest.json", experiment)
    print(args.out_dir / "experiment_manifest.json")


if __name__ == "__main__":
    main()
