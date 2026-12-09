#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path("/path/to/eda_synthesis_baselines")
sys.path.insert(0, str(ROOT / "scripts"))

from run_scaffold_matching_protocol_v2 import (  # noqa: E402
    candidate_paths,
    candidate_profile,
    load_label_to_cell,
    load_pin_arities,
    score,
    target_profile,
)


def dropped_incidence_lower_bound(profile: dict, target: dict) -> int:
    extra = max(0, int(profile["boundary_count"]) - int(target["boundary_count"]))
    degrees: list[int] = []
    for degree, count in profile["boundary_fanout_hist"].items():
        degrees.extend([int(degree)] * int(count))
    return sum(sorted(degrees)[:extra])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-selection", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--v61-root", required=True)
    parser.add_argument("--mapping", default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cell-weight", type=float, default=4.0)
    parser.add_argument("--retained-edge-weight", type=float, default=8.0)
    parser.add_argument("--boundary-weight", type=float, default=2.0)
    parser.add_argument(
        "--allow-boundary-deficit",
        action="store_true",
        help="Permit explicit one-to-many adapter use instead of requiring boundary surplus.",
    )
    args = parser.parse_args()

    manifest = torch.load(args.manifest, map_location="cpu", weights_only=False)
    source = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
    pin_arities = load_pin_arities(load_label_to_cell(Path(args.mapping)))
    targets = sorted(
        [target_profile(source, row, pin_arities) for row in manifest["partition_records"]],
        key=lambda row: row["partition_id"],
    )
    profiles = []
    for candidate_index, path in enumerate(candidate_paths("v61", Path(args.v61_root))[:1024]):
        profile = candidate_profile(path, pin_arities)
        profile["candidate_index"] = candidate_index
        profiles.append(profile)

    costs = np.full((len(targets), len(profiles)), 1e9, dtype=np.float64)
    metadata: dict[tuple[int, int], dict] = {}
    for target_index, target in enumerate(targets):
        for candidate_index, profile in enumerate(profiles):
            if (
                not args.allow_boundary_deficit
                and profile["boundary_count"] < target["boundary_count"]
            ):
                continue
            common, semantic, terms = score(profile, target)
            dropped = dropped_incidence_lower_bound(profile, target)
            missing = max(0, int(target["boundary_count"]) - int(profile["boundary_count"]))
            retained = int(profile["edge_count"]) - dropped + missing
            retained_error = abs(retained - int(target["edge_count"])) / max(int(target["edge_count"]), 1)
            boundary_error = abs(
                int(profile["boundary_count"]) - int(target["boundary_count"])
            ) / max(int(target["boundary_count"]), 1)
            cost = (
                args.cell_weight * terms["cell_count_relative_error"]
                + args.retained_edge_weight * retained_error
                + args.boundary_weight * boundary_error
                + 0.50 * terms["cell_type_TV"]
                + 0.15 * terms["degree_TV"]
                + 0.15 * terms["internal_fanout_TV"]
                + 0.15 * terms["boundary_fanout_TV"]
            )
            costs[target_index, candidate_index] = cost
            metadata[target_index, candidate_index] = {
                "common_score": common,
                "semantic_score": semantic,
                "score_terms": terms,
                "estimated_dropped_incidence_lower_bound": dropped,
                "estimated_retained_incidence": retained,
                "estimated_one_to_many_boundary_splits": missing,
                "global_pareto_cost": float(cost),
            }

    target_indices, candidate_indices = linear_sum_assignment(costs)
    selected = []
    for target_index, candidate_index in zip(target_indices.tolist(), candidate_indices.tolist()):
        target = targets[target_index]
        profile = profiles[candidate_index]
        selected.append({
            "partition_id": int(target["partition_id"]),
            "target_boundary_count": int(target["boundary_count"]),
            "path": str(profile["path"]),
            "attempt": str(profile["attempt"]),
            "candidate_index": int(profile["candidate_index"]),
            "boundary_count": int(profile["boundary_count"]),
            "boundary_feasible": int(profile["boundary_count"]) >= int(target["boundary_count"]),
            **metadata[target_index, candidate_index],
        })
    selected.sort(key=lambda row: row["partition_id"])
    payload = json.loads(Path(args.base_selection).read_text(encoding="utf-8"))
    payload["version"] = "fixed_budget_scaffold_matching_v2_with_v61_global_size_incidence_pareto"
    payload["models"]["v61"]["selected"] = selected
    payload["models"]["v61"].update({
        "selected_count": len(selected),
        "selected_unique_count": len({row["path"] for row in selected}),
        "selected_cell_count_total": sum(profiles[row["candidate_index"]]["cell_count"] for row in selected),
        "selected_boundary_count_total": sum(row["boundary_count"] for row in selected),
        "estimated_dropped_incidence_lower_bound_total": sum(row["estimated_dropped_incidence_lower_bound"] for row in selected),
        "estimated_one_to_many_boundary_splits_total": sum(
            row["estimated_one_to_many_boundary_splits"] for row in selected
        ),
        "estimated_retained_incidence_total": sum(row["estimated_retained_incidence"] for row in selected),
        "selection_objective": {
            "cell_weight": args.cell_weight,
            "retained_edge_weight": args.retained_edge_weight,
            "boundary_weight": args.boundary_weight,
            "hard_constraints": ["one unique candidate per partition"] + (
                [] if args.allow_boundary_deficit else ["candidate boundary count >= target"]
            ),
            "allow_boundary_deficit": bool(args.allow_boundary_deficit),
        },
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["models"]["v61"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
