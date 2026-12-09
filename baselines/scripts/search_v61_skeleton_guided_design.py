#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
DATA_TOOLS = Path("/path/to/elda_data/tools")
for path in (ROOT / "scripts", DATA_TOOLS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from circuit_kahypar.assemble import assemble_generated_design  # noqa: E402
from evaluate_v61_skeleton_guided_stitch import (  # noqa: E402
    build_assignments,
    metric_comparison,
    write_json,
)
from run_scaffold_matching_protocol_v2 import load_label_to_cell  # noqa: E402
from scaffold_replace_baseline_repaired_all import load_pin_names  # noqa: E402


def objective(distance: dict[str, float]) -> float:
    return float(
        distance["cell_count_relative_error"]
        + distance["incidence_edge_count_relative_error"]
        + distance["degree_TV"]
        + distance["net_incidence_degree_TV"]
        + min(distance["relative_component_distance"], 1.0)
        + distance["lcc_ratio_W1_single_design"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory V6.1 skeleton-guided design search.")
    parser.add_argument("--scan-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument(
        "--attempt-root",
        default=str(
            ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts"
        ),
    )
    parser.add_argument(
        "--dataset-root",
        default="/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge",
    )
    parser.add_argument(
        "--mapping",
        default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD/mapping_v61.txt",
    )
    args = parser.parse_args()

    scan = json.loads(Path(args.scan_json).read_text(encoding="utf-8"))
    dataset_root = Path(args.dataset_root)
    meta = torch.load(dataset_root / "meta.pt", map_location="cpu", weights_only=False)
    label_to_cell = load_label_to_cell(Path(args.mapping))
    pin_names = load_pin_names(label_to_cell)
    cell_pin_specs = {
        label_to_cell[label]: {"inputs": pins[0], "outputs": pins[1]}
        for label, pins in pin_names.items()
        if label in label_to_cell
    }
    attempt_paths = sorted(Path(args.attempt_root).glob("attempt_*/decoded_graph.pt"))
    rows: list[dict[str, Any]] = []
    failures = []
    for ordinal, scan_row in enumerate(scan["rows"], 1):
        design = str(scan_row["design_id"])
        try:
            manifest = torch.load(scan_row["manifest"], map_location="cpu", weights_only=False)
            skeleton = torch.load(
                dataset_root / "skeletons" / "graphs" / f"{design}.pt",
                map_location="cpu",
                weights_only=False,
            )
            reference = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
            selected = []
            for item in scan_row["selected"]:
                candidate_index = int(item["candidate_index"])
                selected.append(
                    {
                        **item,
                        "path": str(attempt_paths[candidate_index]),
                        "common_score": float(item["score"]),
                        "score_terms": {},
                    }
                )
            selection = {"models": {"v61": {"selected": selected}}}
            assignments = build_assignments(
                selection,
                skeleton,
                meta,
                label_to_cell,
                pin_names,
            )
            assembled, report = assemble_generated_design(
                skeleton,
                assignments,
                meta,
                mode="conservative",
                label_to_cell=label_to_cell,
                semantic_projection=False,
                cell_pin_specs=cell_pin_specs,
                interface_aware_stub_ordering=True,
                enable_cut_group_expansion=True,
                cut_group_source="typed_shared_net_group_count",
                max_cut_groups_per_pair=64,
                min_cut_groups_per_pair=1,
                cut_group_expansion_mode="full",
            )
            comparison = metric_comparison(assembled, reference)
            row = {
                "design_id": design,
                "manifest": str(scan_row["manifest"]),
                "source_num_nodes": int(scan_row["source_num_nodes"]),
                "partition_count": int(scan_row["partition_count"]),
                "premetric_match_score_mean": float(scan_row["match_score_mean"]),
                "post_metric_oracle_objective": objective(comparison["distance"]),
                "distance": comparison["distance"],
                "generated": comparison["generated"],
                "reference": comparison["reference"],
                "assembly": {
                    "requested_skeleton_edges": report["requested_skeleton_edges"],
                    "realized_skeleton_edges": report["realized_skeleton_edges"],
                    "dropped_skeleton_edges": report["dropped_skeleton_edges"],
                    "requested_cut_group_count": report["requested_cut_group_count"],
                    "realized_cut_group_count": report["realized_cut_group_count"],
                    "dropped_cut_group_count": report["dropped_cut_group_count"],
                    "cut_group_realization_ratio": report["cut_group_realization_ratio"],
                    "role_loss_rate": report["role_loss_rate"],
                },
                "selected": selected,
            }
            rows.append(row)
            print(
                f"[{ordinal}/{len(scan['rows'])}] {design} "
                f"objective={row['post_metric_oracle_objective']:.6f} "
                f"cut_groups={report['realized_cut_group_count']}/{report['requested_cut_group_count']}",
                flush=True,
            )
        except Exception as exc:
            failures.append({"design_id": design, "error": repr(exc)})
            print(f"[{ordinal}/{len(scan['rows'])}] {design} FAILED {exc!r}", flush=True)

    rows.sort(key=lambda row: (row["post_metric_oracle_objective"], row["design_id"]))
    payload = {
        "protocol": "exploratory_skeleton_guided_post_metric_design_search_v1",
        "paper_main_table_eligible": False,
        "reason": "Target design is ranked using V6.1 post-stitch metrics.",
        "candidate_budget": int(scan.get("candidate_count", len(attempt_paths))),
        "eligible_design_count": len(scan["rows"]),
        "successful_design_count": len(rows),
        "metric_view": "deduplicated undirected cell-net incidence",
        "objective": "cell_rel + incidence_rel + degree_TV + net_incidence_degree_TV + min(relative_component_distance,1) + lcc_W1",
        "rows": rows,
        "failures": failures,
    }
    write_json(Path(args.out_json), payload)
    print(f"best={rows[0]['design_id'] if rows else 'N/A'} out={args.out_json}", flush=True)


if __name__ == "__main__":
    main()
