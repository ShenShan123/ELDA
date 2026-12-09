#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path("/path/to/eda_synthesis_baselines")
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_axis_scaffold_assembly_final import incidence_features  # noqa: E402
from evaluate_real_scaffold_assembly_complete import normalized_tv  # noqa: E402
from scaffold_replace_v61_generated_all import replace_all_generated  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory post-stitch design search; not an unbiased main-table protocol.")
    parser.add_argument("--scan-json", required=True)
    parser.add_argument(
        "--attempt-root",
        default=str(ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts"),
    )
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    scan = json.loads(Path(args.scan_json).read_text(encoding="utf-8"))
    attempts = sorted(Path(args.attempt_root).glob("attempt_*/decoded_graph.pt"))
    rows: list[dict[str, Any]] = []
    failures = []
    for ordinal, design in enumerate(scan["rows"], 1):
        try:
            manifest = torch.load(design["manifest"], map_location="cpu", weights_only=False)
            source = torch.load(manifest["source_graph_path"], map_location="cpu", weights_only=False)
            selected_paths = {
                int(item["partition_id"]): attempts[int(item["candidate_index"])]
                for item in design["selected"]
            }
            hybrid, report = replace_all_generated(
                manifest,
                replacement_root=Path(args.attempt_root),
                replacement_pattern="attempt_{partition_id:04d}/decoded_graph.pt",
                partition_ids=sorted(selected_paths),
                net_id=139,
                boundary_stub_id=140,
                selected_paths=selected_paths,
                extra_boundary_policy="merge_constrained",
                missing_boundary_policy="one_to_many_adapter",
                source_metadata_mode="none",
            )
            reference = incidence_features(source)
            post = incidence_features(hybrid)
            metrics = {
                "cell_relative_error": abs(post["cell_count"] - reference["cell_count"])
                / max(reference["cell_count"], 1),
                "incidence_relative_error": abs(post["incidence_edge_count"] - reference["incidence_edge_count"])
                / max(reference["incidence_edge_count"], 1),
                "degree_TV": normalized_tv(post["degree_hist"], reference["degree_hist"]),
                "net_incidence_degree_TV": normalized_tv(
                    post["net_incidence_degree_hist"], reference["net_incidence_degree_hist"]
                ),
                "relative_component_distance": abs(post["component_count"] - reference["component_count"])
                / max(reference["component_count"], 1),
                "lcc_W1": abs(post["lcc_ratio"] - reference["lcc_ratio"]),
            }
            objective = (
                metrics["cell_relative_error"]
                + metrics["incidence_relative_error"]
                + metrics["degree_TV"]
                + metrics["net_incidence_degree_TV"]
                + min(metrics["relative_component_distance"], 1.0)
                + metrics["lcc_W1"]
            )
            rows.append({
                "design_id": design["design_id"],
                "manifest": design["manifest"],
                "source_num_nodes": design["source_num_nodes"],
                "partition_count": design["partition_count"],
                "premetric_match_score_mean": design["match_score_mean"],
                "post_metric_oracle_objective": objective,
                "metrics": metrics,
                "reference": {key: value for key, value in reference.items() if not key.endswith("_hist")},
                "post": {key: value for key, value in post.items() if not key.endswith("_hist")},
                "boundary": {
                    "target": report["total_target_boundary_count"],
                    "generated": report["total_generated_boundary_count"],
                    "many_to_one": report["total_many_to_one_boundary_merge_count"],
                    "one_to_many": report["total_one_to_many_boundary_split_count"],
                    "dropped_incidence": report["total_dropped_generated_edge_count"],
                    "allocator_violations": report["total_primary_fanout_capacity_violation_count"]
                    + report["total_extra_boundary_fanout_violation_count"]
                    + report["total_extra_boundary_same_cell_collision_violation_count"]
                    + report["total_extra_boundary_scaffold_component_violation_count"],
                },
            })
            print(f"[{ordinal}/{len(scan['rows'])}] {design['design_id']} score={objective:.6f}", flush=True)
        except Exception as exc:
            failures.append({"design_id": design.get("design_id"), "error": repr(exc)})
            print(f"[{ordinal}/{len(scan['rows'])}] {design.get('design_id')} FAILED {exc!r}", flush=True)

    rows.sort(key=lambda row: (row["post_metric_oracle_objective"], row["design_id"]))
    payload = {
        "protocol": "exploratory_post_metric_selected_design_search_v1",
        "paper_main_table_eligible": False,
        "reason": "The target design is ranked using post-stitch metrics from V6.1 itself.",
        "metric_view": "common canonical undirected cell-net incidence with reciprocal-edge deduplication",
        "objective": "cell_rel + incidence_rel + degree_TV + net_incidence_degree_TV + min(relative_component_distance,1) + lcc_W1",
        "candidate_budget": scan["candidate_count"],
        "design_count": len(rows),
        "rows": rows,
        "failures": failures,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"best={rows[0]['design_id'] if rows else 'N/A'} out={out}")


if __name__ == "__main__":
    main()
