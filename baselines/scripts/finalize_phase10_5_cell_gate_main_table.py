#!/usr/bin/env python3
"""Recompute the baseline main table using structure metrics available to every method."""

from __future__ import annotations

import csv
import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines")
PYTHON = Path("/path/to/conda/envs/autograph/bin/python")
COMMON = ROOT / "eval_bridge/final_tables/compute_common_graph_distribution_metrics.py"
GC_FULL = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
OUT = ROOT / "reports/final_baseline/phase10_5_structure_main_table"
METRICS = OUT / "metrics"


def run_metrics(
    name: str,
    generated_dir: Path,
    output: Path,
    *,
    pt_glob: str = "*.pt",
    real_dir: Path | None = None,
    real_pt_glob: str = "*.pt",
    reference_name: str = "",
) -> dict:
    cmd = [
        str(PYTHON), str(COMMON), "--generated-dir", str(generated_dir),
        "--generated-pt-glob", pt_glob, "--method-name", name,
        "--output-json", str(output), "--reference-sample-count", "2048", "--seed", "20260623",
    ]
    if real_dir is None:
        cmd += ["--real-test-root", str(GC_FULL)]
    else:
        cmd += [
            "--real-graph-dir", str(real_dir),
            "--real-pt-glob", real_pt_glob,
            "--reference-set-name", reference_name,
        ]
    cmd += [
        "--net-node-type-id", "139",
        "--boundary-stub-node-type-id", "140",
        "--canonicalize-undirected",
    ]
    subprocess.run(cmd, check=True)
    return json.loads(output.read_text())


def display(value: object) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def bounded_w1_match(w1: object) -> float | None:
    if w1 is None:
        return None
    return max(0.0, min(1.0, 1.0 - float(w1)))


def relative_components_w1(reference_mean: object, w1: object) -> float | None:
    if reference_mean is None or w1 is None:
        return None
    return float(w1) / max(float(reference_mean), 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        default=str(ROOT / "results/source_net/controlled_attempts1024_raw_norepair"),
        help="Completed Source-Net controlled-attempt output directory.",
    )
    parser.add_argument("--source-label", default="Source-Net V5 (live)")
    parser.add_argument(
        "--autograph-root",
        default=str(ROOT / "results/autograph_native/phase4_full/raw_outputs"),
        help="AutoGraph decoded graph directory.",
    )
    parser.add_argument("--autograph-label", default="AutoGraph")
    args = parser.parse_args()
    source_root = ROOT / "results/source_net_v6_practical/phase3_raw_source_net_continuation_exhaustedclose_audit1024"
    source_view = source_root / "metrics/v5_output_completed_1024/projected"
    autograph_root = ROOT / "results/autograph_native/phase4_full_labeled_llama_s_max2048_bf16_nw8_cyfix_v4/raw_outputs"
    METRICS.mkdir(parents=True, exist_ok=True)
    specs = [
        ("AutoGraph-labeled-llama-s-e20-best", autograph_root, "*_graph.pt", None, "*.pt", "", 1024),
        (
            "G2PT-labeled-e25-best",
            ROOT / "results/g2pt/phase6_full_labeled_e25_v2_best_resample1024/decoded_graphs",
            "*.pt", None, "*.pt", "", 1024,
        ),
        ("DiGress-full", ROOT / "results/digress/phase9_full_optional/decoded_graphs", "*.pt", None, "*.pt", "", 1024),
        (
            "Source-Net V5 conditioned", source_view / "generated_v5_output_completed", "*.pt",
            source_view / "reference_v5_output_completed", "*.pt",
            "GC_FULL test projected through Source-Net V5 decode + canonical output completion",
            1024,
        ),
        (
            "Nearest-Profile-Retrieval (structural unique)",
            ROOT / "results/retrieval/nearest_profile_gc_full_n1024_structural_unique/retrieved_graphs",
            "*.pt", None, "*.pt", "", 1024,
        ),
        (
            "Source-Net V6.1 best4epoch topology-safe",
            ROOT / "results/source_net_v61/topology_safe_mask_n1024_best4epoch_deadendfix_v2/free_run/attempts",
            "attempt_*/decoded_graph.pt",
            ROOT / "results/source_net_v61/oracle_roundtrip_clean_n2048_strict",
            "sample_*/decoded_v61.pt",
            "source-clean GC_FULL test projected through Source-Net V6.1 decode",
            1024,
        ),
    ]
    all_metrics = {}
    expected_attempts = {}
    for name, generated_dir, pt_glob, real_dir, real_pt_glob, reference_name, attempts in specs:
        slug = name.lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")
        expected_attempts[name] = attempts
        all_metrics[name] = run_metrics(
            name, generated_dir, METRICS / f"{slug}.json",
            pt_glob=pt_glob, real_dir=real_dir, real_pt_glob=real_pt_glob,
            reference_name=reference_name,
        )
    fanout_v2_path = METRICS / "source_load_fanout_tv_v2.json"
    fanout_v2 = json.loads(fanout_v2_path.read_text()) if fanout_v2_path.exists() else {}

    fields = [
        "method_name", "attempt_count", "reference_set", "reference_sample_count",
        "Graph valid↑", "Density W1↓", "Degree TV↓", "Out-degree W1↓",
        "Fanout TV↓", "Relative Components W1↓", "LCC distribution match↑", "Unique ratio↑",
    ]
    rows = []
    for name, metrics in all_metrics.items():
        rows.append({
            "method_name": name,
            "attempt_count": expected_attempts[name],
            "reference_set": metrics["reference_set"],
            "reference_sample_count": metrics["reference_sample_count"],
            "Graph valid↑": metrics["generated_graph_count"] / expected_attempts[name],
            "Density W1↓": metrics.get("edge_density_W1"),
            "Degree TV↓": metrics.get("degree_hist_TV"),
            "Out-degree W1↓": metrics.get("out_degree_W1"),
            "Fanout TV↓": (
                fanout_v2.get(name, {}).get("source_load_fanout_TV")
                if name in fanout_v2
                else metrics.get("source_node_fanout_hist_TV")
            ),
            "Relative Components W1↓": relative_components_w1(
                metrics.get("connected_component_count_mean_real"),
                metrics.get("connected_component_count_W1"),
            ),
            "LCC distribution match↑": bounded_w1_match(
                metrics.get("largest_connected_component_ratio_W1")
            ),
            "Unique ratio↑": metrics.get("generated_unique_ratio"),
        })

    with (OUT / "table2_structure_distribution_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    lines += ["| " + " | ".join(display(row[field]).replace("|", "\\|") for field in fields) + " |" for row in rows]
    (OUT / "table2_structure_distribution_comparison.md").write_text("\n".join(lines) + "\n")
    (OUT / "README.md").write_text(
        "# Structure Main Table\n\n"
        "All rates use the requested generation attempts as denominator. Density, degree, components, and LCC use each method's complete decoded graph. "
        "Source-Net V5 and V6.1 use their corresponding projected reference views.\n\n"
        "`Fanout TV` is TV over the joint distribution P(source_type, fanout_bin). "
        "Fanout counts only source/net-to-load endpoints. For V6.1 this uses exact SOURCE_NET demand assignments; "
        "for generic graph baselines it uses the available canonical incidence proxy: boundary-source degree and internal-net degree minus one driver endpoint. "
        "Per-method coverage and distributions are recorded in `metrics/source_load_fanout_tv_v2.json` and `metric_provenance.json`.\n\n"
        "`LCC distribution match = 1 - LCC-ratio W1`. LCC ratio is bounded in [0, 1], "
        "so this score is also bounded in [0, 1]; 1 means the generated and reference "
        "LCC-ratio distributions match exactly.\n\n"
        "`Relative Components W1 = Components W1 / max(reference components mean, 1)`. "
        "This dimensionless value is used because the V5, V6.1, and raw GC_FULL views "
        "have materially different native component-count scales.\n\n"
        "## Common-view feasibility\n\n"
        "A raw-GC_FULL common-view projection was tested and rejected as a primary "
        "metric because it is not lossless even for oracle references. V6.1 oracle "
        "projection produces node/edge/components W1 of 59.83/39.22/38.88; V5 "
        "output-completed reference projection produces node/edge W1 of 63.07/92.88 "
        "and degree TV 0.182. Forced common-view scores therefore mix model error "
        "with projection error. See "
        "`results/source_net_v61/common_view_projection_feasibility_audit_2048.json` "
        "and `results/source_net_v61/v5_to_raw_gc_full_projection_distortion.json`.\n"
    )
    (OUT / "metric_provenance.json").write_text(json.dumps(all_metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
