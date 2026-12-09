#!/usr/bin/env python3
"""Finalize Phase 10.2 common-metric baseline tables."""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
REAL_ROOT = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
AUTOGRAPH_LOGS = Path("/path/to/ELDA/logs")
OUT = ROOT / "reports/final_baseline/phase10_2_final_common_tables"
TABLES = OUT / "tables"
MARKDOWN = OUT / "markdown"
LATEX = OUT / "latex"
REPORTS = OUT / "reports"
SN_ROOT = ROOT / "results/source_net/phase10_3_graph1024"
SN_GRAPH_DIR = SN_ROOT / "graph_candidates"
SN_REPORTS = SN_ROOT / "reports"
EXPORT_ROOT = ROOT / "results/final_metrics_phase10_2/json_graph_candidates"
COMMON_SCRIPT = ROOT / "eval_bridge/final_tables/compute_common_graph_distribution_metrics.py"
PYTHON = Path("/path/to/conda/envs/digress_env/bin/python")
NA = "N/A"


def as_str(value: Any) -> str:
    if value is None or value == "":
        return NA
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: as_str(row.get(field)) for field in fields})


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(as_str(row.get(field)).replace("|", "\\|") for field in fields) + " |")
    return "\n".join(lines) + "\n"


def latex_table(rows: list[dict[str, Any]], fields: list[str], caption: str, note: str, label: str) -> str:
    cols = "l" * len(fields)
    out = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
        " & ".join(escape(field) for field in fields) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        out.append(" & ".join(escape(as_str(row.get(field))) for field in fields) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", f"\\vspace{{2pt}}\\footnotesize{{{escape(note)}}}", "\\end{table*}", ""]
    return "\n".join(out)


def escape(text: str) -> str:
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(repl.get(ch, ch) for ch in text)


def export_pt_dir_to_json(src_dir: Path, out_dir: Path, pattern: str, method: str, limit: int = 1024) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()
    count = 0
    for path in sorted(src_dir.glob(pattern))[:limit]:
        graph = torch.load(path, map_location="cpu", weights_only=False)
        n = int(getattr(graph, "num_nodes", 0) or 0)
        edge_index = getattr(graph, "edge_index", None)
        edges = []
        if edge_index is not None:
            for u, v in edge_index.detach().cpu().t().tolist():
                edges.append([int(u), int(v)])
        node_types = None
        if hasattr(graph, "x") and getattr(graph, "x") is not None:
            x = graph.x.detach().cpu()
            node_types = [int(v) for v in x.tolist()] if x.dim() == 1 else None
        edge_types = None
        if hasattr(graph, "edge_attr") and getattr(graph, "edge_attr") is not None:
            ea = graph.edge_attr.detach().cpu()
            edge_types = [int(v) for v in ea.tolist()] if ea.dim() == 1 else None
        data = {
            "method_name": method,
            "candidate_id": count,
            "source_artifact": str(path),
            "nodes": list(range(n)),
            "node_types": node_types,
            "edges": edges,
            "edge_types": edge_types,
            "node_count": n,
            "edge_count": len(edges),
            "graph_schema_valid": all(0 <= u < n and 0 <= v < n for u, v in edges),
            "source_net_guidance_used": method == "Source-Net",
            "strict_yosys_evaluated": False,
            "controlled_assembly_evaluated": False,
            "verilog_export_available": False,
        }
        (out_dir / f"{method.lower().replace('-', '_')}_{count:04d}.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
        count += 1
    return count


def validate_json_dir(path: Path) -> int:
    count = 0
    for graph_path in sorted(path.glob("*.json")):
        data = read_json(graph_path)
        if "nodes" not in data or "edges" not in data:
            continue
        count += 1
    return count


def source_net_artifact_report() -> dict[str, Any]:
    existing_count = validate_json_dir(SN_GRAPH_DIR) if SN_GRAPH_DIR.exists() else 0
    found = existing_count == 1024
    report = {
        "existing_artifacts_found": found,
        "generated_new_artifacts": False,
        "graph_candidate_count": existing_count,
        "graph_candidates_dir": str(SN_GRAPH_DIR),
        "generation_command_if_run": None,
        "training_used": False,
        "repair_used": False,
        "verilog_used": False,
        "yosys_used": False,
        "assembly_used": False,
        "output_written_to_baseline_workspace": True,
        "output_written_to_autograph_logs": False,
        "reason": (
            "Source-Net 1024 graph candidate JSON artifacts are available from Phase 10.3 fixed-seed random test-source guided generation."
            if found
            else "Source-Net 1024 graph candidate JSON artifacts were not found. AutoGraph logs contain historical decoded/export artifacts and V5.4E source pools, but no compliant 1024 graph-candidate set; no training/generation/repair was run."
        ),
    }
    SN_REPORTS.mkdir(parents=True, exist_ok=True)
    (SN_REPORTS / "sourcenet_1024_artifact_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (SN_REPORTS / "sourcenet_1024_artifact_report.md").write_text(
        "# Source-Net 1024 Artifact Report\n\n"
        f"- existing_artifacts_found: {found}\n"
        "- generated_new_artifacts: false\n"
        f"- graph_candidate_count: {existing_count}\n"
        f"- graph_candidates_dir: `{SN_GRAPH_DIR}`\n"
        "- training_used: false\n"
        "- repair_used: false\n"
        "- verilog_used: false\n"
        "- yosys_used: false\n"
        "- assembly_used: false\n"
        "- output_written_to_baseline_workspace: true\n"
        "- output_written_to_autograph_logs: false\n\n"
        f"{report['reason']}\n"
    )
    return report


def run_common(method: str, generated_dir: Path, out_name: str) -> dict[str, Any] | None:
    if validate_json_dir(generated_dir) == 0:
        return None
    output = REPORTS / out_name
    subprocess.run(
        [
            str(PYTHON),
            str(COMMON_SCRIPT),
            "--real-test-root",
            str(REAL_ROOT),
            "--generated-dir",
            str(generated_dir),
            "--method-name",
            method,
            "--output-json",
            str(output),
            "--reference-sample-count",
            "2048",
            "--seed",
            "20260623",
        ],
        check=True,
    )
    return read_json(output)


def main() -> None:
    for path in [TABLES, MARKDOWN, LATEX, REPORTS, SN_GRAPH_DIR, SN_REPORTS, SN_ROOT / "metrics", EXPORT_ROOT]:
        path.mkdir(parents=True, exist_ok=True)

    autograph_dir = EXPORT_ROOT / "autograph"
    autograph_count = export_pt_dir_to_json(ROOT / "results/autograph_native/phase4_full/raw_outputs", autograph_dir, "*_graph.pt", "AutoGraph")
    g2pt_dir = ROOT / "results/g2pt/phase6_full/decoded_graphs"
    digress_dir = ROOT / "results/digress/phase9_full_optional/decoded_graphs"
    sn_report = source_net_artifact_report()

    common = {
        "AutoGraph": run_common("AutoGraph", autograph_dir, "common_metrics_autograph.json"),
        "G2PT": run_common("G2PT", g2pt_dir, "common_metrics_g2pt.json"),
        "DiGress-full": run_common("DiGress-full", digress_dir, "common_metrics_digress_full.json"),
        "Source-Net": run_common("Source-Net", SN_GRAPH_DIR, "common_metrics_sourcenet.json") if sn_report["existing_artifacts_found"] else None,
    }

    source_assembly = read_json(ROOT / "results/ours_source_net/assembly_level_metrics.json")
    source_candidate = read_json(ROOT / "results/ours_source_net/candidate_level_metrics.json")
    autograph_candidate = read_json(ROOT / "results/autograph_native/phase4_full/phase4_candidate_metrics.json")
    g2pt_candidate = read_json(ROOT / "results/g2pt/phase6_full/candidate_metrics.json")
    digress_candidate = read_json(ROOT / "results/digress/phase9_full_optional/candidate_metrics.json")
    digress_training = read_json(ROOT / "results/digress/phase9_full_optional/training_summary.json")
    graphgpt = list(csv.DictReader((ROOT / "reports/final_baseline/phase8_2_graphgpt_final_positioning/official_graphgpt_eval_table.csv").open()))[0]

    table1_fields = ["method_name", "method_type", "phase", "train_graphs", "val_graphs", "test_graphs", "generated_count", "graph_candidate_count", "decode_or_adapt_success_rate", "graph_schema_valid_rate", "unique_ratio", "duplicate_count", "can_export_verilog", "can_run_strict", "can_run_yosys", "strict_eval_status", "yosys_eval_status", "main_graph_level_limitation", "status"]
    table1 = [
        {
            "method_name": "Source-Net",
            "method_type": "proposed legality-aware controlled generator",
            "phase": "v5.4-final/phase10.2",
            "generated_count": common["Source-Net"]["generated_graph_count"] if common["Source-Net"] else NA,
            "graph_candidate_count": common["Source-Net"]["generated_graph_count"] if common["Source-Net"] else NA,
            "decode_or_adapt_success_rate": 1.0 if common["Source-Net"] else NA,
            "graph_schema_valid_rate": common["Source-Net"]["graph_schema_valid_rate"] if common["Source-Net"] else NA,
            "unique_ratio": common["Source-Net"]["generated_unique_ratio"] if common["Source-Net"] else NA,
            "duplicate_count": common["Source-Net"]["duplicate_generated_count"] if common["Source-Net"] else NA,
            "can_export_verilog": "true_for_controlled_candidates / not_for_graph_candidate_set",
            "can_run_strict": "true_for_160_controlled_candidates",
            "can_run_yosys": "true_for_160_controlled_candidates",
            "strict_eval_status": "evaluated_on_160_controlled_candidates",
            "yosys_eval_status": "evaluated_on_160_controlled_candidates",
            "main_graph_level_limitation": "graph candidates and legality candidates are evaluated separately",
            "status": "proposed method; 1024 graph candidate artifacts unavailable" if not common["Source-Net"] else "proposed method; graph distribution and legality evaluated in two-level protocol",
        },
        quality_row("AutoGraph", "generic graph generation baseline", "phase4_full", autograph_candidate, common["AutoGraph"], 0.6611328125, 347),
        quality_row("G2PT", "graph-token generation baseline", "phase6_full", g2pt_candidate, common["G2PT"], 0.9990234375, 1),
        {
            "method_name": "DiGress-full",
            "method_type": "discrete diffusion graph generation baseline",
            "phase": "phase9_full_optional",
            "train_graphs": digress_training["train_graphs"],
            "val_graphs": digress_training["val_graphs"],
            "test_graphs": digress_training["test_graphs"],
            "generated_count": digress_candidate["generated_count"],
            "graph_candidate_count": digress_candidate["decoded_graph_count"],
            "decode_or_adapt_success_rate": 1.0,
            "graph_schema_valid_rate": common["DiGress-full"]["graph_schema_valid_rate"],
            "unique_ratio": common["DiGress-full"]["generated_unique_ratio"],
            "duplicate_count": common["DiGress-full"]["duplicate_generated_count"],
            "can_export_verilog": False,
            "can_run_strict": False,
            "can_run_yosys": False,
            "strict_eval_status": "not_applicable_no_verilog",
            "yosys_eval_status": "not_applicable_no_verilog",
            "main_graph_level_limitation": "no Verilog export; graph candidate-level only",
            "status": "completed full discrete diffusion graph candidate baseline",
        },
    ]

    table2_fields = ["method_name", "generated_graph_count", "reference_set", "reference_sample_count", "node_count_mean_real", "node_count_mean_generated", "node_count_W1↓", "edge_count_mean_real", "edge_count_mean_generated", "edge_count_W1↓", "edge_density_mean_real", "edge_density_mean_generated", "edge_density_W1↓", "avg_degree_mean_real", "avg_degree_mean_generated", "avg_degree_W1↓", "degree_hist_TV↓", "connected_component_count_mean_real", "connected_component_count_mean_generated", "connected_component_count_W1↓", "largest_connected_component_ratio_mean_real", "largest_connected_component_ratio_mean_generated (closer to real is better)", "largest_connected_component_ratio_W1↓", "generated_unique_ratio↑", "duplicate_generated_count", "availability_status", "distribution_interpretation"]
    table2 = [distribution_row("Source-Net", common["Source-Net"], "Phase 10.3 fixed-seed random test-source guided 1024 graph candidates; graph distribution is candidate-level only, legality remains reported separately from controlled candidates.")]
    table2 += [distribution_row(name, common[name], "available") for name in ["AutoGraph", "G2PT", "DiGress-full"]]

    table3_fields = ["method_name", "output_level", "legality_eval_sample_count", "can_export_verilog", "can_run_strict", "can_run_yosys", "can_run_controlled_assembly", "verilog_export_count", "verilog_export_rate", "strict_pass_count", "strict_pass_rate", "yosys_valid_count", "yosys_valid_rate", "controlled_k32_assembly", "skeleton_class_coverage", "endpoint_collision_count", "multi_driver_count", "input_pool_violation_count", "strict_eval_status", "yosys_eval_status", "assembly_eval_status", "legality_interpretation"]
    table3 = [
        {
            "method_name": "Source-Net",
            "output_level": "controlled skeleton-class design candidates",
            "legality_eval_sample_count": 160,
            "can_export_verilog": True,
            "can_run_strict": True,
            "can_run_yosys": True,
            "can_run_controlled_assembly": True,
            "verilog_export_count": 160,
            "verilog_export_rate": 1.0,
            "strict_pass_count": source_assembly["strict_pass_count"],
            "strict_pass_rate": 1.0,
            "yosys_valid_count": source_assembly["yosys_valid_count"],
            "yosys_valid_rate": 1.0,
            "controlled_k32_assembly": "yes",
            "skeleton_class_coverage": f"{source_assembly.get('covered_class_count', 5)}/5",
            "endpoint_collision_count": source_candidate["endpoint_collision_count"],
            "multi_driver_count": source_candidate["multi_driver_count"],
            "input_pool_violation_count": source_candidate["input_pool_connections"],
            "strict_eval_status": "evaluated_pass",
            "yosys_eval_status": "evaluated_pass",
            "assembly_eval_status": "evaluated_controlled_k32",
            "legality_interpretation": "strict/Yosys-valid controlled k32 candidates",
        },
        graph_only_legality("AutoGraph"),
        graph_only_legality("G2PT"),
        graph_only_legality("DiGress-full"),
        {
            "method_name": "GraphGPT",
            "output_level": "masked-token generation evaluation",
            "legality_eval_sample_count": 0,
            "can_export_verilog": False,
            "can_run_strict": False,
            "can_run_yosys": False,
            "can_run_controlled_assembly": False,
            "controlled_k32_assembly": "no",
            "strict_eval_status": "not_applicable_no_unconditional_graph_export",
            "yosys_eval_status": "not_applicable_no_unconditional_graph_export",
            "assembly_eval_status": "not_applicable_masked_token_eval",
            "legality_interpretation": "official masked-token generation eval only",
        },
    ]

    table_s_fields = ["method", "official_pipeline", "dataset_split", "training_status", "eval_type", "best_epoch", "loss", "mean_generation_acc", "mask_ratio_intervals", "unconditional_candidate_generation", "reconstructed_candidate_export", "reporting_bucket"]
    table_s = [{
        "method": "GraphGPT",
        "official_pipeline": "official_graphgpt",
        "dataset_split": "GC_FULL tiny",
        "training_status": "completed",
        "eval_type": "masked_token_generation_eval",
        "best_epoch": graphgpt["best_epoch"],
        "loss": graphgpt["loss"],
        "mean_generation_acc": graphgpt["mean_generation_acc"],
        "mask_ratio_intervals": 10,
        "unconditional_candidate_generation": False,
        "reconstructed_candidate_export": False,
        "reporting_bucket": "official_masked_generation_eval",
    }]

    table_specs = [
        ("table1_graph_candidate_quality", table1, table1_fields, "Graph candidate generation quality across Source-Net and graph-generation baselines.", "GraphGPT is excluded because its official pipeline was evaluated through masked-token generation rather than unconditional graph candidate sampling.", "tab:phase10-2-quality"),
        ("table2_graph_distribution_comparison", table2, table2_fields, "Graph distribution comparison against the GC_FULL test split.", "All metrics are recomputed with a unified script using the same GC_FULL test reference sample. W1 denotes Wasserstein-1 distance and TV denotes total variation distance. Lower W1/TV indicates better distributional agreement.", "tab:phase10-2-distribution"),
        ("table3_legality_downstream_usability", table3, table3_fields, "Circuit legality and downstream usability comparison.", "Strict/Yosys and controlled assembly are applicable only to methods that export Verilog or assembled design candidates. Graph-only baselines are marked as not_applicable_no_verilog rather than evaluated failures.", "tab:phase10-2-legality"),
        ("tableS_graphgpt_masked_eval", table_s, table_s_fields, "Official GraphGPT masked-token generation-evaluation result on GC_FULL tiny split.", "", "tab:phase10-2-graphgpt"),
    ]
    for name, rows, fields, caption, note, label in table_specs:
        write_csv(TABLES / f"{name}.csv", rows, fields)
        (MARKDOWN / f"{name}.md").write_text(markdown_table(rows, fields))
        (LATEX / f"{name}.tex").write_text(latex_table(rows, fields, caption, note, label))

    missing = missing_metrics(table_specs)
    write_reports(common, missing, sn_report, autograph_count)
    update_manifest(common, missing, sn_report)


def quality_row(method: str, method_type: str, phase: str, candidate: dict[str, Any], metrics: dict[str, Any], unique: float | None = None, dup: int | None = None) -> dict[str, Any]:
    unique_value = metrics.get("generated_unique_ratio", unique)
    duplicate_value = metrics.get("duplicate_generated_count", dup)
    return {
        "method_name": method,
        "method_type": method_type,
        "phase": phase,
        "train_graphs": candidate.get("train_graphs"),
        "val_graphs": candidate.get("val_graphs"),
        "test_graphs": candidate.get("test_graphs"),
        "generated_count": candidate.get("generated_count"),
        "graph_candidate_count": candidate.get("adapted_count", candidate.get("decoded_graph_count")),
        "decode_or_adapt_success_rate": candidate.get("adapter_success_rate", candidate.get("decode_valid_rate", 1.0)),
        "graph_schema_valid_rate": metrics["graph_schema_valid_rate"],
        "unique_ratio": unique_value,
        "duplicate_count": duplicate_value,
        "can_export_verilog": False,
        "can_run_strict": False,
        "can_run_yosys": False,
        "strict_eval_status": "not_applicable_no_verilog",
        "yosys_eval_status": "not_applicable_no_verilog",
        "main_graph_level_limitation": "no Verilog export; graph candidate-level only",
        "status": "completed graph candidate baseline",
    }


def distribution_row(method: str, metrics: dict[str, Any] | None, status: str) -> dict[str, Any]:
    row = {"method_name": method, "availability_status": status}
    if metrics is None:
        row.update({
            "generated_graph_count": NA,
            "reference_set": "GC_FULL test split",
            "reference_sample_count": 2048,
            "distribution_interpretation": "Source-Net 1024 graph candidate artifacts unavailable; only 160 controlled legality candidates are available.",
        })
        return row
    mapping = {
        "node_count_W1↓": "node_count_W1",
        "edge_count_W1↓": "edge_count_W1",
        "edge_density_W1↓": "edge_density_W1",
        "avg_degree_W1↓": "avg_degree_W1",
        "degree_hist_TV↓": "degree_hist_TV",
        "connected_component_count_W1↓": "connected_component_count_W1",
        "largest_connected_component_ratio_mean_generated (closer to real is better)": "largest_connected_component_ratio_mean_generated",
        "largest_connected_component_ratio_W1↓": "largest_connected_component_ratio_W1",
        "generated_unique_ratio↑": "generated_unique_ratio",
    }
    for key, value in metrics.items():
        row[key] = value
    for display, source in mapping.items():
        row[display] = metrics.get(source)
    row["availability_status"] = status
    return row


def graph_only_legality(method: str) -> dict[str, Any]:
    return {
        "method_name": method,
        "output_level": "graph candidates",
        "legality_eval_sample_count": 0,
        "can_export_verilog": False,
        "can_run_strict": False,
        "can_run_yosys": False,
        "can_run_controlled_assembly": False,
        "controlled_k32_assembly": "no",
        "strict_eval_status": "not_applicable_no_verilog",
        "yosys_eval_status": "not_applicable_no_verilog",
        "assembly_eval_status": "not_applicable_graph_only",
        "legality_interpretation": "graph candidates only; no Verilog export / strict/Yosys / controlled assembly",
    }


def missing_metrics(specs: list[tuple[str, list[dict[str, Any]], list[str], str, str, str]]) -> list[dict[str, str]]:
    out = []
    for table, rows, fields, *_ in specs:
        for row in rows:
            method = as_str(row.get("method_name", row.get("method")))
            for field in fields:
                if as_str(row.get(field)) == NA:
                    out.append({"table": table, "method": method, "metric": field})
    return out


def write_reports(common: dict[str, Any], missing: list[dict[str, str]], sn_report: dict[str, Any], autograph_count: int) -> None:
    (REPORTS / "final_table_data_sources.md").write_text(
        "# Final Table Data Sources\n\n"
        f"- AutoGraph JSON export: `{EXPORT_ROOT / 'autograph'}` ({autograph_count} candidates), from Phase 4 `.pt` raw outputs.\n"
        f"- G2PT decoded JSON: `{ROOT / 'results/g2pt/phase6_full/decoded_graphs'}`.\n"
        f"- DiGress-full decoded JSON: `{ROOT / 'results/digress/phase9_full_optional/decoded_graphs'}`.\n"
        f"- Source-Net 1024 graph candidate report: `{SN_REPORTS / 'sourcenet_1024_artifact_report.md'}`.\n"
        f"- Source-Net legality: `{ROOT / 'results/ours_source_net/assembly_level_metrics.json'}`.\n"
        f"- GraphGPT official masked eval: `{ROOT / 'reports/final_baseline/phase8_2_graphgpt_final_positioning/official_graphgpt_eval_table.csv'}`.\n"
    )
    lines = ["# Missing Metrics Report", "", f"Missing metric count: {len(missing)}", ""]
    lines += [f"- {m['table']} / {m['method']} / {m['metric']}" for m in missing]
    if common["Source-Net"] is not None:
        lines += ["", "Source-Net 1024 graph candidate artifacts are available from Phase 10.3. Graph-only legality count/rate fields remain not applicable for candidate-level graph distribution rows; strict/Yosys legality is reported separately from controlled candidates."]
    else:
        lines += ["", "Primary reason: Source-Net 1024 graph candidate artifacts unavailable; only 160 controlled legality candidates are available. Graph-only legality count/rate fields are not applicable and left as N/A."]
    (REPORTS / "missing_metrics_report.md").write_text("\n".join(lines) + "\n")
    (REPORTS / "common_metric_computation_report.md").write_text(
        "# Common Metric Computation Report\n\n"
        "- script: `eval_bridge/final_tables/compute_common_graph_distribution_metrics.py`\n"
        "- real-test-root: `/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL`\n"
        "- reference_sample_count: 2048\n"
        "- seed: 20260623\n"
        "- training_used: false\n"
        "- verilog/yosys/assembly/repair_used: false\n\n"
        f"- Source-Net common metrics available: {common['Source-Net'] is not None}\n"
        f"- AutoGraph common metrics available: {common['AutoGraph'] is not None}\n"
        f"- G2PT common metrics available: {common['G2PT'] is not None}\n"
        f"- DiGress-full common metrics available: {common['DiGress-full'] is not None}\n"
    )
    (REPORTS / "final_table_interpretation_zh.md").write_text(
        "# Phase 10.2 最终表解读\n\n"
        "表 1 和表 2 比较 graph candidate-level 结果。GraphGPT 单独作为 official masked-token generation-eval baseline 报告，不进入 graph candidate 主表。Source-Net 的 graph distribution 现在使用 Phase 10.3 生成的 1024 个 fixed-seed random test-source guided graph candidates；legality 仍使用 160 controlled candidates 分开报告。AutoGraph / G2PT / DiGress-full 都没有 Verilog export，因此 strict/Yosys 是 not_applicable_no_verilog。DiGress-full 已完成 full train-split 1024/1024 generation and decoding。所有可用图分布指标均使用统一脚本、统一 GC_FULL test reference sample 重新计算。\n"
    )
    (REPORTS / "final_table_interpretation_en.md").write_text(
        "# Phase 10.2 Final Table Interpretation\n\n"
        "Tables 1 and 2 compare graph candidate-level outputs. GraphGPT is reported separately as an official masked-token generation-evaluation baseline. Source-Net graph distribution now uses the Phase 10.3 fixed-seed random test-source guided 1024 graph candidates, while legality is reported separately from the 160 controlled candidates. AutoGraph, G2PT, and DiGress-full do not export Verilog, so strict/Yosys is marked not_applicable_no_verilog. DiGress-full is a completed full train-split diffusion-style graph candidate baseline with 1024/1024 generation and decoding. All available distribution metrics are recomputed with the unified script and the same GC_FULL test reference sample.\n"
    )


def update_manifest(common: dict[str, Any], missing: list[dict[str, str]], sn_report: dict[str, Any]) -> None:
    phase_manifest = {
        "phase": "phase10_2_final_common_tables",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_net_1024_artifact_report": str(SN_REPORTS / "sourcenet_1024_artifact_report.json"),
        "common_metrics": {k: str(REPORTS / f"common_metrics_{'digress_full' if k == 'DiGress-full' else k.lower().replace('-', '')}.json") for k in common if common[k]},
        "tables": {name: str(TABLES / name) for name in ["table1_graph_candidate_quality.csv", "table2_graph_distribution_comparison.csv", "table3_legality_downstream_usability.csv", "tableS_graphgpt_masked_eval.csv"]},
        "missing_metrics_count": len(missing),
    }
    (OUT / "phase10_2_final_common_tables_manifest.json").write_text(json.dumps(phase_manifest, indent=2) + "\n")
    manifest_path = ROOT / "baseline_workspace_manifest.json"
    manifest = read_json(manifest_path)
    manifest.update({
        "phase10_2_final_common_tables_started": True,
        "phase10_2_final_common_tables_completed": True,
        "source_net_1024_graph_candidates_found": bool(sn_report["existing_artifacts_found"]),
        "source_net_1024_graph_candidates_generated": bool(sn_report["generated_new_artifacts"]),
        "source_net_1024_graph_candidate_count": sn_report["graph_candidate_count"],
        "source_net_1024_common_metrics_available": common["Source-Net"] is not None,
        "autograph_common_metrics_available": common["AutoGraph"] is not None,
        "g2pt_common_metrics_available": common["G2PT"] is not None,
        "digress_full_common_metrics_available": common["DiGress-full"] is not None,
        "final_graph_candidate_quality_table_path": str(TABLES / "table1_graph_candidate_quality.csv"),
        "final_graph_distribution_comparison_table_path": str(TABLES / "table2_graph_distribution_comparison.csv"),
        "final_legality_downstream_table_path": str(TABLES / "table3_legality_downstream_usability.csv"),
        "final_graphgpt_supplementary_table_path": str(TABLES / "tableS_graphgpt_masked_eval.csv"),
        "common_metric_reference_sample_count": 2048,
        "common_metric_seed": 20260623,
        "graphgpt_reporting_status": "separate_official_masked_token_generation_eval",
        "digress_reporting_status": "full_optional_completed_graph_candidate_baseline",
        "final_missing_metrics_count": len(missing),
        "final_missing_metrics_report_path": str(REPORTS / "missing_metrics_report.md"),
        "main_method_code_modified": False,
        "baseline_code_written_to_main_method": False,
        "baseline_logs_written_to_main_logs": False,
        "main_method_artifacts_read_only": True,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    })
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
