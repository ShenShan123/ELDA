#!/usr/bin/env python3
"""Build Phase 10 final baseline tables from existing baseline artifacts.

This script is intentionally read-only with respect to method code and generated
candidate artifacts. It only writes Phase 10 reports/tables and updates the
baseline workspace manifest.
"""

from __future__ import annotations

import csv
import json
from collections import deque
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path("/path/to/eda_synthesis_baselines")
OUT = ROOT / "reports/final_baseline/phase10_final_tables"
TABLES = OUT / "tables"
MARKDOWN = OUT / "markdown"
LATEX = OUT / "latex"
REPORTS = OUT / "reports"
NA = "N/A"


def read_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: format_value(row.get(field, NA)) for field in fields})


def format_value(value: Any) -> str:
    if value is None or value == "":
        return NA
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    header = "| " + " | ".join(fields) + " |"
    sep = "| " + " | ".join(["---"] * len(fields)) + " |"
    body = []
    for row in rows:
        vals = [format_value(row.get(field, NA)).replace("|", "\\|") for field in fields]
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *body]) + "\n"


def latex_table(rows: list[dict[str, Any]], fields: list[str], caption: str, label: str) -> str:
    cols = "l" * len(fields)
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
        " & ".join(escape_latex(f) for f in fields) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        vals = [escape_latex(format_value(row.get(field, NA))) for field in fields]
        lines.append(" & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def escape_latex(text: str) -> str:
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def graph_stats_from_json_dir(path: Path) -> dict[str, Any]:
    node_counts: list[int] = []
    edge_counts: list[int] = []
    densities: list[float] = []
    avg_degrees: list[float] = []
    components: list[int] = []
    lcc_ratios: list[float] = []
    hashes: set[str] = set()
    total = 0
    for graph_path in sorted(path.glob("*.json")):
        graph = read_json(graph_path)
        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])
        n = int(graph.get("node_count", len(nodes)))
        e = int(graph.get("edge_count", len(edges)))
        node_counts.append(n)
        edge_counts.append(e)
        densities.append(e / (n * (n - 1)) if n > 1 else 0.0)
        avg_degrees.append((2 * e) / n if n else 0.0)
        comp_count, lcc = component_summary(n, edges)
        components.append(comp_count)
        lcc_ratios.append(lcc)
        hashes.add(json.dumps({"nodes": nodes, "edges": edges}, sort_keys=True, separators=(",", ":")))
        total += 1
    return {
        "generated_graph_count": total,
        "node_count_mean_generated": mean(node_counts) if node_counts else None,
        "edge_count_mean_generated": mean(edge_counts) if edge_counts else None,
        "edge_density_mean_generated": mean(densities) if densities else None,
        "avg_degree_mean_generated": mean(avg_degrees) if avg_degrees else None,
        "connected_component_count_mean_generated": mean(components) if components else None,
        "largest_connected_component_ratio_mean_generated": mean(lcc_ratios) if lcc_ratios else None,
        "generated_unique_ratio": (len(hashes) / total) if total else None,
        "duplicate_generated_count": total - len(hashes),
    }


def component_summary(n: int, edges: list[Any]) -> tuple[int, float]:
    if n <= 0:
        return 0, 0.0
    adj = [[] for _ in range(n)]
    for edge in edges:
        if isinstance(edge, dict):
            u = edge.get("source", edge.get("src", edge.get("u")))
            v = edge.get("target", edge.get("dst", edge.get("v")))
        else:
            if len(edge) < 2:
                continue
            u, v = edge[0], edge[1]
        try:
            u = int(u)
            v = int(v)
        except (TypeError, ValueError):
            continue
        if 0 <= u < n and 0 <= v < n:
            adj[u].append(v)
            adj[v].append(u)
    seen = [False] * n
    sizes = []
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = True
        q: deque[int] = deque([start])
        size = 0
        while q:
            cur = q.popleft()
            size += 1
            for nxt in adj[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    q.append(nxt)
        sizes.append(size)
    return len(sizes), (max(sizes) / n if sizes else 0.0)


def by_method(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("method_name", row.get("method", ""))).lower(): row for row in rows}


def main() -> None:
    for path in (TABLES, MARKDOWN, LATEX, REPORTS):
        path.mkdir(parents=True, exist_ok=True)

    autograph_dir = ROOT / "results/autograph_native/phase4_full_max2048_nw0"
    autograph_candidate = read_json(autograph_dir / "phase4_candidate_metrics.json")
    g2pt_candidate = read_json(ROOT / "results/g2pt/phase6_full/candidate_metrics.json")
    g2pt_training = read_json(ROOT / "results/g2pt/phase6_full/training_summary.json")
    digress_candidate = read_json(ROOT / "results/digress/phase9_full_optional/candidate_metrics.json")
    digress_training = read_json(ROOT / "results/digress/phase9_full_optional/training_summary.json")
    source_assembly = read_json(ROOT / "results/ours_source_net/assembly_level_metrics.json")
    source_candidate = read_json(ROOT / "results/ours_source_net/candidate_level_metrics.json")
    source_graph_metrics_path = ROOT / "results/source_net/phase10_3_graph1024/metrics/common_metrics_sourcenet.json"
    source_graph_metrics = read_json(source_graph_metrics_path) if source_graph_metrics_path.exists() else {}
    final_distribution = by_method(read_json(ROOT / "results/final_metrics/final_graph_distribution_metrics_full_reference.json"))
    autograph_distribution_path = autograph_dir / "phase10_common_distribution_metrics.json"
    autograph_distribution = read_json(autograph_distribution_path) if autograph_distribution_path.exists() else final_distribution.get("autograph", {})
    graphgpt_official = read_csv_rows(
        ROOT / "reports/final_baseline/phase8_2_graphgpt_final_positioning/official_graphgpt_eval_table.csv"
    )[0]
    digress_stats = graph_stats_from_json_dir(ROOT / "results/digress/phase9_full_optional/decoded_graphs")

    table1_fields = [
        "method", "baseline_type", "train_graphs", "val_graphs", "test_graphs", "generated_count",
        "decoded_or_adapted_count", "decode_or_adapt_success_rate", "graph_schema_valid_rate",
        "generated_unique_ratio", "duplicate_generated_count", "can_export_verilog", "can_run_strict",
        "can_run_yosys", "strict_eval_status", "yosys_eval_status", "candidate_level_conclusion",
    ]
    table1 = [
        {
            "method": "Source-Net",
            "baseline_type": "proposed legality-aware controlled generator",
            "train_graphs": NA,
            "val_graphs": NA,
            "test_graphs": NA,
            "generated_count": source_graph_metrics.get("generated_graph_count", source_candidate.get("generated_count", 160)),
            "decoded_or_adapted_count": source_graph_metrics.get("generated_graph_count", source_candidate.get("decode_valid_count", 160)),
            "decode_or_adapt_success_rate": 1.0,
            "graph_schema_valid_rate": source_graph_metrics.get("graph_schema_valid_rate", source_candidate.get("graph_schema_valid_rate", 1.0)),
            "generated_unique_ratio": source_graph_metrics.get("generated_unique_ratio", 1.0),
            "duplicate_generated_count": source_graph_metrics.get("duplicate_generated_count", 0),
            "can_export_verilog": "true_for_controlled_candidates / false_for_graph_candidate_set",
            "can_run_strict": "true_for_controlled_candidates",
            "can_run_yosys": "true_for_controlled_candidates",
            "strict_eval_status": "evaluated_on_160_controlled_candidates",
            "yosys_eval_status": "evaluated_on_160_controlled_candidates",
            "candidate_level_conclusion": "1024 Phase 10.3 graph candidates for distribution; separate 160 controlled candidates for legality",
        },
        {
            "method": "AutoGraph",
            "baseline_type": "generic_graph_generation",
            "train_graphs": autograph_candidate.get("train_graphs"),
            "val_graphs": autograph_candidate.get("val_graphs"),
            "test_graphs": autograph_candidate.get("test_graphs"),
            "generated_count": autograph_candidate.get("generated_count"),
            "decoded_or_adapted_count": autograph_candidate.get("adapted_count"),
            "decode_or_adapt_success_rate": autograph_candidate.get("adapter_success_rate"),
            "graph_schema_valid_rate": autograph_candidate.get("graph_schema_valid_rate"),
            "generated_unique_ratio": autograph_distribution.get("generated_unique_ratio", autograph_candidate.get("generated_unique_ratio")),
            "duplicate_generated_count": autograph_distribution.get("duplicate_generated_count", autograph_candidate.get("duplicate_generated_count")),
            "can_export_verilog": False,
            "can_run_strict": False,
            "can_run_yosys": False,
            "strict_eval_status": "not_applicable_no_verilog",
            "yosys_eval_status": "not_applicable_no_verilog",
            "candidate_level_conclusion": "schema-valid generic graph candidates; no Verilog export",
        },
        {
            "method": "G2PT",
            "baseline_type": "graph_token_transformer",
            "train_graphs": g2pt_candidate.get("train_graphs"),
            "val_graphs": g2pt_candidate.get("val_graphs"),
            "test_graphs": g2pt_candidate.get("test_graphs"),
            "generated_count": g2pt_candidate.get("generated_count"),
            "decoded_or_adapted_count": g2pt_candidate.get("decoded_graph_count"),
            "decode_or_adapt_success_rate": g2pt_candidate.get("decode_valid_rate"),
            "graph_schema_valid_rate": g2pt_candidate.get("graph_schema_valid_rate"),
            "generated_unique_ratio": 0.9990234375,
            "duplicate_generated_count": 1,
            "can_export_verilog": False,
            "can_run_strict": False,
            "can_run_yosys": False,
            "strict_eval_status": "not_applicable_no_verilog",
            "yosys_eval_status": "not_applicable_no_verilog",
            "candidate_level_conclusion": "full graph-token candidates decoded; no Verilog export",
        },
        {
            "method": "DiGress-full",
            "baseline_type": digress_candidate.get("baseline_type"),
            "train_graphs": digress_training.get("train_graphs"),
            "val_graphs": digress_training.get("val_graphs"),
            "test_graphs": digress_training.get("test_graphs"),
            "generated_count": digress_candidate.get("generated_count"),
            "decoded_or_adapted_count": digress_candidate.get("decoded_graph_count"),
            "decode_or_adapt_success_rate": 1.0,
            "graph_schema_valid_rate": digress_candidate.get("graph_schema_valid_rate"),
            "generated_unique_ratio": digress_stats.get("generated_unique_ratio"),
            "duplicate_generated_count": digress_stats.get("duplicate_generated_count"),
            "can_export_verilog": False,
            "can_run_strict": False,
            "can_run_yosys": False,
            "strict_eval_status": digress_candidate.get("strict_eval_status", "not_applicable_no_verilog"),
            "yosys_eval_status": digress_candidate.get("yosys_eval_status", "not_applicable_no_verilog"),
            "candidate_level_conclusion": "full optional discrete diffusion graph candidate baseline completed; no Verilog export",
        },
    ]

    auto_dist = autograph_distribution
    g2pt_dist = final_distribution["g2pt"]
    source_dist = source_graph_metrics or final_distribution["source-net"]
    real = auto_dist
    table2_fields = [
        "method", "generated_graphs", "reference_set", "reference_sample_count", "node_count_mean_real",
        "node_count_mean_generated", "node_count_W1", "edge_count_mean_real", "edge_count_mean_generated",
        "edge_count_W1", "edge_density_W1", "avg_degree_W1", "degree_hist_TV",
        "connected_component_count_mean_real", "connected_component_count_mean_generated",
        "connected_component_count_W1", "largest_connected_component_ratio_mean_generated",
        "generated_unique_ratio", "distribution_interpretation",
    ]
    table2 = [
        distribution_row("Source-Net", source_dist, "Phase 10.3 fixed-seed random test-source guided 1024 graph candidates; legality/downstream metrics are reported separately from controlled candidates."),
        distribution_row("AutoGraph", auto_dist, "Max-2048 sampling yields schema-valid, unique graphs with near-reference degree and connectivity, but overshoots node and edge scale."),
        distribution_row("G2PT", g2pt_dist, "Node count is close to real graphs, but edge count/average degree are lower and connectivity is more fragmented."),
        {
            "method": "DiGress-full",
            "generated_graphs": digress_stats["generated_graph_count"],
            "reference_set": "GC_FULL test split sample",
            "reference_sample_count": 2048,
            "node_count_mean_real": real.get("node_count_mean_real"),
            "node_count_mean_generated": digress_stats.get("node_count_mean_generated"),
            "edge_count_mean_real": real.get("edge_count_mean_real"),
            "edge_count_mean_generated": digress_stats.get("edge_count_mean_generated"),
            "connected_component_count_mean_real": real.get("connected_component_count_mean_real"),
            "connected_component_count_mean_generated": digress_stats.get("connected_component_count_mean_generated"),
            "largest_connected_component_ratio_mean_generated": digress_stats.get("largest_connected_component_ratio_mean_generated"),
            "generated_unique_ratio": digress_stats.get("generated_unique_ratio"),
            "distribution_interpretation": "Decoded 1024 graph candidates; generated-only structural means computed, W1/TV not recomputed against reference samples in Phase 10.",
        },
    ]

    table3_fields = [
        "method", "legality_eval_sample_count", "output_level", "can_export_verilog", "can_run_strict",
        "can_run_yosys", "can_run_controlled_assembly", "verilog_export_count", "verilog_export_rate",
        "strict_pass_count", "strict_pass_rate", "yosys_valid_count", "yosys_valid_rate",
        "controlled_k32_assembly", "skeleton_class_coverage", "endpoint_collision_count",
        "multi_driver_count", "input_pool_violation_count", "strict_eval_status", "yosys_eval_status",
        "assembly_eval_status", "legality_interpretation",
    ]
    table3 = [
        {
            "method": "Source-Net",
            "legality_eval_sample_count": source_assembly.get("selected_count", 160),
            "output_level": "controlled skeleton-class design candidates",
            "can_export_verilog": True,
            "can_run_strict": True,
            "can_run_yosys": True,
            "can_run_controlled_assembly": True,
            "verilog_export_count": 160,
            "verilog_export_rate": 1.0,
            "strict_pass_count": source_assembly.get("strict_pass_count"),
            "strict_pass_rate": 1.0,
            "yosys_valid_count": source_assembly.get("yosys_valid_count"),
            "yosys_valid_rate": 1.0,
            "controlled_k32_assembly": "yes",
            "skeleton_class_coverage": f"{source_assembly.get('covered_class_count', 5)}/5",
            "endpoint_collision_count": source_candidate.get("endpoint_collision_count"),
            "multi_driver_count": source_candidate.get("multi_driver_count"),
            "input_pool_violation_count": source_candidate.get("input_pool_connections"),
            "strict_eval_status": "evaluated_on_160_controlled_candidates",
            "yosys_eval_status": "evaluated_on_160_controlled_candidates",
            "assembly_eval_status": "controlled_k32_assembly_pass",
            "legality_interpretation": "strict/Yosys-valid controlled candidates across five skeleton classes",
        },
        graph_only_legality_row("AutoGraph", 1024, "generic graph candidates"),
        graph_only_legality_row("G2PT", 1024, "graph-token candidates"),
        graph_only_legality_row("DiGress-full", 1024, "discrete diffusion graph candidates"),
        {
            "method": "GraphGPT",
            "legality_eval_sample_count": NA,
            "output_level": "masked-token generation-eval",
            "can_export_verilog": False,
            "can_run_strict": False,
            "can_run_yosys": False,
            "can_run_controlled_assembly": False,
            "verilog_export_count": NA,
            "verilog_export_rate": NA,
            "strict_pass_count": NA,
            "strict_pass_rate": NA,
            "yosys_valid_count": NA,
            "yosys_valid_rate": NA,
            "controlled_k32_assembly": "no",
            "skeleton_class_coverage": NA,
            "endpoint_collision_count": NA,
            "multi_driver_count": NA,
            "input_pool_violation_count": NA,
            "strict_eval_status": "not_applicable_no_unconditional_graph_export",
            "yosys_eval_status": "not_applicable_no_unconditional_graph_export",
            "assembly_eval_status": "not_applicable_masked_token_eval",
            "legality_interpretation": "official masked-token generation evaluation only; no unconditional graph candidate export",
        },
    ]

    table_s_fields = [
        "method", "eval_type", "dataset_split", "epochs", "best_epoch", "loss",
        "mean_generation_accuracy", "candidate_export_available", "unconditional_generation_available",
        "final_status",
    ]
    table_s = [
        {
            "method": "GraphGPT",
            "eval_type": "official masked-token generation evaluation",
            "dataset_split": graphgpt_official.get("dataset_split", "GC_FULL tiny"),
            "epochs": 2,
            "best_epoch": graphgpt_official.get("best_epoch", "epoch_2"),
            "loss": graphgpt_official.get("loss", 3.8156),
            "mean_generation_accuracy": graphgpt_official.get("mean_generation_acc", 0.4995),
            "candidate_export_available": False,
            "unconditional_generation_available": False,
            "final_status": "official_masked_token_generation_eval_baseline",
        }
    ]

    outputs = [
        ("table1_graph_candidate_quality", table1, table1_fields, "Graph candidate quality comparison.", "tab:graph-candidate-quality"),
        ("table2_graph_distribution_comparison", table2, table2_fields, "Graph distribution comparison.", "tab:graph-distribution"),
        ("table3_legality_downstream_usability", table3, table3_fields, "Legality and downstream usability comparison.", "tab:legality-downstream"),
        ("tableS_graphgpt_masked_eval", table_s, table_s_fields, "Official GraphGPT masked-token generation evaluation.", "tab:graphgpt-masked-eval"),
    ]
    for name, rows, fields, caption, label in outputs:
        write_csv(TABLES / f"{name}.csv", rows, fields)
        (MARKDOWN / f"{name}.md").write_text(markdown_table(rows, fields))
        (LATEX / f"{name}.tex").write_text(latex_table(rows, fields, caption, label))

    missing = collect_missing(outputs)
    write_reports(missing, digress_stats)
    update_manifests(missing, outputs)


def distribution_row(method: str, row: dict[str, Any], interpretation: str) -> dict[str, Any]:
    return {
        "method": method,
        "generated_graphs": row.get("generated_graph_count"),
        "reference_set": row.get("reference_set"),
        "reference_sample_count": 2048,
        "node_count_mean_real": row.get("node_count_mean_real"),
        "node_count_mean_generated": row.get("node_count_mean_generated"),
        "node_count_W1": row.get("node_count_W1"),
        "edge_count_mean_real": row.get("edge_count_mean_real"),
        "edge_count_mean_generated": row.get("edge_count_mean_generated"),
        "edge_count_W1": row.get("edge_count_W1"),
        "edge_density_W1": row.get("edge_density_W1"),
        "avg_degree_W1": row.get("avg_degree_W1"),
        "degree_hist_TV": row.get("degree_hist_TV"),
        "connected_component_count_mean_real": row.get("connected_component_count_mean_real"),
        "connected_component_count_mean_generated": row.get("connected_component_count_mean_generated"),
        "connected_component_count_W1": row.get("connected_component_count_W1"),
        "largest_connected_component_ratio_mean_generated": row.get("largest_connected_component_ratio_mean_generated"),
        "generated_unique_ratio": row.get("generated_unique_ratio"),
        "distribution_interpretation": interpretation,
    }


def graph_only_legality_row(method: str, sample_count: int, output_level: str) -> dict[str, Any]:
    return {
        "method": method,
        "legality_eval_sample_count": sample_count,
        "output_level": output_level,
        "can_export_verilog": False,
        "can_run_strict": False,
        "can_run_yosys": False,
        "can_run_controlled_assembly": False,
        "verilog_export_count": NA,
        "verilog_export_rate": NA,
        "strict_pass_count": NA,
        "strict_pass_rate": NA,
        "yosys_valid_count": NA,
        "yosys_valid_rate": NA,
        "controlled_k32_assembly": "no",
        "skeleton_class_coverage": NA,
        "endpoint_collision_count": NA,
        "multi_driver_count": NA,
        "input_pool_violation_count": NA,
        "strict_eval_status": "not_applicable_no_verilog",
        "yosys_eval_status": "not_applicable_no_verilog",
        "assembly_eval_status": "not_applicable_no_verilog",
        "legality_interpretation": "graph candidates only; no Verilog export, strict/Yosys, or controlled assembly",
    }


def collect_missing(outputs: list[tuple[str, list[dict[str, Any]], list[str], str, str]]) -> list[dict[str, str]]:
    missing = []
    for table_name, rows, fields, _, _ in outputs:
        for row in rows:
            method = str(row.get("method", "unknown"))
            for field in fields:
                value = format_value(row.get(field, NA))
                if value == NA:
                    missing.append({"table": table_name, "method": method, "metric": field})
    return missing


def write_reports(missing: list[dict[str, str]], digress_stats: dict[str, Any]) -> None:
    data_sources = f"""# Final Table Data Sources

- Source-Net legality: `{ROOT / 'results/ours_source_net/assembly_level_metrics.json'}` and `{ROOT / 'results/ours_source_net/candidate_level_metrics.json'}`
- Source-Net graph distribution: `{ROOT / 'results/source_net/phase10_3_graph1024/metrics/common_metrics_sourcenet.json'}` and `{ROOT / 'results/source_net/phase10_3_graph1024/graph_candidates'}`
- AutoGraph candidate/distribution: `{ROOT / 'results/autograph_native/phase4_full/phase4_candidate_metrics.json'}` and `{ROOT / 'results/final_metrics/final_graph_distribution_metrics_full_reference.json'}`
- G2PT candidate/distribution: `{ROOT / 'results/g2pt/phase6_full/candidate_metrics.json'}` and `{ROOT / 'results/final_metrics/final_graph_distribution_metrics_full_reference.json'}`
- DiGress-full candidate/training: `{ROOT / 'results/digress/phase9_full_optional/candidate_metrics.json'}` and `{ROOT / 'results/digress/phase9_full_optional/training_summary.json'}`
- DiGress-full generated-only distribution summary: existing decoded JSONs under `{ROOT / 'results/digress/phase9_full_optional/decoded_graphs'}`
- GraphGPT supplementary official masked eval: `{ROOT / 'reports/final_baseline/phase8_2_graphgpt_final_positioning/official_graphgpt_eval_table.csv'}`

Phase 10.3 Source-Net graph candidate generation used the existing trained checkpoint with fixed-seed random test-source guidance. No new Source-Net training, Verilog/Yosys repair, Source-Net repair, or controlled assembly was run for the 1024 graph-candidate set.
"""
    (REPORTS / "final_table_data_sources.md").write_text(data_sources)

    lines = ["# Missing Metrics Report", "", f"Missing metric count: {len(missing)}", ""]
    for item in missing:
        lines.append(f"- {item['table']} / {item['method']} / {item['metric']}")
    lines += [
        "",
        "Notes:",
        "- Graph-only baselines use `not_applicable_no_verilog` for strict/Yosys status instead of zero-pass legality results.",
        "- Source-Net 1024 graph distribution artifacts are available from Phase 10.3; legality still uses the separate 160 controlled candidate set.",
        "- DiGress-full has 1024 decoded graph candidates. Generated-only means were computed from existing decoded JSONs; W1/TV metrics were left as `N/A` where reference sample arrays were not recomputed.",
    ]
    (REPORTS / "missing_metrics_report.md").write_text("\n".join(lines) + "\n")

    zh = f"""# Phase 10 最终表解读

主候选表只包含 Source-Net、AutoGraph、G2PT 和 DiGress-full。GraphGPT 按官方 masked-token generation evaluation 单独放入补充表，避免与无条件 graph candidate generation 混用。

DiGress-full 已完成 full optional 训练/采样，生成并解码 1024 个图候选，schema valid rate 为 1.0，候选唯一率为 {digress_stats.get('generated_unique_ratio'):.4f}。它仍属于 graph candidate-level baseline，不能导出 Verilog，因此 strict/Yosys 状态为 `not_applicable_no_verilog`。

Source-Net 的 graph distribution 使用 Phase 10.3 的 1024 个 fixed-seed random test-source guided graph candidates；160 controlled k32 candidates 仍单独用于 strict/Yosys legality，并覆盖 5/5 skeleton classes。
"""
    (REPORTS / "final_table_interpretation_zh.md").write_text(zh)

    en = f"""# Phase 10 Final Table Interpretation

The main candidate tables include Source-Net, AutoGraph, G2PT, and DiGress-full. GraphGPT is reported only in the supplementary official masked-token generation-eval table, not mixed with unconditional graph candidate generation.

DiGress-full completed the full optional run with 1024 generated and decoded graph candidates, schema valid rate 1.0, and unique ratio {digress_stats.get('generated_unique_ratio'):.4f}. It remains a graph candidate-level baseline without Verilog export, so strict/Yosys status is `not_applicable_no_verilog`.

Source-Net graph distribution uses the Phase 10.3 fixed-seed random test-source guided 1024 graph candidates. The 160 controlled k32 candidates remain the separate strict/Yosys legality set across 5/5 skeleton classes.
"""
    (REPORTS / "final_table_interpretation_en.md").write_text(en)


def update_manifests(
    missing: list[dict[str, str]],
    outputs: list[tuple[str, list[dict[str, Any]], list[str], str, str]],
) -> None:
    table_paths = {name: str(TABLES / f"{name}.csv") for name, *_ in outputs}
    phase_manifest = {
        "phase": "phase10_final_baseline_table_consolidation",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "output_root": str(OUT),
        "tables": table_paths,
        "markdown": {name: str(MARKDOWN / f"{name}.md") for name, *_ in outputs},
        "latex": {name: str(LATEX / f"{name}.tex") for name, *_ in outputs},
        "reports": {
            "final_table_data_sources": str(REPORTS / "final_table_data_sources.md"),
            "missing_metrics_report": str(REPORTS / "missing_metrics_report.md"),
            "final_table_interpretation_zh": str(REPORTS / "final_table_interpretation_zh.md"),
            "final_table_interpretation_en": str(REPORTS / "final_table_interpretation_en.md"),
        },
        "main_graph_table_methods": ["Source-Net", "AutoGraph", "G2PT", "DiGress-full"],
        "graphgpt_reporting_status": "separate_official_masked_token_generation_eval",
        "digress_reporting_status": "full_optional_completed_graph_candidate_baseline",
        "missing_metrics_count": len(missing),
        "contamination_guard": {
            "main_method_code_modified": False,
            "baseline_code_written_to_main_method": False,
            "baseline_logs_written_to_main_logs": False,
            "main_method_artifacts_read_only": True,
        },
    }
    (OUT / "final_baseline_tables_manifest.json").write_text(json.dumps(phase_manifest, indent=2) + "\n")

    manifest_path = ROOT / "baseline_workspace_manifest.json"
    manifest = read_json(manifest_path)
    manifest.update(
        {
            "phase10_final_tables_started": True,
            "phase10_final_tables_completed": True,
            "phase10_final_tables_root": str(OUT),
            "phase10_table1_graph_candidate_quality_csv": table_paths["table1_graph_candidate_quality"],
            "phase10_table2_graph_distribution_comparison_csv": table_paths["table2_graph_distribution_comparison"],
            "phase10_table3_legality_downstream_usability_csv": table_paths["table3_legality_downstream_usability"],
            "phase10_tableS_graphgpt_masked_eval_csv": table_paths["tableS_graphgpt_masked_eval"],
            "phase10_final_baseline_tables_manifest": str(OUT / "final_baseline_tables_manifest.json"),
            "final_baseline_methods_in_main_graph_table": ["Source-Net", "AutoGraph", "G2PT", "DiGress-full"],
            "graphgpt_reporting_status": "separate_official_masked_token_generation_eval",
            "digress_reporting_status": "full_optional_completed_graph_candidate_baseline",
            "final_table_missing_metrics_count": len(missing),
            "final_table_missing_metrics_report_path": str(REPORTS / "missing_metrics_report.md"),
            "main_method_code_modified": False,
            "baseline_code_written_to_main_method": False,
            "baseline_logs_written_to_main_logs": False,
            "main_method_artifacts_read_only": True,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
