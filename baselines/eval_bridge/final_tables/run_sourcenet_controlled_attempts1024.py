#!/usr/bin/env python3
"""Run Source-Net source-conditioned controlled candidate attempts.

This evaluation keeps every attempt and records decode/netlist/Yosys status.
It uses Source-Net's intended source-side conditioning, but does not select,
repair, or discard failed attempts.  Graph distribution metrics are computed
for all decodable graphs and for the Yosys-valid subset.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from omegaconf import open_dict


BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_ROOT = Path("/path/to/ELDA")
if str(AUTOGRAPH_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTOGRAPH_ROOT))

from autograph.models.seq_models import SequenceModel  # noqa: E402
from tools.export_assembled_graph_netlist import (  # noqa: E402
    choose_gate_nets,
    compute_graph_netlist_quality,
    default_nangate45_liberty,
    emit_verilog,
    load_mapping,
    parse_liberty_pin_specs,
    resolve_net_id,
    run_yosys_flow,
)
from tools.run_source_net_v5_generated_smoke import (  # noqa: E402
    _bounded_generate,
    _coverage_decode_status,
    _graph_stats,
    _prefix_until,
)
from tools.run_source_net_v5_output_repair_autopsy import _complete_output_nets  # noqa: E402
from tools.v5_source_net_common import build_v5_tokenizer, iter_partition_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW/llama-s/0/runs/2026-05-28_13-37-28/llama-s.ckpt")
    parser.add_argument("--dataset-root", default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW")
    parser.add_argument("--gc-full-root", default="/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
    parser.add_argument("--mapping", default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW/mapping_v5.txt")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-attempts", type=int, default=1024)
    parser.add_argument("--split", default="test")
    parser.add_argument("--source-selection-seed", type=int, default=20260623)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--source-net-record-budget", type=int, default=0)
    parser.add_argument("--source-net-min-completion-ratio", type=float, default=0.95)
    parser.add_argument("--source-net-optional", action="store_true",
                        help="Enable optional SOURCE_NET closure behavior (diagnostic only).")
    parser.add_argument("--source-net-force-close-diagnostic", action="store_true",
                        help="Artificially close SOURCE_NET at a record boundary (diagnostic only).")
    parser.add_argument("--run-yosys", action="store_true")
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    parser.add_argument("--liberty", default="")
    parser.add_argument("--cuda-device", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reference-sample-count", type=int, default=2048)
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_design_from_path(path: Path) -> str:
    name = path.name
    stem = name[:-3] if name.endswith(".pt") else path.stem
    design = stem.rsplit("__p", 1)[0]
    prefix, sep, rest = design.partition("__")
    if sep and prefix.isdigit() and rest:
        design = rest
    return design


def select_source_paths(root: Path, split: str, count: int, start: int, seed: int) -> tuple[list[Path], dict[str, Any]]:
    population = list(iter_partition_paths(root, split=split))
    used_split = split
    if not population:
        population = list(iter_partition_paths(root))
        used_split = "fallback_all"
    by_design: dict[str, list[Path]] = defaultdict(list)
    for path in population:
        by_design[source_design_from_path(path)].append(path)
    rng = __import__("random").Random(int(seed))
    designs = sorted(by_design)
    rng.shuffle(designs)
    for paths in by_design.values():
        rng.shuffle(paths)

    ordered: list[Path] = []
    for design in designs:
        ordered.append(by_design[design][0])
    extra_round = 1
    while len(ordered) < start + count and designs:
        added = False
        for design in designs:
            paths = by_design[design]
            if extra_round < len(paths):
                ordered.append(paths[extra_round])
                added = True
                if len(ordered) >= start + count:
                    break
        if not added:
            break
        extra_round += 1
    selected = ordered[start : start + count]
    return selected, {
        "source_selection_policy": "design_coverage_then_extra_partitions",
        "source_selection_seed": int(seed),
        "source_selection_split": used_split,
        "source_selection_population_partitions": len(population),
        "source_selection_population_designs": len(by_design),
        "source_selection_start_index": int(start),
        "source_selection_requested_count": int(count),
        "source_selection_selected_count": len(selected),
        "source_selection_selected_unique_designs": len({source_design_from_path(p) for p in selected}),
    }


def configure_model(args: argparse.Namespace) -> Any:
    if args.cuda_device:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    model = SequenceModel.load_from_checkpoint(str(args.ckpt), map_location="cpu", weights_only=False)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    with open_dict(model.cfg):
        model.cfg.sampling.max_length = int(args.max_length)
        model.cfg.sampling.batch_size = 1
        model.cfg.sampling.top_k = int(args.top_k)
        model.cfg.sampling.top_p = float(args.top_p)
        model.cfg.sampling.temperature = float(args.temperature)
        model.cfg.sampling.pin_slot_mask = True
        model.cfg.sampling.pin_slot_mask_mode = "source_net_v5_light"
        model.cfg.sampling.disable_metric_init = True
    return model


def materialize_attempt(model: Any, real_tok: Any, source_path: Path, attempt_id: int, args: argparse.Namespace, attempt_dir: Path) -> dict[str, Any]:
    started = time.time()
    real = torch.load(source_path, map_location="cpu", weights_only=False)
    real_stats = _graph_stats(real, real_tok)
    tok = model.tokenizer
    setattr(tok, "source_net_v5_expected_demand_records", int(real_stats.get("required_input_count", 0)))
    setattr(tok, "source_net_v5_expected_sink_demand_records", int(real_stats.get("required_input_count", 0)))
    setattr(tok, "source_net_v5_expected_cell_records", int(real_stats.get("cell_count", 0)))
    setattr(tok, "source_net_v5_expected_source_net_records", int(real_stats.get("source_net_count", 0)))
    setattr(tok, "source_net_v5_record_budget_tolerance", 0)

    true_tokens = [int(x) for x in real_tok.tokenize(real).reshape(-1).tolist()]
    prefix = _prefix_until(true_tokens, int(tok.sink_demand_section_end))
    with torch.no_grad():
        gen = _bounded_generate(
            model,
            prefix,
            max_new_tokens=int(args.max_length),
            timeout_sec=int(args.timeout_sec),
            top_k=int(args.top_k),
            top_p=float(args.top_p),
            temperature=float(args.temperature),
            use_grammar=True,
            dump_every_n_tokens=0,
            profile_generation=False,
            section_token_budget=False,
            force_close_sections=False,
            source_net_optional=bool(args.source_net_optional),
            source_net_min_completion_ratio=float(args.source_net_min_completion_ratio),
            source_net_record_budget=int(args.source_net_record_budget),
            source_net_force_close_diagnostic=bool(args.source_net_force_close_diagnostic),
        )
    seq = torch.tensor(gen["generated_ids"], dtype=torch.long)
    dec = tok.decode(seq)
    status = _coverage_decode_status([int(x) for x in seq.reshape(-1).tolist()], tok)
    stats = _graph_stats(dec, tok)
    graph_path = attempt_dir / "decoded_graph.pt"
    torch.save(dec, graph_path)
    # This is the assembly skeleton view.  The raw decoded graph remains saved
    # for generation/decode auditing and netlist-status evaluation.
    completed, completion_stats = _complete_output_nets(dec, real_tok)
    output_completed_graph_path = attempt_dir / "decoded_graph_with_stubs_output_completed.pt"
    torch.save(completed, output_completed_graph_path)
    (attempt_dir / "generated_tokens.json").write_text(
        json.dumps({"attempt_id": attempt_id, "source_path": str(source_path), "token_ids": [int(x) for x in seq.reshape(-1).tolist()]}) + "\n"
    )
    row = {
        "attempt_id": int(attempt_id),
        "source_path": str(source_path),
        "source_design": source_design_from_path(source_path),
        "graph_path": str(graph_path),
        "output_completed_graph_path": str(output_completed_graph_path),
        "distribution_graph_path": str(output_completed_graph_path),
        "pt_saved": True,
        "prefix_through_sink_demand": True,
        "prefix_token_count": int(len(prefix)),
        "sequence_length": int(seq.numel()),
        "stopped_reason": str(gen.get("stopped_reason", "")),
        "timeout": str(gen.get("stopped_reason", "")) == "timeout",
        "decode_valid": bool(stats.get("decode_valid", False)),
        "coverage_decode_valid": bool(status.get("coverage_decode_valid", False)),
        "source_net_complete": bool(status.get("source_net_complete", False)),
        "source_net_force_closed": bool(gen.get("source_net_force_closed", False)),
        "source_net_completion_ratio": float(status.get("source_net_completion_ratio", 0.0)),
        "node_count": int(getattr(dec, "num_nodes", 0) or 0),
        "edge_count": int(dec.edge_index.size(1)) if getattr(dec, "edge_index", None) is not None else 0,
        "output_completed_node_count": int(getattr(completed, "num_nodes", 0) or 0),
        "output_completed_edge_count": int(completed.edge_index.size(1)) if getattr(completed, "edge_index", None) is not None else 0,
        "real_node_count": int(getattr(real, "num_nodes", 0) or 0),
        "real_edge_count": int(real.edge_index.size(1)) if getattr(real, "edge_index", None) is not None else 0,
        "real_cell_count": int(real_stats.get("cell_count", 0) or 0),
        "real_required_input_count": int(real_stats.get("required_input_count", 0) or 0),
        "real_source_net_count": int(real_stats.get("source_net_count", 0) or 0),
        "sample_elapsed_sec": round(time.time() - started, 3),
        **completion_stats,
        **{f"decode_{k}": v for k, v in stats.items() if isinstance(v, (int, float, bool, str))},
    }
    write_json(attempt_dir / "materialization_report.json", row)
    return row


def export_netlist(graph_path: Path, attempt_id: int, attempt_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    mapping_path = Path(args.mapping)
    label_to_cell = load_mapping(mapping_path)
    net_id = resolve_net_id(mapping_path, 0)
    liberty_path = Path(args.liberty) if args.liberty else default_nangate45_liberty()
    liberty_specs = parse_liberty_pin_specs(liberty_path) if liberty_path and liberty_path.exists() else None
    fallback_events: list[dict[str, Any]] = []
    gate_records, driver_count, load_count, warnings, used_specs, issue_counter, _cell_summary = choose_gate_nets(
        graph=graph,
        net_id=net_id,
        label_to_cell=label_to_cell,
        liberty_specs=liberty_specs,
        strict_mode=True,
        split_multi_driver_nets=False,
        input_pool_enabled=False,
        enable_helper_input_stages=False,
        allow_input_reuse=False,
        use_const_pool_for_missing_inputs=False,
        fallback_events=fallback_events,
        fallback_event_context={"attempt_id": int(attempt_id), "source_net_controlled_attempt": True},
        report_repeated_input_signatures=True,
        critical_optional_output_policy="report_only",
    )
    quality = compute_graph_netlist_quality(
        graph=graph,
        gate_records=gate_records,
        driver_count=driver_count,
        load_count=load_count,
        issue_counter=issue_counter,
        label_to_cell=label_to_cell,
        net_id=net_id,
        liberty_specs=liberty_specs,
    )
    module = f"sourcenet_controlled_{attempt_id:04d}"
    verilog_path = attempt_dir / "candidate.v"
    export_error = ""
    verilog_emitted = False
    try:
        export_stats = emit_verilog(
            graph=graph,
            gate_records=gate_records,
            driver_count=driver_count,
            load_count=load_count,
            used_specs=used_specs,
            output_path=verilog_path,
            module_name=module,
            net_id=net_id,
            emit_blackboxes=bool(liberty_specs is None),
        )
        verilog_emitted = bool(verilog_path.exists())
    except Exception as exc:
        export_stats = {}
        export_error = f"{type(exc).__name__}: {str(exc)[:500]}"

    yosys_report = {
        "skipped": True,
        "reason": "not_run",
        "yosys_read_verilog_pass": False,
        "yosys_check_pass": False,
        "yosys_synth_pass": False,
        "returncode": -1,
    }
    if bool(args.run_yosys) and verilog_emitted:
        yosys_bin = str(args.yosys_bin or "")
        if not yosys_bin:
            yosys_bin = shutil.which("yosys") or "/opt/OpenROAD/oss-cad-suite/bin/yosys"
        if yosys_bin and Path(yosys_bin).exists():
            yosys_report = run_yosys_flow(
                verilog_path=verilog_path,
                module_name=module,
                output_dir=attempt_dir,
                liberty_path=None if liberty_specs is None else liberty_path,
                yosys_bin=yosys_bin,
            )
            yosys_report["skipped"] = False
        else:
            yosys_report["reason"] = f"yosys binary not found: {yosys_bin}"
    elif bool(args.run_yosys):
        yosys_report["reason"] = "verilog_not_emitted"

    fallback_path = attempt_dir / "fallback_events.jsonl"
    with fallback_path.open("w", encoding="utf-8") as fh:
        for event in fallback_events:
            fh.write(json.dumps(event, sort_keys=True) + "\n")

    netq = quality.get("netlist", {})
    repair_like_event_count = int(
        netq.get("synthetic_inputs", 0)
        + netq.get("repaired_output_nets", 0)
        + netq.get("reused_inputs", 0)
        + netq.get("helper_input_stages", 0)
        + netq.get("input_pool_connections", 0)
    )
    row = {
        "verilog_path": str(verilog_path),
        "verilog_emitted": bool(verilog_emitted),
        "netlist_export_error": export_error,
        "netlist_export_failed": bool(export_error or not verilog_emitted),
        "strict_no_repair_export": True,
        "repair_like_event_count": repair_like_event_count,
        "missing_required_input_before_pool": int(netq.get("missing_required_input_before_pool", 0)),
        "missing_required_input_after_pool": int(netq.get("missing_required_input_after_pool", 0)),
        "missing_input_pins": int(netq.get("missing_input_pins", 0)),
        "missing_output_pins": int(netq.get("missing_output_pins", 0)),
        "driver_conflict_nets": int(netq.get("driver_conflict_nets", 0)),
        "synthetic_inputs": int(netq.get("synthetic_inputs", 0)),
        "repaired_output_nets": int(netq.get("repaired_output_nets", 0)),
        "reused_inputs": int(netq.get("reused_inputs", 0)),
        "input_pool_connections": int(netq.get("input_pool_connections", 0)),
        "yosys_skipped": bool(yosys_report.get("skipped", False)),
        "yosys_reason": str(yosys_report.get("reason", "")),
        "yosys_returncode": int(yosys_report.get("returncode", -1)),
        "yosys_read_verilog_pass": bool(yosys_report.get("yosys_read_verilog_pass", False)),
        "yosys_check_pass": bool(yosys_report.get("yosys_check_pass", False)),
        "yosys_synth_pass": bool(yosys_report.get("yosys_synth_pass", False)),
        "yosys_valid": bool(
            yosys_report.get("yosys_read_verilog_pass", False)
            and yosys_report.get("yosys_check_pass", False)
            and yosys_report.get("yosys_synth_pass", False)
        ),
        "final_cell_count_after_yosys": int(yosys_report.get("final_cell_count_after_yosys", -1)),
        "final_wire_count_after_yosys": int(yosys_report.get("final_wire_count_after_yosys", -1)),
        "quality_metrics": quality,
        "export_stats": export_stats,
    }
    write_json(attempt_dir / "netlist_yosys_report.json", row)
    return row


def copy_graph(src: str, dst_dir: Path, attempt_id: int) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / f"sourcenet_controlled_{attempt_id:04d}.pt")


def run_distribution_metrics(args: argparse.Namespace, generated_dir: Path, output_json: Path, method_name: str) -> None:
    cmd = [
        sys.executable,
        str(BASE / "eval_bridge/final_tables/compute_common_graph_distribution_metrics.py"),
        "--real-test-root",
        str(args.gc_full_root),
        "--generated-dir",
        str(generated_dir),
        "--method-name",
        method_name,
        "--output-json",
        str(output_json),
        "--reference-sample-count",
        str(args.reference_sample_count),
        "--seed",
        str(args.source_selection_seed),
    ]
    subprocess.run(cmd, check=True)


def run_v5_projected_distribution_metrics(args: argparse.Namespace, generated_dir: Path, projection_dir: Path, output_json: Path, method_name: str) -> None:
    """Compare in the V5 decoded/output-completed view, not raw GC_FULL."""
    cmd = [
        sys.executable,
        str(BASE / "eval_bridge/final_tables/project_sourcenet_v5_output_completed_reference.py"),
        "--v5-root", str(args.dataset_root),
        "--generated-dir", str(generated_dir),
        "--out-dir", str(projection_dir),
        "--split", str(args.split),
        "--max-length", str(args.max_length),
        "--reference-count", str(args.reference_sample_count),
        "--seed", str(args.source_selection_seed),
        "--resume",
        "--method-name", method_name,
        "--output-json", str(output_json),
    ]
    subprocess.run(cmd, check=True)


def summarize(rows: list[dict[str, Any]], selection: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    n = len(rows)
    decodable = [r for r in rows if r.get("decode_valid") and r.get("coverage_decode_valid") and int(r.get("node_count", 0) or 0) > 0]
    yosys_valid = [r for r in rows if r.get("yosys_valid")]
    verilog_emitted = [r for r in rows if r.get("verilog_emitted")]
    return {
        "method": "Source-Net controlled source-conditioned attempts",
        "attempt_count": n,
        "target_attempt_count": int(args.num_attempts),
        **selection,
        "decodable_graph_count": len(decodable),
        "decode_valid_count": sum(1 for r in rows if r.get("decode_valid")),
        "coverage_decode_valid_count": sum(1 for r in rows if r.get("coverage_decode_valid")),
        "source_net_force_closed_count": sum(1 for r in rows if r.get("source_net_force_closed")),
        "timeout_count": sum(1 for r in rows if r.get("timeout")),
        "pt_saved_count": sum(1 for r in rows if r.get("pt_saved")),
        "verilog_emitted_count": len(verilog_emitted),
        "netlist_export_failed_count": sum(1 for r in rows if r.get("netlist_export_failed")),
        "strict_netlist_missing_required_input_count": sum(1 for r in rows if int(r.get("missing_required_input_after_pool", 0) or 0) > 0),
        "strict_netlist_driver_conflict_count": sum(1 for r in rows if int(r.get("driver_conflict_nets", 0) or 0) > 0),
        "yosys_valid_count": len(yosys_valid),
        "yosys_read_pass_count": sum(1 for r in rows if r.get("yosys_read_verilog_pass")),
        "yosys_check_pass_count": sum(1 for r in rows if r.get("yosys_check_pass")),
        "yosys_synth_pass_count": sum(1 for r in rows if r.get("yosys_synth_pass")),
        "repair_like_event_attempt_count": sum(1 for r in rows if int(r.get("repair_like_event_count", 0) or 0) > 0),
        "missing_required_input_attempt_count": sum(1 for r in rows if int(r.get("missing_required_input_after_pool", 0) or 0) > 0),
        "decode_rate": len(decodable) / max(1, n),
        "verilog_emitted_rate": len(verilog_emitted) / max(1, n),
        "yosys_valid_rate": len(yosys_valid) / max(1, n),
        "run_yosys": bool(args.run_yosys),
        "strict_no_repair_export": True,
        "no_selection_no_repair_policy": True,
        "graph_distribution_all_decodable": "metrics/distribution_metrics_all_decodable.json",
        "graph_distribution_yosys_valid": "metrics/distribution_metrics_yosys_valid.json",
        "v5_output_completed_distribution_all_decodable": "metrics/distribution_metrics_v5_output_completed_all_decodable.json",
        "v5_output_completed_distribution_yosys_valid": "metrics/distribution_metrics_v5_output_completed_yosys_valid.json",
    }


def write_markdown_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Source-Net Controlled Attempts Report",
        "",
        f"- attempt_count: `{summary.get('attempt_count')}`",
        f"- selected_unique_designs: `{summary.get('source_selection_selected_unique_designs')}` / population `{summary.get('source_selection_population_designs')}`",
        f"- decodable_graph_count: `{summary.get('decodable_graph_count')}`",
        f"- pt_saved_count: `{summary.get('pt_saved_count')}`",
        f"- verilog_emitted_count: `{summary.get('verilog_emitted_count')}`",
        f"- netlist_export_failed_count: `{summary.get('netlist_export_failed_count')}`",
        f"- strict_netlist_missing_required_input_count: `{summary.get('strict_netlist_missing_required_input_count')}`",
        f"- strict_netlist_driver_conflict_count: `{summary.get('strict_netlist_driver_conflict_count')}`",
        f"- yosys_valid_count: `{summary.get('yosys_valid_count')}`",
        f"- timeout_count: `{summary.get('timeout_count')}`",
        f"- source_net_force_closed_count: `{summary.get('source_net_force_closed_count')}`",
        f"- all-decodable metrics: `{summary.get('graph_distribution_all_decodable')}`",
        f"- Yosys-valid metrics: `{summary.get('graph_distribution_yosys_valid')}`",
        f"- V5/output-completed all-decodable metrics: `{summary.get('v5_output_completed_distribution_all_decodable')}`",
        f"- V5/output-completed Yosys-valid metrics: `{summary.get('v5_output_completed_distribution_yosys_valid')}`",
        "",
        "Policy: source-side controlled attempts; no success filtering; strict no-repair netlist export status is reported per attempt.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    attempts_dir = out / "attempts"
    graph_all_dir = out / "graphs_all_decodable"
    graph_yosys_dir = out / "graphs_yosys_valid"
    reports_dir = out / "reports"
    metrics_dir = out / "metrics"
    for path in [attempts_dir, graph_all_dir, graph_yosys_dir, reports_dir, metrics_dir]:
        path.mkdir(parents=True, exist_ok=True)

    root = Path(args.dataset_root)
    real_tok, _meta = build_v5_tokenizer(root, max_length=int(args.max_length))
    paths, selection = select_source_paths(
        root,
        split=str(args.split),
        count=int(args.num_attempts),
        start=int(args.start_index),
        seed=int(args.source_selection_seed),
    )
    write_json(reports_dir / "source_design_selection.json", {**selection, "selected_source_paths": [str(p) for p in paths]})
    if len(paths) < int(args.num_attempts):
        raise RuntimeError(f"selected {len(paths)} source paths for requested {int(args.num_attempts)}")

    model = configure_model(args)
    rows: list[dict[str, Any]] = []
    jsonl = reports_dir / "attempts.jsonl"
    with jsonl.open("a" if args.resume else "w", encoding="utf-8") as jsonl_fh:
        if args.resume and (reports_dir / "attempts.csv").exists():
            with (reports_dir / "attempts.csv").open(newline="", encoding="utf-8") as fh:
                rows = [dict(row) for row in csv.DictReader(fh)]
        done = {int(r.get("attempt_id", -1)) for r in rows if str(r.get("attempt_id", "")).isdigit()}
        for local_idx, source_path in enumerate(paths):
            attempt_id = int(args.start_index) + local_idx
            if attempt_id in done:
                continue
            attempt_dir = attempts_dir / f"attempt_{attempt_id:04d}"
            attempt_dir.mkdir(parents=True, exist_ok=True)
            row: dict[str, Any] = {
                "attempt_id": attempt_id,
                "source_path": str(source_path),
                "source_design": source_design_from_path(source_path),
                "attempt_status": "started",
            }
            try:
                row.update(materialize_attempt(model, real_tok, source_path, attempt_id, args, attempt_dir))
                if row.get("decode_valid") and row.get("coverage_decode_valid") and int(row.get("node_count", 0) or 0) > 0:
                    copy_graph(str(row["distribution_graph_path"]), graph_all_dir, attempt_id)
                    row.update(export_netlist(Path(row["graph_path"]), attempt_id, attempt_dir, args))
                    if row.get("yosys_valid"):
                        copy_graph(str(row["distribution_graph_path"]), graph_yosys_dir, attempt_id)
                    row["attempt_status"] = "yosys_valid" if row.get("yosys_valid") else ("verilog_emitted" if row.get("verilog_emitted") else "netlist_export_failed")
                else:
                    row["attempt_status"] = "decode_failed"
            except Exception as exc:
                row["attempt_status"] = "exception"
                row["exception"] = f"{type(exc).__name__}: {str(exc)[:1000]}"
            rows.append(row)
            jsonl_fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
            jsonl_fh.flush()
            if (len(rows) % 16) == 0:
                write_csv(reports_dir / "attempts.csv", rows)
                write_json(metrics_dir / "controlled_attempts_summary.partial.json", summarize(rows, selection, args))

    write_csv(reports_dir / "attempts.csv", rows)
    summary = summarize(rows, selection, args)
    write_json(metrics_dir / "controlled_attempts_summary.json", summary)
    write_json(reports_dir / "controlled_attempts_report.json", summary)
    write_markdown_report(reports_dir / "controlled_attempts_report.md", summary)

    run_distribution_metrics(
        args,
        graph_all_dir,
        metrics_dir / "distribution_metrics_all_decodable.json",
        "Source-Net-controlled-all-decodable",
    )
    run_distribution_metrics(
        args,
        graph_yosys_dir,
        metrics_dir / "distribution_metrics_yosys_valid.json",
        "Source-Net-controlled-yosys-valid",
    )
    run_v5_projected_distribution_metrics(
        args,
        graph_all_dir,
        metrics_dir / "v5_output_completed_all_decodable",
        metrics_dir / "distribution_metrics_v5_output_completed_all_decodable.json",
        "Source-Net-controlled-all-decodable-V5-output-completed",
    )
    run_v5_projected_distribution_metrics(
        args,
        graph_yosys_dir,
        metrics_dir / "v5_output_completed_yosys_valid",
        metrics_dir / "distribution_metrics_v5_output_completed_yosys_valid.json",
        "Source-Net-controlled-yosys-valid-V5-output-completed",
    )

    final_summary = summarize(rows, selection, args)
    final_summary["distribution_metrics_all_decodable"] = json.loads((metrics_dir / "distribution_metrics_all_decodable.json").read_text())
    final_summary["distribution_metrics_yosys_valid"] = json.loads((metrics_dir / "distribution_metrics_yosys_valid.json").read_text())
    final_summary["distribution_metrics_v5_output_completed_all_decodable"] = json.loads((metrics_dir / "distribution_metrics_v5_output_completed_all_decodable.json").read_text())
    final_summary["distribution_metrics_v5_output_completed_yosys_valid"] = json.loads((metrics_dir / "distribution_metrics_v5_output_completed_yosys_valid.json").read_text())
    write_json(metrics_dir / "controlled_attempts_summary.json", final_summary)
    write_json(reports_dir / "controlled_attempts_report.json", final_summary)
    write_markdown_report(reports_dir / "controlled_attempts_report.md", final_summary)
    print(json.dumps(final_summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
