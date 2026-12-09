#!/usr/bin/env python3
"""Export Source-Net V5 graph candidates as JSON without Verilog/Yosys/assembly."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from omegaconf import open_dict


AUTOGRAPH_ROOT = Path("/path/to/ELDA")
if str(AUTOGRAPH_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTOGRAPH_ROOT))

from autograph.models.seq_models import SequenceModel  # noqa: E402
from tools.run_source_net_v5_generated_smoke import (  # noqa: E402
    _bounded_generate,
    _graph_stats,
    _install_hard_reference_payload,
    _prefix_until,
    _set_hard_reference_sections,
)
from tools.v5_source_net_common import build_v5_tokenizer, iter_partition_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="/path/to/ELDA/logs/train/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW/llama-s/0/runs/2026-05-28_13-37-28/llama-s.ckpt")
    parser.add_argument("--dataset-root", default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW")
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--candidate-id-offset", type=int, default=0)
    parser.add_argument("--source-selection", choices=["ordered", "random_test"], default="ordered")
    parser.add_argument("--source-selection-seed", type=int, default=20260623)
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--cuda-device", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pin-slot-mask", action="store_true")
    parser.add_argument("--pin-slot-mask-mode", default="source_net_v5_light")
    parser.add_argument("--enable-boundary-identity-refinement", action="store_true")
    parser.add_argument("--boundary-identity-mode", default="demand_group")
    parser.add_argument("--boundary-identity-group-size", type=int, default=8)
    parser.add_argument("--boundary-source-fanout-cap", type=int, default=8)
    parser.add_argument("--cell-output-source-fanout-cap", type=int, default=1000000000)
    parser.add_argument("--stub-source-fanout-cap", type=int, default=8)
    parser.add_argument("--source-kind-budget-mode", default="boundary_cap")
    parser.add_argument("--source-net-min-completion-ratio", type=float, default=0.95)
    parser.add_argument("--source-net-token-budget", type=int, default=0)
    parser.add_argument("--source-net-record-budget", type=int, default=0)
    parser.add_argument("--source-net-force-close-diagnostic", action="store_true")
    parser.add_argument("--disable-hard-reference-mask", action="store_true")
    parser.add_argument("--hard-reference-mask-sections", default="DEMAND,CELL,SINK_DEMAND")
    parser.add_argument("--prefix-through-sink-demand", action="store_true")
    return parser.parse_args()


def select_source_paths(root: Path, args: argparse.Namespace) -> tuple[list[Path], dict[str, Any]]:
    start = int(args.start_index)
    count = int(args.num_samples)
    end = start + count
    policy = str(args.source_selection)
    seed = int(args.source_selection_seed)

    if policy == "random_test":
        population = list(iter_partition_paths(root, split="test"))
        split = "test"
        if not population:
            population = list(iter_partition_paths(root))
            split = "fallback_all"
        rng = random.Random(seed)
        rng.shuffle(population)
        paths = population[start:end]
    else:
        paths = list(iter_partition_paths(root, limit=end, split="test"))[start:end]
        split = "test"
        if not paths:
            paths = list(iter_partition_paths(root, limit=end))[start:end]
            split = "fallback_all"
        population = None

    selection = {
        "source_selection": policy,
        "source_selection_seed": seed if policy == "random_test" else None,
        "source_selection_split": split,
        "source_selection_start_index": start,
        "source_selection_end_index": end,
        "source_selection_requested_count": count,
        "source_selection_available_count": len(population) if population is not None else None,
        "source_selection_selected_count": len(paths),
    }
    return paths, selection


def tensor_or_none(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if value.dim() == 0:
            return int(value.item())
        return value.tolist()
    return value


def graph_to_json(data: Any, candidate_id: int, source_path: Path, stats: dict[str, Any], gen: dict[str, Any]) -> dict[str, Any]:
    n = int(getattr(data, "num_nodes", 0) or 0)
    edge_index = getattr(data, "edge_index", None)
    edges = []
    if edge_index is not None:
        for u, v in edge_index.detach().cpu().t().tolist():
            edges.append([int(u), int(v)])
    x = tensor_or_none(getattr(data, "x", None))
    edge_attr = tensor_or_none(getattr(data, "edge_attr", None))
    schema_valid = bool(n >= 0 and all(0 <= u < n and 0 <= v < n for u, v in edges))
    return {
        "method_name": "Source-Net",
        "candidate_id": candidate_id,
        "source_design": getattr(data, "design_id", None) or source_path.name.rsplit("__p", 1)[0],
        "source_path": str(source_path),
        "skeleton_class": None,
        "nodes": list(range(n)),
        "node_types": x,
        "edges": edges,
        "edge_types": edge_attr,
        "node_count": n,
        "edge_count": len(edges),
        "graph_schema_valid": schema_valid,
        "decode_valid": bool(stats.get("decode_valid", False)),
        "coverage_decode_valid": bool(stats.get("coverage_decode_valid", False)),
        "source_net_complete": bool(stats.get("source_net_complete", False)),
        "source_net_force_closed": bool(stats.get("source_net_force_closed", False)),
        "source_net_completion_ratio": float(stats.get("source_net_completion_ratio", 0.0) or 0.0),
        "timeout": str(stats.get("generation_stopped_reason", "")) == "timeout",
        "generation_stopped_reason": str(stats.get("generation_stopped_reason", "")),
        "sequence_length": int(stats.get("sequence_length", 0) or 0),
        "strict_yosys_evaluated": False,
        "controlled_assembly_evaluated": False,
        "verilog_export_available": "false_for_this_graph_set",
        "graph_candidate_level_only": True,
        "training_used": False,
        "repair_used": False,
        "verilog_used": False,
        "yosys_used": False,
        "assembly_used": False,
        "generation_trace_status": {
            "stopped_reason": gen.get("stopped_reason"),
            "source_net_force_closed": gen.get("source_net_force_closed"),
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    if args.cuda_device != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    out = Path(args.out_dir)
    graph_dir = out / "graph_candidates"
    raw_dir = out / "raw_outputs"
    metrics_dir = out / "metrics"
    reports_dir = out / "reports"
    for path in [out, graph_dir, raw_dir, metrics_dir, reports_dir]:
        path.mkdir(parents=True, exist_ok=True)

    root = Path(args.dataset_root)
    real_tok, _meta = build_v5_tokenizer(root, max_length=int(args.max_length))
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
        model.cfg.sampling.pin_slot_mask = bool(args.pin_slot_mask)
        model.cfg.sampling.pin_slot_mask_mode = str(args.pin_slot_mask_mode)
        model.cfg.sampling.disable_metric_init = True

    setattr(model.tokenizer, "source_net_v5_boundary_source_fanout_cap", int(args.boundary_source_fanout_cap))
    setattr(model.tokenizer, "source_net_v5_cell_output_source_fanout_cap", int(args.cell_output_source_fanout_cap))
    setattr(model.tokenizer, "source_net_v5_stub_source_fanout_cap", int(args.stub_source_fanout_cap))
    setattr(model.tokenizer, "source_net_v5_source_kind_budget_mode", str(args.source_kind_budget_mode))
    setattr(model.tokenizer, "source_net_v5_enable_boundary_identity_refinement", bool(args.enable_boundary_identity_refinement))
    setattr(model.tokenizer, "source_net_v5_boundary_identity_mode", str(args.boundary_identity_mode))
    setattr(model.tokenizer, "source_net_v5_boundary_identity_group_size", int(args.boundary_identity_group_size))

    requested_end = int(args.start_index) + int(args.num_samples)
    paths, source_selection = select_source_paths(root, args)
    if len(paths) < int(args.num_samples):
        errors = [{
            "candidate_id": None,
            "source_path": None,
            "error": (
                f"selected only {len(paths)} source paths for requested {int(args.num_samples)} "
                f"with policy={source_selection['source_selection']}"
            ),
        }]
    else:
        errors = []
    (reports_dir / "source_design_selection.json").write_text(json.dumps({
        **source_selection,
        "selected_source_paths": [str(path) for path in paths],
    }, indent=2) + "\n")
    rows = []
    started = time.time()
    for local_idx, source_path in enumerate(paths):
        idx = int(args.candidate_id_offset) + local_idx
        graph_path = graph_dir / f"sourcenet_{idx:04d}.json"
        if args.resume and graph_path.exists():
            continue
        sample_started = time.time()
        try:
            real = torch.load(source_path, map_location="cpu", weights_only=False)
            real_stat = _graph_stats(real, real_tok)
            expected_count = int(real_stat.get("required_input_count", 0))
            setattr(model.tokenizer, "source_net_v5_expected_demand_records", expected_count)
            setattr(model.tokenizer, "source_net_v5_expected_sink_demand_records", expected_count)
            setattr(model.tokenizer, "source_net_v5_expected_cell_records", int(real_stat.get("cell_count", 0)))
            setattr(model.tokenizer, "source_net_v5_expected_source_net_records", int(real_stat.get("source_net_count", 0)))
            hard_reference_payload_stats = {}
            if not bool(args.disable_hard_reference_mask):
                hard_reference_payload_stats = _install_hard_reference_payload(model.tokenizer, real, real_stat)
                _set_hard_reference_sections(model.tokenizer, str(args.hard_reference_mask_sections))
            else:
                setattr(model.tokenizer, "source_net_v5_enable_hard_reference_mask", False)
                setattr(model.tokenizer, "source_net_v5_hard_reference_sections", None)
                setattr(model.tokenizer, "source_net_v5_hard_reference_records", None)
            prefix = [int(model.tokenizer.sos)]
            if bool(args.prefix_through_sink_demand):
                true_tokens = [int(x) for x in real_tok.tokenize(real).reshape(-1).tolist()]
                prefix = _prefix_until(true_tokens, int(model.tokenizer.sink_demand_section_end))
            with torch.no_grad():
                gen = _bounded_generate(
                    model,
                    prefix,
                    max_new_tokens=int(args.max_length),
                    timeout_sec=int(args.timeout_sec),
                    top_k=int(args.top_k),
                    top_p=float(args.top_p),
                    temperature=float(args.temperature),
                    use_grammar=bool(args.pin_slot_mask),
                    dump_every_n_tokens=0,
                    profile_generation=False,
                    section_token_budget=bool(args.source_net_token_budget),
                    force_close_sections=False,
                    source_net_optional=True,
                    source_net_min_completion_ratio=float(args.source_net_min_completion_ratio),
                    source_net_record_budget=int(args.source_net_record_budget),
                    source_net_force_close_diagnostic=bool(args.source_net_force_close_diagnostic),
                )
            seq = torch.tensor(gen["generated_ids"], dtype=torch.long)
            dec = model.tokenizer.decode(seq)
            stats = _graph_stats(dec, model.tokenizer)
            status = gen.get("coverage_decode_status", {})
            stats.update({
                "coverage_decode_valid": bool(status.get("coverage_decode_valid", False)),
                "source_net_complete": bool(status.get("source_net_complete", False)),
                "source_net_force_closed": bool(gen.get("source_net_force_closed", False)),
                "source_net_completion_ratio": float(status.get("source_net_completion_ratio", 0.0)),
                "generation_stopped_reason": str(gen.get("stopped_reason", "")),
                "sequence_length": int(seq.numel()),
            })
            sample_elapsed_sec = round(time.time() - sample_started, 3)
            candidate = graph_to_json(dec, idx, source_path, stats, gen)
            candidate.update({
                "source_selection": source_selection["source_selection"],
                "source_selection_seed": source_selection["source_selection_seed"],
                "source_selection_split": source_selection["source_selection_split"],
                "source_selection_global_index": int(args.start_index) + local_idx,
                "sample_elapsed_sec": sample_elapsed_sec,
                "hard_reference_mask_enabled": not bool(args.disable_hard_reference_mask),
                "hard_reference_mask_sections": [
                    x.strip()
                    for x in str(args.hard_reference_mask_sections).split(",")
                    if x.strip()
                ],
                "hard_reference_payload_stats": hard_reference_payload_stats,
                "hard_reference_mask_stats": dict(getattr(model.tokenizer, "last_source_net_v5_hard_mask_stats", {}) or {}),
                "prefix_through_sink_demand": bool(args.prefix_through_sink_demand),
                "prefix_token_count": int(len(prefix)),
            })
            graph_path.write_text(json.dumps(candidate, separators=(",", ":")) + "\n")
            (raw_dir / f"sourcenet_{idx:04d}_tokens.json").write_text(json.dumps({"candidate_id": idx, "source_path": str(source_path), "token_ids": [int(x) for x in seq.reshape(-1).tolist()]}) + "\n")
            rows.append({
                "candidate_id": idx,
                "source_path": str(source_path),
                "source_selection": source_selection["source_selection"],
                "source_selection_seed": source_selection["source_selection_seed"],
                "source_selection_split": source_selection["source_selection_split"],
                "source_selection_global_index": int(args.start_index) + local_idx,
                "node_count": candidate["node_count"],
                "edge_count": candidate["edge_count"],
                "graph_schema_valid": candidate["graph_schema_valid"],
                "decode_valid": candidate["decode_valid"],
                "coverage_decode_valid": candidate["coverage_decode_valid"],
                "source_net_complete": candidate["source_net_complete"],
                "source_net_force_closed": candidate["source_net_force_closed"],
                "source_net_completion_ratio": candidate["source_net_completion_ratio"],
                "timeout": candidate["timeout"],
                "generation_stopped_reason": candidate["generation_stopped_reason"],
                "sequence_length": candidate["sequence_length"],
                "sample_elapsed_sec": sample_elapsed_sec,
                "hard_reference_mask_enabled": not bool(args.disable_hard_reference_mask),
            })
        except Exception as exc:
            errors.append({
                "candidate_id": idx,
                "source_path": str(source_path),
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                "sample_elapsed_sec": round(time.time() - sample_started, 3),
            })
        if (idx + 1) % 16 == 0:
            write_csv(reports_dir / "sourcenet_1024_generation_rows.partial.csv", rows)
            (reports_dir / "sourcenet_1024_generation_errors.partial.json").write_text(json.dumps(errors, indent=2) + "\n")

    graph_files = sorted(graph_dir.glob("*.json"))
    schema_valid = 0
    hashes = set()
    for path in graph_files:
        data = json.loads(path.read_text())
        schema_valid += int(bool(data.get("graph_schema_valid", False)))
        hashes.add(json.dumps({"n": data.get("node_count"), "e": data.get("edges"), "x": data.get("node_types"), "ea": data.get("edge_types")}, sort_keys=True, separators=(",", ":"), default=str))
    count = len(graph_files)
    report = {
        "generated_count": count,
        "graph_candidate_count": count,
        "graph_schema_valid_count": schema_valid,
        "graph_schema_valid_rate": schema_valid / max(1, count),
        "unique_ratio": len(hashes) / max(1, count),
        "duplicate_count": count - len(hashes),
        "requested_count": int(args.num_samples),
        "start_index": int(args.start_index),
        "candidate_id_offset": int(args.candidate_id_offset),
        **source_selection,
        "error_count": len(errors),
        "elapsed_sec": round(time.time() - started, 3),
        "ckpt": str(args.ckpt),
        "dataset_root": str(root),
        "graph_candidates_dir": str(graph_dir),
        "training_used": False,
        "repair_used": False,
        "verilog_used": False,
        "yosys_used": False,
        "assembly_used": False,
        "hard_reference_mask_enabled": not bool(args.disable_hard_reference_mask),
        "hard_reference_mask_sections": [
            x.strip()
            for x in str(args.hard_reference_mask_sections).split(",")
            if x.strip()
        ],
        "output_written_to_baseline_workspace": True,
        "output_written_to_autograph_logs": False,
    }
    write_csv(reports_dir / "sourcenet_1024_generation_rows.csv", rows)
    (reports_dir / "sourcenet_1024_generation_errors.json").write_text(json.dumps(errors, indent=2) + "\n")
    (metrics_dir / "candidate_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (reports_dir / "sourcenet_1024_generation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (reports_dir / "sourcenet_1024_generation_report.md").write_text(
        "# Source-Net 1024 Graph Candidate Export\n\n"
        f"- generated_count: `{report['generated_count']}`\n"
        f"- graph_schema_valid_rate: `{report['graph_schema_valid_rate']}`\n"
        f"- unique_ratio: `{report['unique_ratio']}`\n"
        f"- duplicate_count: `{report['duplicate_count']}`\n"
        f"- source_selection: `{report['source_selection']}`\n"
        f"- source_selection_seed: `{report['source_selection_seed']}`\n"
        "- training/repair/verilog/yosys/assembly used: `false/false/false/false/false`\n"
        f"- output: `{graph_dir}`\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
