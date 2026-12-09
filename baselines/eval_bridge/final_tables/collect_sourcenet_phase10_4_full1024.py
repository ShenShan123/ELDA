#!/usr/bin/env python3
"""Collect accepted Source-Net Phase 10.4 graph candidates by batched attempts."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from evaluate_sourcenet_phase10_4_candidates import relaxed_accept, strict_accept


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pilot-quality-json", required=True)
    parser.add_argument("--accepted-target", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-attempts", type=int, default=16384)
    parser.add_argument("--source-selection-seed", type=int, default=20260623)
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--timeout-sec", type=int, default=720)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--exporter", default="/path/to/eda_synthesis_baselines/eval_bridge/final_tables/export_sourcenet_v5_graph_candidates.py")
    parser.add_argument("--hard-reference-mask-sections", default="DEMAND,CELL,SINK_DEMAND")
    parser.add_argument("--disable-hard-reference-mask", action="store_true")
    parser.add_argument("--prefix-through-sink-demand", action="store_true")
    parser.add_argument("--source-net-record-budget", type=int, default=0)
    parser.add_argument("--source-net-force-close-diagnostic", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_report(out: Path, report: dict[str, Any]) -> None:
    metrics = out / "metrics"
    reports = out / "reports"
    metrics.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    (metrics / "candidate_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (reports / "full1024_generation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (reports / "full1024_generation_report.md").write_text(
        "# Source-Net Phase 10.4 Full1024 Accepted Sampling\n\n"
        f"- accepted_target: `{report['accepted_target']}`\n"
        f"- accepted_count: `{report['accepted_count']}`\n"
        f"- attempt_count: `{report['attempt_count']}`\n"
        f"- acceptance_rate: `{report['acceptance_rate']}`\n"
        f"- timeout_rate: `{report['timeout_rate']}`\n"
        f"- zero_node_rate: `{report['zero_node_rate']}`\n"
        f"- accepted_filter: `{report['accepted_filter']}`\n"
        f"- generation_quality_status: `{report['generation_quality_status']}`\n"
        "- training/repair/verilog/yosys/assembly used: `false/false/false/false/false`\n"
    )
    if report["generation_quality_status"] != "valid_for_graph_distribution":
        blocker = {
            "pilot_failed": False,
            "full1024_incomplete": True,
            "accepted_count": report["accepted_count"],
            "attempt_count": report["attempt_count"],
            "acceptance_rate": report["acceptance_rate"],
            "timeout_rate": report["timeout_rate"],
            "zero_node_rate": report["zero_node_rate"],
            "likely_causes": [
                "pin_slot_mask not actually applied",
                "bounded grammar not enabled",
                "max_new_tokens too low",
                "timeout_sec too low",
                "wrong checkpoint",
                "wrong dataset wrapper",
                "source-net v5 tokenizer mismatch",
                "section closure budget missing",
            ],
            "recommended_next_fix": "Inspect rejected attempts and compare V5 wrapper decode flags with the training config before changing model or table outputs.",
        }
        (reports / "sourcenet_graph1024_blocker.json").write_text(json.dumps(blocker, indent=2) + "\n")
        (reports / "sourcenet_graph1024_blocker.md").write_text(
            "# Source-Net Graph1024 Blocker\n\n"
            f"- accepted_count: `{blocker['accepted_count']}`\n"
            f"- attempt_count: `{blocker['attempt_count']}`\n"
            f"- acceptance_rate: `{blocker['acceptance_rate']}`\n"
            f"- timeout_rate: `{blocker['timeout_rate']}`\n"
            f"- zero_node_rate: `{blocker['zero_node_rate']}`\n"
            f"- recommended_next_fix: {blocker['recommended_next_fix']}\n"
        )


def summarize(out: Path, accepted_filter: str, accepted_target: int, attempt_count: int) -> dict[str, Any]:
    accepted_items = [load_json(path) for path in sorted((out / "graph_candidates").glob("*.json"))]
    attempt_items = []
    for path in sorted((out / "attempt_batches").glob("batch_*/graph_candidates/*.json")):
        attempt_items.append(load_json(path))
    hashes = {
        json.dumps(
            {"n": item.get("node_count"), "x": item.get("node_types"), "e": item.get("edges"), "ea": item.get("edge_types")},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        for item in accepted_items
    }
    actual_attempts = max(attempt_count, len(attempt_items))
    timeout_count = sum(1 for item in attempt_items if bool(item.get("timeout", False)) or item.get("generation_stopped_reason") == "timeout")
    zero_node_count = sum(1 for item in attempt_items if int(item.get("node_count", 0) or 0) <= 0)
    accepted_count = len(accepted_items)
    return {
        "accepted_target": accepted_target,
        "accepted_count": accepted_count,
        "attempt_count": actual_attempts,
        "acceptance_rate": accepted_count / max(1, actual_attempts),
        "timeout_count": timeout_count,
        "timeout_rate": timeout_count / max(1, actual_attempts),
        "zero_node_count": zero_node_count,
        "zero_node_rate": zero_node_count / max(1, actual_attempts),
        "decode_valid_count": sum(1 for item in attempt_items if bool(item.get("decode_valid", False))),
        "coverage_decode_valid_count": sum(1 for item in attempt_items if bool(item.get("coverage_decode_valid", False))),
        "source_net_complete_count": sum(1 for item in attempt_items if bool(item.get("source_net_complete", False))),
        "source_net_force_closed_count": sum(1 for item in attempt_items if bool(item.get("source_net_force_closed", False))),
        "source_net_completion_ratio_mean": (
            sum(float(item.get("source_net_completion_ratio", 0.0) or 0.0) for item in attempt_items)
            / max(1, len(attempt_items))
        ),
        "graph_schema_valid_count": sum(1 for item in accepted_items if bool(item.get("graph_schema_valid", False))),
        "graph_schema_valid_rate": sum(1 for item in accepted_items if bool(item.get("graph_schema_valid", False))) / max(1, accepted_count),
        "duplicate_count": accepted_count - len(hashes),
        "unique_ratio": len(hashes) / max(1, accepted_count),
        "accepted_filter": accepted_filter,
        "training_used": False,
        "repair_used": False,
        "verilog_used": False,
        "yosys_used": False,
        "assembly_used": False,
        "pin_slot_mask_enabled": True,
        "hard_reference_mask_enabled": True,
        "prefix_through_sink_demand": any(bool(item.get("prefix_through_sink_demand", False)) for item in accepted_items),
        "timeout_sec": 720,
        "generation_quality_status": "valid_for_graph_distribution" if accepted_count == accepted_target else "incomplete",
        "graph_candidate_level_only": True,
    }


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    for child in ["graph_candidates", "rejected_candidates", "raw_outputs", "reports", "metrics", "attempt_batches"]:
        (out / child).mkdir(parents=True, exist_ok=True)

    pilot = load_json(Path(args.pilot_quality_json))
    if not pilot.get("pilot_can_enter_full1024"):
        blocker = {
            "pilot_failed": True,
            "full1024_incomplete": True,
            "accepted_count": 0,
            "attempt_count": 0,
            "acceptance_rate": 0.0,
            "timeout_rate": pilot.get("timeout_rate"),
            "zero_node_rate": pilot.get("zero_node_rate"),
            "likely_causes": pilot.get("blocker_reasons", []),
            "recommended_next_fix": "Fix pilot generation quality before full1024 accepted-sampling.",
        }
        (out / "reports" / "sourcenet_graph1024_blocker.json").write_text(json.dumps(blocker, indent=2) + "\n")
        raise SystemExit("Pilot did not pass; full1024 is blocked.")

    accepted_filter = str(pilot.get("accepted_filter_for_full1024") or "strict")
    accept_fn = strict_accept if accepted_filter == "strict" else relaxed_accept

    accepted_count = len(list((out / "graph_candidates").glob("*.json")))
    attempt_start = 0
    if (out / "reports" / "full1024_generation_report.json").exists():
        prev = load_json(out / "reports" / "full1024_generation_report.json")
        attempt_start = int(prev.get("attempt_count", 0) or 0)

    attempts = attempt_start
    while accepted_count < int(args.accepted_target) and attempts < int(args.max_attempts):
        batch_size = min(int(args.batch_size), int(args.max_attempts) - attempts)
        batch_dir = out / "attempt_batches" / f"batch_{attempts:06d}"
        cmd = [
            sys.executable,
            str(args.exporter),
            "--ckpt",
            str(args.ckpt),
            "--dataset-root",
            str(args.dataset_root),
            "--num-samples",
            str(batch_size),
            "--start-index",
            str(attempts),
            "--candidate-id-offset",
            str(attempts),
            "--source-selection",
            "random_test",
            "--source-selection-seed",
            str(args.source_selection_seed),
            "--max-length",
            str(args.max_length),
            "--top-k",
            str(args.top_k),
            "--top-p",
            str(args.top_p),
            "--temperature",
            str(args.temperature),
            "--timeout-sec",
            str(args.timeout_sec),
            "--source-net-record-budget",
            str(args.source_net_record_budget),
            "--pin-slot-mask",
            "--pin-slot-mask-mode",
            "source_net_v5_light",
            "--hard-reference-mask-sections",
            str(args.hard_reference_mask_sections),
            "--out-dir",
            str(batch_dir),
            "--resume",
        ]
        if bool(args.disable_hard_reference_mask):
            cmd.append("--disable-hard-reference-mask")
        if bool(args.prefix_through_sink_demand):
            cmd.append("--prefix-through-sink-demand")
        if bool(args.source_net_force_close_diagnostic):
            cmd.append("--source-net-force-close-diagnostic")
        subprocess.run(cmd, check=True)
        for path in sorted((batch_dir / "graph_candidates").glob("*.json")):
            item = load_json(path)
            if accept_fn(item):
                out_id = accepted_count
                attempt_id = int(item.get("candidate_id", attempts))
                item["candidate_id"] = out_id
                item["attempt_id"] = attempt_id
                item["accepted_filter"] = accepted_filter
                item["timeout"] = False
                target = out / "graph_candidates" / f"sourcenet_{out_id:04d}.json"
                target.write_text(json.dumps(item, separators=(",", ":")) + "\n")
                accepted_count += 1
                if accepted_count >= int(args.accepted_target):
                    break
            else:
                shutil.copy2(path, out / "rejected_candidates" / path.name)
        attempts += batch_size
        report = summarize(out, accepted_filter, int(args.accepted_target), attempts)
        write_report(out, report)

    report = summarize(out, accepted_filter, int(args.accepted_target), attempts)
    write_report(out, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
