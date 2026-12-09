#!/usr/bin/env python3
"""Evaluate Source-Net Phase 10.4 graph candidate quality gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-dir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--target-count", type=int, default=32)
    parser.add_argument("--mode", choices=["pilot", "full1024"], default="pilot")
    parser.add_argument("--accepted-filter", choices=["strict", "relaxed_source_net_complete"], default="strict")
    return parser.parse_args()


def load_candidate(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    data["_path"] = str(path)
    return data


def is_timeout(item: dict[str, Any]) -> bool:
    return bool(item.get("timeout", False)) or str(item.get("generation_stopped_reason", "")) == "timeout"


def strict_accept(item: dict[str, Any]) -> bool:
    return (
        not is_timeout(item)
        and bool(item.get("decode_valid", False))
        and bool(item.get("coverage_decode_valid", False))
        and bool(item.get("source_net_complete", False))
        and bool(item.get("graph_schema_valid", False))
        and int(item.get("node_count", 0) or 0) > 0
        and int(item.get("edge_count", 0) or 0) > 0
    )


def relaxed_accept(item: dict[str, Any]) -> bool:
    return (
        not is_timeout(item)
        and bool(item.get("source_net_complete", False))
        and bool(item.get("graph_schema_valid", False))
        and int(item.get("node_count", 0) or 0) > 0
        and int(item.get("edge_count", 0) or 0) > 0
    )


def graph_hash(item: dict[str, Any]) -> str:
    payload = {
        "n": item.get("node_count"),
        "x": item.get("node_types"),
        "e": item.get("edges"),
        "ea": item.get("edge_types"),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


def summarize(items: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    count = len(items)
    timeout_count = sum(1 for item in items if is_timeout(item))
    zero_node_count = sum(1 for item in items if int(item.get("node_count", 0) or 0) <= 0)
    strict_count = sum(1 for item in items if strict_accept(item))
    relaxed_count = sum(1 for item in items if relaxed_accept(item))
    elapsed = [float(item.get("sample_elapsed_sec")) for item in items if item.get("sample_elapsed_sec") is not None]
    completion_ratios = [
        float(item.get("source_net_completion_ratio"))
        for item in items
        if item.get("source_net_completion_ratio") is not None
    ]
    unique_count = len({graph_hash(item) for item in items})
    selected_accept_count = strict_count if args.accepted_filter == "strict" else relaxed_count

    pilot_status = "not_applicable"
    pilot_can_enter_full1024 = False
    accepted_filter_for_full1024 = None
    blocker_reasons: list[str] = []
    if args.mode == "pilot":
        timeout_rate = timeout_count / max(1, count)
        zero_node_rate = zero_node_count / max(1, count)
        strict_ok = strict_count >= 8 and timeout_rate <= 0.5 and zero_node_rate == 0
        relaxed_ok = relaxed_count >= 16 and timeout_rate <= 0.5 and zero_node_rate == 0
        pilot_can_enter_full1024 = bool(strict_ok or relaxed_ok)
        accepted_filter_for_full1024 = "strict" if strict_ok else ("relaxed_source_net_complete" if relaxed_ok else None)
        if pilot_can_enter_full1024:
            pilot_status = "pass"
        else:
            pilot_status = "fail"
            if timeout_rate > 0.8:
                blocker_reasons.append("timeout_rate_gt_0.8")
            if zero_node_rate > 0.2:
                blocker_reasons.append("zero_node_rate_gt_0.2")
            if relaxed_count == 0:
                blocker_reasons.append("accepted_count_relaxed_eq_0")
            if not blocker_reasons:
                blocker_reasons.append("pilot_acceptance_threshold_not_met")

    generation_quality_status = "valid_for_graph_distribution" if (
        args.mode == "full1024" and selected_accept_count >= int(args.target_count)
    ) else ("pilot_pass" if pilot_can_enter_full1024 else ("pilot_fail" if args.mode == "pilot" else "incomplete"))

    return {
        "mode": args.mode,
        "target_count": int(args.target_count),
        "candidate_count": count,
        "timeout_count": timeout_count,
        "timeout_rate": timeout_count / max(1, count),
        "decode_valid_count": sum(1 for item in items if bool(item.get("decode_valid", False))),
        "coverage_decode_valid_count": sum(1 for item in items if bool(item.get("coverage_decode_valid", False))),
        "source_net_complete_count": sum(1 for item in items if bool(item.get("source_net_complete", False))),
        "source_net_force_closed_count": sum(1 for item in items if bool(item.get("source_net_force_closed", False))),
        "source_net_completion_ratio_mean": mean(completion_ratios) if completion_ratios else None,
        "zero_node_count": zero_node_count,
        "zero_node_rate": zero_node_count / max(1, count),
        "graph_schema_valid_count": sum(1 for item in items if bool(item.get("graph_schema_valid", False))),
        "graph_schema_valid_rate": sum(1 for item in items if bool(item.get("graph_schema_valid", False))) / max(1, count),
        "accepted_count_strict": strict_count,
        "accepted_count_relaxed": relaxed_count,
        "accepted_rate_strict": strict_count / max(1, count),
        "accepted_rate_relaxed": relaxed_count / max(1, count),
        "accepted_filter": args.accepted_filter,
        "accepted_count": selected_accept_count,
        "acceptance_rate": selected_accept_count / max(1, count),
        "sample_elapsed_time_mean": mean(elapsed) if elapsed else None,
        "sample_elapsed_time_p95": percentile(elapsed, 0.95),
        "duplicate_count": count - unique_count,
        "unique_ratio": unique_count / max(1, count),
        "pin_slot_mask_enabled": True,
        "timeout_sec": 720,
        "pilot_status": pilot_status,
        "pilot_can_enter_full1024": pilot_can_enter_full1024,
        "accepted_filter_for_full1024": accepted_filter_for_full1024,
        "blocker_reasons": blocker_reasons,
        "generation_quality_status": generation_quality_status,
        "training_used": False,
        "repair_used": False,
        "verilog_used": False,
        "yosys_used": False,
        "assembly_used": False,
        "graph_candidate_level_only": True,
    }


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Source-Net Phase 10.4 Candidate Quality",
        "",
        f"- mode: `{report['mode']}`",
        f"- candidate_count: `{report['candidate_count']}`",
        f"- timeout_rate: `{report['timeout_rate']}`",
        f"- zero_node_rate: `{report['zero_node_rate']}`",
        f"- decode_valid_count: `{report['decode_valid_count']}`",
        f"- coverage_decode_valid_count: `{report['coverage_decode_valid_count']}`",
        f"- source_net_complete_count: `{report['source_net_complete_count']}`",
        f"- source_net_force_closed_count: `{report['source_net_force_closed_count']}`",
        f"- source_net_completion_ratio_mean: `{report['source_net_completion_ratio_mean']}`",
        f"- graph_schema_valid_rate: `{report['graph_schema_valid_rate']}`",
        f"- accepted_count_strict: `{report['accepted_count_strict']}`",
        f"- accepted_count_relaxed: `{report['accepted_count_relaxed']}`",
        f"- accepted_filter_for_full1024: `{report['accepted_filter_for_full1024']}`",
        f"- pilot_status: `{report['pilot_status']}`",
        f"- generation_quality_status: `{report['generation_quality_status']}`",
        f"- blocker_reasons: `{', '.join(report['blocker_reasons']) if report['blocker_reasons'] else 'none'}`",
        "",
        "No training, Verilog export, Yosys, assembly, or repair was used.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    items = [load_candidate(path) for path in sorted(Path(args.candidate_dir).glob("*.json"))]
    report = summarize(items, args)
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    write_markdown(out_md, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
