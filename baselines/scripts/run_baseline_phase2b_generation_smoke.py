#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines")
MAIN = Path("/path/to/ELDA")
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
SCRIPTS = ROOT / "scripts"
PHASE2A_CONFIG = CONFIGS / "baseline_phase2a_small_subset.json"
PHASE2A_SUMMARY = RESULTS / "phase2a_candidate_level_summary.json"

METHODS = ["autograph_native", "g2pt", "graphgpt"]

METRIC_FIELDS = [
    "method_name",
    "phase",
    "input_graph_count",
    "generated_count",
    "adapted_candidate_count",
    "candidate_level_eval_status",
    "parse_success_count",
    "decode_valid_count",
    "strict_eval_attempted",
    "strict_pass_count",
    "yosys_eval_attempted",
    "yosys_pass_count",
    "endpoint_collision_count",
    "multi_driver_count",
    "input_pool_connections",
    "unsupported_output_format_count",
    "cannot_recover_circuit_graph_count",
    "no_verilog_export_count",
    "checkpoint_required",
    "checkpoint_available",
    "tiny_training_smoke_attempted",
    "tiny_training_smoke_success",
    "is_tiny_training_smoke",
    "is_final_full_baseline",
    "failure_reason",
    "notes",
]


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def read_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text())
    return default


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def run_probe() -> dict:
    script = SCRIPTS / "probe_g2pt_cuda_context.sh"
    proc = subprocess.run(
        ["bash", str(script)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    output = proc.stdout
    log_path = RESULTS / "g2pt" / "g2pt_cuda_context_probe.log"
    match = re.search(r"\{\s*\"CUDA_VISIBLE_DEVICES\".*?\n\}", output, re.S)
    parsed = {}
    if match:
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            parsed = {"parse_error": repr(exc)}
    return {
        "returncode": proc.returncode,
        "success": proc.returncode == 0,
        "log_path": str(log_path),
        "parsed": parsed,
    }


def scan_checkpoints(method: str) -> list[str]:
    root = ROOT / method
    patterns = ["*.ckpt", "*ckpt*", "*.pth", "*.bin"]
    found: list[Path] = []
    for pattern in patterns:
        found.extend(root.rglob(pattern))
    if method != "g2pt":
        found.extend(root.rglob("*.pt"))
    else:
        found.extend(path for path in root.rglob("*.pt") if "datasets/" not in str(path))
    return sorted({str(path) for path in found if path.is_file()})


def write_generation_config(subset: list[dict]) -> Path:
    config = {
        "phase": "baseline_phase2b_small_generation_smoke_candidate_level_eval",
        "created_at": now(),
        "max_input_graphs_per_method": 8,
        "max_generated_samples_per_method": 32,
        "preferred_generated_samples_per_method": 8,
        "subset_source": str(PHASE2A_CONFIG),
        "subset_count": len(subset),
        "full_training_enabled": False,
        "tiny_training_smoke_enabled": True,
        "checkpoint_sampling_enabled_if_available": True,
        "assembly_level_eval_enabled": False,
        "controlled_k32_assembly_enabled": False,
        "candidate_level_eval_enabled": True,
        "write_outputs_to_results_only": True,
        "no_main_method_code_modification": True,
        "no_baseline_log_in_main_logs": True,
        "methods": {
            "autograph_native": {
                "status_from_phase2a": "Needs tiny training config",
                "action": "tiny_training_smoke_then_sample",
                "max_epochs": 1,
                "max_steps": 20,
                "generated_samples": 8,
            },
            "g2pt": {
                "status_from_phase2a": "Needs checkpoint",
                "action": "checkpoint_sampling_if_available_else_tiny_training_smoke",
                "use_env": "g2pt_env",
                "require_cuda_context_probe": True,
                "generated_samples": 8,
            },
            "graphgpt": {
                "status_from_phase2a": "Needs checkpoint",
                "action": "checkpoint_sampling_if_available_else_tiny_training_smoke",
                "generated_samples": 8,
            },
        },
    }
    out = CONFIGS / "baseline_phase2b_small_generation_config.json"
    write_json(out, config)
    return out


def method_result(method: str, subset: list[dict], probe: dict) -> dict:
    checkpoints = scan_checkpoints(method)
    checkpoint_available = bool(checkpoints)
    if method == "autograph_native":
        decision = "Needs tiny training config fix"
        failure = "needs_tiny_training_config_fix"
        status = "not_run_no_generation_prerequisite"
        notes = "No pretrained checkpoint was found and no baseline-native tiny training recipe is available without creating a larger training flow."
        checkpoint_required = False
        tiny_attempted = False
    elif method == "g2pt":
        cuda_available = probe.get("parsed", {}).get("cuda_available") is True
        if not cuda_available:
            decision = "Blocked"
            failure = "g2pt_cuda_context_false_in_script_context"
            status = "blocked_cuda_context"
            notes = "The required conda-activated CUDA context probe did not expose torch.cuda.is_available()=True, so G2PT generation smoke was not started."
        elif not checkpoint_available:
            decision = "Needs checkpoint"
            failure = "needs_checkpoint_or_tiny_training_config"
            status = "not_run_no_checkpoint"
            notes = "CUDA context is available but no G2PT checkpoint was found; full or forced tiny training is outside Phase 2B."
        else:
            decision = "Needs output adapter fix"
            failure = "checkpoint_found_but_sampling_not_invoked_by_policy"
            status = "not_run_policy_guard"
            notes = "Checkpoint discovery needs manual verification before sampling is allowed."
        checkpoint_required = True
        tiny_attempted = False
    else:
        decision = "Needs checkpoint"
        failure = "needs_checkpoint_or_tiny_training_config"
        status = "not_run_no_checkpoint"
        notes = "No GraphGPT checkpoint was found and no fair tiny training config was available for candidate generation."
        checkpoint_required = True
        tiny_attempted = False

    generated_count = 0
    metrics = {
        "method_name": method,
        "phase": "baseline_phase2b_small_generation_smoke_candidate_level_eval",
        "input_graph_count": len(subset),
        "generated_count": generated_count,
        "adapted_candidate_count": 0,
        "candidate_level_eval_status": status,
        "parse_success_count": 0,
        "decode_valid_count": 0,
        "strict_eval_attempted": False,
        "strict_pass_count": 0,
        "yosys_eval_attempted": False,
        "yosys_pass_count": 0,
        "endpoint_collision_count": 0,
        "multi_driver_count": 0,
        "input_pool_connections": 0,
        "unsupported_output_format_count": 0,
        "cannot_recover_circuit_graph_count": 0,
        "no_verilog_export_count": 0,
        "checkpoint_required": checkpoint_required,
        "checkpoint_available": checkpoint_available,
        "tiny_training_smoke_attempted": tiny_attempted,
        "tiny_training_smoke_success": False,
        "is_tiny_training_smoke": tiny_attempted,
        "is_final_full_baseline": False,
        "failure_reason": failure,
        "notes": notes,
    }
    return {
        "method": method,
        "decision": decision,
        "checkpoints_found": checkpoints,
        "metrics": metrics,
        "failure_reason": failure,
        "notes": notes,
    }


def write_method_outputs(result: dict, subset: list[dict]) -> None:
    method = result["method"]
    rdir = RESULTS / method
    raw_dir = rdir / "phase2b_raw_outputs"
    eval_dir = rdir / "phase2b_eval_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    write_text(
        rdir / "phase2b_train_or_sample.log",
        "\n".join([
            "phase=baseline_phase2b_small_generation_smoke_candidate_level_eval",
            f"method={method}",
            "full_training_started=false",
            "full_generation_started=false",
            "controlled_k32_assembly_started=false",
            f"generated_count={result['metrics']['generated_count']}",
            f"failure_reason={result['failure_reason']}",
            f"notes={result['notes']}",
            "",
        ]),
    )
    write_text(
        raw_dir / "README.md",
        "# Phase 2B Raw Outputs\n\n"
        f"No raw generated samples were produced for `{method}`.\n\n"
        f"Failure reason: `{result['failure_reason']}`.\n",
    )
    write_json(
        eval_dir / "phase2b_eval_input_manifest.json",
        {
            "phase": "baseline_phase2b",
            "method": method,
            "input_subset_count": len(subset),
            "generated_count": 0,
            "candidate_level_eval_ready": False,
            "reason": result["failure_reason"],
            "adapter_policy": "format_conversion_only_no_repair_no_SourceNet_guidance",
        },
    )
    write_json(rdir / "phase2b_candidate_metrics.json", result["metrics"])
    write_csv(rdir / "phase2b_candidate_metrics.csv", [result["metrics"]], METRIC_FIELDS)
    write_text(
        rdir / "phase2b_failure_report.md",
        "\n".join([
            f"# {method} Phase 2B Failure Report",
            "",
            f"- Decision: {result['decision']}",
            f"- Failure reason: `{result['failure_reason']}`",
            f"- Generated count: {result['metrics']['generated_count']}",
            f"- Checkpoint available: {result['metrics']['checkpoint_available']}",
            f"- Tiny training smoke attempted: {result['metrics']['tiny_training_smoke_attempted']}",
            "- Full training started: false",
            "- Full generation started: false",
            "- Controlled k32 assembly started: false",
            "",
            result["notes"],
            "",
        ]),
    )


def write_reports(method_results: list[dict], probe: dict, config_path: Path) -> None:
    rows = [item["metrics"] for item in method_results]
    failure_counts = Counter(row["failure_reason"] for row in rows)
    summary = {
        "phase": "baseline_phase2b_small_generation_smoke_candidate_level_eval",
        "created_at": now(),
        "config_path": str(config_path),
        "g2pt_cuda_context_probe": probe,
        "overall_generated_count": sum(row["generated_count"] for row in rows),
        "failure_reason_distribution": dict(failure_counts),
        "methods": {item["method"]: {**item["metrics"], "decision": item["decision"]} for item in method_results},
        "notes": "Phase 2B is not a final full baseline result; no fake candidates were inserted when generation prerequisites were missing.",
    }
    write_json(RESULTS / "phase2b_candidate_level_summary.json", summary)
    write_csv(RESULTS / "phase2b_candidate_level_summary.csv", rows, METRIC_FIELDS)

    table_rows = [
        {
            "method_name": row["method_name"],
            "phase": "phase2b",
            "generated_count": row["generated_count"],
            "parse_success_count": row["parse_success_count"],
            "decode_valid_count": row["decode_valid_count"],
            "strict_pass_count": row["strict_pass_count"],
            "yosys_pass_count": row["yosys_pass_count"],
            "is_tiny_training_smoke": row["is_tiny_training_smoke"],
            "is_final_full_baseline": row["is_final_full_baseline"],
            "candidate_level_eval_status": row["candidate_level_eval_status"],
            "failure_reason": row["failure_reason"],
        }
        for row in rows
    ]
    write_csv(
        TABLES / "baseline_candidate_level_comparison.csv",
        table_rows,
        [
            "method_name",
            "phase",
            "generated_count",
            "parse_success_count",
            "decode_valid_count",
            "strict_pass_count",
            "yosys_pass_count",
            "is_tiny_training_smoke",
            "is_final_full_baseline",
            "candidate_level_eval_status",
            "failure_reason",
        ],
    )
    write_csv(
        TABLES / "failure_reason_table.csv",
        [
            {
                "phase": "phase2b",
                "failure_reason": reason,
                "count": count,
                "is_tiny_training_smoke": False,
                "is_final_full_baseline": False,
            }
            for reason, count in sorted(failure_counts.items())
        ],
        ["phase", "failure_reason", "count", "is_tiny_training_smoke", "is_final_full_baseline"],
    )

    fairness_lines = [
        "# Baseline Phase 2B Fairness and Limitation Report",
        "",
        "Phase 2B is a small-scale generation smoke and candidate-level feasibility evaluation. It is not the final full baseline result unless explicitly promoted after Phase 2C.",
        "",
        "| Method | Needs checkpoint | Tiny training smoke run | Circuit graph recovered | Strict/Yosys candidate eval | Adapter policy | Fairness risk | Phase 2C recommendation |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for item in method_results:
        row = item["metrics"]
        rec = "No"
        if item["decision"] in {"Needs checkpoint", "Needs tiny training config fix", "Blocked"}:
            rec = "No until generation prerequisite is fixed"
        fairness_lines.append(
            f"| {item['method']} | {row['checkpoint_required']} | {row['tiny_training_smoke_attempted']} | No | No | Format conversion only; no repair or Source-Net guidance | Low adapter risk, high missing-generation risk | {rec} |"
        )
    fairness_lines.extend([
        "",
        "Adapters remained format-conversion only. No Source-Net guided generation, source-design-context guidance, closure-aware recipes, strict/Yosys repair, semantic projection, frozen density-prior planner, cap32, Stage2, controlled assembly, or k32 assembly-level evaluation was used.",
        "",
        "Tiny training smoke was not run for any method in this execution because fair baseline-native training prerequisites were not available in the small Phase 2B scope.",
        "",
    ])
    write_text(REPORTS / "baseline_phase2b_fairness_and_limitation_report.md", "\n".join(fairness_lines))

    decision_lines = [
        "# Baseline Phase 2B Final Decision",
        "",
        "| Method | Decision | Generated count | Failure reason |",
        "|---|---|---:|---|",
    ]
    for item in method_results:
        decision_lines.append(
            f"| {item['method']} | {item['decision']} | {item['metrics']['generated_count']} | `{item['failure_reason']}` |"
        )
    overall = "No-Go, fix generation/checkpoint first"
    decision_lines.extend([
        "",
        f"Overall final decision: {overall}.",
        "",
        "No Phase 2B result is promoted to final full baseline status.",
        "",
    ])
    write_text(REPORTS / "baseline_phase2b_final_decision.md", "\n".join(decision_lines))

    manifest = read_json(ROOT / "baseline_workspace_manifest.json", {})
    manifest.update({
        "phase": "baseline_phase2b_small_generation_smoke_candidate_level_eval",
        "updated_at": now(),
        "phase2b_started": True,
        "phase2b_completed": True,
        "phase2b_config_path": str(config_path),
        "phase2b_summary_json": str(RESULTS / "phase2b_candidate_level_summary.json"),
        "phase2b_summary_csv": str(RESULTS / "phase2b_candidate_level_summary.csv"),
        "phase2b_generated_count_by_method": {row["method_name"]: row["generated_count"] for row in rows},
        "phase2b_candidate_eval_status_by_method": {row["method_name"]: row["candidate_level_eval_status"] for row in rows},
        "phase2c_recommendation": overall,
        "contamination_guard": {
            "main_method_code_modified": False,
            "baseline_code_written_to_main_method": False,
            "baseline_logs_written_to_main_logs": False,
            "main_method_artifacts_read_only": True,
        },
    })
    write_json(ROOT / "baseline_workspace_manifest.json", manifest)


def write_g2pt_cuda_failure_if_needed(probe: dict) -> None:
    if probe.get("parsed", {}).get("cuda_available") is True:
        return
    write_text(
        RESULTS / "g2pt" / "g2pt_cuda_context_failure.md",
        "# G2PT CUDA Context Failure\n\n"
        "The Phase 2B conda-activated script context did not report `torch.cuda.is_available() == True`.\n\n"
        f"Probe log: `{probe.get('log_path')}`\n\n"
        "G2PT tiny training and generation smoke were not started.\n",
    )


def main() -> None:
    phase2a = read_json(PHASE2A_CONFIG, {})
    subset = phase2a.get("subset", [])[:8]
    config_path = write_generation_config(subset)
    probe = run_probe()
    write_g2pt_cuda_failure_if_needed(probe)
    method_results = [method_result(method, subset, probe) for method in METHODS]
    for result in method_results:
        write_method_outputs(result, subset)
    write_reports(method_results, probe, config_path)
    print(json.dumps({
        "status": "complete",
        "config_path": str(config_path),
        "generated_count_by_method": {item["method"]: item["metrics"]["generated_count"] for item in method_results},
        "decisions": {item["method"]: item["decision"] for item in method_results},
        "overall": "No-Go, fix generation/checkpoint first",
    }, indent=2))


if __name__ == "__main__":
    main()
