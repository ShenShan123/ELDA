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
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
CONFIGS = ROOT / "configs"
SCRIPTS = ROOT / "scripts"
SUBSET_CONFIG = CONFIGS / "baseline_phase2a_small_subset.json"

METHODS = ["autograph_native", "g2pt", "graphgpt"]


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


def run_gpu_triage() -> dict:
    proc = subprocess.run(
        ["bash", str(SCRIPTS / "probe_gpu_context_all.sh")],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    log_path = RESULTS / "g2pt" / "gpu_context_triage.log"
    text = log_path.read_text() if log_path.exists() else proc.stdout
    ordinary_ok = "ordinary_nvidia_smi_status=0" in text
    g2pt_ok = "g2pt_nvidia_smi_status=0" in text
    match = re.search(r"g2pt_torch_probe_json_begin\n(.*?)\ng2pt_torch_probe_json_end", text, re.S)
    torch_probe = {}
    if match:
        try:
            torch_probe = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            torch_probe = {"parse_error": repr(exc)}
    cuda_ok = torch_probe.get("torch_cuda_is_available") is True
    if not ordinary_ok and not g2pt_ok:
        status = "gpu_driver_or_nvml_unavailable"
        next_status = "Blocked: GPU context unavailable"
    elif ordinary_ok and not g2pt_ok:
        status = "g2pt_env_nvml_unavailable"
        next_status = "Blocked: GPU context unavailable"
    elif ordinary_ok and g2pt_ok and not cuda_ok:
        status = "torch_cuda_unavailable"
        next_status = "Blocked: GPU context unavailable"
    else:
        status = "gpu_context_available"
        next_status = "GPU context available"
    return {
        "returncode": proc.returncode,
        "log_path": str(log_path),
        "ordinary_nvidia_smi_ok": ordinary_ok,
        "g2pt_nvidia_smi_ok": g2pt_ok,
        "torch_probe": torch_probe,
        "gpu_context_status": status,
        "next_status": next_status,
    }


def discover_keywords(root: Path, patterns: list[str]) -> list[str]:
    matches = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.stat().st_size > 2_000_000:
            continue
        if any(part in {".git", "__pycache__", ".qoder"} for part in path.parts):
            continue
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            text = path.read_text(errors="ignore")
        except Exception:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            lower = line.lower()
            if any(p in lower for p in patterns):
                rel = path.relative_to(root)
                matches.append(f"{rel}:{lineno}: {line.strip()[:220]}")
                break
        if len(matches) >= 60:
            break
    return matches


def checkpoint_files(root: Path, include_pt: bool = True) -> list[str]:
    patterns = ["*.ckpt", "*ckpt*", "*.pth", "*.bin"]
    if include_pt:
        patterns.append("*.pt")
    found: set[str] = set()
    for pattern in patterns:
        for path in root.rglob(pattern):
            if path.is_file() and ".git" not in path.parts:
                if "datasets/" in str(path) and path.suffix == ".pt":
                    continue
                found.add(str(path))
    return sorted(found)


def auto_graph_recovery(subset: list[dict]) -> dict:
    out = RESULTS / "autograph_native"
    raw = out / "phase2b1_raw_outputs"
    raw.mkdir(parents=True, exist_ok=True)
    tiny_config = {
        "phase": "baseline_phase2b1_autograph_tiny_training_config_adapter",
        "created_at": now(),
        "policy": {
            "full_training_enabled": False,
            "full_generation_enabled": False,
            "controlled_k32_assembly_enabled": False,
            "assembly_level_eval_enabled": False,
            "source_net_guidance_enabled": False,
            "strict_yosys_repair_enabled": False,
            "is_tiny_training_smoke": True,
            "is_final_full_baseline": False,
        },
        "limits": {
            "max_input_graphs": min(len(subset), 8),
            "max_epochs": 2,
            "max_steps": 20,
            "generated_samples": 8,
        },
        "blocked_reason": "AutoGraph official datamodule accepts built-in benchmark dataset names only; no fair circuit-subset datamodule is available without adding baseline code beyond a tiny config adapter.",
    }
    yaml = "\n".join([
        "phase: baseline_phase2b1_autograph_tiny_training_config_adapter",
        "is_tiny_training_smoke: true",
        "is_final_full_baseline: false",
        "max_input_graphs: 8",
        "max_epochs: 2",
        "max_steps: 20",
        "generated_samples: 8",
        "full_training_enabled: false",
        "full_generation_enabled: false",
        "controlled_k32_assembly_enabled: false",
        "assembly_level_eval_enabled: false",
        "source_net_guidance_enabled: false",
        "strict_yosys_repair_enabled: false",
        "blocked_reason: official datamodule has no circuit-subset loader",
        "",
    ])
    write_text(out / "phase2b1_tiny_config.yaml", yaml)
    write_text(
        out / "phase2b1_train.log",
        "phase=baseline_phase2b1_autograph_tiny_training_recovery\n"
        "tiny_training_smoke_run=false\n"
        "generated_count=0\n"
        "reason=official_datamodule_lacks_circuit_subset_loader\n"
        "full_training_started=false\n"
        "controlled_k32_assembly_started=false\n",
    )
    write_text(raw / "README.md", "# Phase 2B.1 AutoGraph Raw Outputs\n\nNo generated samples were produced.\n")
    report = {
        "method": "autograph_native",
        "phase": "baseline_phase2b1_generation_blocker_recovery",
        "tiny_config_ready": False,
        "tiny_training_smoke_run": False,
        "generated_count": 0,
        "candidate_eval_ready": False,
        "next_status": "Needs tiny training config fix",
        "failure_reason": "official_datamodule_lacks_circuit_subset_loader",
        "tiny_config_path": str(out / "phase2b1_tiny_config.yaml"),
        "notes": tiny_config["blocked_reason"],
    }
    write_json(out / "phase2b1_generation_report.json", report)
    write_text(
        out / "phase2b1_failure_report.md",
        "# AutoGraph Phase 2B.1 Failure Report\n\n"
        "- Tiny config ready: false\n"
        "- Tiny training smoke run: false\n"
        "- Generated count: 0\n"
        "- Failure reason: `official_datamodule_lacks_circuit_subset_loader`\n\n"
        "The official AutoGraph baseline code exposes built-in benchmark datamodules, not a direct circuit-subset loader for the Phase 2A graph paths. Running a built-in synthetic benchmark would not be a fair circuit baseline sample.\n",
    )
    metrics = {
        "method_name": "autograph_native",
        "phase": "phase2b1",
        "generated_count": 0,
        "candidate_eval_ready": False,
        "parse_success_count": 0,
        "decode_valid_count": 0,
        "strict_pass_count": 0,
        "yosys_pass_count": 0,
        "is_tiny_training_smoke": False,
        "is_final_full_baseline": False,
        "candidate_level_eval_status": "not_run_tiny_config_blocked",
        "failure_reason": "official_datamodule_lacks_circuit_subset_loader",
    }
    write_json(out / "phase2b1_candidate_metrics.json", metrics)
    write_csv(out / "phase2b1_candidate_metrics.csv", [metrics], list(metrics.keys()))
    return report


def graphgpt_recovery() -> dict:
    out = RESULTS / "graphgpt"
    root = ROOT / "graphgpt"
    checkpoints = checkpoint_files(root)
    matches = discover_keywords(root, ["checkpoint", "pretrained", "pre-trained", "check-point", "modelscope", "sample", "generate", "inference", "train"])
    readme_evidence = []
    readme = root / "README.md"
    if readme.exists():
        for lineno, line in enumerate(readme.read_text(errors="ignore").splitlines(), 1):
            lower = line.lower()
            if any(term in lower for term in ["checkpoint", "check-point", "pre-trained", "modelscope"]):
                readme_evidence.append(f"README.md:{lineno}: {line.strip()[:220]}")
    evidence = readme_evidence + [m for m in matches if m not in readme_evidence]
    has_remote_ckpt = any("modelscope" in line.lower() or "check-point" in line.lower() or "checkpoint" in line.lower() for line in evidence)
    if checkpoints:
        next_status = "Ready for checkpoint sampling smoke"
        checkpoint_status = "local_checkpoint_available"
        tiny_status = "not_needed"
    elif has_remote_ckpt:
        next_status = "Ready for checkpoint sampling smoke"
        checkpoint_status = "remote_checkpoint_documented_not_downloaded"
        tiny_status = "not_prepared_checkpoint_preferred"
    else:
        next_status = "Blocked: no checkpoint and training interface unclear"
        checkpoint_status = "not_found"
        tiny_status = "training_interface_unclear"
    write_text(
        out / "phase2b1_checkpoint_discovery.md",
        "# GraphGPT Phase 2B.1 Checkpoint Discovery\n\n"
        f"- Local checkpoints found: {len(checkpoints)}\n"
        f"- Checkpoint status: `{checkpoint_status}`\n"
        f"- Next status: {next_status}\n\n"
        "## Evidence\n\n"
        + "\n".join(f"- `{line}`" for line in evidence[:30])
        + "\n",
    )
    plan = {
        "method": "graphgpt",
        "phase": "baseline_phase2b1_generation_blocker_recovery",
        "checkpoint_status": checkpoint_status,
        "local_checkpoints": checkpoints,
        "tiny_config_status": tiny_status,
        "next_status": next_status,
        "full_training_started": False,
        "full_generation_started": False,
        "controlled_assembly_started": False,
    }
    write_json(out / "phase2b1_generation_recovery_plan.json", plan)
    return plan


def g2pt_recovery(gpu: dict) -> dict:
    out = RESULTS / "g2pt"
    root = ROOT / "g2pt"
    if gpu["gpu_context_status"] != "gpu_context_available":
        checkpoint_status = "skipped_gpu_context_unavailable"
        tiny_status = "skipped_gpu_context_unavailable"
        next_status = "Blocked: GPU context unavailable"
        evidence = ["Checkpoint discovery was not continued because GPU context did not recover."]
    else:
        checkpoints = checkpoint_files(root, include_pt=False)
        matches = discover_keywords(root, ["checkpoint", "pretrained", "sample", "generate", "inference", "train", "huggingface"])
        has_remote_ckpt = any("huggingface" in line.lower() or "xchen16/g2pt" in line.lower() for line in matches)
        checkpoint_status = "local_checkpoint_available" if checkpoints else ("remote_checkpoint_documented_not_downloaded" if has_remote_ckpt else "not_found")
        tiny_status = "not_prepared_checkpoint_preferred" if has_remote_ckpt else "needs_tiny_training_config"
        next_status = "Ready for checkpoint sampling smoke" if has_remote_ckpt or checkpoints else "Needs tiny training config"
        evidence = matches[:30]
    write_text(
        out / "phase2b1_checkpoint_discovery.md",
        "# G2PT Phase 2B.1 Checkpoint Discovery\n\n"
        f"- GPU context status: `{gpu['gpu_context_status']}`\n"
        f"- Checkpoint status: `{checkpoint_status}`\n"
        f"- Tiny config status: `{tiny_status}`\n"
        f"- Next status: {next_status}\n\n"
        "## Evidence\n\n"
        + "\n".join(f"- `{line}`" for line in evidence)
        + "\n",
    )
    plan = {
        "method": "g2pt",
        "phase": "baseline_phase2b1_generation_blocker_recovery",
        "gpu_context_status": gpu["gpu_context_status"],
        "gpu_triage_log": gpu["log_path"],
        "checkpoint_status": checkpoint_status,
        "tiny_config_status": tiny_status,
        "next_status": next_status,
        "full_training_started": False,
        "full_generation_started": False,
        "controlled_assembly_started": False,
    }
    write_json(out / "phase2b1_generation_recovery_plan.json", plan)
    return plan


def update_tables(auto: dict, graphgpt: dict, g2pt: dict) -> None:
    rows = [
        {
            "method_name": "autograph_native",
            "phase": "phase2b1",
            "generated_count": auto["generated_count"],
            "parse_success_count": 0,
            "decode_valid_count": 0,
            "strict_pass_count": 0,
            "yosys_pass_count": 0,
            "is_tiny_training_smoke": auto["tiny_training_smoke_run"],
            "is_final_full_baseline": False,
            "candidate_level_eval_status": "not_run_tiny_config_blocked",
            "failure_reason": auto["failure_reason"],
        },
        {
            "method_name": "g2pt",
            "phase": "phase2b1",
            "generated_count": 0,
            "parse_success_count": 0,
            "decode_valid_count": 0,
            "strict_pass_count": 0,
            "yosys_pass_count": 0,
            "is_tiny_training_smoke": False,
            "is_final_full_baseline": False,
            "candidate_level_eval_status": "blocked_gpu_context",
            "failure_reason": g2pt["gpu_context_status"],
        },
        {
            "method_name": "graphgpt",
            "phase": "phase2b1",
            "generated_count": 0,
            "parse_success_count": 0,
            "decode_valid_count": 0,
            "strict_pass_count": 0,
            "yosys_pass_count": 0,
            "is_tiny_training_smoke": False,
            "is_final_full_baseline": False,
            "candidate_level_eval_status": "checkpoint_discovery_only",
            "failure_reason": graphgpt["checkpoint_status"],
        },
    ]
    fields = list(rows[0].keys())
    write_csv(TABLES / "baseline_candidate_level_comparison.csv", rows, fields)
    counts = Counter(row["failure_reason"] for row in rows)
    write_csv(
        TABLES / "failure_reason_table.csv",
        [
            {
                "phase": "phase2b1",
                "failure_reason": reason,
                "count": count,
                "is_tiny_training_smoke": False,
                "is_final_full_baseline": False,
            }
            for reason, count in sorted(counts.items())
        ],
        ["phase", "failure_reason", "count", "is_tiny_training_smoke", "is_final_full_baseline"],
    )


def write_reports(gpu: dict, auto: dict, graphgpt: dict, g2pt: dict) -> str:
    if auto["generated_count"] > 0:
        overall = "Go to Phase 2B retry"
    elif graphgpt["next_status"] == "Ready for checkpoint sampling smoke":
        overall = "Partial Go to Phase 2B retry"
    else:
        overall = "No-Go, blockers remain"
    summary = [
        "# Baseline Phase 2B.1 Recovery Summary",
        "",
        "## autograph_native",
        f"- tiny_config_ready: {auto['tiny_config_ready']}",
        f"- tiny_training_smoke_run: {auto['tiny_training_smoke_run']}",
        f"- generated_count: {auto['generated_count']}",
        f"- candidate_eval_ready: {auto['candidate_eval_ready']}",
        f"- next_status: {auto['next_status']}",
        "",
        "## g2pt",
        f"- gpu_context_status: {g2pt['gpu_context_status']}",
        f"- checkpoint_status: {g2pt['checkpoint_status']}",
        f"- tiny_config_status: {g2pt['tiny_config_status']}",
        f"- next_status: {g2pt['next_status']}",
        "",
        "## graphgpt",
        f"- checkpoint_status: {graphgpt['checkpoint_status']}",
        f"- tiny_config_status: {graphgpt['tiny_config_status']}",
        f"- next_status: {graphgpt['next_status']}",
        "",
        f"Overall final decision: {overall}.",
        "",
    ]
    write_text(REPORTS / "baseline_phase2b1_recovery_summary.md", "\n".join(summary))
    decision = [
        "# Baseline Phase 2B.1 Final Decision",
        "",
        "| Method | Next status | Generated count | Key blocker |",
        "|---|---|---:|---|",
        f"| autograph_native | {auto['next_status']} | {auto['generated_count']} | `{auto['failure_reason']}` |",
        f"| g2pt | {g2pt['next_status']} | 0 | `{g2pt['gpu_context_status']}` |",
        f"| graphgpt | {graphgpt['next_status']} | 0 | `{graphgpt['checkpoint_status']}` |",
        "",
        f"Overall final decision: {overall}.",
        "",
        "No full training, full generation, controlled k32 assembly, assembly-level evaluation, or downstream utility was run.",
        "",
    ]
    write_text(REPORTS / "baseline_phase2b1_final_decision.md", "\n".join(decision))
    return overall


def update_manifest(overall: str, gpu: dict, auto: dict, graphgpt: dict, g2pt: dict) -> None:
    manifest = read_json(ROOT / "baseline_workspace_manifest.json", {})
    manifest.update({
        "phase": "baseline_phase2b1_generation_blocker_recovery",
        "updated_at": now(),
        "phase2b1_started": True,
        "phase2b1_completed": True,
        "phase2b1_gpu_context_status": gpu["gpu_context_status"],
        "phase2b1_generated_count_by_method": {
            "autograph_native": auto["generated_count"],
            "g2pt": 0,
            "graphgpt": 0,
        },
        "phase2b1_next_status_by_method": {
            "autograph_native": auto["next_status"],
            "g2pt": g2pt["next_status"],
            "graphgpt": graphgpt["next_status"],
        },
        "phase2b_retry_recommendation": overall,
        "contamination_guard": {
            "main_method_code_modified": False,
            "baseline_code_written_to_main_method": False,
            "baseline_logs_written_to_main_logs": False,
            "main_method_artifacts_read_only": True,
        },
    })
    write_json(ROOT / "baseline_workspace_manifest.json", manifest)


def main() -> None:
    subset = read_json(SUBSET_CONFIG, {}).get("subset", [])[:8]
    gpu = run_gpu_triage()
    auto = auto_graph_recovery(subset)
    graphgpt = graphgpt_recovery()
    g2pt = g2pt_recovery(gpu)
    update_tables(auto, graphgpt, g2pt)
    overall = write_reports(gpu, auto, graphgpt, g2pt)
    update_manifest(overall, gpu, auto, graphgpt, g2pt)
    print(json.dumps({
        "status": "complete",
        "gpu_context_status": gpu["gpu_context_status"],
        "generated_count_by_method": {
            "autograph_native": auto["generated_count"],
            "g2pt": 0,
            "graphgpt": 0,
        },
        "next_status_by_method": {
            "autograph_native": auto["next_status"],
            "g2pt": g2pt["next_status"],
            "graphgpt": graphgpt["next_status"],
        },
        "overall": overall,
    }, indent=2))


if __name__ == "__main__":
    main()
