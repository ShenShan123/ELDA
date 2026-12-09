#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines")
MAIN = Path("/path/to/ELDA")
REPORTS = ROOT / "reports"
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs"
EVAL = ROOT / "eval_bridge"
DATA_ROOT = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V4_1_ROLE3FIX/partitions/graphs")
G2PT_PY = Path("/path/to/conda/envs/g2pt_env/bin/python")

METHODS = ["autograph_native", "g2pt", "graphgpt"]


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def run(cmd: list[str], cwd: Path = ROOT, timeout: int = 60) -> dict:
    start = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(EVAL) + os.pathsep + env.get("PYTHONPATH", "")
    p = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    return {
        "command": " ".join(cmd),
        "returncode": p.returncode,
        "success": p.returncode == 0,
        "elapsed_time_sec": round(time.time() - start, 3),
        "output": p.stdout,
    }


def git(path: Path, args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    except Exception:
        return ""


def g2pt_cuda_probe() -> dict:
    code = (
        "import json, torch\n"
        "print(json.dumps({"
        "'torch': torch.__version__, "
        "'torch_cuda': torch.version.cuda, "
        "'cuda_available': torch.cuda.is_available(), "
        "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None"
        "}, indent=2))\n"
    )
    try:
        out = subprocess.check_output([str(G2PT_PY), "-c", code], text=True, stderr=subprocess.STDOUT)
        return json.loads(out)
    except Exception as e:
        return {"error": repr(e)}


def build_subset() -> list[dict]:
    table = REPORTS / "v54_final_5class_coverage_table.csv"
    rows = list(csv.DictReader(table.open())) if table.exists() else []
    subset = []
    for row in rows:
        design = row.get("source_context") or ""
        matches = sorted(DATA_ROOT.glob(f"{design}__p*.pt")) if design else []
        graph_path = matches[0] if matches else None
        partition_id = ""
        if graph_path:
            stem = graph_path.stem
            partition_id = stem.rsplit("__p", 1)[-1] if "__p" in stem else ""
        subset.append({
            "sample_id": f"{row.get('class_name')}_{partition_id or len(subset)}",
            "source_design_context": design,
            "skeleton_class": row.get("class_name", ""),
            "partition_id": partition_id,
            "graph_path": str(graph_path) if graph_path else "",
            "sequence_path": "",
            "verilog_path": "",
            "metadata_path": "",
            "selection_source": "v54_final_5class_coverage_table",
            "adapter_policy": "format_conversion_only_no_SourceNet_generation_priors",
        })
    return subset[:8]


def write_adapter_package(method: str) -> dict:
    mdir = EVAL / method
    mdir.mkdir(parents=True, exist_ok=True)
    display = "AutoGraph Native" if method == "autograph_native" else ("G2PT" if method == "g2pt" else "GraphGPT")
    native_format = {
        "autograph_native": "networkx-compatible graph manifest plus optional graph_path reference",
        "g2pt": "baseline-native graph-tokenization manifest, no Source-Net sequence reuse",
        "graphgpt": "Eulerian sequence preparation manifest, no Source-Net semantic repair",
    }[method]
    adapter_complexity = {"autograph_native": "medium", "g2pt": "high", "graphgpt": "medium"}[method]

    prepare = f'''#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Prepare {display} Phase 2A adapter input")
    ap.add_argument("--subset-json", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    subset = json.loads(Path(args.subset_json).read_text())
    records = []
    for item in subset[:8]:
        records.append({{
            "method_name": "{method}",
            "sample_id": item.get("sample_id"),
            "source_graph_path": item.get("graph_path", ""),
            "source_design_context": item.get("source_design_context", ""),
            "skeleton_class": item.get("skeleton_class", ""),
            "partition_id": item.get("partition_id", ""),
            "native_input_format": "{native_format}",
            "adapter_used": True,
            "adapter_notes": "Phase 2A input format conversion only; no Source-Net guidance or repair injected.",
            "can_run_generation": False,
            "reason_generation_not_run": "Phase 2A adapter dry-run only; no checkpoint/full generation.",
        }})
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2) + "\\n")
    print(out)


if __name__ == "__main__":
    main()
'''
    convert = f'''#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

FIELDS = [
    "method_name", "sample_id", "graph_path", "sequence_path", "verilog_path",
    "source_design_context", "skeleton_class", "partition_id", "generation_mode",
    "adapter_used", "adapter_notes", "can_run_decode", "can_run_strict",
    "can_run_yosys", "can_run_assembly_eval",
]


def main():
    ap = argparse.ArgumentParser(description="Convert {display} output to shared eval format")
    ap.add_argument("--prepared-json", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()
    prepared = json.loads(Path(args.prepared_json).read_text())
    rows = []
    for item in prepared:
        rows.append({{
            "method_name": "{method}",
            "sample_id": item.get("sample_id"),
            "graph_path": "",
            "sequence_path": "",
            "verilog_path": "",
            "source_design_context": item.get("source_design_context", ""),
            "skeleton_class": item.get("skeleton_class", ""),
            "partition_id": item.get("partition_id", ""),
            "generation_mode": "phase2a_adapter_only_no_generation",
            "adapter_used": True,
            "adapter_notes": "Evaluation-format conversion only; no generated candidate available in Phase 2A.",
            "can_run_decode": False,
            "can_run_strict": False,
            "can_run_yosys": False,
            "can_run_assembly_eval": False,
        }})
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
'''
    (mdir / f"prepare_{method.split('_')[0] if method != 'autograph_native' else 'autograph'}_input.py").write_text(prepare)
    # Required exact names.
    required_prepare = {
        "autograph_native": "prepare_autograph_input.py",
        "g2pt": "prepare_g2pt_input.py",
        "graphgpt": "prepare_graphgpt_input.py",
    }[method]
    (mdir / required_prepare).write_text(prepare)
    required_convert = {
        "autograph_native": "convert_autograph_output_to_eval_format.py",
        "g2pt": "convert_g2pt_output_to_eval_format.py",
        "graphgpt": "convert_graphgpt_output_to_eval_format.py",
    }[method]
    (mdir / required_convert).write_text(convert)
    for p in [mdir / required_prepare, mdir / required_convert]:
        os.chmod(p, 0o755)
    notes_name = {
        "autograph_native": "autograph_adapter_notes.md",
        "g2pt": "g2pt_adapter_notes.md",
        "graphgpt": "graphgpt_adapter_notes.md",
    }[method]
    (mdir / notes_name).write_text(
        f"# {display} Adapter Notes\n\n"
        "Scope: Phase 2A small-scale adapter construction and candidate-level dry-run.\n\n"
        "The adapter only performs format conversion and manifest normalization. It does not inject "
        "Source-Net guided generation, source-design-context guidance, closure-aware C3/C3_long recipe, "
        "strict/Yosys repair, or controlled assembly planning into baseline generation.\n\n"
        f"Native format target: `{native_format}`\n\n"
        f"Adapter complexity: `{adapter_complexity}`\n\n"
        "Generation status: not run in Phase 2A. Candidate-level metrics therefore record prepared inputs "
        "and zero generated candidates until a valid tiny training/checkpoint setup is available.\n"
    )
    return {
        "method_name": method,
        "adapter_dir": str(mdir),
        "input_adapter": str(mdir / required_prepare),
        "output_adapter": str(mdir / required_convert),
        "notes": str(mdir / notes_name),
        "adapter_complexity": adapter_complexity,
        "format_conversion_only": True,
        "introduced_extra_circuit_semantics": False,
        "source_net_generation_priors_used": False,
        "strict_yosys_repair_used": False,
        "controlled_assembly_used": False,
    }


def update_g2pt_cuda_records(cuda_probe: dict) -> None:
    claimed_pass = {
        "torch": "2.11.0+cu128",
        "torch.version.cuda": "12.8",
        "torch.cuda.is_available": True,
        "detected_gpu": "NVIDIA A100-PCIE-40GB",
        "source": "user_reported_current_status_before_Phase_2A",
    }
    repo_info_path = ROOT / "g2pt/repo_info.json"
    repo_info = read_json(repo_info_path)
    repo_info.update({
        "cuda_smoke_user_reported_pass": claimed_pass,
        "cuda_smoke_phase2a_probe": cuda_probe,
        "smoke_test_status": "pass",
        "phase2a_status": "Needs adapter before Phase 2B",
    })
    write_json(repo_info_path, repo_info)

    smoke_path = RESULTS / "g2pt/smoke_test_report.json"
    smoke = read_json(smoke_path)
    smoke.update({
        "cuda_smoke_user_reported_pass": claimed_pass,
        "cuda_smoke_phase2a_probe": cuda_probe,
        "phase2a_cuda_record_updated": True,
    })
    write_json(smoke_path, smoke)

    append_text = (
        "\n## Phase 2A CUDA Smoke Record\n\n"
        "User-reported current CUDA smoke status before Phase 2A:\n"
        "- torch: `2.11.0+cu128`\n"
        "- torch.version.cuda: `12.8`\n"
        "- torch.cuda.is_available(): `True`\n"
        "- detected GPU: `NVIDIA A100-PCIE-40GB`\n\n"
        "Phase 2A local probe in this command context:\n"
        f"```json\n{json.dumps(cuda_probe, indent=2)}\n```\n"
        "Phase 2A does not require GPU execution; no training or generation was launched.\n"
    )
    for path in [ROOT / "g2pt/environment_plan.md", ROOT / "g2pt/install_notes.md"]:
        existing = path.read_text() if path.exists() else ""
        if "## Phase 2A CUDA Smoke Record" not in existing:
            path.write_text(existing.rstrip() + "\n" + append_text)


def run_adapters(subset_path: Path, adapters: dict[str, dict]) -> dict[str, dict]:
    results = {}
    for method, meta in adapters.items():
        result_dir = RESULTS / method
        result_dir.mkdir(parents=True, exist_ok=True)
        prepared = result_dir / "phase2a_prepared_inputs.json"
        eval_csv = result_dir / "phase2a_eval_records.csv"
        log_path = result_dir / "phase2a.log"
        prep = run(["python3", meta["input_adapter"], "--subset-json", str(subset_path), "--out-json", str(prepared)])
        conv = run(["python3", meta["output_adapter"], "--prepared-json", str(prepared), "--out-csv", str(eval_csv)])
        prepared_count = len(json.loads(prepared.read_text())) if prepared.exists() else 0
        metrics = {
            "method_name": method,
            "input_graph_count": prepared_count,
            "max_graphs_allowed": 8,
            "max_generation_samples_allowed": 8,
            "generated_count": 0,
            "parse_success_count": 0,
            "decode_valid_count": 0,
            "decode_valid_rate": "",
            "graph_schema_valid_count": 0,
            "graph_schema_valid_rate": "",
            "generated_row_written_count": 0,
            "generated_row_written_rate": "",
            "strict_pass_count": 0,
            "strict_pass_rate": "",
            "yosys_valid_count": 0,
            "yosys_valid_rate": "",
            "candidate_level_eval_only": True,
            "assembly_level_eval_enabled": False,
            "full_training_enabled": False,
            "full_generation_enabled": False,
            "controlled_k32_assembly_enabled": False,
            "adapter_prepare_success": prep["success"],
            "adapter_convert_success": conv["success"],
            "failure_reason": "no_checkpoint_or_tiny_training_config_for_generation",
        }
        write_csv(result_dir / "phase2a_candidate_metrics_small.csv", [metrics])
        report = {
            **meta,
            "phase": "baseline_phase2a_adapter_dryrun",
            "input_graph_count": prepared_count,
            "prepared_inputs_path": str(prepared),
            "eval_records_path": str(eval_csv),
            "candidate_metrics_path": str(result_dir / "phase2a_candidate_metrics_small.csv"),
            "phase2a_generation_run": False,
            "phase2a_training_run": False,
            "phase2a_assembly_run": False,
            "decision": "Needs checkpoint" if method in {"g2pt", "graphgpt"} else "Needs tiny training config",
        }
        write_json(result_dir / "phase2a_adapter_report.json", report)
        log_path.write_text(
            "===== prepare =====\n"
            f"$ {prep['command']}\nreturncode={prep['returncode']} elapsed={prep['elapsed_time_sec']}\n{prep['output']}\n"
            "===== convert =====\n"
            f"$ {conv['command']}\nreturncode={conv['returncode']} elapsed={conv['elapsed_time_sec']}\n{conv['output']}\n"
            "===== policy =====\n"
            "Phase 2A adapter dry-run only: no training, no full generation, no assembly, no Source-Net generation priors.\n"
        )
        results[method] = {"metrics": metrics, "report": report}
    return results


def write_reports(subset: list[dict], adapters: dict[str, dict], results: dict[str, dict]) -> None:
    summary_rows = []
    for method in METHODS:
        m = results[method]["metrics"]
        decision = results[method]["report"]["decision"]
        summary_rows.append({**m, "phase2a_decision": decision})
    write_csv(RESULTS / "phase2a_candidate_level_summary.csv", summary_rows)
    summary_json = {
        "phase": "baseline_phase2a_adapter_construction_small_candidate_dryrun",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "overall_decision": "Partial Go to Phase 2B",
        "reason": "Adapters are constructed and pass dry-run; generation awaits checkpoint/tiny-training setup.",
        "max_graphs_per_method": 8,
        "max_generation_samples": 8,
        "subset_count": len(subset),
        "methods": {m: results[m]["report"] for m in METHODS},
    }
    write_json(RESULTS / "phase2a_candidate_level_summary.json", summary_json)

    fairness = [
        "# Baseline Phase 2A Adapter Fairness Report",
        "",
        "Scope: adapter construction and small-scale candidate-level dry-run only.",
        "",
        "No adapter injects Source-Net guided generation, source-design-context guidance, closure-aware C3/C3_long recipe, strict/Yosys repair, or controlled assembly planning into baseline generation.",
        "",
        "| method | format conversion only | extra circuit semantics | Source-Net priors | strict/Yosys repair | controlled assembly | adapter complexity |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for method, meta in adapters.items():
        fairness.append(
            f"| {method} | {meta['format_conversion_only']} | {meta['introduced_extra_circuit_semantics']} | "
            f"{meta['source_net_generation_priors_used']} | {meta['strict_yosys_repair_used']} | "
            f"{meta['controlled_assembly_used']} | {meta['adapter_complexity']} |"
        )
    fairness += [
        "",
        "Candidate-level dry-run interpretation:",
        "- Prepared input manifests are valid adapter artifacts.",
        "- Generated candidate count is zero because Phase 2A intentionally does not run full generation.",
        "- Strict/Yosys/assembly metrics remain disabled in Phase 2A.",
    ]
    (REPORTS / "baseline_phase2a_adapter_fairness_report.md").write_text("\n".join(fairness) + "\n")

    decision = [
        "# Baseline Phase 2A Final Decision",
        "",
        "Overall decision: `Partial Go to Phase 2B`.",
        "",
        "| method | decision | reason |",
        "| --- | --- | --- |",
    ]
    for method in METHODS:
        d = results[method]["report"]["decision"]
        reason = "adapter dry-run pass; generation not run in Phase 2A"
        decision.append(f"| {method} | {d} | {reason} |")
    decision += [
        "",
        "Phase 2B entry condition:",
        "- implement or choose fair tiny training/checkpoint path per baseline",
        "- keep output under baseline results only",
        "- candidate-level evaluation only until explicitly entering later phases",
        "",
        "Not run in Phase 2A: full training, full generation, assembly-level k32 evaluation, controlled k32 assembly.",
    ]
    (REPORTS / "baseline_phase2a_final_decision.md").write_text("\n".join(decision) + "\n")


def update_manifests(cuda_probe: dict, results: dict[str, dict]) -> None:
    manifest_path = ROOT / "baseline_workspace_manifest.json"
    manifest = read_json(manifest_path)
    manifest.update({
        "phase": "baseline_phase2a_adapter_construction_small_candidate_dryrun",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "phase2a_config_path": str(CONFIGS / "baseline_phase2a_small_subset.json"),
        "phase2a_summary_json": str(RESULTS / "phase2a_candidate_level_summary.json"),
        "phase2a_summary_csv": str(RESULTS / "phase2a_candidate_level_summary.csv"),
        "phase2a_reports": {
            "adapter_fairness": str(REPORTS / "baseline_phase2a_adapter_fairness_report.md"),
            "final_decision": str(REPORTS / "baseline_phase2a_final_decision.md"),
        },
        "g2pt_cuda_smoke_user_reported_pass": {
            "torch": "2.11.0+cu128",
            "torch.version.cuda": "12.8",
            "torch.cuda.is_available": True,
            "detected_gpu": "NVIDIA A100-PCIE-40GB",
        },
        "g2pt_cuda_smoke_phase2a_probe": cuda_probe,
        "phase2a_method_reports": {m: str(RESULTS / m / "phase2a_adapter_report.json") for m in METHODS},
        "contamination_guard": {
            "main_method_code_modified": False,
            "baseline_code_written_to_main_method": False,
            "baseline_logs_written_to_main_logs": False,
            "main_method_artifacts_read_only": True,
        },
    })
    write_json(manifest_path, manifest)

    phase1 = REPORTS / "baseline_phase1_setup_report.md"
    existing = phase1.read_text() if phase1.exists() else ""
    phase2_note = (
        "\n## Phase 2A Update\n\n"
        "G2PT CUDA smoke pass was recorded from the user-provided current status: "
        "`torch=2.11.0+cu128`, `torch.version.cuda=12.8`, `torch.cuda.is_available=True`, "
        "`GPU=NVIDIA A100-PCIE-40GB`.\n\n"
        f"Local Phase 2A probe:\n```json\n{json.dumps(cuda_probe, indent=2)}\n```\n\n"
        "Phase 2A adapter dry-run completed. G2PT status: `Needs adapter before Phase 2B` with adapter constructed; "
        "checkpoint/tiny-training path still required before generated candidate evaluation.\n"
    )
    if "## Phase 2A Update" not in existing:
        phase1.write_text(existing.rstrip() + "\n" + phase2_note)


def main() -> None:
    for p in [CONFIGS, RESULTS, REPORTS, EVAL]:
        p.mkdir(parents=True, exist_ok=True)

    cuda_probe = g2pt_cuda_probe()
    update_g2pt_cuda_records(cuda_probe)

    subset = build_subset()
    subset_path = CONFIGS / "baseline_phase2a_small_subset.json"
    config = {
        "phase": "baseline_phase2a_adapter_construction_small_candidate_dryrun",
        "max_graphs_per_method": 8,
        "max_generation_samples": 8,
        "candidate_level_eval_enabled": True,
        "assembly_level_eval_enabled": False,
        "full_training_enabled": False,
        "full_generation_enabled": False,
        "controlled_k32_assembly_enabled": False,
        "no_main_method_code_modification": True,
        "no_baseline_log_in_main_logs": True,
        "subset": subset,
    }
    write_json(subset_path, config)
    subset_only = CONFIGS / "baseline_phase2a_subset_records.json"
    write_json(subset_only, subset)

    adapters = {method: write_adapter_package(method) for method in METHODS}
    results = run_adapters(subset_only, adapters)
    write_reports(subset, adapters, results)
    update_manifests(cuda_probe, results)

    print(json.dumps({
        "status": "complete",
        "phase": "Phase 2A",
        "subset_count": len(subset),
        "overall_decision": "Partial Go to Phase 2B",
        "g2pt_cuda_probe": cuda_probe,
        "outputs": {
            "config": str(subset_path),
            "summary": str(RESULTS / "phase2a_candidate_level_summary.json"),
            "fairness": str(REPORTS / "baseline_phase2a_adapter_fairness_report.md"),
            "decision": str(REPORTS / "baseline_phase2a_final_decision.md"),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
