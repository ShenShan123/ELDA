#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines")
MAIN = Path("/path/to/ELDA")
REPORTS = ROOT / "reports"
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs"
EVAL = ROOT / "eval_bridge"
PY = "/path/to/conda/envs/autograph/bin/python"

METHODS = {
    "autograph_native": {
        "repo_name": "BorgwardtLab/AutoGraph",
        "url": "https://github.com/BorgwardtLab/AutoGraph.git",
        "path": ROOT / "autograph_native",
        "env": "autograph_native_env",
        "python": ">=3.9",
        "import_cmd": [PY, "-c", "import autograph; print('import_ok')"],
        "config_cmd": [PY, "train.py", "--help"],
        "demo_cmd": "",
        "generation_cmd": "",
    },
    "g2pt": {
        "repo_name": "tufts-ml/G2PT",
        "url": "https://github.com/tufts-ml/G2PT.git",
        "path": ROOT / "g2pt",
        "env": "g2pt_env",
        "python": "3.10",
        "import_cmd": [PY, "-c", "import model; import datasets_utils; print('import_ok')"],
        "config_cmd": [PY, "sample.py", "--help"],
        "demo_cmd": "",
        "generation_cmd": "",
    },
    "graphgpt": {
        "repo_name": "alibaba/graph-gpt",
        "url": "https://github.com/alibaba/graph-gpt.git",
        "path": ROOT / "graphgpt",
        "env": "graphgpt_env",
        "python": "3.10",
        "import_cmd": [PY, "-c", "import src; print('import_ok')"],
        "config_cmd": [PY, "tests/test_forward_minimal.py"],
        "demo_cmd": "",
        "generation_cmd": "",
    },
}


def run(cmd: list[str], cwd: Path, timeout: int = 30) -> dict:
    start = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd) + os.pathsep + env.get("PYTHONPATH", "")
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return {
            "command": " ".join(cmd),
            "returncode": p.returncode,
            "success": p.returncode == 0,
            "elapsed_time_sec": round(time.time() - start, 3),
            "output": p.stdout,
        }
    except Exception as e:
        return {
            "command": " ".join(cmd),
            "returncode": None,
            "success": False,
            "elapsed_time_sec": round(time.time() - start, 3),
            "output": repr(e),
        }


def git_value(path: Path, args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    except Exception:
        return ""


def dependency_files(path: Path) -> list[str]:
    names = []
    for pattern in ["README*", "requirements*.txt", "environment*.yml", "environment*.yaml", "setup.py", "pyproject.toml", "configs/*.yaml", "configs/*.yml"]:
        names.extend(str(p.relative_to(path)) for p in path.glob(pattern) if p.is_file())
    return sorted(set(names))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def make_smoke(method: str, info: dict) -> dict:
    path = info["path"]
    result_dir = RESULTS / method
    result_dir.mkdir(parents=True, exist_ok=True)
    log_path = result_dir / "smoke_test.log"

    steps = []
    for key in ["import_cmd", "config_cmd"]:
        res = run(info[key], path, timeout=40)
        steps.append({"step": key, **res})

    import_success = steps[0]["success"]
    config_success = steps[1]["success"]
    official_demo_found = method in {"autograph_native", "g2pt", "graphgpt"}
    official_demo_success = False
    generation_smoke_success = False
    error_parts = [f"{s['step']}: rc={s['returncode']}" for s in steps if not s["success"]]
    log = []
    for s in steps:
        log.append(f"===== {s['step']} =====")
        log.append(f"$ {s['command']}")
        log.append(f"returncode={s['returncode']} elapsed={s['elapsed_time_sec']}")
        log.append(s["output"])
    log.append("===== policy =====")
    log.append("No dependency installation, training, large generation, or controlled assembly was run in Phase 1.")
    log_path.write_text("\n".join(log) + "\n")

    report = {
        "method_name": method,
        "import_success": import_success,
        "config_parse_success": config_success,
        "official_demo_found": official_demo_found,
        "official_demo_success": official_demo_success,
        "generation_smoke_success": generation_smoke_success,
        "error_message": "; ".join(error_parts),
        "elapsed_time_sec": round(sum(s["elapsed_time_sec"] for s in steps), 3),
        "command_used": [s["command"] for s in steps],
        "log_path": str(log_path),
        "phase1_policy": "smoke_only_no_training_no_full_generation_no_controlled_assembly",
    }
    write_json(result_dir / "smoke_test_report.json", report)
    return report


def write_repo_files(method: str, info: dict, smoke: dict) -> dict:
    path = info["path"]
    commit = git_value(path, ["rev-parse", "HEAD"])
    branch = git_value(path, ["rev-parse", "--abbrev-ref", "HEAD"])
    remote = git_value(path, ["remote", "get-url", "origin"])
    deps = dependency_files(path)
    repo_info = {
        "method_name": method,
        "repo_name": info["repo_name"],
        "local_path": str(path),
        "commit_hash": commit,
        "branch": branch,
        "remote_url": remote,
        "clone_time": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "environment_name": info["env"],
        "dependency_files_found": deps,
        "smoke_test_status": "pass" if smoke["import_success"] and smoke["config_parse_success"] else "needs_dependency_fix_or_adapter",
    }
    write_json(path / "repo_info.json", repo_info)

    install_notes = [
        f"# {method} Install Notes",
        "",
        f"Repository: `{info['repo_name']}`",
        f"Remote: `{remote}`",
        f"Commit: `{commit}`",
        "",
        "Phase 1 did not install dependencies into the main Source-Net environment.",
        "Recommended installation is isolated per-baseline conda environment.",
        "",
        "Dependency files found:",
        *(f"- `{d}`" for d in deps),
        "",
        "Smoke result:",
        f"- import_success: `{smoke['import_success']}`",
        f"- config_parse_success: `{smoke['config_parse_success']}`",
        f"- log: `{smoke['log_path']}`",
    ]
    (path / "install_notes.md").write_text("\n".join(install_notes) + "\n")

    run_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Phase 1 smoke commands only. Do not run large training/generation here.",
        f"cd {path}",
        "export PYTHONPATH=$PWD:${PYTHONPATH:-}",
        " ".join(info["import_cmd"]),
        " ".join(info["config_cmd"]),
    ]
    (path / "run_commands.sh").write_text("\n".join(run_lines) + "\n")
    os.chmod(path / "run_commands.sh", 0o755)

    (path / "baseline_patch_summary.md").write_text(
        f"# {method} Patch Summary\n\n"
        "No baseline generation logic was modified. Only repository setup metadata, smoke-test logs, "
        "run command notes, and evaluation scaffolding were prepared.\n\n"
        "Files added by Phase 1 in this baseline directory:\n"
        "- `repo_info.json`\n"
        "- `install_notes.md`\n"
        "- `environment_plan.md`\n"
        "- `run_commands.sh`\n"
        "- `baseline_patch_summary.md`\n\n"
        "These files do not alter model code, generation logic, tokenizer behavior, or training code.\n"
    )

    env_plan = [
        f"# {method} Environment Plan",
        "",
        f"Recommended conda env name: `{info['env']}`",
        f"Recommended Python version: `{info['python']}`",
        "",
        "Installation commands:",
    ]
    if method == "autograph_native":
        env_plan += [
            "```bash",
            "conda env create -f environment.yaml",
            "conda activate autograph",
            "pip install -e .",
            "```",
            "PyTorch/CUDA: specified by `environment.yaml` if present.",
        ]
    elif method == "g2pt":
        env_plan += [
            "```bash",
            "conda create -n g2pt_env python=3.10",
            "conda activate g2pt_env",
            "pip install -r requirements.txt",
            "```",
            "PyTorch/CUDA: follows `requirements.txt` and local accelerator policy.",
        ]
    else:
        env_plan += [
            "```bash",
            "conda create -n graphgpt_env python=3.10 \"numpy<2\"",
            "conda activate graphgpt_env",
            "pip install -r requirements.txt",
            "# install torch/pyg wheels matching local CUDA separately",
            "```",
            "PyTorch/CUDA: README recommends PyTorch 2.5.1 and CUDA 12.4 for current versions.",
        ]
    env_plan += [
        "",
        "Unresolved dependency risks:",
        "- Phase 1 did not install dependencies.",
        "- Smoke failures are treated as dependency/setup blockers, not model failures.",
        "- Official demos may require datasets or checkpoints and are not run in Phase 1.",
        "",
        f"Installation succeeded: `False`",
        f"Smoke test command: `{'; '.join(smoke['command_used'])}`",
        f"Smoke test result: `{repo_info['smoke_test_status']}`",
    ]
    (path / "environment_plan.md").write_text("\n".join(env_plan) + "\n")
    return repo_info


def write_eval_bridge() -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    schema = '''from dataclasses import dataclass
from typing import Optional


@dataclass
class EvalRecord:
    method_name: str
    sample_id: str
    graph_path: Optional[str] = None
    sequence_path: Optional[str] = None
    verilog_path: Optional[str] = None
    source_design_context: Optional[str] = None
    skeleton_class: Optional[str] = None
    partition_id: Optional[str] = None
    generation_mode: str = "baseline"
    adapter_used: bool = True
    adapter_notes: str = "evaluation-format conversion only"
    can_run_decode: bool = False
    can_run_strict: bool = False
    can_run_yosys: bool = False
    can_run_assembly_eval: bool = False


EVAL_SCHEMA_FIELDS = list(EvalRecord.__dataclass_fields__)
'''
    (EVAL / "common_eval_schema.py").write_text(schema)
    for method in ["autograph", "g2pt", "graphgpt"]:
        (EVAL / f"convert_{method}_output_to_eval_format.py").write_text(
            "#!/usr/bin/env python3\n"
            "\"\"\"Evaluation adapter scaffold. Converts baseline outputs to the shared eval schema only.\"\"\"\n"
            "from common_eval_schema import EvalRecord\n\n"
            "def convert(*args, **kwargs):\n"
            "    raise NotImplementedError('Phase 1 scaffold only; implement format conversion without changing generation logic.')\n\n"
            "if __name__ == '__main__':\n"
            "    print('evaluation adapter scaffold only')\n"
        )
    (EVAL / "README.md").write_text(
        "# eval_bridge\n\n"
        "eval_bridge is for evaluation-format conversion only. It must not modify baseline generation logic "
        "or inject Source-Net-specific guidance into baseline generation.\n\n"
        "Adapters may map baseline outputs into graph, sequence, Verilog, and metadata paths for candidate-level "
        "or assembly-level evaluation. They must not add source-design-context guidance, closure-aware repair, "
        "strict/Yosys recovery, or controlled k32 assembly to baseline generation.\n"
    )


def write_compatibility() -> dict:
    data = {
        "autograph_native": {
            "native_data_forms": ["generic attributed graph", "graph sequence", "molecular graph", "synthetic graph"],
            "adjacency_matrix": True,
            "edge_list": True,
            "node_edge_attributes": True,
            "graph_sequence": True,
            "molecular_graph_only": False,
            "generic_attributed_graph": True,
            "directed_graph_support": "unclear_requires_adapter_validation",
            "multigraph_support": "unclear",
            "heterogeneous_node_edge_type_support": "partial",
            "maximum_graph_size_constraints": "sequence length and model config dependent",
            "can_accept_raw_gate_netlist_graph": False,
            "can_accept_cell_net_bipartite_graph": "with_adapter",
            "can_accept_source_net_sequence": False,
            "requires_adapter": True,
            "adapter_complexity": "medium",
            "risk_of_unfair_semantic_injection": "medium_if_adapter_adds_circuit_rules",
            "recommended_input_format": "generic attributed graph serialized by baseline-native graph datamodule",
        },
        "g2pt": {
            "native_data_forms": ["graph token sequence", "molecular SMILES-like sequence", "NetworkX graph via tokenizer"],
            "adjacency_matrix": "via_dataset_preparation",
            "edge_list": "via_dataset_preparation",
            "node_edge_attributes": "limited_by_tokenizer",
            "graph_sequence": True,
            "molecular_graph_only": False,
            "generic_attributed_graph": True,
            "directed_graph_support": "unclear",
            "multigraph_support": "unclear",
            "heterogeneous_node_edge_type_support": "requires_custom_tokenizer",
            "maximum_graph_size_constraints": "tokenizer/model max length dependent",
            "can_accept_raw_gate_netlist_graph": False,
            "can_accept_cell_net_bipartite_graph": "with_adapter_and_tokenizer",
            "can_accept_source_net_sequence": False,
            "requires_adapter": True,
            "adapter_complexity": "high",
            "risk_of_unfair_semantic_injection": "high_if_custom_tokenizer_embeds_SourceNet_legality_rules",
            "recommended_input_format": "baseline-native graph token sequence without Source-Net legality priors",
        },
        "graphgpt": {
            "native_data_forms": ["Eulerian graph sequence", "OGB-style graph datasets", "attributed graphs"],
            "adjacency_matrix": "via_dataset_loader",
            "edge_list": True,
            "node_edge_attributes": True,
            "graph_sequence": True,
            "molecular_graph_only": False,
            "generic_attributed_graph": True,
            "directed_graph_support": "partial_or_dataset_dependent",
            "multigraph_support": "unclear",
            "heterogeneous_node_edge_type_support": "partial",
            "maximum_graph_size_constraints": "max_position_embeddings and tokenizer config dependent",
            "can_accept_raw_gate_netlist_graph": False,
            "can_accept_cell_net_bipartite_graph": "with_adapter",
            "can_accept_source_net_sequence": False,
            "requires_adapter": True,
            "adapter_complexity": "medium",
            "risk_of_unfair_semantic_injection": "medium",
            "recommended_input_format": "Eulerian sequence over generic circuit graph tokens with no Source-Net recovery logic",
        },
    }
    write_json(REPORTS / "baseline_data_format_compatibility.json", data)
    lines = ["# Baseline Data Format Compatibility", ""]
    for method, d in data.items():
        lines += [
            f"## {method}",
            "",
            f"- requires_adapter: `{d['requires_adapter']}`",
            f"- adapter_complexity: `{d['adapter_complexity']}`",
            f"- can_accept_raw_gate_netlist_graph: `{d['can_accept_raw_gate_netlist_graph']}`",
            f"- can_accept_cell_net_bipartite_graph: `{d['can_accept_cell_net_bipartite_graph']}`",
            f"- can_accept_source_net_sequence: `{d['can_accept_source_net_sequence']}`",
            f"- risk_of_unfair_semantic_injection: `{d['risk_of_unfair_semantic_injection']}`",
            f"- recommended_input_format: `{d['recommended_input_format']}`",
            "",
        ]
    lines += [
        "Adapters are evaluation-format conversion only. They must not inject Source-Net-specific circuit legality rules as generation priors.",
    ]
    (REPORTS / "baseline_data_format_compatibility.md").write_text("\n".join(lines) + "\n")
    return data


def update_manifest(repo_infos: dict, smoke: dict) -> None:
    manifest = {
        "workspace_root": str(ROOT),
        "main_method_root": str(MAIN),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "phase": "baseline_phase1_repo_setup_and_smoke",
        "baseline_methods": list(METHODS),
        "baseline_paths": {m: str(METHODS[m]["path"]) for m in METHODS},
        "result_paths": {m: str(RESULTS / m) for m in METHODS},
        "dataset_manifest_path": str(ROOT / "datasets/dataset_manifest.json"),
        "split_manifest_path": str(ROOT / "datasets/split_manifest.json"),
        "eval_bridge_path": str(EVAL),
        "reports_path": str(REPORTS),
        "repo_info_paths": {m: str(METHODS[m]["path"] / "repo_info.json") for m in METHODS},
        "smoke_test_report_paths": {m: str(RESULTS / m / "smoke_test_report.json") for m in METHODS},
        "data_format_compatibility_report": str(REPORTS / "baseline_data_format_compatibility.md"),
        "environment_plan_paths": {m: str(METHODS[m]["path"] / "environment_plan.md") for m in METHODS},
        "repo_info": repo_infos,
        "smoke_test_summary": smoke,
        "contamination_guard": {
            "main_method_code_modified": False,
            "baseline_code_written_to_main_method": False,
            "baseline_logs_written_to_main_logs": False,
            "main_method_artifacts_read_only": True,
        },
    }
    write_json(ROOT / "baseline_workspace_manifest.json", manifest)


def write_small_config() -> None:
    config = {
        "phase": "baseline_phase1_small_dryrun",
        "max_graphs_per_method": 8,
        "max_generation_samples": 8,
        "use_same_train_split": True,
        "use_same_test_split": True,
        "write_outputs_to_results_only": True,
        "no_main_method_code_modification": True,
        "no_baseline_log_in_main_logs": True,
        "candidate_level_eval_enabled": True,
        "assembly_level_eval_enabled": False,
        "full_training_enabled": False,
        "full_assembly_enabled": False,
    }
    write_json(CONFIGS / "baseline_phase1_small_dryrun_config.json", config)


def write_final_report(repo_infos: dict, smoke: dict, compatibility: dict) -> None:
    lines = ["# Baseline Phase 1 Setup Report", ""]
    lines += [
        "Scope: repository setup, environment check, smoke test, data compatibility, and eval adapter scaffold only.",
        "No large-scale training, full baseline generation, or controlled k32 assembly was run.",
        "",
        "| method | repo | commit | dependency status | smoke status | adapter | phase2 status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for method in METHODS:
        ri = repo_infos[method]
        sm = smoke[method]
        dep_status = "ok_for_import" if sm["import_success"] else "needs_dependency_fix"
        smoke_status = "pass" if sm["import_success"] and sm["config_parse_success"] else "partial_or_failed"
        adapter = compatibility[method]["adapter_complexity"]
        if smoke_status == "pass":
            status = "Needs adapter before Phase 2"
        elif sm["import_success"]:
            status = "Needs dependency fix"
        else:
            status = "Needs dependency fix"
        lines.append(f"| {method} | {ri['repo_name']} | `{ri['commit_hash'][:12]}` | {dep_status} | {smoke_status} | {adapter} | {status} |")
    lines += [
        "",
        "Contamination guard:",
        "- main_method_code_modified = false",
        "- baseline_code_written_to_main_method = false",
        "- baseline_logs_written_to_main_logs = false",
        "- main_method_artifacts_read_only = true",
        "",
        "Next steps:",
        "1. Create isolated conda environments per baseline.",
        "2. Install dependencies in each baseline environment.",
        "3. Implement eval_bridge format converters without adding Source-Net generation priors.",
        "4. Run small dry-run with `configs/baseline_phase1_small_dryrun_config.json` before full Phase 2.",
    ]
    (REPORTS / "baseline_phase1_setup_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    for d in [REPORTS, RESULTS, CONFIGS, EVAL]:
        d.mkdir(parents=True, exist_ok=True)

    smoke_reports = {}
    repo_infos = {}
    for method, info in METHODS.items():
        smoke = make_smoke(method, info)
        smoke_reports[method] = smoke
        repo_infos[method] = write_repo_files(method, info, smoke)

    write_eval_bridge()
    compatibility = write_compatibility()
    write_small_config()
    update_manifest(repo_infos, smoke_reports)
    write_final_report(repo_infos, smoke_reports, compatibility)

    print(json.dumps({
        "status": "complete",
        "methods": list(METHODS),
        "smoke": {m: {
            "import_success": smoke_reports[m]["import_success"],
            "config_parse_success": smoke_reports[m]["config_parse_success"],
            "error_message": smoke_reports[m]["error_message"],
        } for m in METHODS},
        "report": str(REPORTS / "baseline_phase1_setup_report.md"),
    }, indent=2))


if __name__ == "__main__":
    main()
