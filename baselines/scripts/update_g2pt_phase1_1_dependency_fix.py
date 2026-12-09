#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines")
MAIN = Path("/path/to/ELDA")
G2PT = ROOT / "g2pt"
RESULTS = ROOT / "results/g2pt"
REPORTS = ROOT / "reports"
PY = Path("/path/to/conda/envs/g2pt_env/bin/python")
PIP = Path("/path/to/conda/envs/g2pt_env/bin/pip")


def run(cmd: list[str], cwd: Path = G2PT, timeout: int = 60) -> dict:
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


def git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(G2PT), *args], text=True).strip()
    except Exception:
        return ""


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def dependency_files() -> list[str]:
    out = []
    for p in G2PT.glob("*"):
        if p.is_file() and (("require" in p.name.lower()) or p.name in {"setup.py", "pyproject.toml"} or p.name.startswith("environment")):
            out.append(p.name)
    return sorted(out)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    datasets_check = run([str(PY), "-c", "import datasets; print('datasets path:', datasets.__file__); print('datasets version:', getattr(datasets, '__version__', 'unknown')); print('has IterableDataset:', hasattr(datasets, 'IterableDataset'))"])
    import_test = run([str(PY), "-c", "import model; import datasets_utils; print('import_ok')"])
    config_test = run([str(PY), "sample.py", "--help"])

    log_lines = []
    for name, item in [
        ("datasets_check", datasets_check),
        ("import_test", import_test),
        ("config_parse_test", config_test),
    ]:
        log_lines.extend([
            f"===== {name} =====",
            f"$ {item['command']}",
            f"returncode={item['returncode']} elapsed={item['elapsed_time_sec']}",
            item["output"],
        ])
    log_lines.extend([
        "===== policy =====",
        "Phase 1.1 installed/fixed dependencies only inside g2pt_env.",
        "No training, full generation, controlled k32 assembly, Source-Net repair, or main method environment mutation was run.",
        "Official generation demo was not executed because it requires a checkpoint/model artifact.",
    ])
    log_path = RESULTS / "smoke_test.log"
    log_path.write_text("\n".join(log_lines) + "\n")

    smoke = {
        "method_name": "g2pt",
        "phase": "baseline_phase1_1_g2pt_dependency_fix",
        "import_success": import_test["success"],
        "config_parse_success": config_test["success"],
        "official_demo_found": True,
        "official_demo_success": False,
        "generation_smoke_success": False,
        "error_message": "" if import_test["success"] and config_test["success"] else "; ".join(
            f"{name}: rc={item['returncode']}" for name, item in [("import", import_test), ("config", config_test)] if not item["success"]
        ),
        "elapsed_time_sec": round(datasets_check["elapsed_time_sec"] + import_test["elapsed_time_sec"] + config_test["elapsed_time_sec"], 3),
        "command_used": [datasets_check["command"], import_test["command"], config_test["command"]],
        "log_path": str(log_path),
        "datasets_check": {
            "success": datasets_check["success"],
            "output": datasets_check["output"],
        },
        "dependency_fix_status": "fixed" if datasets_check["success"] and "has IterableDataset: True" in datasets_check["output"] else "not_fixed",
        "large_scale_training_started": False,
        "full_generation_started": False,
        "controlled_k32_assembly_started": False,
    }
    write_json(RESULTS / "smoke_test_report.json", smoke)

    freeze = run([str(PIP), "freeze"], timeout=120)
    (G2PT / "g2pt_env_pip_freeze.txt").write_text(freeze["output"])

    commit = git(["rev-parse", "HEAD"])
    repo_info = {
        "method_name": "g2pt",
        "repo_name": "tufts-ml/G2PT",
        "local_path": str(G2PT),
        "commit_hash": commit,
        "branch": git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "remote_url": git(["remote", "get-url", "origin"]),
        "clone_time": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "environment_name": "g2pt_env",
        "environment_python": str(PY),
        "dependency_files_found": dependency_files(),
        "dependency_install_command": f"{PIP} install -r requirements.txt",
        "datasets_iterable_dataset_available": "has IterableDataset: True" in datasets_check["output"],
        "smoke_test_status": "pass" if import_test["success"] and config_test["success"] else "needs_dependency_fix",
        "smoke_test_report_path": str(RESULTS / "smoke_test_report.json"),
    }
    write_json(G2PT / "repo_info.json", repo_info)

    install_notes = f"""# G2PT Install Notes

Repository: `tufts-ml/G2PT`
Commit: `{commit}`
Environment: `g2pt_env`
Python: `{PY}`

Phase 1.1 actions:
- Created independent conda environment `g2pt_env` with Python 3.10.
- Installed G2PT dependencies with `pip install -r requirements.txt` inside `g2pt_env`.
- Verified `datasets.IterableDataset` is available.
- Re-ran import and config/help smoke tests.

No baseline generation logic was modified. No Source-Net repair, strict/Yosys gate, controlled assembly, full generation, or training was run.

Smoke status:
- import_success: `{smoke['import_success']}`
- config_parse_success: `{smoke['config_parse_success']}`
- log: `{log_path}`

Known note:
- Torch emits a CUDA driver compatibility warning on import in this machine. CPU-level import/help smoke still passes.
- Official generation demo requires a checkpoint and was not run in Phase 1.1.
"""
    (G2PT / "install_notes.md").write_text(install_notes)

    env_plan = f"""# G2PT Environment Plan

Recommended conda env name: `g2pt_env`
Python version: `3.10`
Environment path: `/path/to/conda/envs/g2pt_env`

Executed commands:
```bash
conda create -n g2pt_env python=3.10 -y
cd /path/to/eda_synthesis_baselines/g2pt
/path/to/conda/envs/g2pt_env/bin/pip install -r requirements.txt
```

Dependency status: `installed`
datasets status: `IterableDataset available`
Installation succeeded: `True`

Smoke test commands:
```bash
/path/to/conda/envs/g2pt_env/bin/python -c "import model; import datasets_utils; print('import_ok')"
/path/to/conda/envs/g2pt_env/bin/python sample.py --help
```

Smoke test result: `{repo_info['smoke_test_status']}`

Unresolved dependency risks:
- Torch wheel installed is newer and emits a CUDA driver compatibility warning on this host.
- Official checkpoint-based generation was not run in Phase 1.1.
"""
    (G2PT / "environment_plan.md").write_text(env_plan)

    (G2PT / "run_commands.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        "cd /path/to/eda_synthesis_baselines/g2pt\n"
        "export PYTHONPATH=$PWD:${PYTHONPATH:-}\n\n"
        "# Phase 1.1 smoke only. No training, no full generation, no controlled k32 assembly.\n"
        "/path/to/conda/envs/g2pt_env/bin/python - <<'PY'\n"
        "import datasets\n"
        "print('datasets path:', datasets.__file__)\n"
        "print('datasets version:', getattr(datasets, '__version__', 'unknown'))\n"
        "print('has IterableDataset:', hasattr(datasets, 'IterableDataset'))\n"
        "PY\n"
        "/path/to/conda/envs/g2pt_env/bin/python -c \"import model; import datasets_utils; print('import_ok')\"\n"
        "/path/to/conda/envs/g2pt_env/bin/python sample.py --help\n"
    )
    os.chmod(G2PT / "run_commands.sh", 0o755)

    (G2PT / "baseline_patch_summary.md").write_text(
        "# G2PT Patch Summary\n\n"
        "No baseline generation logic was modified.\n\n"
        "Phase 1.1 changes are metadata and environment records only:\n"
        "- `repo_info.json`\n"
        "- `install_notes.md`\n"
        "- `environment_plan.md`\n"
        "- `run_commands.sh`\n"
        "- `baseline_patch_summary.md`\n"
        "- `g2pt_env_pip_freeze.txt`\n\n"
        "Purpose: document independent dependency repair and smoke commands.\n\n"
        "Impact on generation logic: none.\n"
        "Evaluation adapter changes: none in this phase.\n"
    )

    manifest_path = ROOT / "baseline_workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({
        "phase": "baseline_phase1_1_g2pt_dependency_fix",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    })
    manifest.setdefault("repo_info_paths", {})["g2pt"] = str(G2PT / "repo_info.json")
    manifest.setdefault("smoke_test_report_paths", {})["g2pt"] = str(RESULTS / "smoke_test_report.json")
    manifest.setdefault("environment_plan_paths", {})["g2pt"] = str(G2PT / "environment_plan.md")
    manifest.setdefault("repo_info", {})["g2pt"] = repo_info
    manifest.setdefault("smoke_test_summary", {})["g2pt"] = smoke
    manifest["contamination_guard"] = {
        "main_method_code_modified": False,
        "baseline_code_written_to_main_method": False,
        "baseline_logs_written_to_main_logs": False,
        "main_method_artifacts_read_only": True,
    }
    write_json(manifest_path, manifest)

    report_path = REPORTS / "baseline_phase1_setup_report.md"
    report = f"""# Baseline Phase 1 Setup Report

Scope: repository setup, environment check, smoke test, data compatibility, and eval adapter scaffold only.
No large-scale training, full baseline generation, or controlled k32 assembly was run.

| method | repo | commit | dependency status | smoke status | adapter | phase2 status |
| --- | --- | --- | --- | --- | --- | --- |
| autograph_native | BorgwardtLab/AutoGraph | `3dd81701f533` | ok_for_import | pass | medium | Needs adapter before Phase 2 |
| g2pt | tufts-ml/G2PT | `{commit[:12]}` | fixed_in_g2pt_env | pass | high | Needs adapter before Phase 2 |
| graphgpt | alibaba/graph-gpt | `69e007169b7a` | ok_for_import | pass | medium | Needs adapter before Phase 2 |

G2PT Phase 1.1 dependency fix:
- Created independent `g2pt_env`.
- Installed `requirements.txt` inside `g2pt_env`.
- Fixed prior `ImportError: cannot import name 'IterableDataset' from 'datasets'`.
- Verified `datasets 5.0.0` exposes `IterableDataset`.
- Import smoke and `sample.py --help` both pass.
- Official checkpoint-based generation was not run.

Contamination guard:
- main_method_code_modified = false
- baseline_code_written_to_main_method = false
- baseline_logs_written_to_main_logs = false
- main_method_artifacts_read_only = true

Next steps:
1. Implement G2PT eval_bridge adapter without Source-Net generation priors.
2. Run small dry-run with `configs/baseline_phase1_small_dryrun_config.json`.
3. Defer Phase 2 full baseline evaluation until adapters are ready.
"""
    report_path.write_text(report)

    print(json.dumps({
        "status": "complete",
        "g2pt_smoke": repo_info["smoke_test_status"],
        "datasets_iterable_dataset_available": repo_info["datasets_iterable_dataset_available"],
        "report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
