#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines")
DATASET = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
AUTOGRAPH_PHASE4 = ROOT / "results" / "autograph_native" / "phase4_full"
G2PT = ROOT / "g2pt"
GRAPHGPT = ROOT / "graphgpt"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
FINAL = REPORTS / "final_baseline"
FINAL_TABLES = FINAL / "tables"
CONFIGS = ROOT / "configs"
SCRIPTS = ROOT / "scripts"
EVAL_BRIDGE = ROOT / "eval_bridge"


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def read_manifest() -> list[dict]:
    with (DATASET / "full_manifest.csv").open() as f:
        return list(csv.DictReader(f))


def select_tiny(rows: list[dict]) -> dict[str, list[dict]]:
    limits = {"train": 512, "val": 128, "test": 128}
    out = {k: [] for k in limits}
    for split, limit in limits.items():
        split_rows = [r for r in rows if r.get("split") == split and Path(r["path"]).exists()]
        for bucket in [str(i) for i in range(8)]:
            for r in split_rows:
                if len(out[split]) >= limit:
                    break
                if r.get("gate_bucket") == bucket and r not in out[split]:
                    out[split].append(r)
            if len(out[split]) >= limit:
                break
        for r in split_rows:
            if len(out[split]) >= limit:
                break
            if r not in out[split]:
                out[split].append(r)
    return out


def ensure_autograph_frozen() -> dict:
    required = [
        AUTOGRAPH_PHASE4 / "phase4_candidate_metrics.json",
        AUTOGRAPH_PHASE4 / "phase4_candidate_metrics.csv",
        AUTOGRAPH_PHASE4 / "phase4_distribution_metrics.json",
        AUTOGRAPH_PHASE4 / "phase4_generation_report.json",
        FINAL / "autograph_final_baseline_report.md",
        FINAL_TABLES / "final_baseline_candidate_level_comparison.csv",
        FINAL_TABLES / "final_failure_reason_table.csv",
        FINAL_TABLES / "final_distribution_metrics_table.csv",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        write_json(FINAL / "phase5_autograph_freeze_missing_summary.json", {"missing": missing, "autograph_rerun_started": False})
    metrics = json.loads((AUTOGRAPH_PHASE4 / "phase4_candidate_metrics.json").read_text())
    consolidation = FINAL / "final_baseline_consolidation_report.md"
    text = consolidation.read_text() if consolidation.exists() else "# Final Baseline Consolidation Report\n"
    freeze_note = (
        "\n\n## Phase 5 Freeze\n"
        "AutoGraph completed as final full train-split generic graph generation baseline, but remains legality-limited for synthesizable netlist generation. "
        "Its Phase 4 adapter is a native generic graph baseline with node_type_preserved=false, edge_type_preserved=false, labeled_graph=false, undirected=true; no Source-Net repair is applied.\n"
    )
    if "## Phase 5 Freeze" not in text:
        consolidation.write_text(text.rstrip() + freeze_note)
    return {"missing": missing, "metrics": metrics}


def write_config(tiny: dict[str, list[dict]]) -> dict:
    cfg = {
        "phase": "phase5_g2pt_graphgpt_dataset_backed_recovery",
        "created_at": now(),
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "dataset_path": str(DATASET),
        "default_execution_level": "tiny_only",
        "tiny": {"train_graphs": 512, "val_graphs": 128, "test_graphs": 128, "generated_samples": 128, "max_epochs": 2, "purpose": "generation_smoke"},
        "pilot": {"train_graphs": 5000, "val_graphs": 512, "test_graphs": 512, "generated_samples": 512, "max_epochs": 5, "purpose": "candidate_level_pilot", "run_only_if_tiny_pass": True},
        "full": {"train_graphs": 173700, "val_graphs": 10054, "test_graphs": 11681, "generated_samples": 1024, "max_epochs": "10 to 20", "purpose": "final_full_train_split_baseline", "run_only_if_tiny_and_pilot_pass": True},
        "selected_tiny_counts": {k: len(v) for k, v in tiny.items()},
        "source_net_guidance_injected": False,
        "strict_yosys_repair_injected": False,
        "controlled_assembly_injected": False,
    }
    write_json(CONFIGS / "phase5_g2pt_graphgpt_baseline_config.json", cfg)
    return cfg


def write_adapter_files() -> None:
    g2pt_prepare = r'''#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch


FIELDS = ["sample_id", "split", "source_graph_path", "native_sequence", "native_sequence_format", "num_nodes", "num_edges", "adapter_notes"]


def load_rows(manifest_csv: Path, split: str, limit: int) -> list[dict]:
    with manifest_csv.open() as f:
        rows = [r for r in csv.DictReader(f) if r.get("split") == split and Path(r["path"]).exists()]
    return rows[:limit]


def graph_to_edge_sequence(graph) -> str:
    edge_index = graph.edge_index.cpu()
    edges = []
    for i in range(edge_index.shape[1]):
        u, v = int(edge_index[0, i]), int(edge_index[1, i])
        edges.append(f"E {u} {v}")
    node_tokens = [f"N {i}" for i in range(int(graph.num_nodes))]
    return " <sep> ".join(["<boc>", *node_tokens, *edges, "<eoc>"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare dataset-backed G2PT input from GC_FULL graphs")
    ap.add_argument("--dataset-dir", default="/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-limit", type=int, default=512)
    ap.add_argument("--val-limit", type=int, default=128)
    ap.add_argument("--test-limit", type=int, default=128)
    args = ap.parse_args()
    dataset = Path(args.dataset_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    limits = {"train": args.train_limit, "val": args.val_limit, "test": args.test_limit}
    counts = {}
    failures = {}
    for split, limit in limits.items():
        rows = load_rows(dataset / "full_manifest.csv", split, limit)
        counts[split] = 0
        with (out / f"{split}_g2pt_sequences.jsonl").open("w") as f:
            for row in rows:
                try:
                    graph = torch.load(row["path"], map_location="cpu", weights_only=False)
                    rec = {
                        "sample_id": Path(row["path"]).stem,
                        "split": split,
                        "source_graph_path": row["path"],
                        "native_sequence": graph_to_edge_sequence(graph),
                        "native_sequence_format": "G2PT-compatible generic edge-list token sequence; not a Source-Net sequence",
                        "num_nodes": int(graph.num_nodes),
                        "num_edges": int(graph.edge_index.shape[1]),
                        "adapter_notes": "format conversion only; no Source-Net guidance, repair, or controlled assembly",
                    }
                    f.write(json.dumps(rec) + "\n")
                    counts[split] += 1
                except Exception as exc:
                    failures[type(exc).__name__] = failures.get(type(exc).__name__, 0) + 1
    report = {
        "method_name": "g2pt",
        "phase": "phase5_input_adapter",
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "input_counts": limits,
        "converted_counts": counts,
        "failed_conversion_count": sum(failures.values()),
        "failure_reason_distribution": failures,
        "format_conversion_only": True,
        "source_net_guidance_injected": False,
        "strict_yosys_repair_injected": False,
        "controlled_assembly_injected": False,
        "f16_candidate_pool_used": False,
        "output_dir": str(out),
    }
    (out / "phase5_input_adapter_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out / "phase5_input_adapter_report.json")


if __name__ == "__main__":
    main()
'''
    g2pt_convert = r'''#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = [
    "method_name", "sample_id", "graph_path", "sequence_path", "verilog_path", "generation_mode",
    "adapter_used", "adapter_notes", "can_run_decode", "can_run_strict", "can_run_yosys",
    "can_run_assembly_eval", "failure_reason",
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert G2PT outputs to shared eval format without repair")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--generation-mode", default="phase5_tiny_smoke")
    args = ap.parse_args()
    raw = Path(args.raw_dir)
    rows = []
    for path in sorted(raw.glob("*")):
        if path.is_file():
            rows.append({
                "method_name": "g2pt",
                "sample_id": path.stem,
                "graph_path": "",
                "sequence_path": str(path),
                "verilog_path": "",
                "generation_mode": args.generation_mode,
                "adapter_used": True,
                "adapter_notes": "G2PT output conversion only; no repair or Verilog synthesis injected.",
                "can_run_decode": False,
                "can_run_strict": False,
                "can_run_yosys": False,
                "can_run_assembly_eval": False,
                "failure_reason": "cannot_recover_circuit_graph",
            })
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
    graphgpt_prepare = g2pt_prepare.replace("G2PT", "GraphGPT").replace("g2pt", "graphgpt").replace("G2PT-compatible generic edge-list token sequence", "GraphGPT-style Eulerian/edge-list token sequence")
    graphgpt_convert = g2pt_convert.replace("G2PT", "GraphGPT").replace("g2pt", "graphgpt")
    files = {
        EVAL_BRIDGE / "g2pt" / "prepare_g2pt_input.py": g2pt_prepare,
        EVAL_BRIDGE / "g2pt" / "convert_g2pt_output_to_eval_format.py": g2pt_convert,
        EVAL_BRIDGE / "graphgpt" / "prepare_graphgpt_input.py": graphgpt_prepare,
        EVAL_BRIDGE / "graphgpt" / "convert_graphgpt_output_to_eval_format.py": graphgpt_convert,
    }
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.chmod(path, 0o755)
    (EVAL_BRIDGE / "g2pt" / "g2pt_adapter_notes.md").write_text(
        "# G2PT Phase 5 Adapter Notes\n\n"
        "The adapter converts GC_FULL PyG graphs into generic edge-list graph token sequences for G2PT-side ingestion. It does not use Source-Net sequence data, source context guidance, closure-aware recipes, strict/Yosys repair, required-input repair, controlled assembly, or F1.6 candidate pools.\n"
    )
    (EVAL_BRIDGE / "graphgpt" / "graphgpt_adapter_notes.md").write_text(
        "# GraphGPT Phase 5 Adapter Notes\n\n"
        "The adapter converts GC_FULL PyG graphs into generic Eulerian/edge-list token sequences. It is format conversion only and does not inject Source-Net guidance, closure recipes, strict/Yosys repair, or controlled assembly planning.\n"
    )


def run_adapters() -> None:
    for method in ["g2pt", "graphgpt"]:
        out = RESULTS / method / "phase5_tiny" / "prepared_inputs"
        script = EVAL_BRIDGE / method / f"prepare_{method}_input.py"
        os.system(f"/path/to/conda/envs/autograph/bin/python {script} --out-dir {out}")
        report = json.loads((out / "phase5_input_adapter_report.json").read_text())
        results_dir = RESULTS / method
        write_json(results_dir / "phase5_input_adapter_report.json", report)
        (results_dir / "phase5_input_adapter_report.md").write_text(
            f"# {method.upper()} Phase 5 Input Adapter Report\n\n"
            f"- dataset: {report['dataset']}\n"
            f"- converted_counts: {report['converted_counts']}\n"
            f"- failed_conversion_count: {report['failed_conversion_count']}\n"
            "- policy: format conversion only; no Source-Net guidance, repair, or controlled assembly.\n"
        )


def scan_repo(repo: Path) -> dict:
    keywords = ["checkpoint", "pretrained", "ckpt", "pth", "pt", "model", "sample", "generate", "inference", "train", "config", "yaml", "json", "README"]
    files = [p for p in repo.rglob("*") if p.is_file() and ".git/" not in str(p)]
    matched = []
    checkpoint_like = []
    text_hits = Counter()
    for p in files:
        name = p.name.lower()
        if any(k.lower() in name for k in keywords):
            matched.append(str(p))
        if p.suffix.lower() in [".pt", ".pth", ".ckpt", ".bin", ".safetensors"]:
            checkpoint_like.append(str(p))
        if p.suffix.lower() in [".md", ".py", ".sh", ".yaml", ".yml", ".json", ".txt"]:
            try:
                txt = p.read_text(errors="ignore")[:200000].lower()
                for k in keywords:
                    if k.lower() in txt:
                        text_hits[k] += 1
            except Exception:
                pass
    return {"matched_files": matched, "checkpoint_like_files": checkpoint_like, "text_hits": dict(text_hits)}


def discovery_reports() -> tuple[dict, dict]:
    g2 = scan_repo(G2PT)
    gg = scan_repo(GRAPHGPT)
    g2_report = {
        "official_checkpoint_download_documented": True,
        "official_checkpoint_note": "README documents HuggingFace G2PT Collection, but checkpoints are for public molecule/synthetic graph datasets, not circuit GC_FULL.",
        "local_checkpoint_found": bool(g2["checkpoint_like_files"]),
        "sample_py_direct_checkpoint_usage": (G2PT / "sample.py").exists(),
        "train_py_entry_found": (G2PT / "train.py").exists(),
        "config_examples_found": bool(list((G2PT / "configs").rglob("*.py"))),
        "needs_manual_training": True,
        "can_run_tiny_training": False,
        "tiny_training_blocker": "training_interface_unclear_for_custom_circuit_dataset_tokenizer",
        "manual_tmux_recommended": True,
        "script_context_cuda_risk": "previous script_context_gpu_visibility_failure",
    }
    gg_report = {
        "official_checkpoint_download_documented": True,
        "official_checkpoint_note": "README references ModelScope organization checkpoints; no local GC_FULL-compatible checkpoint is present.",
        "local_checkpoint_found": bool(gg["checkpoint_like_files"]),
        "sample_generate_command_found": bool([p for p in gg["matched_files"] if re.search(r"sample|generate|generation", p, re.I)]),
        "train_entry_found": (GRAPHGPT / "examples" / "train_pretrain.py").exists(),
        "config_examples_found": bool(list((GRAPHGPT / "configs").rglob("*.yaml"))),
        "needs_tiny_training": True,
        "can_be_fair_graph_generation_baseline": True,
        "recommend_tiny_training_smoke": False,
        "tiny_training_blocker": "training_interface_unclear_for_custom_gc_full_dataset_and_no_local_checkpoint",
    }
    write_json(RESULTS / "g2pt" / "phase5_training_interface_report.json", g2_report)
    write_json(RESULTS / "graphgpt" / "phase5_training_interface_report.json", gg_report)
    (RESULTS / "g2pt" / "phase5_checkpoint_discovery.md").write_text(
        "# G2PT Phase 5 Checkpoint / Training Interface Discovery\n\n"
        f"- official checkpoint download documented: {g2_report['official_checkpoint_download_documented']}\n"
        f"- local checkpoint-like files found: {len(g2['checkpoint_like_files'])}\n"
        f"- sample.py direct checkpoint usage: {g2_report['sample_py_direct_checkpoint_usage']}\n"
        f"- train.py entry found: {g2_report['train_py_entry_found']}\n"
        f"- config examples found: {g2_report['config_examples_found']}\n"
        f"- tiny training status: blocked, {g2_report['tiny_training_blocker']}\n"
        "\nMatched files:\n" + "\n".join(f"- `{p}`" for p in g2["matched_files"][:120]) + "\n"
    )
    (RESULTS / "graphgpt" / "phase5_checkpoint_discovery.md").write_text(
        "# GraphGPT Phase 5 Checkpoint / Training Interface Discovery\n\n"
        f"- official checkpoint download documented: {gg_report['official_checkpoint_download_documented']}\n"
        f"- local checkpoint-like files found: {len(gg['checkpoint_like_files'])}\n"
        f"- sample/generate command found: {gg_report['sample_generate_command_found']}\n"
        f"- train entry found: {gg_report['train_entry_found']}\n"
        f"- config examples found: {gg_report['config_examples_found']}\n"
        f"- tiny training status: blocked, {gg_report['tiny_training_blocker']}\n"
        "\nMatched files:\n" + "\n".join(f"- `{p}`" for p in gg["matched_files"][:160]) + "\n"
    )
    return g2_report, gg_report


def write_manual_scripts() -> None:
    SCRIPTS.mkdir(parents=True, exist_ok=True)
    g2 = SCRIPTS / "run_g2pt_phase5_tiny_manual.sh"
    g2.write_text("""#!/usr/bin/env bash
set -euo pipefail
ROOT="/path/to/eda_synthesis_baselines"
OUT="$ROOT/results/g2pt/phase5_tiny"
mkdir -p "$OUT/raw_outputs" "$OUT/eval_inputs"
cd "$ROOT/g2pt"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate g2pt_env
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0
{
echo "===== G2PT Phase 5 tiny manual probe ====="
date
which python
python - <<'PY'
import os, sys, torch
print("sys.executable:", sys.executable)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch.__version__:", torch.__version__)
print("torch.version.cuda:", torch.version.cuda)
print("torch.cuda.is_available():", torch.cuda.is_available())
print("torch.cuda.device_count():", torch.cuda.device_count())
if torch.cuda.is_available():
    print("torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))
else:
    raise SystemExit(42)
PY
nvidia-smi
echo "Prepared dataset-backed sequences are under $OUT/prepared_inputs"
echo "TODO: G2PT custom circuit tokenizer/config is not yet mapped to train.py dataset registry."
echo "status=training_interface_unclear"
} 2>&1 | tee "$OUT/phase5_train_or_sample.log"
""")
    gg = SCRIPTS / "run_graphgpt_phase5_tiny_or_checkpoint.sh"
    gg.write_text("""#!/usr/bin/env bash
set -euo pipefail
ROOT="/path/to/eda_synthesis_baselines"
OUT="$ROOT/results/graphgpt/phase5_tiny"
mkdir -p "$OUT/raw_outputs" "$OUT/eval_inputs"
cd "$ROOT/graphgpt"
{
echo "===== GraphGPT Phase 5 tiny/checkpoint smoke ====="
date
echo "Prepared dataset-backed sequences are under $OUT/prepared_inputs"
find . -maxdepth 5 -type f \\( -iname '*ckpt*' -o -iname '*.pt' -o -iname '*.pth' \\) | sort || true
echo "TODO: no local GC_FULL-compatible checkpoint and custom dataset training interface remains unmapped."
echo "status=training_interface_unclear_or_checkpoint_missing"
} 2>&1 | tee "$OUT/phase5_train_or_sample.log"
""")
    os.chmod(g2, 0o755)
    os.chmod(gg, 0o755)


def blocked_metrics(method: str, blocker: str) -> dict:
    tiny = RESULTS / method / "phase5_tiny"
    (tiny / "raw_outputs").mkdir(parents=True, exist_ok=True)
    (tiny / "eval_inputs").mkdir(parents=True, exist_ok=True)
    metrics = {
        "method_name": method,
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "phase": "phase5_recovery",
        "status": "blocked",
        "blocker": blocker,
        "generated_count": 0,
        "adapted_count": 0,
        "adapter_success_rate": 0.0,
        "decode_valid_count": 0,
        "decode_valid_rate": 0.0,
        "graph_schema_valid_count": 0,
        "graph_schema_valid_rate": 0.0,
        "strict_pass_count": 0,
        "strict_pass_rate": 0.0,
        "yosys_valid_count": 0,
        "yosys_valid_rate": 0.0,
        "no_verilog_export_count": 0,
        "cannot_recover_circuit_graph_count": 0,
        "failure_reason_distribution": {blocker: 1},
        "is_tiny_training_smoke": True,
        "is_final_full_baseline": False,
    }
    write_json(tiny / "candidate_metrics.json", metrics)
    write_csv(tiny / "candidate_metrics.csv", [metrics], list(metrics.keys()))
    (tiny / "phase5_train_or_sample.log").write_text(f"status=blocked\nblocker={blocker}\ngenerated_count=0\nno_samples_fabricated=true\n")
    return metrics


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def update_tables(g2_metrics: dict, gg_metrics: dict) -> None:
    path = FINAL_TABLES / "final_baseline_candidate_level_comparison.csv"
    rows = [r for r in read_csv_rows(path) if not (r.get("method_name") in ["g2pt", "graphgpt"] and r.get("phase", "").startswith("phase5"))]
    for m in [g2_metrics, gg_metrics]:
        rows.append({
            "method_name": m["method_name"],
            "baseline_type": "generic_graph_generation",
            "dataset": m["dataset"],
            "phase": m["phase"],
            "train_graphs": 512,
            "val_graphs": 128,
            "test_graphs": 128,
            "generated_count": m["generated_count"],
            "adapted_count": m["adapted_count"],
            "decode_valid_rate": m["decode_valid_rate"],
            "graph_schema_valid_rate": m["graph_schema_valid_rate"],
            "strict_pass_rate": m["strict_pass_rate"],
            "yosys_valid_rate": m["yosys_valid_rate"],
            "no_verilog_export_count": m["no_verilog_export_count"],
            "dominant_failure_reason": m["blocker"],
            "is_tiny_training_smoke": True,
            "is_pilot_baseline": False,
            "is_formal_candidate_baseline": False,
            "is_full_train_split_baseline": False,
            "is_final_full_baseline": False,
            "conclusion": f"blocked: {m['blocker']}",
            "status": "blocked",
            "blocker": m["blocker"],
        })
    fields = sorted({k for r in rows for k in r})
    preferred = ["method_name", "baseline_type", "dataset", "phase", "train_graphs", "val_graphs", "test_graphs", "generated_count", "adapted_count", "decode_valid_rate", "graph_schema_valid_rate", "strict_pass_rate", "yosys_valid_rate", "no_verilog_export_count", "dominant_failure_reason", "is_tiny_training_smoke", "is_pilot_baseline", "is_formal_candidate_baseline", "is_full_train_split_baseline", "is_final_full_baseline", "status", "blocker", "conclusion"]
    fields = preferred + [f for f in fields if f not in preferred]
    write_csv(path, rows, fields)
    failure_path = FINAL_TABLES / "final_failure_reason_table.csv"
    frows = [r for r in read_csv_rows(failure_path) if not (r.get("method_name") in ["g2pt", "graphgpt"] and r.get("phase", "").startswith("phase5"))]
    for m in [g2_metrics, gg_metrics]:
        frows.append({"phase": m["phase"], "method_name": m["method_name"], "failure_reason": m["blocker"], "count": 1, "is_final_full_baseline": False, "status": "blocked"})
    write_csv(failure_path, frows, sorted({k for r in frows for k in r}))


def write_phase5_report(g2_report: dict, gg_report: dict, g2_metrics: dict, gg_metrics: dict) -> None:
    (FINAL / "phase5_g2pt_graphgpt_recovery_report.md").write_text(
        "# Phase 5 G2PT / GraphGPT Recovery Report\n\n"
        "## AutoGraph\n"
        "AutoGraph Phase 4 is frozen as the final full train-split generic graph generation baseline. It remains legality-limited for synthesizable netlist generation because it does not model circuit-specific pin role, driver-load direction, required-input, or Verilog export semantics.\n\n"
        "## G2PT\n"
        f"- adapter ready: true\n"
        f"- checkpoint documented: {g2_report['official_checkpoint_download_documented']}\n"
        f"- local checkpoint found: {g2_report['local_checkpoint_found']}\n"
        f"- training interface clear for GC_FULL: false\n"
        f"- CUDA context: manual interactive/tmux run recommended because prior script context showed GPU visibility failure\n"
        f"- tiny smoke completed: false\n"
        f"- blocker: {g2_metrics['blocker']}\n\n"
        "## GraphGPT\n"
        f"- adapter ready: true\n"
        f"- checkpoint documented: {gg_report['official_checkpoint_download_documented']}\n"
        f"- local checkpoint found: {gg_report['local_checkpoint_found']}\n"
        f"- training interface clear for GC_FULL: false\n"
        f"- tiny smoke completed: false\n"
        f"- blocker: {gg_metrics['blocker']}\n\n"
        "## Decision\n"
        "- G2PT / GraphGPT do not enter pilot yet.\n"
        "- Do not block paper results on these side baselines.\n"
        "- Report them as attempted/blocked baselines unless a GC_FULL-compatible tokenizer/config/checkpoint is added and tiny smoke is rerun.\n"
    )


def update_manifest(g2_report: dict, gg_report: dict, g2_metrics: dict, gg_metrics: dict) -> None:
    path = ROOT / "baseline_workspace_manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.update({
        "phase5_started": True,
        "phase5_completed": True,
        "g2pt_adapter_status": "ready_format_conversion_only",
        "g2pt_checkpoint_status": "official_checkpoints_documented_but_no_local_gc_full_checkpoint",
        "g2pt_training_interface_status": "training_interface_unclear_for_custom_circuit_dataset_tokenizer",
        "g2pt_tiny_smoke_status": "blocked",
        "g2pt_generated_count": g2_metrics["generated_count"],
        "graphgpt_adapter_status": "ready_format_conversion_only",
        "graphgpt_checkpoint_status": "official_checkpoints_documented_but_no_local_gc_full_checkpoint",
        "graphgpt_training_interface_status": "training_interface_unclear_for_custom_gc_full_dataset",
        "graphgpt_tiny_smoke_status": "blocked",
        "graphgpt_generated_count": gg_metrics["generated_count"],
        "final_baseline_table_updated": True,
        "updated_at": now(),
        "contamination_guard": {
            "main_method_code_modified": False,
            "baseline_code_written_to_main_method": False,
            "baseline_logs_written_to_main_logs": False,
            "main_method_artifacts_read_only": True,
        },
    })
    write_json(path, manifest)


def main() -> None:
    for p in [CONFIGS, RESULTS / "g2pt", RESULTS / "graphgpt", FINAL_TABLES, SCRIPTS]:
        p.mkdir(parents=True, exist_ok=True)
    ensure_autograph_frozen()
    rows = read_manifest()
    tiny = select_tiny(rows)
    write_config(tiny)
    write_adapter_files()
    run_adapters()
    g2_report, gg_report = discovery_reports()
    write_manual_scripts()
    g2_metrics = blocked_metrics("g2pt", "training_interface_unclear")
    gg_metrics = blocked_metrics("graphgpt", "training_interface_unclear_or_checkpoint_missing")
    update_tables(g2_metrics, gg_metrics)
    write_phase5_report(g2_report, gg_report, g2_metrics, gg_metrics)
    update_manifest(g2_report, gg_report, g2_metrics, gg_metrics)
    print(json.dumps({
        "status": "complete",
        "g2pt_tiny_smoke_status": g2_metrics["status"],
        "g2pt_generated_count": g2_metrics["generated_count"],
        "graphgpt_tiny_smoke_status": gg_metrics["status"],
        "graphgpt_generated_count": gg_metrics["generated_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
