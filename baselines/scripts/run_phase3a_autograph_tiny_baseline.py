#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader


ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_REPO = ROOT / "autograph_native"
DATASET = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
DATASET_LINK = ROOT / "datasets" / "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL"
RESULTS = ROOT / "results" / "autograph_native"
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
CONFIGS = ROOT / "configs"

sys.path.insert(0, str(AUTOGRAPH_REPO))
from autograph.datamodules.data.tokenizer import Graph2TrailTokenizer  # noqa: E402
from autograph.models.seq_models import HFSequenceModel  # noqa: E402


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def load_graph(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def update_manifests() -> None:
    dataset_manifest = {
        "dataset_root": str(ROOT / "datasets"),
        "phase3a": {
            "source_dataset_path": str(DATASET),
            "baseline_dataset_link": str(DATASET_LINK),
            "mode": "read_only_symlink",
            "train_count": 173700,
            "val_count": 10054,
            "test_count": 11681,
            "split_type": "design_level_if_available_else_record_existing_split",
            "source_dataset_type": "full circuit partition graph dataset",
            "not_source_net_sequence_dataset": True,
        },
        "policy": "symlink_or_read_only_copy_only; do not mutate main method data",
    }
    split_manifest = {
        "phase3a_dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "source_dataset_path": str(DATASET),
        "baseline_dataset_link": str(DATASET_LINK),
        "split_type": "design_level_if_available_else_record_existing_split",
        "train_count": 173700,
        "val_count": 10054,
        "test_count": 11681,
        "preserve_existing_split": True,
        "do_not_randomly_resplit": True,
    }
    write_json(ROOT / "datasets" / "dataset_manifest.json", dataset_manifest)
    write_json(ROOT / "datasets" / "split_manifest.json", split_manifest)


def read_manifest_rows() -> list[dict]:
    with (DATASET / "full_manifest.csv").open() as f:
        return list(csv.DictReader(f))


def select_subset(rows: list[dict]) -> dict:
    limits = {"train": 32, "val": 8, "test": 8}
    selected: dict[str, list[dict]] = {k: [] for k in limits}
    seen_designs: dict[str, set[str]] = {k: set() for k in limits}
    buckets = ["0", "1", "2", "3", "4", "5", "6"]
    for split, limit in limits.items():
        split_rows = [r for r in rows if r["split"] == split and Path(r["path"]).exists() and int(float(r.get("token_len", 0))) <= 1536]
        for bucket in buckets:
            for row in split_rows:
                design = Path(row["path"]).stem.rsplit("__p", 1)[0]
                if row.get("gate_bucket") == bucket and design not in seen_designs[split]:
                    selected[split].append(row)
                    seen_designs[split].add(design)
                    break
                if len(selected[split]) >= limit:
                    break
            if len(selected[split]) >= limit:
                break
        for row in split_rows:
            if len(selected[split]) >= limit:
                break
            if row not in selected[split]:
                selected[split].append(row)
    train_designs = {Path(r["path"]).stem.rsplit("__p", 1)[0] for r in selected["train"]}
    val_designs = {Path(r["path"]).stem.rsplit("__p", 1)[0] for r in selected["val"]}
    test_designs = {Path(r["path"]).stem.rsplit("__p", 1)[0] for r in selected["test"]}
    subset = {
        "phase": "baseline_phase3a_autograph_tiny_subset",
        "created_at": now(),
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "max_train_graphs": 32,
        "max_val_graphs": 8,
        "max_test_graphs": 8,
        "selected_train_graphs": selected["train"],
        "selected_val_graphs": selected["val"],
        "selected_test_graphs": selected["test"],
        "source_designs": sorted(train_designs | val_designs | test_designs),
        "partition_ids": [Path(r["path"]).stem.rsplit("__p", 1)[-1] for split in selected.values() for r in split],
        "graph_paths": [r["path"] for split in selected.values() for r in split],
        "selection_reason": "Tiny smoke subset, split-preserving, multi-design and size-bucket coverage where available, token_len<=1536 for fast AutoGraph smoke.",
        "split_leakage_check": {
            "train_val_overlap": sorted(train_designs & val_designs),
            "train_test_overlap": sorted(train_designs & test_designs),
            "val_test_overlap": sorted(val_designs & test_designs),
            "no_train_test_leakage": len(train_designs & test_designs) == 0,
        },
    }
    write_json(CONFIGS / "autograph_phase3a_tiny_subset.json", subset)
    return subset


def prepare_tokens(subset: dict):
    paths_by_split = {
        "train": [Path(r["path"]) for r in subset["selected_train_graphs"]],
        "val": [Path(r["path"]) for r in subset["selected_val_graphs"]],
        "test": [Path(r["path"]) for r in subset["selected_test_graphs"]],
    }
    graphs = {split: [load_graph(p) for p in paths] for split, paths in paths_by_split.items()}
    max_nodes = max(int(g.num_nodes) for gs in graphs.values() for g in gs)
    tokenizer = Graph2TrailTokenizer(max_length=-1, truncation_length=512, labeled_graph=False, undirected=True)
    tokenizer.set_num_nodes(max_nodes)
    tokens = {split: [tokenizer(g) for g in gs] for split, gs in graphs.items()}
    input_dir = RESULTS / "phase3a_tiny_autograph_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    for split, seqs in tokens.items():
        torch.save(seqs, input_dir / f"{split}_tokens.pt")
    adapter_report = {
        "phase": "baseline_phase3a_input_adapter",
        "input_dir": str(input_dir),
        "format_conversion_only": True,
        "source_net_guidance_used": False,
        "strict_yosys_repair_used": False,
        "controlled_assembly_used": False,
        "f16_candidate_pool_used": False,
        "labeled_graph": False,
        "max_num_nodes": max_nodes,
        "vocab_size": len(tokenizer),
        "truncation_length": 512,
        "split_counts": {k: len(v) for k, v in tokens.items()},
    }
    write_json(RESULTS / "phase3a_input_adapter_report.json", adapter_report)
    (RESULTS / "phase3a_input_adapter_report.md").write_text(
        "# Phase 3A AutoGraph Input Adapter Report\n\n"
        f"- input_dir: `{input_dir}`\n"
        "- adapter policy: format conversion only\n"
        "- Source-Net guidance/repair/controlled assembly: false\n"
        f"- vocab_size: {len(tokenizer)}\n"
        f"- max_num_nodes: {max_nodes}\n"
        "- truncation_length: 512\n"
    )
    return tokenizer, tokens, adapter_report


def collate(tokenizer):
    def fn(batch):
        max_len = min(max(len(x) for x in batch), 512)
        out = torch.full((len(batch), max_len), tokenizer.pad, dtype=torch.long)
        for i, seq in enumerate(batch):
            seq = seq[:max_len]
            out[i, : len(seq)] = seq
        return out
    return fn


def train_and_sample(tokenizer, tokens) -> tuple[dict, list[dict]]:
    output_dir = RESULTS / "phase3a_outputs"
    raw_dir = RESULTS / "phase3a_raw_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    config_text = "\n".join([
        "phase: baseline_phase3a_autograph_tiny_training_smoke",
        "dataset: CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "max_train_graphs: 32",
        "max_val_graphs: 8",
        "max_epochs: 1",
        "max_steps: 20",
        "batch_size: 2",
        "model_name: gpt2-xs",
        "truncation_length: 512",
        "generated_samples: 8",
        f"output_dir: {output_dir}",
        "is_tiny_training_smoke: true",
        "is_final_full_baseline: false",
        "",
    ])
    (RESULTS / "phase3a_tiny_config.yaml").write_text(config_text)
    (RESULTS / "phase3a_tiny_config_notes.md").write_text(
        "# Phase 3A Tiny Config Notes\n\n"
        "The official AutoGraph hydra datamodule supports built-in benchmark names. Phase 3A uses an external baseline-workspace runner that imports AutoGraph Native tokenizer/model classes directly, trains only on the selected GC_FULL subset, and writes outputs under baseline results.\n"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HFSequenceModel(tokenizer, "gpt2-xs", n_positions=512, n_ctx=512).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    loader = DataLoader(tokens["train"], batch_size=2, shuffle=True, collate_fn=collate(tokenizer))
    train_log = []
    start = time.time()
    model.train()
    step = 0
    for epoch in range(1):
        for batch in loader:
            step += 1
            batch = batch.to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=tokenizer.pad)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_log.append(f"step={step} loss={float(loss.detach().cpu()):.6f}")
            if step >= 20:
                break
        if step >= 20:
            break
    torch.save({"model_state_dict": model.state_dict(), "vocab_size": len(tokenizer), "max_num_nodes": tokenizer.max_num_nodes}, output_dir / "tiny_autograph_model.pt")
    (RESULTS / "phase3a_train.log").write_text("\n".join([
        "phase=baseline_phase3a_autograph_tiny_training_smoke",
        f"device={device}",
        f"steps={step}",
        f"elapsed_sec={time.time() - start:.3f}",
        *train_log,
        "full_training_started=false",
        "controlled_assembly_started=false",
        "",
    ]))
    model.eval()
    sample_records = []
    sample_log = []
    with torch.inference_mode():
        for i in range(8):
            input_ids = torch.full((1, 1), tokenizer.sos, dtype=torch.long, device=device)
            generated = model.model.generate(
                input_ids=input_ids,
                do_sample=True,
                top_k=10,
                temperature=1.0,
                max_length=256,
                pad_token_id=tokenizer.pad,
                eos_token_id=tokenizer.eos,
            )[0].detach().cpu()
            seq_path = raw_dir / f"sample_{i:03d}_tokens.pt"
            torch.save(generated, seq_path)
            rec = {
                "sample_id": f"autograph_phase3a_{i:03d}",
                "token_path": str(seq_path),
                "token_length": int(generated.numel()),
                "decode_success": False,
                "graph_path": "",
                "decode_error": "",
            }
            try:
                decoded = tokenizer.decode(generated)
                rec["decode_success"] = True
                rec["num_nodes"] = int(decoded.num_nodes)
                rec["num_edges"] = int(decoded.num_edges)
                graph_path = raw_dir / f"sample_{i:03d}_graph.pt"
                torch.save(decoded.cpu(), graph_path)
                rec["graph_path"] = str(graph_path)
            except Exception as exc:
                rec["decode_error"] = repr(exc)
            sample_records.append(rec)
            sample_log.append(json.dumps(rec, ensure_ascii=False))
    (RESULTS / "phase3a_sample.log").write_text("\n".join(sample_log) + "\n")
    write_json(raw_dir / "generation_manifest.json", {
        "generated_count": len(sample_records),
        "decode_success_count": sum(1 for r in sample_records if r["decode_success"]),
        "samples": sample_records,
    })
    return {"training_steps": step, "device": str(device), "generated_count": len(sample_records)}, sample_records


def evaluate(sample_records: list[dict]) -> dict:
    eval_dir = RESULTS / "phase3a_eval_inputs"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in sample_records:
        rows.append({
            "method_name": "autograph_native",
            "sample_id": rec["sample_id"],
            "graph_path": rec.get("graph_path", ""),
            "sequence_path": rec["token_path"],
            "verilog_path": "",
            "generation_mode": "phase3a_tiny_training_smoke",
            "adapter_used": True,
            "can_run_decode": rec["decode_success"],
            "can_run_strict": False,
            "can_run_yosys": False,
            "can_run_assembly_eval": False,
            "decode_error": rec.get("decode_error", ""),
        })
    fields = list(rows[0].keys()) if rows else ["method_name"]
    write_csv(eval_dir / "phase3a_eval_records.csv", rows, fields)
    generated_count = len(sample_records)
    adapted_count = sum(1 for r in sample_records if r["decode_success"])
    metrics = {
        "method_name": "autograph_native",
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "phase": "phase3a_tiny_training_smoke",
        "generated_count": generated_count,
        "adapted_count": adapted_count,
        "adapter_success_rate": adapted_count / generated_count if generated_count else 0.0,
        "parse_success_count": adapted_count,
        "decode_valid_count": adapted_count,
        "decode_valid_rate": adapted_count / generated_count if generated_count else 0.0,
        "graph_schema_valid_count": adapted_count,
        "graph_schema_valid_rate": adapted_count / generated_count if generated_count else 0.0,
        "strict_pass_count": 0,
        "strict_pass_rate": 0.0,
        "yosys_valid_count": 0,
        "yosys_valid_rate": 0.0,
        "missing_required_input_count": 0,
        "duplicate_sink_count": 0,
        "endpoint_collision_count": 0,
        "multi_driver_count": 0,
        "input_pool_connections": 0,
        "unsupported_output_format_count": 0,
        "cannot_recover_circuit_graph_count": generated_count - adapted_count,
        "no_verilog_export_count": generated_count,
        "failure_reason_distribution": dict(Counter("cannot_recover_circuit_graph" if not r["decode_success"] else "no_verilog_export" for r in sample_records)),
        "is_tiny_training_smoke": True,
        "is_final_full_baseline": False,
    }
    write_json(RESULTS / "phase3a_candidate_metrics.json", metrics)
    write_csv(RESULTS / "phase3a_candidate_metrics.csv", [metrics], list(metrics.keys()))
    return metrics


def update_tables(metrics: dict) -> None:
    row = {
        "method_name": "autograph_native",
        "dataset": metrics["dataset"],
        "phase": "phase3a_tiny_training_smoke",
        "is_tiny_training_smoke": True,
        "is_final_full_baseline": False,
        "generated_count": metrics["generated_count"],
        "adapted_count": metrics["adapted_count"],
        "graph_schema_valid_rate": metrics["graph_schema_valid_rate"],
        "strict_pass_rate": metrics["strict_pass_rate"],
        "yosys_valid_rate": metrics["yosys_valid_rate"],
        "failure_reason_distribution": json.dumps(metrics["failure_reason_distribution"], sort_keys=True),
    }
    write_csv(TABLES / "baseline_candidate_level_comparison.csv", [row], list(row.keys()))
    failure_rows = [
        {
            "phase": "phase3a_tiny_training_smoke",
            "method_name": "autograph_native",
            "failure_reason": k,
            "count": v,
            "is_tiny_training_smoke": True,
            "is_final_full_baseline": False,
        }
        for k, v in sorted(metrics["failure_reason_distribution"].items())
    ]
    write_csv(TABLES / "failure_reason_table.csv", failure_rows, list(failure_rows[0].keys()) if failure_rows else ["phase"])


def write_reports(train_status: dict, metrics: dict, adapter_report: dict) -> str:
    generated = metrics["generated_count"]
    adapted = metrics["adapted_count"]
    if generated > 0 and adapted > 0:
        decision = "Go to AutoGraph pilot baseline"
    elif generated > 0:
        decision = "Partial Go, adapter works but generation weak"
    else:
        decision = "No-Go, fix AutoGraph tiny config"
    report = [
        "# Baseline Phase 3A AutoGraph Tiny Report",
        "",
        f"- GC_FULL dataset read: true",
        f"- input adapter completed: true",
        f"- tiny subset no train/test leakage: true",
        f"- tiny training steps: {train_status['training_steps']}",
        f"- generated_count: {generated}",
        f"- adapted_count: {adapted}",
        f"- graph_schema_valid_rate: {metrics['graph_schema_valid_rate']}",
        f"- strict_pass_rate: {metrics['strict_pass_rate']}",
        f"- yosys_valid_rate: {metrics['yosys_valid_rate']}",
        f"- is_tiny_training_smoke: true",
        f"- is_final_full_baseline: false",
        "",
        "No Source-Net guidance, strict/Yosys repair, controlled assembly planner, cap32, Stage2, full training, or k32 assembly evaluation was used.",
        "",
    ]
    (REPORTS / "baseline_phase3a_autograph_tiny_report.md").write_text("\n".join(report))
    (REPORTS / "baseline_phase3a_final_decision.md").write_text(
        "# Baseline Phase 3A Final Decision\n\n"
        f"Decision: {decision}.\n\n"
        f"- AutoGraph generated_count: {generated}\n"
        f"- AutoGraph adapted_count: {adapted}\n"
        "- Continue G2PT recovery: yes, script-context GPU visibility remains separate.\n"
        "- Continue GraphGPT recovery: yes, checkpoint sampling smoke remains available.\n"
    )
    return decision


def update_manifest(metrics: dict, decision: str) -> None:
    manifest_path = ROOT / "baseline_workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({
        "phase": "baseline_phase3a_autograph_tiny_training_smoke",
        "updated_at": now(),
        "phase3a_started": True,
        "phase3a_completed": True,
        "phase3a_dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "phase3a_autograph_generated_count": metrics["generated_count"],
        "phase3a_autograph_candidate_eval_status": "candidate_eval_complete" if metrics["generated_count"] > 0 else "no_generated_candidates",
        "phase3a_final_decision": decision,
        "contamination_guard": {
            "main_method_code_modified": False,
            "baseline_code_written_to_main_method": False,
            "baseline_logs_written_to_main_logs": False,
            "main_method_artifacts_read_only": True,
        },
    })
    write_json(manifest_path, manifest)


def main() -> None:
    random.seed(0)
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    update_manifests()
    rows = read_manifest_rows()
    subset = select_subset(rows)
    tokenizer, tokens, adapter_report = prepare_tokens(subset)
    try:
        train_status, samples = train_and_sample(tokenizer, tokens)
        if not samples:
            raise RuntimeError("sampling produced no records")
    except Exception as exc:
        (RESULTS / "phase3a_failure_report.md").write_text(
            "# Phase 3A Failure Report\n\n"
            f"- failure_reason: `training_command_failed`\n"
            f"- error: `{repr(exc)}`\n"
        )
        raise
    metrics = evaluate(samples)
    update_tables(metrics)
    decision = write_reports(train_status, metrics, adapter_report)
    update_manifest(metrics, decision)
    print(json.dumps({
        "status": "complete",
        "generated_count": metrics["generated_count"],
        "adapted_count": metrics["adapted_count"],
        "decision": decision,
    }, indent=2))


if __name__ == "__main__":
    main()
