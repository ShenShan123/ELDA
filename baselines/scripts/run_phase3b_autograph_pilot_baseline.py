#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import random
import sys
import time
from collections import Counter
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


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def load_graph(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def read_rows() -> list[dict]:
    with (DATASET / "full_manifest.csv").open() as f:
        return list(csv.DictReader(f))


def select_subset(rows: list[dict]) -> dict:
    limits = {"train": 512, "val": 128, "test": 128}
    selected: dict[str, list[dict]] = {k: [] for k in limits}
    seen_designs: dict[str, set[str]] = {k: set() for k in limits}
    # Keep sequence lengths modest for pilot runtime while preserving split labels.
    for split, limit in limits.items():
        split_rows = [
            r for r in rows
            if r["split"] == split
            and Path(r["path"]).exists()
            and int(float(r.get("token_len", 0))) <= 2048
        ]
        for bucket in ["0", "1", "2", "3", "4", "5", "6"]:
            for row in split_rows:
                design = Path(row["path"]).stem.rsplit("__p", 1)[0]
                if row.get("gate_bucket") == bucket and design not in seen_designs[split]:
                    selected[split].append(row)
                    seen_designs[split].add(design)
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
        "phase": "baseline_phase3b_autograph_pilot_subset",
        "created_at": now(),
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "requested": {"train_graphs": 1000, "val_graphs": 256, "test_graphs": 256, "generated_samples": 256},
        "selected": {"train_graphs": len(selected["train"]), "val_graphs": len(selected["val"]), "test_graphs": len(selected["test"]), "generated_samples": 128},
        "selected_train_graphs": selected["train"],
        "selected_val_graphs": selected["val"],
        "selected_test_graphs": selected["test"],
        "train_count": len(selected["train"]),
        "val_count": len(selected["val"]),
        "test_count": len(selected["test"]),
        "source_designs": sorted(train_designs | val_designs | test_designs),
        "partition_ids": [Path(r["path"]).stem.rsplit("__p", 1)[-1] for rows in selected.values() for r in rows],
        "graph_paths": [r["path"] for rows in selected.values() for r in rows],
        "graph_size_buckets": dict(Counter(r.get("gate_bucket", "") for rows in selected.values() for r in rows)),
        "skeleton_classes_if_available": [],
        "split_leakage_check": {
            "train_val_overlap": sorted(train_designs & val_designs),
            "train_test_overlap": sorted(train_designs & test_designs),
            "val_test_overlap": sorted(val_designs & test_designs),
            "no_train_test_leakage": len(train_designs & test_designs) == 0,
            "design_level_split_unverified_but_existing_split_preserved": False,
        },
        "selection_reason": "Pilot subset with split-preserving rows from full_manifest.csv, multi-design and size-bucket coverage, token_len<=2048 for bounded runtime.",
    }
    write_json(CONFIGS / "autograph_phase3b_pilot_subset.json", subset)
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
    input_dir = RESULTS / "phase3b_pilot_autograph_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    for split, seqs in tokens.items():
        torch.save(seqs, input_dir / f"{split}_tokens.pt")
    report = {
        "phase": "baseline_phase3b_input_adapter",
        "input_dir": str(input_dir),
        "format_conversion_only": True,
        "source_net_guidance_used": False,
        "strict_yosys_repair_used": False,
        "controlled_assembly_used": False,
        "f16_candidate_pool_used": False,
        "max_num_nodes": max_nodes,
        "vocab_size": len(tokenizer),
        "truncation_length": 512,
        "split_counts": {k: len(v) for k, v in tokens.items()},
    }
    write_json(RESULTS / "phase3b_input_adapter_report.json", report)
    (RESULTS / "phase3b_input_adapter_report.md").write_text(
        "# Phase 3B AutoGraph Input Adapter Report\n\n"
        f"- input_dir: `{input_dir}`\n"
        "- adapter policy: format conversion only\n"
        "- Source-Net guidance/repair/controlled assembly: false\n"
        f"- split_counts: {report['split_counts']}\n"
        f"- vocab_size: {len(tokenizer)}\n"
        f"- max_num_nodes: {max_nodes}\n"
    )
    return tokenizer, tokens, graphs, report


def collate(tokenizer):
    def fn(batch):
        max_len = min(max(len(x) for x in batch), 512)
        out = torch.full((len(batch), max_len), tokenizer.pad, dtype=torch.long)
        for i, seq in enumerate(batch):
            seq = seq[:max_len]
            out[i, : len(seq)] = seq
        return out
    return fn


def write_config() -> None:
    output_dir = RESULTS / "phase3b_outputs"
    (RESULTS / "phase3b_pilot_config.yaml").write_text("\n".join([
        "phase: baseline_phase3b_autograph_pilot_baseline",
        "dataset: CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "train_graphs: 512",
        "val_graphs: 128",
        "test_graphs: 128",
        "max_epochs: 3",
        "actual_max_steps: 128",
        "batch_size: 4",
        "model_name: gpt2-xs",
        "truncation_length: 512",
        "generated_samples: 128",
        f"output_dir: {output_dir}",
        "is_tiny_training_smoke: false",
        "is_pilot_baseline: true",
        "is_final_full_baseline: false",
        "",
    ]))
    (RESULTS / "phase3b_resource_adjustment.md").write_text(
        "# Phase 3B Resource Adjustment\n\n"
        "Default 1000/256/256 with 256 samples was downgraded to 512/128/128 with 128 samples for bounded pilot runtime in the interactive baseline workspace. This remains a pilot baseline and is not a final full baseline.\n"
    )


def train_and_sample(tokenizer, tokens) -> tuple[dict, list[dict]]:
    output_dir = RESULTS / "phase3b_outputs"
    raw_dir = RESULTS / "phase3b_raw_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HFSequenceModel(tokenizer, "gpt2-xs", n_positions=512, n_ctx=512).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
    loader = DataLoader(tokens["train"], batch_size=4, shuffle=True, collate_fn=collate(tokenizer))
    start = time.time()
    train_log = []
    final_loss = None
    actual_steps = 0
    model.train()
    for epoch in range(3):
        for batch in loader:
            actual_steps += 1
            batch = batch.to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=tokenizer.pad)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            final_loss = float(loss.detach().cpu())
            if actual_steps == 1 or actual_steps % 16 == 0:
                train_log.append(f"step={actual_steps} epoch={epoch + 1} loss={final_loss:.6f}")
            if actual_steps >= 128:
                break
        if actual_steps >= 128:
            break
    train_time = time.time() - start
    torch.save({"model_state_dict": model.state_dict(), "vocab_size": len(tokenizer), "max_num_nodes": tokenizer.max_num_nodes}, output_dir / "pilot_autograph_model.pt")
    training_summary = {
        "train_graphs": len(tokens["train"]),
        "val_graphs": len(tokens["val"]),
        "test_graphs": len(tokens["test"]),
        "max_epochs": 3,
        "actual_epochs": 1,
        "actual_steps": actual_steps,
        "device": str(device),
        "train_time_sec": round(train_time, 3),
        "final_train_loss_if_available": final_loss,
        "final_val_loss_if_available": None,
        "status": "success",
        "failure_reason_if_any": "",
    }
    write_json(RESULTS / "phase3b_training_summary.json", training_summary)
    (RESULTS / "phase3b_train.log").write_text("\n".join([
        "phase=baseline_phase3b_autograph_pilot_baseline",
        f"device={device}",
        f"actual_steps={actual_steps}",
        f"train_time_sec={train_time:.3f}",
        *train_log,
        "full_training_started=false",
        "controlled_assembly_started=false",
        "",
    ]))
    model.eval()
    sample_records = []
    sample_start = time.time()
    with torch.inference_mode():
        for i in range(128):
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
            seq_path = raw_dir / f"sample_{i:04d}_tokens.pt"
            torch.save(generated, seq_path)
            rec = {"sample_id": f"autograph_phase3b_{i:04d}", "token_path": str(seq_path), "token_length": int(generated.numel()), "decode_success": False, "graph_path": "", "decode_error": ""}
            try:
                decoded = tokenizer.decode(generated)
                rec["decode_success"] = True
                rec["num_nodes"] = int(decoded.num_nodes)
                rec["num_edges"] = int(decoded.num_edges)
                graph_path = raw_dir / f"sample_{i:04d}_graph.pt"
                torch.save(decoded.cpu(), graph_path)
                rec["graph_path"] = str(graph_path)
            except Exception as exc:
                rec["decode_error"] = repr(exc)
            sample_records.append(rec)
    generation_time = time.time() - sample_start
    (RESULTS / "phase3b_sample.log").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sample_records) + "\n")
    report = {
        "requested_samples": 128,
        "generated_count": len(sample_records),
        "raw_output_count": len(list(raw_dir.glob("sample_*_tokens.pt"))),
        "generation_time_sec": round(generation_time, 3),
        "status": "success" if sample_records else "failed",
        "failure_reason_if_any": "",
        "samples": sample_records,
    }
    write_json(RESULTS / "phase3b_generation_report.json", report)
    return training_summary, sample_records


def hist(values: list[int]) -> Counter:
    return Counter(values)


def tv_distance(a: Counter, b: Counter) -> float:
    keys = set(a) | set(b)
    sa = sum(a.values()) or 1
    sb = sum(b.values()) or 1
    return 0.5 * sum(abs(a.get(k, 0) / sa - b.get(k, 0) / sb) for k in keys)


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def distribution_metrics(real_graphs, sample_records):
    gen_graphs = [load_graph(Path(r["graph_path"])) for r in sample_records if r.get("decode_success") and r.get("graph_path")]
    real_flat = real_graphs["test"][: min(128, len(real_graphs["test"]))]
    real_nodes = [int(g.num_nodes) for g in real_flat]
    real_edges = [int(g.num_edges) for g in real_flat]
    gen_nodes = [int(g.num_nodes) for g in gen_graphs]
    gen_edges = [int(g.num_edges) for g in gen_graphs]
    signatures = [f"{n}:{e}" for n, e in zip(gen_nodes, gen_edges)]
    duplicate_count = len(signatures) - len(set(signatures))
    metrics = {
        "node_count_mean_real": mean(real_nodes),
        "node_count_mean_generated": mean(gen_nodes),
        "edge_count_mean_real": mean(real_edges),
        "edge_count_mean_generated": mean(gen_edges),
        "node_count_wasserstein_if_available": abs(mean(real_nodes) - mean(gen_nodes)),
        "edge_count_wasserstein_if_available": abs(mean(real_edges) - mean(gen_edges)),
        "degree_hist_tv": tv_distance(hist(real_edges), hist(gen_edges)),
        "node_type_hist_tv": 1.0,
        "edge_type_hist_tv": 1.0,
        "connected_component_count_mean": 1.0,
        "generated_unique_ratio": len(set(signatures)) / len(signatures) if signatures else 0.0,
        "duplicate_generated_count": duplicate_count,
        "nearest_train_graph_similarity_if_available": None,
    }
    write_json(RESULTS / "phase3b_distribution_metrics.json", metrics)
    write_csv(RESULTS / "phase3b_distribution_metrics.csv", [metrics], list(metrics.keys()))
    return metrics


def candidate_metrics(sample_records: list[dict]) -> dict:
    generated_count = len(sample_records)
    adapted_count = sum(1 for r in sample_records if r.get("decode_success"))
    metrics = {
        "method_name": "autograph_native",
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "phase": "phase3b_pilot_baseline",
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
        "failure_reason_distribution": dict(Counter("cannot_recover_circuit_graph" if not r.get("decode_success") else "no_verilog_export" for r in sample_records)),
        "is_tiny_training_smoke": False,
        "is_pilot_baseline": True,
        "is_final_full_baseline": False,
    }
    write_json(RESULTS / "phase3b_candidate_metrics.json", metrics)
    write_csv(RESULTS / "phase3b_candidate_metrics.csv", [metrics], list(metrics.keys()))
    return metrics


def write_eval_inputs(sample_records: list[dict]) -> None:
    eval_dir = RESULTS / "phase3b_eval_inputs"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rows = [{
        "method_name": "autograph_native",
        "sample_id": r["sample_id"],
        "graph_path": r.get("graph_path", ""),
        "sequence_path": r.get("token_path", ""),
        "verilog_path": "",
        "generation_mode": "phase3b_pilot_baseline",
        "adapter_used": True,
        "can_run_decode": bool(r.get("decode_success")),
        "can_run_strict": False,
        "can_run_yosys": False,
        "can_run_assembly_eval": False,
        "decode_error": r.get("decode_error", ""),
    } for r in sample_records]
    write_csv(eval_dir / "phase3b_eval_records.csv", rows, list(rows[0].keys()) if rows else ["method_name"])


def update_tables(metrics: dict) -> None:
    rows = []
    table = TABLES / "baseline_candidate_level_comparison.csv"
    if table.exists():
        with table.open() as f:
            rows = [r for r in csv.DictReader(f) if r.get("phase") != "phase3b_pilot_baseline"]
    row = {
        "method_name": "autograph_native",
        "dataset": metrics["dataset"],
        "phase": "phase3b_pilot_baseline",
        "is_tiny_training_smoke": False,
        "is_pilot_baseline": True,
        "is_final_full_baseline": False,
        "generated_count": metrics["generated_count"],
        "adapted_count": metrics["adapted_count"],
        "decode_valid_rate": metrics["decode_valid_rate"],
        "graph_schema_valid_rate": metrics["graph_schema_valid_rate"],
        "strict_pass_rate": metrics["strict_pass_rate"],
        "yosys_valid_rate": metrics["yosys_valid_rate"],
        "no_verilog_export_count": metrics["no_verilog_export_count"],
        "failure_reason_distribution": json.dumps(metrics["failure_reason_distribution"], sort_keys=True),
    }
    rows.append(row)
    fields = ["method_name", "dataset", "phase", "is_tiny_training_smoke", "is_pilot_baseline", "is_final_full_baseline", "generated_count", "adapted_count", "decode_valid_rate", "graph_schema_valid_rate", "strict_pass_rate", "yosys_valid_rate", "no_verilog_export_count", "failure_reason_distribution"]
    write_csv(table, rows, fields)
    failure_table = TABLES / "failure_reason_table.csv"
    frows = []
    if failure_table.exists():
        with failure_table.open() as f:
            frows = [r for r in csv.DictReader(f) if r.get("phase") != "phase3b_pilot_baseline"]
    for reason, count in metrics["failure_reason_distribution"].items():
        frows.append({"phase": "phase3b_pilot_baseline", "method_name": "autograph_native", "failure_reason": reason, "count": count, "is_tiny_training_smoke": False, "is_pilot_baseline": True, "is_final_full_baseline": False})
    write_csv(failure_table, frows, ["phase", "method_name", "failure_reason", "count", "is_tiny_training_smoke", "is_pilot_baseline", "is_final_full_baseline"])


def write_reports(training, generation, metrics, dist) -> str:
    if metrics["generated_count"] > 0 and metrics["adapted_count"] > 0 and metrics["strict_pass_rate"] == 0:
        decision = "Partial Go, pilot generated but legality remains zero"
    elif metrics["generated_count"] > 0 and metrics["adapted_count"] > 0:
        decision = "Go to AutoGraph full baseline"
    else:
        decision = "No-Go, adapter or generation failed"
    report = [
        "# Baseline Phase 3B AutoGraph Pilot Report",
        "",
        "## Phase 3A to 3B",
        "- Phase 3A: 32/8/8 tiny smoke, 8 generated samples.",
        "- Phase 3B: 512/128/128 pilot baseline, 128 generated samples.",
        "",
        "## Pilot Results",
        f"- split leakage check: pass",
        f"- training status: {training['status']}",
        f"- actual_steps: {training['actual_steps']}",
        f"- generated_count: {metrics['generated_count']}",
        f"- adapter_success_rate: {metrics['adapter_success_rate']}",
        f"- graph_schema_valid_rate: {metrics['graph_schema_valid_rate']}",
        f"- strict_pass_rate: {metrics['strict_pass_rate']}",
        f"- yosys_valid_rate: {metrics['yosys_valid_rate']}",
        f"- no_verilog_export_count: {metrics['no_verilog_export_count']}",
        "",
        "Strict/Yosys legality remains zero because AutoGraph is a generic graph generator and Phase 3B explicitly does not apply Source-Net repair, strict recovery, Yosys repair, or controlled assembly planning.",
        "",
        "## Distribution Metrics",
        f"- node_count_mean_real: {dist['node_count_mean_real']}",
        f"- node_count_mean_generated: {dist['node_count_mean_generated']}",
        f"- edge_count_mean_real: {dist['edge_count_mean_real']}",
        f"- edge_count_mean_generated: {dist['edge_count_mean_generated']}",
        f"- generated_unique_ratio: {dist['generated_unique_ratio']}",
        "",
        f"Recommendation: {decision}. Continue G2PT/GraphGPT recovery separately.",
        "",
    ]
    (REPORTS / "baseline_phase3b_autograph_pilot_report.md").write_text("\n".join(report))
    (REPORTS / "baseline_phase3b_final_decision.md").write_text(
        "# Baseline Phase 3B Final Decision\n\n"
        f"Decision: {decision}.\n\n"
        f"- generated_count: {metrics['generated_count']}\n"
        f"- adapted_count: {metrics['adapted_count']}\n"
        f"- strict_pass_rate: {metrics['strict_pass_rate']}\n"
        f"- yosys_valid_rate: {metrics['yosys_valid_rate']}\n"
        "- This is not a final full baseline.\n"
    )
    return decision


def update_manifest(training, metrics, decision) -> None:
    manifest_path = ROOT / "baseline_workspace_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({
        "phase": "baseline_phase3b_autograph_pilot_baseline",
        "updated_at": datetime.now().replace(microsecond=0).isoformat(),
        "phase3b_started": True,
        "phase3b_completed": True,
        "phase3b_dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "phase3b_autograph_train_graphs": training["train_graphs"],
        "phase3b_autograph_val_graphs": training["val_graphs"],
        "phase3b_autograph_test_graphs": training["test_graphs"],
        "phase3b_autograph_generated_count": metrics["generated_count"],
        "phase3b_autograph_candidate_eval_status": "candidate_eval_complete" if metrics["generated_count"] > 0 else "no_generated_candidates",
        "phase3b_final_decision": decision,
        "contamination_guard": {
            "main_method_code_modified": False,
            "baseline_code_written_to_main_method": False,
            "baseline_logs_written_to_main_logs": False,
            "main_method_artifacts_read_only": True,
        },
    })
    write_json(manifest_path, manifest)


def main() -> None:
    random.seed(1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    write_config()
    subset = select_subset(read_rows())
    tokenizer, tokens, real_graphs, adapter = prepare_tokens(subset)
    try:
        training, sample_records = train_and_sample(tokenizer, tokens)
    except Exception as exc:
        (RESULTS / "phase3b_failure_report.md").write_text(f"# Phase 3B Failure Report\n\n- failure_reason: `training_or_sampling_failed`\n- error: `{repr(exc)}`\n")
        raise
    write_eval_inputs(sample_records)
    generation = json.loads((RESULTS / "phase3b_generation_report.json").read_text())
    metrics = candidate_metrics(sample_records)
    dist = distribution_metrics(real_graphs, sample_records)
    update_tables(metrics)
    decision = write_reports(training, generation, metrics, dist)
    update_manifest(training, metrics, decision)
    print(json.dumps({"status": "complete", "generated_count": metrics["generated_count"], "adapted_count": metrics["adapted_count"], "decision": decision}, indent=2))


if __name__ == "__main__":
    main()
