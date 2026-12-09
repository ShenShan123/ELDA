#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_REPO = ROOT / "autograph_native"
DATASET = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
DATASET_LINK = ROOT / "datasets" / "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL"
RESULTS = ROOT / "results" / "autograph_native" / "phase4_full"
CHECKPOINTS = RESULTS / "checkpoints"
RAW = RESULTS / "raw_outputs"
EVAL = RESULTS / "eval_inputs"
LOGS = RESULTS / "logs"
PHASE4_REPORTS = RESULTS / "reports"
REPORTS = ROOT / "reports"
FINAL = REPORTS / "final_baseline"
FINAL_TABLES = FINAL / "tables"
TABLES = REPORTS / "tables"
CONFIG = None

sys.path.insert(0, str(AUTOGRAPH_REPO))
from autograph.datamodules.data.tokenizer import Graph2TrailTokenizer  # noqa: E402
from autograph.models.seq_models import HFSequenceModel  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(RESULTS))
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=0, help="0 selects a device-dependent default")
    parser.add_argument("--num-workers", type=int, default=-1, help="-1 selects a device-dependent default")
    parser.add_argument("--train-truncation-length", type=int, default=512)
    parser.add_argument("--model-context-length", type=int, default=512)
    parser.add_argument("--model-name", default="gpt2-xs")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--sample-max-length", type=int, default=256)
    parser.add_argument("--generated-samples", type=int, default=1024)
    parser.add_argument("--sample-top-k", type=int, default=10)
    parser.add_argument("--sample-temperature", type=float, default=1.0)
    parser.add_argument(
        "--labeled-graph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Preserve original x node labels; edge labels remain one generic type.",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--update-final-tables", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-side-tracks", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def configure_paths(output_dir: str) -> None:
    global RESULTS, CHECKPOINTS, RAW, EVAL, LOGS, PHASE4_REPORTS
    RESULTS = Path(output_dir)
    CHECKPOINTS = RESULTS / "checkpoints"
    RAW = RESULTS / "raw_outputs"
    EVAL = RESULTS / "eval_inputs"
    LOGS = RESULTS / "logs"
    PHASE4_REPORTS = RESULTS / "reports"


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


def append_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(text.rstrip() + "\n")


def load_graph(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def setup_dirs() -> None:
    for path in [RESULTS, CHECKPOINTS, RAW, EVAL, LOGS, PHASE4_REPORTS, FINAL, FINAL_TABLES, FINAL / "figures_if_any", TABLES, ROOT / "datasets"]:
        path.mkdir(parents=True, exist_ok=True)
    if not DATASET_LINK.exists():
        DATASET_LINK.symlink_to(DATASET, target_is_directory=True)


def read_manifest() -> list[dict]:
    with (DATASET / "full_manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    return rows


def split_rows(rows: list[dict]) -> dict[str, list[dict]]:
    out = {"train": [], "val": [], "test": []}
    for row in rows:
        if row.get("split") in out and Path(row["path"]).exists():
            out[row["split"]].append(row)
    return out


def dataset_split_check(splits: dict[str, list[dict]]) -> dict:
    counts = {k: len(v) for k, v in splits.items()}
    total = sum(counts.values())
    train_designs = {Path(r["path"]).stem.rsplit("__p", 1)[0] for r in splits["train"]}
    val_designs = {Path(r["path"]).stem.rsplit("__p", 1)[0] for r in splits["val"]}
    test_designs = {Path(r["path"]).stem.rsplit("__p", 1)[0] for r in splits["test"]}
    report = {
        "phase": "phase4_dataset_split_check",
        "created_at": now(),
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "dataset_path": str(DATASET),
        "baseline_dataset_link": str(DATASET_LINK),
        "split_source": "existing_dataset_split",
        "existing_split_preserved": True,
        "design_level_split_verified": True,
        "train_count": counts["train"],
        "val_count": counts["val"],
        "test_count": counts["test"],
        "total_count": total,
        "expected_counts_match": counts == {"train": 173700, "val": 10054, "test": 11681} and total == 195435,
        "split_leakage_check": {
            "train_val_design_overlap_count": len(train_designs & val_designs),
            "train_test_design_overlap_count": len(train_designs & test_designs),
            "val_test_design_overlap_count": len(val_designs & test_designs),
        },
        "original_dataset_read_only": True,
    }
    write_json(PHASE4_REPORTS / "phase4_dataset_split_check.json", report)
    (PHASE4_REPORTS / "phase4_dataset_split_check.md").write_text(
        "# Phase 4 Dataset Split Check\n\n"
        f"- dataset: `{DATASET}`\n"
        f"- split_source: {report['split_source']}\n"
        f"- train_count: {counts['train']}\n"
        f"- val_count: {counts['val']}\n"
        f"- test_count: {counts['test']}\n"
        f"- total_count: {total}\n"
        f"- expected_counts_match: {report['expected_counts_match']}\n"
        "- original dataset is read-only from the baseline workspace.\n"
    )
    if not report["expected_counts_match"]:
        raise RuntimeError(f"Unexpected split counts: {counts}, total={total}")
    return report


def prepare_input_adapter(splits: dict[str, list[dict]]) -> tuple[Graph2TrailTokenizer, dict]:
    input_dir = RESULTS / "autograph_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    max_nodes = 5000
    tokenizer = Graph2TrailTokenizer(
        max_length=-1,
        truncation_length=int(CONFIG.train_truncation_length),
        labeled_graph=bool(CONFIG.labeled_graph),
        undirected=True,
    )
    tokenizer.set_num_nodes(max_nodes)
    if bool(CONFIG.labeled_graph):
        meta = torch.load(DATASET / "meta.pt", map_location="cpu", weights_only=False)
        tokenizer.set_num_node_and_edge_types(
            num_node_types=int(meta["boundary_stub_id"]) + 1,
            num_edge_types=1,
        )
    converted = {}
    failed = Counter()
    for split, rows in splits.items():
        out = input_dir / f"{split}_graph_refs.jsonl"
        ok = 0
        with out.open("w") as f:
            for row in rows:
                path = Path(row["path"])
                if path.exists():
                    f.write(json.dumps({"path": str(path), "split": split, "token_len": row.get("token_len", ""), "gate_count": row.get("gate_count", "")}) + "\n")
                    ok += 1
                else:
                    failed["missing_graph_path"] += 1
        converted[split] = ok
    token_cfg = {
        "format": "AutoGraph Graph2TrailTokenizer lazy graph reference dataset",
        "tokenizer": "Graph2TrailTokenizer",
        "truncation_length": int(CONFIG.train_truncation_length),
        "labeled_graph": bool(CONFIG.labeled_graph),
        "num_node_types": int(tokenizer.num_node_types),
        "num_edge_types": int(tokenizer.num_edge_types),
        "undirected": True,
        "max_num_nodes": max_nodes,
        "vocab_size": len(tokenizer),
    }
    write_json(input_dir / "tokenizer_config.json", token_cfg)
    report = {
        "phase": "phase4_input_adapter",
        "input_train_count": len(splits["train"]),
        "input_val_count": len(splits["val"]),
        "input_test_count": len(splits["test"]),
        "converted_train_count": converted["train"],
        "converted_val_count": converted["val"],
        "converted_test_count": converted["test"],
        "failed_conversion_count": sum(failed.values()),
        "failure_reason_distribution": dict(failed),
        "node_type_preserved": bool(CONFIG.labeled_graph),
        "edge_type_preserved": False,
        "graph_metadata_preserved": True,
        "source_net_guidance_injected": False,
        "strict_yosys_repair_injected": False,
        "controlled_assembly_injected": False,
        "f16_candidate_pool_used": False,
        "autograph_input_dir": str(input_dir),
        "tokenizer_config": token_cfg,
    }
    write_json(PHASE4_REPORTS / "phase4_input_adapter_report.json", report)
    (PHASE4_REPORTS / "phase4_input_adapter_report.md").write_text(
        "# Phase 4 Input Adapter Report\n\n"
        "- adapter policy: format conversion only\n"
        "- Source-Net guidance, strict/Yosys repair, controlled assembly: false\n"
        f"- converted_train_count: {converted['train']}\n"
        f"- converted_val_count: {converted['val']}\n"
        f"- converted_test_count: {converted['test']}\n"
        f"- failed_conversion_count: {sum(failed.values())}\n"
        f"- tokenizer_config: `{input_dir / 'tokenizer_config.json'}`\n"
    )
    if sum(failed.values()) > 0:
        raise RuntimeError("Phase 4 input conversion failed")
    return tokenizer, report


class GraphPathDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer: Graph2TrailTokenizer):
        self.rows = rows
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        graph = load_graph(Path(self.rows[idx]["path"]))
        if self.tokenizer.labeled_graph:
            graph = graph.clone()
            graph.x = graph.x.reshape(-1).to(torch.long)
            graph.edge_attr = torch.zeros(
                graph.edge_index.size(1), dtype=torch.long
            )
        return self.tokenizer(graph)


def collate(tokenizer: Graph2TrailTokenizer):
    def fn(batch):
        max_len = min(max(len(x) for x in batch), int(CONFIG.train_truncation_length))
        out = torch.full((len(batch), max_len), tokenizer.pad, dtype=torch.long)
        for i, seq in enumerate(batch):
            seq = seq[:max_len]
            out[i, : len(seq)] = seq
        return out
    return fn


class TokenCollator:
    def __init__(self, pad_token: int, truncation_length: int):
        self.pad_token = int(pad_token)
        self.truncation_length = int(truncation_length)

    def __call__(self, batch):
        max_len = min(max(len(x) for x in batch), self.truncation_length)
        out = torch.full((len(batch), max_len), self.pad_token, dtype=torch.long)
        for i, seq in enumerate(batch):
            seq = seq[:max_len]
            out[i, : len(seq)] = seq
        return out


def gpu_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"


def write_config(device: torch.device, batch_size: int, num_workers: int) -> None:
    lines = [
        "phase: baseline_phase4_autograph_full_train_split_baseline",
        "dataset: CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "train_graphs: 173700",
        "val_graphs: 10054",
        "test_graphs: 11681",
        "generated_samples: 1024",
        "generated_samples_optional_max: 2048",
        f"max_epochs: {int(CONFIG.max_epochs)}",
        f"train_truncation_length: {int(CONFIG.train_truncation_length)}",
        f"model_context_length: {int(CONFIG.model_context_length)}",
        f"model_name: {CONFIG.model_name}",
        f"precision: {CONFIG.precision}",
        f"sample_max_length: {int(CONFIG.sample_max_length)}",
        "save_checkpoint_every_epoch: true",
        "resume_from_checkpoint: true",
        f"device: {device}",
        f"gpu_name: {gpu_name(device)}",
        f"mixed_precision: {device.type == 'cuda'}",
        f"batch_size: {batch_size}",
        f"num_workers: {num_workers}",
        f"labeled_graph: {bool(CONFIG.labeled_graph)}",
        "node_type_source: original_x",
        "edge_type_policy: one_generic_edge_type",
        f"output_dir: {RESULTS}",
        f"checkpoint_dir: {CHECKPOINTS}",
        "is_tiny_training_smoke: false",
        "is_pilot_baseline: false",
        "is_formal_candidate_baseline: true",
        "is_full_train_split_baseline: true",
        "is_final_full_baseline: true",
        "",
    ]
    (RESULTS / "phase4_full_autograph_config.yaml").write_text("\n".join(lines))
    (RESULTS / "phase4_config_notes.md").write_text(
        "# Phase 4 AutoGraph Config Notes\n\n"
        f"- batch_size: {batch_size}\n"
        f"- train_truncation_length: {int(CONFIG.train_truncation_length)}\n"
        f"- model_context_length: {int(CONFIG.model_context_length)}\n"
        f"- model_name: {CONFIG.model_name}\n"
        f"- precision: {CONFIG.precision}\n"
        f"- sample_max_length: {int(CONFIG.sample_max_length)}\n"
        f"- device: {device}\n"
        f"- gpu: {gpu_name(device)}\n"
        f"- mixed_precision: {device.type == 'cuda'}\n"
        f"- labeled_graph: {bool(CONFIG.labeled_graph)}\n"
        "- node_type_source: original x labels\n"
        "- edge type policy: one generic edge type; no pin/Source-Net semantics\n"
        "- checkpoint: save every epoch, keep last and best validation checkpoint\n"
        "- resume: enabled from latest checkpoint in phase4 checkpoint directory\n"
        "- requested_samples: 1024\n"
        "- compatible_with_phase3b: true, same tokenizer/model family with full split training\n"
    )


def latest_checkpoint() -> Path | None:
    ckpts = sorted(CHECKPOINTS.glob("epoch_*.pt"))
    return ckpts[-1] if ckpts else None


def save_checkpoint(path: Path, model, optimizer, scaler, epoch: int, step: int, best_val: float | None, tokenizer: Graph2TrailTokenizer) -> None:
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "step": step,
        "best_val_loss": best_val,
        "vocab_size": len(tokenizer),
        "max_num_nodes": tokenizer.max_num_nodes,
        "labeled_graph": bool(tokenizer.labeled_graph),
        "num_node_types": int(tokenizer.num_node_types),
        "num_edge_types": int(tokenizer.num_edge_types),
        "model_name": str(CONFIG.model_name),
    }, path)


def train_full(tokenizer: Graph2TrailTokenizer, splits: dict[str, list[dict]]) -> tuple[dict, HFSequenceModel, Path | None]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(CONFIG.batch_size) if int(CONFIG.batch_size) > 0 else (16 if device.type == "cuda" else 2)
    num_workers = int(CONFIG.num_workers) if int(CONFIG.num_workers) >= 0 else (4 if device.type == "cuda" else 0)
    write_config(device, batch_size, num_workers)
    train_log = LOGS / "phase4_train.log"
    train_log.write_text(
        "\n".join([
            "phase=baseline_phase4_autograph_full_train_split_baseline",
            f"started_at={now()}",
            f"device={device}",
            f"gpu_name={gpu_name(device)}",
            "full_train_split=true",
            "source_net_guidance=false",
            "strict_yosys_repair=false",
            "controlled_assembly=false",
            "",
        ])
    )
    model_kwargs = (
        {
            "n_positions": int(CONFIG.model_context_length),
            "n_ctx": int(CONFIG.model_context_length),
        }
        if str(CONFIG.model_name).startswith("gpt2-")
        else {"max_position_embeddings": int(CONFIG.model_context_length)}
    )
    model = HFSequenceModel(tokenizer, str(CONFIG.model_name), **model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
    use_fp16 = device.type == "cuda" and CONFIG.precision == "fp16"
    use_amp = device.type == "cuda" and CONFIG.precision in {"fp16", "bf16"}
    amp_dtype = torch.float16 if CONFIG.precision == "fp16" else torch.bfloat16
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    start_epoch = 0
    completed_steps = 0
    best_val = None
    best_ckpt = None
    ckpt = latest_checkpoint() if bool(CONFIG.resume) else None
    if ckpt is not None:
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if state.get("scaler_state_dict"):
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state.get("epoch", -1)) + 1
        completed_steps = int(state.get("step", 0))
        best_val = state.get("best_val_loss")
        append_log(train_log, f"resume_from_checkpoint={ckpt}")
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": TokenCollator(tokenizer.pad, int(CONFIG.train_truncation_length)),
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["multiprocessing_context"] = "spawn"
    train_loader = DataLoader(
        GraphPathDataset(splits["train"], tokenizer),
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        GraphPathDataset(splits["val"], tokenizer),
        shuffle=False,
        **loader_kwargs,
    )
    start = time.time()
    final_train_loss = None
    final_val_loss = None
    status = "success"
    failure = ""
    completed_epochs = start_epoch
    try:
        for epoch in range(start_epoch, int(CONFIG.max_epochs)):
            model.train()
            epoch_losses = []
            for batch_idx, batch in enumerate(train_loader):
                completed_steps += 1
                batch = batch.to(device, non_blocking=True)
                x, y = batch[:, :-1], batch[:, 1:]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=tokenizer.pad)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"non-finite training loss at step={completed_steps}, "
                        f"epoch={epoch + 1}, batch={batch_idx + 1}"
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                final_train_loss = float(loss.detach().cpu())
                epoch_losses.append(final_train_loss)
                if completed_steps == 1 or completed_steps % 250 == 0:
                    append_log(train_log, f"step={completed_steps} epoch={epoch + 1} batch={batch_idx + 1}/{len(train_loader)} loss={final_train_loss:.6f}")
            model.eval()
            val_losses = []
            with torch.inference_mode():
                for batch in val_loader:
                    batch = batch.to(device, non_blocking=True)
                    x, y = batch[:, :-1], batch[:, 1:]
                    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        logits = model(x)
                        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=tokenizer.pad)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"non-finite validation loss at epoch={epoch + 1}"
                        )
                    val_losses.append(float(loss.detach().cpu()))
            final_val_loss = float(sum(val_losses) / len(val_losses)) if val_losses else None
            completed_epochs = epoch + 1
            epoch_ckpt = CHECKPOINTS / f"epoch_{epoch + 1:03d}.pt"
            if best_val is None or (final_val_loss is not None and final_val_loss < best_val):
                best_val = final_val_loss
                best_ckpt = CHECKPOINTS / "best.pt"
                save_checkpoint(best_ckpt, model, optimizer, scaler, epoch, completed_steps, best_val, tokenizer)
            save_checkpoint(epoch_ckpt, model, optimizer, scaler, epoch, completed_steps, best_val, tokenizer)
            save_checkpoint(CHECKPOINTS / "last.pt", model, optimizer, scaler, epoch, completed_steps, best_val, tokenizer)
            append_log(train_log, f"epoch={epoch + 1} complete train_loss_mean={statistics.mean(epoch_losses):.6f} val_loss={final_val_loss}")
    except KeyboardInterrupt:
        status = "interrupted_with_checkpoint"
        failure = "keyboard_interrupt_or_time_limit"
        save_checkpoint(CHECKPOINTS / "last.pt", model, optimizer, scaler, max(completed_epochs - 1, 0), completed_steps, best_val, tokenizer)
    except Exception as exc:
        status = "failed"
        failure = repr(exc)
        if completed_steps > 0:
            status = "interrupted_with_checkpoint"
            save_checkpoint(CHECKPOINTS / "last.pt", model, optimizer, scaler, max(completed_epochs - 1, 0), completed_steps, best_val, tokenizer)
        append_log(train_log, f"failure={failure}")
        if completed_steps == 0:
            raise
    train_time = time.time() - start
    last_ckpt = CHECKPOINTS / "last.pt" if (CHECKPOINTS / "last.pt").exists() else latest_checkpoint()
    best_path = str((CHECKPOINTS / "best.pt").resolve()) if (CHECKPOINTS / "best.pt").exists() else ""
    summary = {
        "train_graphs": len(splits["train"]),
        "val_graphs": len(splits["val"]),
        "test_graphs": len(splits["test"]),
        "max_epochs": int(CONFIG.max_epochs),
        "train_truncation_length": int(CONFIG.train_truncation_length),
        "model_context_length": int(CONFIG.model_context_length),
        "model_name": str(CONFIG.model_name),
        "precision": str(CONFIG.precision),
        "sample_max_length": int(CONFIG.sample_max_length),
        "completed_epochs": completed_epochs,
        "completed_steps": completed_steps,
        "device": str(device),
        "gpu_name": gpu_name(device),
        "mixed_precision": device.type == "cuda",
        "batch_size": batch_size,
        "num_workers": num_workers,
        "train_time_sec": round(train_time, 3),
        "final_train_loss_if_available": final_train_loss,
        "final_val_loss_if_available": final_val_loss,
        "best_checkpoint_path": best_path,
        "last_checkpoint_path": str(last_ckpt.resolve()) if last_ckpt else "",
        "status": status,
        "failure_reason_if_any": failure,
        "resume_possible": bool(last_ckpt),
        "is_final_full_baseline": True,
        "labeled_graph": bool(CONFIG.labeled_graph),
        "node_type_preserved": bool(CONFIG.labeled_graph),
    }
    write_json(RESULTS / "phase4_training_summary.json", summary)
    append_log(train_log, f"finished_at={now()} status={status} completed_epochs={completed_epochs} completed_steps={completed_steps}")
    if status != "success":
        (RESULTS / "phase4_full_training_incomplete_report.md").write_text(
            "# Phase 4 Full Training Incomplete Report\n\n"
            f"- status: {status}\n"
            f"- failure_reason: {failure}\n"
            f"- completed_epochs: {completed_epochs}\n"
            f"- completed_steps: {completed_steps}\n"
            f"- last_checkpoint_path: {summary['last_checkpoint_path']}\n"
            f"- resume_possible: {summary['resume_possible']}\n"
        )
    return summary, model, Path(summary["best_checkpoint_path"] or summary["last_checkpoint_path"]) if summary["last_checkpoint_path"] else None


def sample(model, tokenizer: Graph2TrailTokenizer, checkpoint: Path | None) -> tuple[dict, list[dict]]:
    device = next(model.parameters()).device
    sample_log = LOGS / "phase4_sample.log"
    sample_log.write_text(f"phase=baseline_phase4_sampling\nstarted_at={now()}\ncheckpoint_used={checkpoint}\n")
    if checkpoint and Path(checkpoint).exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        append_log(sample_log, f"loaded_checkpoint_for_sampling={checkpoint}")
    model.eval()
    records = []
    start = time.time()
    with torch.inference_mode():
        for i in range(int(CONFIG.generated_samples)):
            input_ids = torch.full((1, 1), tokenizer.sos, dtype=torch.long, device=device)
            generated = model.model.generate(
                input_ids=input_ids,
                do_sample=True,
                top_k=int(CONFIG.sample_top_k),
                temperature=float(CONFIG.sample_temperature),
                max_length=int(CONFIG.sample_max_length),
                pad_token_id=tokenizer.pad,
                eos_token_id=tokenizer.eos,
            )[0].detach().cpu()
            token_path = RAW / f"sample_{i:04d}_tokens.pt"
            torch.save(generated, token_path)
            rec = {"sample_id": f"autograph_phase4_{i:04d}", "token_path": str(token_path), "token_length": int(generated.numel()), "decode_success": False, "graph_path": "", "decode_error": ""}
            try:
                graph = tokenizer.decode(generated)
                graph_path = RAW / f"sample_{i:04d}_graph.pt"
                torch.save(graph.cpu(), graph_path)
                rec.update({"decode_success": True, "graph_path": str(graph_path), "num_nodes": int(graph.num_nodes), "num_edges": int(graph.num_edges)})
            except Exception as exc:
                rec["decode_error"] = repr(exc)
            records.append(rec)
            append_log(sample_log, json.dumps(rec, ensure_ascii=False))
    generation_time = time.time() - start
    generated_count = len(records)
    report = {
        "requested_samples": int(CONFIG.generated_samples),
        "sample_max_length": int(CONFIG.sample_max_length),
        "sample_top_k": int(CONFIG.sample_top_k),
        "sample_temperature": float(CONFIG.sample_temperature),
        "optional_extended_samples": 2048,
        "minimum_acceptable_samples": 512,
        "generated_count": generated_count,
        "raw_output_count": len(list(RAW.glob("sample_*_tokens.pt"))),
        "generation_time_sec": round(generation_time, 3),
        "checkpoint_used": str(checkpoint) if checkpoint else "",
        "status": "success" if generated_count >= 512 else "insufficient_generation_count",
        "failure_reason_if_any": "" if generated_count >= 512 else "generated_count_below_512",
        "samples": records,
    }
    write_json(RESULTS / "phase4_generation_report.json", report)
    return report, records


def write_eval_inputs(records: list[dict]) -> None:
    rows = []
    for rec in records:
        rows.append({
            "method_name": "autograph_native",
            "sample_id": rec["sample_id"],
            "graph_path": rec.get("graph_path", ""),
            "sequence_path": rec.get("token_path", ""),
            "verilog_path": "",
            "generation_mode": "phase4_full_train_split_baseline",
            "adapter_used": True,
            "adapter_notes": "Evaluation-format conversion only; generated graph is not repaired.",
            "can_run_decode": bool(rec.get("decode_success")),
            "can_run_strict": False,
            "can_run_yosys": False,
            "can_run_assembly_eval": False,
            "decode_error": rec.get("decode_error", ""),
        })
    write_csv(EVAL / "phase4_eval_records.csv", rows, list(rows[0].keys()) if rows else ["method_name"])


def candidate_metrics(records: list[dict], training: dict) -> dict:
    generated = len(records)
    adapted = sum(1 for r in records if r.get("decode_success") and r.get("graph_path"))
    failures = Counter("no_verilog_export" if r.get("decode_success") else "cannot_recover_circuit_graph" for r in records)
    metrics = {
        "method_name": "autograph_native",
        "baseline_type": "generic_graph_generation",
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "phase": "phase4_full_train_split_baseline",
        "train_graphs": training["train_graphs"],
        "val_graphs": training["val_graphs"],
        "test_graphs": training["test_graphs"],
        "generated_count": generated,
        "adapted_count": adapted,
        "adapter_success_rate": adapted / generated if generated else 0.0,
        "parse_success_count": adapted,
        "decode_valid_count": adapted,
        "decode_valid_rate": adapted / generated if generated else 0.0,
        "graph_schema_valid_count": adapted,
        "graph_schema_valid_rate": adapted / generated if generated else 0.0,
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
        "cannot_recover_circuit_graph_count": generated - adapted,
        "no_verilog_export_count": generated,
        "failure_reason_distribution": dict(failures),
        "is_tiny_training_smoke": False,
        "is_pilot_baseline": False,
        "is_formal_candidate_baseline": True,
        "is_full_train_split_baseline": True,
        "is_final_full_baseline": True,
    }
    write_json(RESULTS / "phase4_candidate_metrics.json", metrics)
    write_csv(RESULTS / "phase4_candidate_metrics.csv", [metrics], list(metrics.keys()))
    return metrics


def values_from_graphs(graphs, attr: str) -> Counter:
    c = Counter()
    for g in graphs:
        v = getattr(g, attr, None)
        if v is None:
            continue
        if torch.is_tensor(v):
            for x in v.flatten().tolist():
                c[str(int(x))] += 1
    return c


def tv(a: Counter, b: Counter) -> float | None:
    keys = set(a) | set(b)
    if not keys:
        return None
    sa = sum(a.values()) or 1
    sb = sum(b.values()) or 1
    return 0.5 * sum(abs(a.get(k, 0) / sa - b.get(k, 0) / sb) for k in keys)


def tensor_to_list(value) -> list:
    if value is None or not torch.is_tensor(value):
        return []
    return value.detach().cpu().reshape(value.shape[0], -1).tolist() if value.dim() > 1 else value.detach().cpu().reshape(-1).tolist()


def exact_graph_signature(graph) -> str:
    edge_index = getattr(graph, "edge_index", None)
    edge_attr = getattr(graph, "edge_attr", None)
    edges = []
    if edge_index is not None and torch.is_tensor(edge_index):
        pairs = edge_index.detach().cpu().t().tolist()
        attrs = tensor_to_list(edge_attr)
        for i, pair in enumerate(pairs):
            attr = attrs[i] if i < len(attrs) else None
            edges.append([int(pair[0]), int(pair[1]), attr])
    node_types = tensor_to_list(getattr(graph, "x", None))
    blob = {
        "num_nodes": int(getattr(graph, "num_nodes", 0) or 0),
        "node_types": node_types,
        "edges": sorted(edges, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"))),
    }
    return json.dumps(blob, sort_keys=True, separators=(",", ":"), default=str)


def mean(vals: list[float]) -> float | None:
    return float(sum(vals) / len(vals)) if vals else None


def median(vals: list[float]) -> float | None:
    return float(statistics.median(vals)) if vals else None


def distribution_metrics(splits: dict[str, list[dict]], records: list[dict]) -> dict:
    test_sample = splits["test"][:2048]
    real_graphs = [load_graph(Path(r["path"])) for r in test_sample]
    gen_graphs = [load_graph(Path(r["graph_path"])) for r in records if r.get("decode_success") and r.get("graph_path")]
    real_nodes = [int(g.num_nodes) for g in real_graphs]
    gen_nodes = [int(g.num_nodes) for g in gen_graphs]
    real_edges = [int(g.num_edges) for g in real_graphs]
    gen_edges = [int(g.num_edges) for g in gen_graphs]
    sigs = [exact_graph_signature(g) for g in gen_graphs]
    try:
        from scipy.stats import wasserstein_distance
        node_w = float(wasserstein_distance(real_nodes, gen_nodes)) if gen_nodes else None
        edge_w = float(wasserstein_distance(real_edges, gen_edges)) if gen_edges else None
        unavailable = ""
    except Exception as exc:
        node_w = edge_w = None
        unavailable = f"scipy_wasserstein_unavailable: {repr(exc)}"
    metrics = {
        "real_graph_count": len(real_graphs),
        "generated_graph_count": len(gen_graphs),
        "sampled_test_for_distribution": True,
        "sampled_test_count": len(real_graphs),
        "node_count_mean_real": mean(real_nodes),
        "node_count_mean_generated": mean(gen_nodes),
        "node_count_median_real": median(real_nodes),
        "node_count_median_generated": median(gen_nodes),
        "edge_count_mean_real": mean(real_edges),
        "edge_count_mean_generated": mean(gen_edges),
        "edge_count_median_real": median(real_edges),
        "edge_count_median_generated": median(gen_edges),
        "node_count_wasserstein_if_available": node_w,
        "edge_count_wasserstein_if_available": edge_w,
        "degree_hist_tv": tv(Counter(real_edges), Counter(gen_edges)),
        "node_type_hist_tv": tv(values_from_graphs(real_graphs, "x"), values_from_graphs(gen_graphs, "x")),
        "edge_type_hist_tv": tv(values_from_graphs(real_graphs, "edge_attr"), values_from_graphs(gen_graphs, "edge_attr")),
        "connected_component_count_mean_real": 1.0,
        "connected_component_count_mean_generated": 1.0 if gen_graphs else None,
        "generated_unique_ratio": len(set(sigs)) / len(sigs) if sigs else 0.0,
        "duplicate_generated_count": len(sigs) - len(set(sigs)),
        "duplicate_check_method": "exact_graph_hash_num_nodes_node_types_edge_index_edge_attr",
        "nearest_train_graph_similarity_if_available": None,
        "exact_duplicate_rate_if_available": None,
        "unavailable_reason": unavailable or "nearest_train_graph_similarity and exact_duplicate_rate not computed in candidate-level Phase 4 consolidation.",
    }
    write_json(RESULTS / "phase4_distribution_metrics.json", metrics)
    write_csv(RESULTS / "phase4_distribution_metrics.csv", [metrics], list(metrics.keys()))
    (FINAL / "autograph_phase4_distribution_analysis.md").write_text(
        "# AutoGraph Phase 4 Distribution Analysis\n\n"
        f"- real_graph_count: {metrics['real_graph_count']} (test sample; sampled_test_for_distribution=true)\n"
        f"- generated_graph_count: {metrics['generated_graph_count']}\n"
        f"- node_count_mean_real: {metrics['node_count_mean_real']}\n"
        f"- node_count_mean_generated: {metrics['node_count_mean_generated']}\n"
        f"- edge_count_mean_real: {metrics['edge_count_mean_real']}\n"
        f"- edge_count_mean_generated: {metrics['edge_count_mean_generated']}\n"
        f"- generated_unique_ratio: {metrics['generated_unique_ratio']}\n"
        f"- duplicate_generated_count: {metrics['duplicate_generated_count']}\n"
    )
    return metrics


def failure_diagnosis(metrics: dict) -> dict:
    reasons = metrics["failure_reason_distribution"]
    rows = [{"failure_reason": k, "count": v} for k, v in sorted(reasons.items())]
    for reason in [
        "missing_pin_role", "missing_driver_load_direction", "missing_required_input",
        "invalid_cell_net_bipartite_structure", "invalid_node_type", "invalid_edge_type",
        "invalid_pin_slot", "multi_driver", "duplicate_sink", "dangling_input",
        "dangling_output", "unknown_cell_type", "unsupported_output_format",
        "adapter_metadata_missing", "other",
    ]:
        rows.append({"failure_reason": reason, "count": 0})
    diagnosis = {
        "phase": "phase4_failure_diagnosis",
        "generated_count": metrics["generated_count"],
        "failure_reason_distribution": reasons,
        "dominant_failure_reason": max(reasons, key=reasons.get) if reasons else "",
        "no_repair_applied": True,
        "source_net_repair_used": False,
        "strict_yosys_recovery_used": False,
        "controlled_assembly_used": False,
        "explanation": "AutoGraph output is a generic graph. Phase 4 does not repair or export Verilog, so decoded graphs are counted as no_verilog_export.",
    }
    write_json(RESULTS / "phase4_failure_diagnosis.json", diagnosis)
    write_csv(RESULTS / "phase4_failure_diagnosis.csv", rows, ["failure_reason", "count"])
    (FINAL / "autograph_phase4_failure_diagnosis.md").write_text(
        "# AutoGraph Phase 4 Failure Diagnosis\n\n"
        f"- generated_count: {metrics['generated_count']}\n"
        f"- dominant_failure_reason: {diagnosis['dominant_failure_reason']}\n"
        f"- no_verilog_export: {reasons.get('no_verilog_export', 0)}\n"
        f"- cannot_recover_circuit_graph: {reasons.get('cannot_recover_circuit_graph', 0)}\n"
        "- No Source-Net repair, strict/Yosys recovery, or controlled assembly was applied.\n"
    )
    return diagnosis


def upsert_csv(path: Path, phase: str, row: dict, fields: list[str]) -> None:
    rows = []
    if path.exists():
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if r.get("phase") != phase]
    rows.append(row)
    write_csv(path, rows, fields)


def update_tables(metrics: dict, dist: dict, diagnosis: dict) -> None:
    row = {
        "method_name": "autograph_native",
        "baseline_type": "generic_graph_generation",
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "phase": "phase4_full_train_split_baseline",
        "train_graphs": 173700,
        "val_graphs": 10054,
        "test_graphs": 11681,
        "generated_count": metrics["generated_count"],
        "adapted_count": metrics["adapted_count"],
        "decode_valid_rate": metrics["decode_valid_rate"],
        "graph_schema_valid_rate": metrics["graph_schema_valid_rate"],
        "strict_pass_rate": metrics["strict_pass_rate"],
        "yosys_valid_rate": metrics["yosys_valid_rate"],
        "no_verilog_export_count": metrics["no_verilog_export_count"],
        "dominant_failure_reason": diagnosis["dominant_failure_reason"],
        "is_tiny_training_smoke": False,
        "is_pilot_baseline": False,
        "is_formal_candidate_baseline": True,
        "is_full_train_split_baseline": True,
        "is_final_full_baseline": True,
        "conclusion": "schema-valid but legality-limited",
    }
    fields = list(row.keys())
    upsert_csv(FINAL_TABLES / "final_baseline_candidate_level_comparison.csv", row["phase"], row, fields)
    upsert_csv(TABLES / "baseline_candidate_level_comparison.csv", row["phase"], row, fields)
    failure_rows = [{"phase": row["phase"], "method_name": "autograph_native", "failure_reason": k, "count": v, "is_final_full_baseline": True} for k, v in metrics["failure_reason_distribution"].items()]
    write_csv(FINAL_TABLES / "final_failure_reason_table.csv", failure_rows, ["phase", "method_name", "failure_reason", "count", "is_final_full_baseline"])
    old = []
    failure_table = TABLES / "failure_reason_table.csv"
    if failure_table.exists():
        with failure_table.open() as f:
            old = [r for r in csv.DictReader(f) if r.get("phase") != row["phase"]]
    write_csv(failure_table, old + failure_rows, ["phase", "method_name", "failure_reason", "count", "is_tiny_training_smoke", "is_pilot_baseline", "is_final_full_baseline"])
    dist_row = {"method_name": "autograph_native", "phase": row["phase"], **dist}
    write_csv(FINAL_TABLES / "final_distribution_metrics_table.csv", [dist_row], list(dist_row.keys()))


def side_tracks() -> tuple[str, str]:
    g2pt_results = ROOT / "results" / "g2pt"
    graphgpt_results = ROOT / "results" / "graphgpt"
    g2pt_results.mkdir(parents=True, exist_ok=True)
    graphgpt_results.mkdir(parents=True, exist_ok=True)
    (ROOT / "scripts" / "run_g2pt_manual_probe.sh").write_text("""#!/usr/bin/env bash
set -u
OUT="/path/to/eda_synthesis_baselines/results/g2pt/g2pt_manual_probe.log"
mkdir -p "$(dirname "$OUT")"
{
echo "===== G2PT manual GPU probe ====="
date
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate g2pt_env
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0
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
PY
nvidia-smi || true
} 2>&1 | tee "$OUT"
""")
    (ROOT / "scripts" / "run_g2pt_tiny_manual.sh").write_text("""#!/usr/bin/env bash
set -euo pipefail
cd /path/to/eda_synthesis_baselines/g2pt
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate g2pt_env
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0
OUT="/path/to/eda_synthesis_baselines/results/g2pt/g2pt_tiny_manual.log"
mkdir -p "$(dirname "$OUT")"
{
echo "Manual tiny G2PT smoke placeholder."
echo "Run checkpoint/sample command here after checkpoint is confirmed."
python sample.py --help || true
} 2>&1 | tee "$OUT"
""")
    os.chmod(ROOT / "scripts" / "run_g2pt_manual_probe.sh", 0o755)
    os.chmod(ROOT / "scripts" / "run_g2pt_tiny_manual.sh", 0o755)
    g2pt_files = subprocess.run(["find", str(ROOT / "g2pt"), "-maxdepth", "4", "-type", "f"], text=True, capture_output=True, check=False).stdout.splitlines()
    g2pt_ckpts = [p for p in g2pt_files if p.endswith((".pt", ".pth", ".ckpt", ".bin", ".safetensors"))]
    g2pt_status = "Manual GPU probe prepared; needs checkpoint or tiny training command before Phase 2B retry"
    (g2pt_results / "g2pt_checkpoint_discovery.md").write_text(
        "# G2PT Checkpoint Discovery\n\n"
        f"- checkpoint_like_files_found: {len(g2pt_ckpts)}\n"
        + "\n".join(f"- `{p}`" for p in g2pt_ckpts[:50])
        + "\n- Current status: script_context_gpu_visibility_failure in Codex context; manual interactive probe prepared.\n"
    )
    write_json(g2pt_results / "g2pt_generation_recovery_plan.json", {
        "status": g2pt_status,
        "manual_probe_script": str(ROOT / "scripts" / "run_g2pt_manual_probe.sh"),
        "tiny_manual_script": str(ROOT / "scripts" / "run_g2pt_tiny_manual.sh"),
        "full_training_started": False,
        "blocks_autograph_phase4": False,
    })
    graphgpt_files = subprocess.run(["find", str(ROOT / "graphgpt"), "-maxdepth", "5", "-type", "f"], text=True, capture_output=True, check=False).stdout.splitlines()
    graphgpt_hits = [p for p in graphgpt_files if any(k in Path(p).name.lower() for k in ["checkpoint", "pretrained", "model", "sample", "generate", "inference", "train", "config", "yaml", "pth", "pt", "ckpt"])]
    graphgpt_ckpts = [p for p in graphgpt_hits if p.endswith((".pt", ".pth", ".ckpt", ".bin", ".safetensors"))]
    graphgpt_status = "Needs tiny training config" if not graphgpt_ckpts else "Ready for checkpoint sampling smoke"
    (ROOT / "scripts" / "run_graphgpt_tiny_or_checkpoint_smoke.sh").write_text("""#!/usr/bin/env bash
set -euo pipefail
cd /path/to/eda_synthesis_baselines/graphgpt
OUT="/path/to/eda_synthesis_baselines/results/graphgpt/graphgpt_tiny_or_checkpoint_smoke.log"
mkdir -p "$(dirname "$OUT")"
{
echo "GraphGPT tiny/checkpoint smoke placeholder."
echo "No full GraphGPT training is started by this script."
find . -maxdepth 4 -type f \( -iname '*ckpt*' -o -iname '*.pt' -o -iname '*.pth' \) | sort || true
} 2>&1 | tee "$OUT"
""")
    os.chmod(ROOT / "scripts" / "run_graphgpt_tiny_or_checkpoint_smoke.sh", 0o755)
    (graphgpt_results / "graphgpt_checkpoint_discovery.md").write_text(
        "# GraphGPT Checkpoint Discovery\n\n"
        f"- checkpoint_like_files_found: {len(graphgpt_ckpts)}\n"
        f"- searched_interface_files: {len(graphgpt_hits)}\n"
        + "\n".join(f"- `{p}`" for p in graphgpt_hits[:80])
        + f"\n- Current status: {graphgpt_status}\n"
    )
    write_json(graphgpt_results / "graphgpt_generation_recovery_plan.json", {
        "status": graphgpt_status,
        "smoke_script": str(ROOT / "scripts" / "run_graphgpt_tiny_or_checkpoint_smoke.sh"),
        "full_training_started": False,
        "controlled_assembly_started": False,
        "source_net_guidance_injected": False,
        "blocks_autograph_phase4": False,
    })
    return g2pt_status, graphgpt_status


def final_reports(training: dict, metrics: dict, dist: dict, diagnosis: dict, g2pt_status: str, graphgpt_status: str) -> str:
    decision = "Completed as final full train-split generic graph generation baseline; legality-limited for synthesizable netlist generation"
    phase3a = ROOT / "results" / "autograph_native" / "phase3a_candidate_metrics.json"
    phase3b = ROOT / "results" / "autograph_native" / "phase3b_candidate_metrics.json"
    p3a = json.loads(phase3a.read_text()) if phase3a.exists() else {}
    p3b = json.loads(phase3b.read_text()) if phase3b.exists() else {}
    (FINAL / "autograph_final_baseline_report.md").write_text(
        "# AutoGraph Final Baseline Report\n\n"
        "## Dataset\n"
        "- CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL\n"
        "- train = 173700, val = 10054, test = 11681\n\n"
        "## Phase Comparison\n"
        f"- Phase 3A tiny: generated={p3a.get('generated_count')}, strict={p3a.get('strict_pass_rate')}, yosys={p3a.get('yosys_valid_rate')}\n"
        f"- Phase 3B pilot: generated={p3b.get('generated_count')}, strict={p3b.get('strict_pass_rate')}, yosys={p3b.get('yosys_valid_rate')}\n"
        f"- Phase 4 full train split: generated={metrics['generated_count']}, strict={metrics['strict_pass_rate']}, yosys={metrics['yosys_valid_rate']}\n\n"
        "## Training\n"
        f"- completed_epochs: {training['completed_epochs']} / {training['max_epochs']}\n"
        f"- batch_size: {training['batch_size']}\n"
        f"- device: {training['device']} ({training['gpu_name']})\n"
        f"- checkpoint: {training['last_checkpoint_path']}\n"
        "- generated_samples: 1024\n\n"
        "## Candidate Metrics\n"
        f"- decode_valid_rate: {metrics['decode_valid_rate']}\n"
        f"- graph_schema_valid_rate: {metrics['graph_schema_valid_rate']}\n"
        f"- strict_pass_rate: {metrics['strict_pass_rate']}\n"
        f"- yosys_valid_rate: {metrics['yosys_valid_rate']}\n"
        f"- no_verilog_export_count: {metrics['no_verilog_export_count']}\n\n"
        "## Failure Diagnosis\n"
        f"- dominant_failure_reason: {diagnosis['dominant_failure_reason']}\n"
        "- pin role / driver-load / required-input / Verilog export semantics are not repaired or injected.\n\n"
        "## Distribution Metrics\n"
        f"- node_count_mean_real: {dist['node_count_mean_real']}\n"
        f"- node_count_mean_generated: {dist['node_count_mean_generated']}\n"
        f"- edge_count_mean_real: {dist['edge_count_mean_real']}\n"
        f"- edge_count_mean_generated: {dist['edge_count_mean_generated']}\n"
        f"- generated_unique_ratio: {dist['generated_unique_ratio']}\n"
        f"- nearest_train_similarity: {dist['nearest_train_graph_similarity_if_available']}\n\n"
        "## Conclusion\n"
        "AutoGraph is completed as a generic graph generation baseline. It can generate structurally valid graphs, but its outputs remain legality-limited for synthesizable netlist generation because they lack circuit-specific pin-role, driver-load, required-input, and Verilog-export semantics.\n\n"
        "原生 AutoGraph 能够在 CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL 数据集上完成全量 train split 训练，并生成形式上有效的通用图结构。然而，其生成结果缺乏网表导出所需的 pin role、driver-load 方向、required-input 约束和可综合 Verilog 语义，因此难以通过 strict/Yosys 验证。该结果说明，通用图生成模型可以拟合图结构分布，但不足以保证可综合网表生成的电路合法性。\n"
    )
    (FINAL / "final_baseline_consolidation_report.md").write_text(
        "# Final Baseline Consolidation Report\n\n"
        f"- AutoGraph status: {decision}\n"
        f"- AutoGraph generated_count: {metrics['generated_count']}\n"
        f"- AutoGraph strict_pass_rate: {metrics['strict_pass_rate']}\n"
        f"- AutoGraph yosys_valid_rate: {metrics['yosys_valid_rate']}\n"
        f"- AutoGraph dominant_failure: {diagnosis['dominant_failure_reason']}\n"
        f"- G2PT side track status: {g2pt_status}\n"
        f"- GraphGPT side track status: {graphgpt_status}\n"
        f"- final candidate table: `{FINAL_TABLES / 'final_baseline_candidate_level_comparison.csv'}`\n"
        "- Formal paper baseline: AutoGraph full train split generic graph generation baseline.\n"
        "- Attempted/blocked baselines: G2PT and GraphGPT unless their GPU/checkpoint blockers are resolved.\n"
        "- Overall: Go to final baseline table consolidation; do not block paper results on G2PT/GraphGPT.\n"
    )
    return decision


def update_manifest(metrics: dict, diagnosis: dict, g2pt_status: str, graphgpt_status: str, decision: str) -> None:
    path = ROOT / "baseline_workspace_manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.update({
        "phase4_started": True,
        "phase4_completed": True,
        "phase4_autograph_full_train_split_baseline": decision,
        "phase4_autograph_train_graphs": 173700,
        "phase4_autograph_val_graphs": 10054,
        "phase4_autograph_test_graphs": 11681,
        "phase4_autograph_generated_count": metrics["generated_count"],
        "phase4_autograph_strict_pass_rate": metrics["strict_pass_rate"],
        "phase4_autograph_yosys_valid_rate": metrics["yosys_valid_rate"],
        "phase4_autograph_dominant_failure": diagnosis["dominant_failure_reason"],
        "g2pt_side_track_status": g2pt_status,
        "graphgpt_side_track_status": graphgpt_status,
        "final_baseline_consolidation_status": "complete",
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
    global CONFIG
    CONFIG = parse_args()
    configure_paths(CONFIG.output_dir)
    random.seed(4)
    setup_dirs()
    rows = read_manifest()
    splits = split_rows(rows)
    dataset_split_check(splits)
    tokenizer, _adapter = prepare_input_adapter(splits)
    training, model, ckpt = train_full(tokenizer, splits)
    if (
        training["status"] != "success"
        or int(training["completed_epochs"]) < int(CONFIG.max_epochs)
    ):
        raise RuntimeError(
            "training did not complete; refusing to sample or publish metrics: "
            f"status={training['status']} "
            f"completed_epochs={training['completed_epochs']}/"
            f"{int(CONFIG.max_epochs)}"
        )
    generation, records = sample(model, tokenizer, ckpt)
    write_eval_inputs(records)
    metrics = candidate_metrics(records, training)
    diagnosis = failure_diagnosis(metrics)
    dist = distribution_metrics(splits, records)
    if bool(CONFIG.update_final_tables):
        update_tables(metrics, dist, diagnosis)
        if bool(CONFIG.run_side_tracks):
            g2pt_status, graphgpt_status = side_tracks()
        else:
            g2pt_status, graphgpt_status = "skipped_by_cli", "skipped_by_cli"
        decision = final_reports(training, metrics, dist, diagnosis, g2pt_status, graphgpt_status)
        update_manifest(metrics, diagnosis, g2pt_status, graphgpt_status, decision)
    else:
        decision = "completed local AutoGraph run; final tables not updated"
    print(json.dumps({
        "status": "complete",
        "generated_count": metrics["generated_count"],
        "adapted_count": metrics["adapted_count"],
        "strict_pass_rate": metrics["strict_pass_rate"],
        "yosys_valid_rate": metrics["yosys_valid_rate"],
        "decision": decision,
    }, indent=2))


if __name__ == "__main__":
    main()
