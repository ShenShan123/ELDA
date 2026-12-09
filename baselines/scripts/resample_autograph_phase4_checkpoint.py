#!/usr/bin/env python3
"""Resample a trained Phase 4 AutoGraph checkpoint without retraining.

The length cap is a sampling ablation, not post-hoc candidate selection.  It
keeps every decoded candidate and records whether generation ended with EOS or
at the configured maximum length.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = ROOT / "autograph_native"
if str(AUTOGRAPH) not in sys.path:
    sys.path.insert(0, str(AUTOGRAPH))

from autograph.datamodules.data.tokenizer import Graph2TrailTokenizer  # noqa: E402
from autograph.models.seq_models import HFSequenceModel  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "results/autograph_native/phase4_full_max2048_nw0/checkpoints/best.pt"))
    parser.add_argument("--out-dir", default=str(ROOT / "results/autograph_native/phase4_full_resample_max1024"))
    parser.add_argument("--generated-samples", type=int, default=1024)
    parser.add_argument("--sample-max-length", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--cuda-device", default="")
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.cuda_device:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    out = Path(args.out_dir)
    raw = out / "raw_outputs"
    # The launcher may create ``logs/`` before this process starts.  Treat
    # logs as non-artifact state, but never overwrite candidates or metrics.
    existing_artifacts = [path for path in out.iterdir() if path.name != "logs"] if out.exists() else []
    if existing_artifacts:
        raise RuntimeError(f"refusing to overwrite output artifacts: {existing_artifacts}")
    raw.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Graph2TrailTokenizer(max_length=-1, truncation_length=2048, labeled_graph=False, undirected=True)
    tokenizer.set_num_nodes(5000)
    model = HFSequenceModel(tokenizer, "gpt2-xs", n_positions=2048, n_ctx=2048).to(device)
    checkpoint = Path(args.checkpoint)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    records = []
    started = time.time()
    with torch.inference_mode():
        for index in range(int(args.generated_samples)):
            sequence = model.model.generate(
                input_ids=torch.full((1, 1), tokenizer.sos, dtype=torch.long, device=device),
                do_sample=True,
                top_k=int(args.top_k),
                temperature=float(args.temperature),
                max_length=int(args.sample_max_length),
                pad_token_id=tokenizer.pad,
                eos_token_id=tokenizer.eos,
            )[0].detach().cpu()
            token_path = raw / f"sample_{index:04d}_tokens.pt"
            torch.save(sequence, token_path)
            ended_with_eos = bool(sequence.numel() and int(sequence[-1]) == int(tokenizer.eos))
            record = {
                "sample_id": f"autograph_phase4_len{args.sample_max_length}_{index:04d}",
                "token_path": str(token_path),
                "token_length": int(sequence.numel()),
                "ended_with_eos": ended_with_eos,
                "hit_max_length_without_eos": bool(sequence.numel() >= int(args.sample_max_length) and not ended_with_eos),
                "decode_success": False,
                "graph_path": "",
                "decode_error": "",
            }
            try:
                graph = tokenizer.decode(sequence)
                graph_path = raw / f"sample_{index:04d}_graph.pt"
                torch.save(graph.cpu(), graph_path)
                record.update({
                    "decode_success": True,
                    "graph_path": str(graph_path),
                    "num_nodes": int(graph.num_nodes),
                    "num_edges": int(graph.num_edges),
                })
            except Exception as exc:
                record["decode_error"] = f"{type(exc).__name__}: {exc}"
            records.append(record)
            if (index + 1) % 16 == 0:
                write_json(out / "generation_report.partial.json", {"records": records, "completed": index + 1})

    report = {
        "method": "AutoGraph checkpoint-only length-capped resampling",
        "checkpoint": str(checkpoint),
        "generated_samples_requested": int(args.generated_samples),
        "generated_count": len(records),
        "sample_max_length": int(args.sample_max_length),
        "top_k": int(args.top_k),
        "temperature": float(args.temperature),
        "seed": int(args.seed),
        "device": str(device),
        "decode_success_count": sum(bool(row["decode_success"]) for row in records),
        "eos_terminated_count": sum(bool(row["ended_with_eos"]) for row in records),
        "length_capped_without_eos_count": sum(bool(row["hit_max_length_without_eos"]) for row in records),
        "generation_time_sec": round(time.time() - started, 3),
        "selection_policy": "none_all_attempts_retained",
        "interpretation": "sampling-length ablation; no post-hoc node/edge filtering",
        "samples": records,
    }
    write_json(out / "generation_report.json", report)

    metrics_path = out / "phase10_common_distribution_metrics.json"
    subprocess.run([
        sys.executable,
        str(ROOT / "eval_bridge/final_tables/compute_common_graph_distribution_metrics.py"),
        "--real-test-root", "/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "--generated-dir", str(raw),
        "--generated-pt-glob", "*_graph.pt",
        "--method-name", "AutoGraph-max-length-1024",
        "--output-json", str(metrics_path),
        "--reference-sample-count", "2048",
        "--seed", "20260623",
    ], check=True)
    print(json.dumps({key: report[key] for key in ["generated_count", "decode_success_count", "eos_terminated_count", "length_capped_without_eos_count", "generation_time_sec"]}, indent=2))


if __name__ == "__main__":
    main()
