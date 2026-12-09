#!/usr/bin/env python3
"""Inference-only length calibration for the trained AutoGraph checkpoint.

This is deliberately a sampling ablation: it does not alter checkpoint weights,
the Graph2Trail tokenizer, or decoded graphs.  Every attempt is retained.  The
only intervention is an EOS logit bias that grows with generated length using
quantiles estimated from real *training* Graph2Trail sequences.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList


ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = ROOT / "autograph_native"
if str(AUTOGRAPH) not in sys.path:
    sys.path.insert(0, str(AUTOGRAPH))

from autograph.datamodules.data.tokenizer import Graph2TrailTokenizer  # noqa: E402
from autograph.models.seq_models import HFSequenceModel  # noqa: E402
from autograph.datamodules.data.sent_utils import reconstruct_graph_from_sent  # noqa: E402


TRAIN_REFS = ROOT / "results/autograph_native/phase4_full_max2048_nw0/autograph_input/train_graph_refs.jsonl"
TEST_REFS = ROOT / "results/autograph_native/phase4_full_max2048_nw0/autograph_input/test_graph_refs.jsonl"


class ScheduledEOSBias(LogitsProcessor):
    """Add a linear EOS bias from ``start`` through ``end`` generated tokens."""

    def __init__(self, eos_token_id: int, start: int, end: int, max_bias: float):
        self.eos_token_id = int(eos_token_id)
        self.start = int(start)
        self.end = max(int(end), self.start + 1)
        self.max_bias = float(max_bias)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # ``input_ids`` includes the initial SOS, so generated length is L - 1.
        generated = int(input_ids.shape[1]) - 1
        if generated >= self.start:
            progress = min(1.0, (generated - self.start) / (self.end - self.start))
            scores[:, self.eos_token_id] += self.max_bias * progress
        return scores


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(ROOT / "results/autograph_native/phase4_full_max2048_nw0/checkpoints/best.pt"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--generated-samples", type=int, default=32)
    p.add_argument("--sample-max-length", type=int, default=1536)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20260624)
    p.add_argument("--cuda-device", default="")
    p.add_argument("--prior-sample-count", type=int, default=1024)
    p.add_argument("--eos-start-quantile", type=float, default=0.50)
    p.add_argument("--eos-full-quantile", type=float, default=0.95)
    p.add_argument("--eos-max-bias", type=float, default=3.0)
    p.add_argument("--growth-reference-count", type=int, default=1024)
    return p.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def quantile(values: list[int], q: float) -> int:
    values = sorted(values)
    return int(values[round((len(values) - 1) * q)])


def make_tokenizer() -> Graph2TrailTokenizer:
    tok = Graph2TrailTokenizer(max_length=-1, truncation_length=2048, labeled_graph=False, undirected=True)
    tok.set_num_nodes(5000)
    return tok


def growth_stats(sequence: torch.Tensor, tokenizer: Graph2TrailTokenizer) -> dict:
    """Trace node-ID and valid undirected edge events in a decoded SENT stream.

    Node IDs are token IDs >= ``idx_offset``.  Edge events reproduce the
    unlabeled SENT reconstruction state machine, then keep only node-to-node
    events.  A repeated undirected endpoint pair is a revisit event.
    """
    sent = [int(x) for x in sequence.tolist() if int(x) not in {tokenizer.sos, tokenizer.eos, tokenizer.pad}]
    node_tokens = [x for x in sent if x >= tokenizer.idx_offset]
    seen_nodes: set[int] = set()
    new_nodes = reused_nodes = 0
    for node in node_tokens:
        if node in seen_nodes:
            reused_nodes += 1
        else:
            seen_nodes.add(node)
            new_nodes += 1

    # Call the native Cython reconstruction routine rather than maintain a
    # second Python parser whose bracket semantics could drift from decoding.
    raw = reconstruct_graph_from_sent(
        torch.tensor(sent, dtype=torch.long).numpy(),
        tokenizer.reset, tokenizer.ladj, tokenizer.radj,
    )
    edge_events: list[tuple[int, int]] = []
    invalid_edge_events = 0
    for left, right in raw.T.tolist():
        if left >= tokenizer.idx_offset and right >= tokenizer.idx_offset and left != right:
            edge_events.append(tuple(sorted((left, right))))
        else:
            invalid_edge_events += 1

    seen_edges: set[tuple[int, int]] = set()
    new_edges = revisit_edges = 0
    for edge in edge_events:
        if edge in seen_edges:
            revisit_edges += 1
        else:
            seen_edges.add(edge)
            new_edges += 1
    length = int(sequence.numel())
    return {
        "token_length": length,
        "new_node_token_count": new_nodes,
        "reused_node_token_count": reused_nodes,
        "new_edge_event_count": new_edges,
        "revisit_edge_event_count": revisit_edges,
        "invalid_edge_event_count": invalid_edge_events,
        "unique_node_id_count": len(seen_nodes),
        "unique_edge_count": len(seen_edges),
        "new_node_rate": new_nodes / max(1, length),
        "edge_event_rate": new_edges / max(1, length),
    }


def summarize_growth(rows: list[dict]) -> dict:
    keys = [
        "token_length", "new_node_token_count", "reused_node_token_count",
        "new_edge_event_count", "revisit_edge_event_count", "invalid_edge_event_count",
        "unique_node_id_count", "unique_edge_count", "new_node_rate", "edge_event_rate",
    ]
    if not rows:
        return {"sample_count": 0, **{f"mean_{key}": None for key in keys}}
    return {"sample_count": len(rows), **{f"mean_{key}": sum(float(row[key]) for row in rows) / len(rows) for key in keys}}


def test_growth_reference(tokenizer: Graph2TrailTokenizer, count: int, seed: int) -> dict:
    rows = [json.loads(line) for line in TEST_REFS.read_text(encoding="utf-8").splitlines()]
    random.Random(seed).shuffle(rows)
    traces = []
    for row in rows[: min(count, len(rows))]:
        graph = torch.load(row["path"], map_location="cpu", weights_only=False)
        traces.append(growth_stats(tokenizer(graph), tokenizer))
    return {"source": str(TEST_REFS), "sample_count": len(traces), **summarize_growth(traces)}


def estimate_train_prior(tokenizer: Graph2TrailTokenizer, count: int, seed: int) -> tuple[dict, list[int]]:
    rows = [json.loads(line) for line in TRAIN_REFS.read_text(encoding="utf-8").splitlines()]
    random.Random(seed).shuffle(rows)
    values: list[int] = []
    for row in rows[: min(count, len(rows))]:
        graph = torch.load(row["path"], map_location="cpu", weights_only=False)
        values.append(int(tokenizer(graph).numel()))
    return {
        "source": str(TRAIN_REFS),
        "sample_count": len(values),
        "seed": int(seed),
        "mean": sum(values) / len(values),
        "p50": quantile(values, 0.50),
        "p90": quantile(values, 0.90),
        "p95": quantile(values, 0.95),
        "p99": quantile(values, 0.99),
        "max": max(values),
        "values_over_1024": sum(v > 1024 for v in values),
    }, values


def metric_command(generated_dir: Path, out_json: Path, method: str) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "eval_bridge/final_tables/compute_common_graph_distribution_metrics.py"),
        "--real-test-root", "/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "--generated-dir", str(generated_dir),
        "--generated-pt-glob", "*_graph.pt",
        "--method-name", method,
        "--output-json", str(out_json),
        "--reference-sample-count", "2048",
        "--seed", "20260623",
    ]


def main() -> None:
    args = parse_args()
    if args.cuda_device:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"refusing to overwrite existing output directory: {out}")
    raw, eos_only = out / "raw_outputs", out / "natural_eos_only"
    raw.mkdir(parents=True)
    eos_only.mkdir()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tok = make_tokenizer()
    prior, prior_lengths = estimate_train_prior(tok, args.prior_sample_count, args.seed)
    start = quantile(prior_lengths, args.eos_start_quantile)
    end = quantile(prior_lengths, args.eos_full_quantile)
    start, end = int(start), int(max(end, start + 1))

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this probe; refusing an accidental CPU fallback")
    device = torch.device("cuda")
    model = HFSequenceModel(tok, "gpt2-xs", n_positions=2048, n_ctx=2048).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    processor = LogitsProcessorList([ScheduledEOSBias(tok.eos, start, end, args.eos_max_bias)])

    records = []
    t0 = time.time()
    with torch.inference_mode():
        for i in range(args.generated_samples):
            sequence = model.model.generate(
                input_ids=torch.full((1, 1), tok.sos, dtype=torch.long, device=device),
                do_sample=True, top_k=args.top_k, temperature=args.temperature,
                max_length=args.sample_max_length, pad_token_id=tok.pad,
                eos_token_id=tok.eos, logits_processor=processor,
            )[0].detach().cpu()
            token_path = raw / f"sample_{i:04d}_tokens.pt"
            torch.save(sequence, token_path)
            eos = bool(sequence.numel() and int(sequence[-1]) == tok.eos)
            rec = {
                "sample_id": f"autograph_length_calibrated_{i:04d}",
                "token_path": str(token_path), "token_length": int(sequence.numel()),
                "ended_with_eos": eos,
                "hit_max_length_without_eos": bool(sequence.numel() >= args.sample_max_length and not eos),
                "decode_success": False, "graph_path": "", "decode_error": "",
            }
            rec.update(growth_stats(sequence, tok))
            try:
                graph = tok.decode(sequence)
                graph_path = raw / f"sample_{i:04d}_graph.pt"
                torch.save(graph.cpu(), graph_path)
                rec.update({"decode_success": True, "graph_path": str(graph_path), "num_nodes": int(graph.num_nodes), "num_edges": int(graph.num_edges)})
                if eos:
                    (eos_only / graph_path.name).hardlink_to(graph_path)
            except Exception as exc:
                rec["decode_error"] = f"{type(exc).__name__}: {exc}"
            records.append(rec)
            if (i + 1) % 16 == 0:
                write_json(out / "generation_report.partial.json", {"records": records, "completed": i + 1})

    report = {
        "method": "AutoGraph inference-only length calibration", "checkpoint": str(args.checkpoint),
        "generated_samples_requested": args.generated_samples, "generated_count": len(records),
        "sampling": {"top_k": args.top_k, "temperature": args.temperature, "sample_max_length": args.sample_max_length, "seed": args.seed},
        "train_length_prior": prior,
        "eos_bias_schedule": {"start_token_length": start, "full_bias_token_length": end, "max_bias": args.eos_max_bias, "shape": "linear"},
        "eos_terminated_count": sum(x["ended_with_eos"] for x in records),
        "length_capped_without_eos_count": sum(x["hit_max_length_without_eos"] for x in records),
        "decode_success_count": sum(x["decode_success"] for x in records),
        "generation_time_sec": round(time.time() - t0, 3),
        "selection_policy": "none_all_attempts_retained; natural_eos_only_is_reported_separately",
        "records": records,
    }
    growth = {
        "definition": "Node IDs are >= tokenizer.idx_offset; edge events follow the unlabeled SENT reconstruction state machine and are canonicalized as undirected endpoint pairs.",
        "generated_all_attempts": summarize_growth(records),
        "generated_natural_eos_only": summarize_growth([row for row in records if row["ended_with_eos"]]),
        "real_test_reference": test_growth_reference(tok, args.growth_reference_count, args.seed),
    }
    report["growth_diagnostics_path"] = str(out / "growth_rate_diagnostics.json")
    write_json(out / "generation_report.json", report)
    write_json(out / "growth_rate_diagnostics.json", growth)
    subprocess.run(metric_command(raw, out / "all_attempts_distribution_metrics.json", "AutoGraph-length-calibrated-all-attempts"), check=True)
    if report["eos_terminated_count"]:
        subprocess.run(metric_command(eos_only, out / "natural_eos_only_distribution_metrics.json", "AutoGraph-length-calibrated-natural-EOS-only"), check=True)
    print(json.dumps({k: report[k] for k in ["generated_count", "eos_terminated_count", "length_capped_without_eos_count", "decode_success_count"]}, indent=2))


if __name__ == "__main__":
    main()
