#!/usr/bin/env python3
"""Run the inference-only AutoGraph EOS length-schedule grid sequentially."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wasserstein_distance


ROOT = Path("/path/to/eda_synthesis_baselines")
SAMPLER = ROOT / "scripts/sample_autograph_length_calibrated.py"
AUTOGRAPH = ROOT / "autograph_native"
sys.path.insert(0, str(AUTOGRAPH))
from autograph.datamodules.data.tokenizer import Graph2TrailTokenizer  # noqa: E402


GRID = [
    ("A1", 0.50, 0.90, 4.0), ("A2", 0.50, 0.90, 5.0), ("A3", 0.50, 0.90, 6.0),
    ("B1", 0.40, 0.85, 4.0), ("B2", 0.40, 0.85, 5.0), ("B3", 0.40, 0.85, 6.0),
    ("C1", 0.35, 0.80, 4.0), ("C2", 0.35, 0.80, 5.0), ("C3", 0.35, 0.80, 6.0),
]
TEST_REFS = ROOT / "results/autograph_native/phase4_full_max2048_nw0/autograph_input/test_graph_refs.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", required=True)
    p.add_argument("--checkpoint", default=str(ROOT / "results/autograph_native/phase4_full_max2048_nw0/checkpoints/best.pt"))
    p.add_argument("--cuda-device", default="0")
    p.add_argument("--generated-samples", type=int, default=32)
    p.add_argument("--sample-max-length", type=int, default=1536)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20260624)
    p.add_argument("--prior-sample-count", type=int, default=1024)
    p.add_argument("--reference-count", type=int, default=2048)
    return p.parse_args()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def graph2trail_test_lengths(count: int, seed: int) -> list[int]:
    rows = [json.loads(x) for x in TEST_REFS.read_text().splitlines()]
    random.Random(seed).shuffle(rows)
    tok = Graph2TrailTokenizer(max_length=-1, truncation_length=2048, labeled_graph=False, undirected=True)
    tok.set_num_nodes(5000)
    return [int(tok(torch.load(row["path"], map_location="cpu", weights_only=False)).numel()) for row in rows[:count]]


def metric(path: Path) -> dict:
    return json.loads(path.read_text())


def row_for(group: str, run: Path, real_lengths: list[int]) -> dict:
    report = metric(run / "generation_report.json")
    records = report["records"]
    dist = metric(run / "all_attempts_distribution_metrics.json")
    growth = metric(run / "growth_rate_diagnostics.json")
    generated_lengths = [int(r["token_length"]) for r in records]
    capped = sum(bool(r["hit_max_length_without_eos"]) for r in records) / len(records)
    eos = sum(bool(r["ended_with_eos"]) for r in records) / len(records)
    return {
        "group": group,
        "run_dir": str(run),
        "schedule": f"p{int(report['eos_bias_schedule']['start_token_length'])}->p{int(report['eos_bias_schedule']['full_bias_token_length'])}",
        "start_quantile": report.get("requested_eos_start_quantile"),
        "full_quantile": report.get("requested_eos_full_quantile"),
        "max_bias": report["eos_bias_schedule"]["max_bias"],
        "generated_count": len(records),
        "natural_eos_rate": eos,
        "capped_rate": capped,
        "token_length_mean": float(np.mean(generated_lengths)),
        "token_length_W1": float(wasserstein_distance(real_lengths, generated_lengths)),
        "new_node_rate": growth["generated_all_attempts"]["mean_new_node_rate"],
        "edge_event_rate": growth["generated_all_attempts"]["mean_edge_event_rate"],
        "node_count_mean": dist["node_count_mean_generated"],
        "node_count_W1": dist["node_count_W1"],
        "edge_count_mean": dist["edge_count_mean_generated"],
        "edge_count_W1": dist["edge_count_W1"],
        "degree_TV": dist["degree_hist_TV"],
        "components_W1": dist["connected_component_count_W1"],
        "components_mean": dist["connected_component_count_mean_generated"],
        "unique_ratio": dist["generated_unique_ratio"],
    }


def score(row: dict, real_lengths: list[int], real_metrics: dict) -> float:
    # Each W1 is normalized by its corresponding real mean; token length has
    # the requested highest weight.  Lower is better.
    return (
        0.35 * row["token_length_W1"] / float(np.mean(real_lengths))
        + 0.20 * row["node_count_W1"] / real_metrics["node_count_mean_real"]
        + 0.20 * row["edge_count_W1"] / real_metrics["edge_count_mean_real"]
        + 0.10 * row["degree_TV"]
        + 0.10 * row["components_W1"] / real_metrics["connected_component_count_mean_real"]
        + 0.05 * row["capped_rate"]
    )


def main() -> None:
    args = parse_args()
    out = Path(args.out_root)
    # ``tee "$OUT/run.log"`` creates this log before Python starts.  It is not
    # an experiment artifact and must not make an otherwise fresh output root
    # look resumable.  Any other pre-existing content remains a hard error.
    existing = list(out.iterdir()) if out.exists() else []
    blocking = [path for path in existing if path.name != "run.log"]
    if blocking:
        raise RuntimeError(f"refusing to overwrite non-empty grid directory: {blocking}")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.cuda_device), PYTHONUNBUFFERED="1")
    real_lengths = graph2trail_test_lengths(args.reference_count, args.seed)
    write_json(out / "real_test_graph2trail_length_reference.json", {
        "count": len(real_lengths), "seed": args.seed, "mean": float(np.mean(real_lengths)),
        "p50": int(np.quantile(real_lengths, .50)), "p90": int(np.quantile(real_lengths, .90)),
        "p95": int(np.quantile(real_lengths, .95)), "p99": int(np.quantile(real_lengths, .99)),
    })

    rows = []
    for group, start_q, end_q, bias in GRID:
        run = out / group
        cmd = [
            sys.executable, str(SAMPLER), "--out-dir", str(run), "--checkpoint", args.checkpoint,
            "--generated-samples", str(args.generated_samples), "--sample-max-length", str(args.sample_max_length),
            "--top-k", str(args.top_k), "--temperature", str(args.temperature), "--seed", str(args.seed),
            "--cuda-device", str(args.cuda_device), "--prior-sample-count", str(args.prior_sample_count),
            "--growth-reference-count", str(args.reference_count), "--eos-start-quantile", str(start_q),
            "--eos-full-quantile", str(end_q), "--eos-max-bias", str(bias),
        ]
        subprocess.run(cmd, check=True, env=env)
        report = metric(run / "generation_report.json")
        report["requested_eos_start_quantile"] = start_q
        report["requested_eos_full_quantile"] = end_q
        write_json(run / "generation_report.json", report)
        rows.append(row_for(group, run, real_lengths))

    real_metrics = metric(out / "A1/all_attempts_distribution_metrics.json")
    for row in rows:
        row["selection_score"] = score(row, real_lengths, real_metrics)
    rows.sort(key=lambda x: x["selection_score"])
    for rank, row in enumerate(rows, 1): row["rank"] = rank
    fields = list(rows[0])
    with (out / "selection_ranking.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    write_json(out / "selection_ranking.json", rows)
    md = ["# AutoGraph length-schedule grid", "", "Selection score: token W1 (0.35), node W1 (0.20), edge W1 (0.20), degree TV (0.10), components W1 (0.10), capped rate (0.05).", "", "| rank | group | score | token W1 | token mean | EOS rate | capped | node W1 | edge W1 | degree TV | components W1 | unique |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['rank']} | {r['group']} | {r['selection_score']:.5f} | {r['token_length_W1']:.2f} | {r['token_length_mean']:.2f} | {r['natural_eos_rate']:.3f} | {r['capped_rate']:.3f} | {r['node_count_W1']:.2f} | {r['edge_count_W1']:.2f} | {r['degree_TV']:.4f} | {r['components_W1']:.3f} | {r['unique_ratio']:.3f} |")
    (out / "selection_ranking.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
