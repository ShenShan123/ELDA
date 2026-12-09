#!/usr/bin/env python3
"""Attach native Graph2Trail growth-rate diagnostics to an existing run."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import torch


SAMPLER = Path("/path/to/eda_synthesis_baselines/scripts/sample_autograph_length_calibrated.py")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--reference-count", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20260624)
    args = p.parse_args()
    run = Path(args.run_dir)
    report_path = run / "generation_report.json"
    report = json.loads(report_path.read_text())
    records = report.get("records", report.get("samples", []))

    spec = importlib.util.spec_from_file_location("autograph_calibration", SAMPLER)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    tokenizer = mod.make_tokenizer()
    traced = []
    for record in records:
        token_path = record.get("token_path")
        if not token_path:
            continue
        trace = mod.growth_stats(torch.load(token_path, map_location="cpu", weights_only=False), tokenizer)
        traced.append({"sample_id": record.get("sample_id", ""), "ended_with_eos": record.get("ended_with_eos", False), "hit_max_length_without_eos": record.get("hit_max_length_without_eos", False), **trace})

    payload = {
        "definition": "Node IDs are >= tokenizer.idx_offset. Edge events use the native unlabeled SENT reconstruction routine and are canonicalized as undirected endpoint pairs.",
        "generated_all_attempts": mod.summarize_growth(traced),
        "generated_natural_eos_only": mod.summarize_growth([row for row in traced if row["ended_with_eos"]]),
        "generated_capped_only": mod.summarize_growth([row for row in traced if row["hit_max_length_without_eos"]]),
        "real_test_reference": mod.test_growth_reference(tokenizer, args.reference_count, args.seed),
    }
    (run / "growth_rate_diagnostics.json").write_text(json.dumps(payload, indent=2) + "\n")
    fields = list(traced[0]) if traced else ["sample_id"]
    with (run / "growth_per_sample.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(traced)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
