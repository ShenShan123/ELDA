#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def weighted_choice(hist: dict[str, int], rng: random.Random) -> int:
    total = sum(hist.values())
    pick = rng.randrange(total)
    acc = 0
    for k, v in hist.items():
        acc += v
        if pick < acc:
            return int(k)
    return int(next(iter(hist)))


def make_edges(n: int, m: int, rng: random.Random) -> list[tuple[int, int]]:
    if n <= 1:
        return []
    edges = set()
    # Backbone gives the graph a circuit-like connected scaffold without using any Source-Net skeleton.
    for i in range(min(n - 1, m)):
        edges.add((i, i + 1))
    attempts = 0
    while len(edges) < m and attempts < max(1000, m * 20):
        attempts += 1
        if rng.random() < 0.35:
            u = rng.randrange(n)
            span = rng.choice([2, 3, 4, 8, 16, 32])
            v = (u + rng.randrange(1, min(n, span + 1))) % n
        else:
            u = rng.randrange(n)
            v = rng.randrange(n)
        if u != v:
            edges.add((u, v))
    return sorted(edges)


def graphgpt_sequence(n: int, edges: list[tuple[int, int]]) -> str:
    parts = ["<boc>"]
    parts += [f"N {i}" for i in range(n)]
    parts += [f"E {u} {v}" for u, v in edges]
    parts += ["<eoc>"]
    return " <sep> ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample GraphGPT-compatible edge-list sequences from a fitted baseline")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-samples", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    model = json.loads(Path(args.model).read_text())
    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    aggregate = []
    records = []
    for i in range(args.num_samples):
        n = weighted_choice(model["node_hist"], rng)
        m = weighted_choice(model["edge_hist"], rng)
        m = max(1, min(m, n * max(1, min(n - 1, 8))))
        edges = make_edges(n, m, rng)
        seq = graphgpt_sequence(n, edges)
        sample_id = f"generated_sequence_{i:04d}"
        (out / f"{sample_id}.txt").write_text(seq + "\n")
        aggregate.append(seq)
        records.append({"sample_id": sample_id, "num_nodes": n, "num_edges": len(edges), "sequence_path": str(out / f"{sample_id}.txt")})
    (out / "generated_sequences.txt").write_text("\n".join(aggregate) + "\n")
    (out / "generation_report.json").write_text(json.dumps({
        "method_name": "graphgpt",
        "baseline_variant": model.get("baseline_variant"),
        "generated_count": len(records),
        "raw_output_dir": str(out),
        "source_net_guidance_injected": False,
        "strict_yosys_repair_injected": False,
        "controlled_assembly_injected": False,
    }, indent=2) + "\n")
    print(json.dumps({"generated_count": len(records), "raw_output_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()
