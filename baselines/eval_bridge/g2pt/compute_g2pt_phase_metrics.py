#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        with path.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def tv_distance(a: Counter, b: Counter) -> float | None:
    total_a = sum(a.values())
    total_b = sum(b.values())
    if total_a == 0 or total_b == 0:
        return None
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0) / total_a - b.get(k, 0) / total_b) for k in keys)


def graph_stats_from_json(path: Path) -> dict:
    obj = json.loads(path.read_text())
    nodes = obj.get("nodes", [])
    edges = obj.get("edges", [])
    degree = Counter()
    parent = {n: n for n in nodes}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for u, v in edges:
        degree[u] += 1
        degree[v] += 1
        union(u, v)
    components = len({find(n) for n in nodes}) if nodes else 0
    return {
        "node_count": len(nodes),
        "edge_count": len(edges),
        "degree_hist": Counter(degree.get(n, 0) for n in nodes),
        "component_count": components,
        "signature": json.dumps({"n": sorted(nodes), "e": sorted([sorted(e) for e in edges])}, sort_keys=True),
    }


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def write_single_row_csv(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data.keys()))
        writer.writeheader()
        writer.writerow(data)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute G2PT candidate and graph distribution metrics for a baseline phase")
    ap.add_argument("--phase-name", required=True)
    ap.add_argument("--phase-dir", required=True)
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--eval-csv", required=True)
    ap.add_argument("--decoded-dir", required=True)
    ap.add_argument("--train-graphs", type=int, required=True)
    ap.add_argument("--val-graphs", type=int, required=True)
    ap.add_argument("--test-graphs", type=int, required=True)
    ap.add_argument("--generated-target", type=int, default=None)
    args = ap.parse_args()

    phase_dir = Path(args.phase_dir)
    prepared_dir = Path(args.prepared_dir)
    eval_rows = list(csv.DictReader(Path(args.eval_csv).open()))
    decode_report_path = Path(args.decoded_dir) / "decode_report.json"
    decode_report = json.loads(decode_report_path.read_text()) if decode_report_path.exists() else {}
    generated_count = int(decode_report.get("generated_count", len(eval_rows)))
    decoded_graph_count = int(decode_report.get("decoded_graph_count", sum(1 for r in eval_rows if r.get("graph_path"))))
    failed_decode_count = generated_count - decoded_graph_count

    failures = Counter((r.get("failure_reason") or "decoded_graph_available") for r in eval_rows)
    candidate_metrics = {
        "method_name": "g2pt",
        "dataset": "CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL",
        "phase": args.phase_name,
        "train_graphs": args.train_graphs,
        "val_graphs": args.val_graphs,
        "test_graphs": args.test_graphs,
        "generated_target": args.generated_target,
        "generated_count": generated_count,
        "adapted_count": len(eval_rows),
        "decoded_graph_count": decoded_graph_count,
        "failed_decode_count": failed_decode_count,
        "decode_valid_rate": decoded_graph_count / generated_count if generated_count else 0.0,
        "graph_schema_valid_rate": decoded_graph_count / generated_count if generated_count else 0.0,
        "strict_pass_count": 0,
        "strict_pass_rate": 0.0,
        "yosys_valid_count": 0,
        "yosys_valid_rate": 0.0,
        "no_verilog_export_count": decoded_graph_count,
        "cannot_recover_circuit_graph_count": failed_decode_count,
        "failure_reason_distribution": dict(failures),
        "source_net_repair_used": False,
        "strict_yosys_repair_used": False,
        "controlled_assembly_used": False,
        "is_pilot_baseline": False,
        "is_final_full_baseline": args.phase_name == "phase6_full",
    }
    (phase_dir / "candidate_metrics.json").write_text(json.dumps(candidate_metrics, indent=2) + "\n")
    write_single_row_csv(phase_dir / "candidate_metrics.csv", candidate_metrics)

    real_rows = read_jsonl(prepared_dir / "test_g2pt_sequences.jsonl")
    real_node_counts = [r["num_nodes"] for r in real_rows]
    real_edge_counts = [r["num_edges"] for r in real_rows]

    generated_graph_paths = sorted(Path(args.decoded_dir).glob("generated_sequence_*.json"))
    gen_stats = [graph_stats_from_json(p) for p in generated_graph_paths]
    generated_degree_hist = Counter()
    for s in gen_stats:
        generated_degree_hist.update(s["degree_hist"])

    distribution = {
        "phase": args.phase_name,
        "real_graph_count": len(real_rows),
        "decoded_generated_graph_count": len(gen_stats),
        "node_count_mean_real": mean(real_node_counts),
        "node_count_mean_generated": mean([s["node_count"] for s in gen_stats]),
        "edge_count_mean_real": mean(real_edge_counts),
        "edge_count_mean_generated": mean([s["edge_count"] for s in gen_stats]),
        "degree_hist_tv": tv_distance(Counter(), generated_degree_hist),
        "connected_component_count_mean_real": None,
        "connected_component_count_mean_generated": mean([s["component_count"] for s in gen_stats]),
        "generated_unique_ratio": len({s["signature"] for s in gen_stats}) / len(gen_stats) if gen_stats else 0.0,
        "duplicate_generated_count": len(gen_stats) - len({s["signature"] for s in gen_stats}),
        "unavailable_reason": "real degree/component hist unavailable from prepared sequence metadata",
    }
    (phase_dir / "distribution_metrics.json").write_text(json.dumps(distribution, indent=2) + "\n")
    write_single_row_csv(phase_dir / "distribution_metrics.csv", distribution)
    print(json.dumps({"generated_count": generated_count, "decoded_graph_count": decoded_graph_count}, indent=2))


if __name__ == "__main__":
    main()
