#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch


def graph_from_pt(path: Path) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    edge_index = getattr(obj, "edge_index", None)
    num_nodes = int(getattr(obj, "num_nodes", 0) or 0)
    edges = []
    if edge_index is not None:
        edge_index = edge_index.cpu()
        for i in range(edge_index.shape[1]):
            edges.append((int(edge_index[0, i]), int(edge_index[1, i])))
    return {"nodes": list(range(num_nodes)), "edges": edges}


def graph_from_json(path: Path) -> dict:
    obj = json.loads(path.read_text())
    nodes = obj.get("nodes", [])
    edges = [tuple(e) for e in obj.get("edges", [])]
    return {"nodes": nodes, "edges": edges}


def load_graphs(paths: list[Path]) -> list[dict]:
    graphs = []
    for p in paths:
        try:
            if p.suffix == ".pt":
                graphs.append(graph_from_pt(p))
            elif p.suffix == ".json":
                graphs.append(graph_from_json(p))
        except Exception:
            continue
    return graphs


def graph_stats(g: dict) -> dict:
    nodes = list(g.get("nodes", []))
    edges = [tuple(e) for e in g.get("edges", [])]
    node_set = set(nodes)
    degree = Counter({n: 0 for n in nodes})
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

    undirected_edges = set()
    for u, v in edges:
        if u not in node_set:
            nodes.append(u)
            node_set.add(u)
            degree[u] = 0
            parent[u] = u
        if v not in node_set:
            nodes.append(v)
            node_set.add(v)
            degree[v] = 0
            parent[v] = v
        degree[u] += 1
        degree[v] += 1
        union(u, v)
        undirected_edges.add(tuple(sorted((u, v))))

    comp_sizes = Counter(find(n) for n in nodes)
    component_count = len(comp_sizes) if nodes else 0
    lcc_ratio = (max(comp_sizes.values()) / len(nodes)) if nodes and comp_sizes else 0.0
    n = len(nodes)
    m = len(edges)
    density = m / (n * (n - 1)) if n > 1 else 0.0
    avg_degree = (2 * m / n) if n else 0.0
    triangles = 0
    if n <= 4096:
        adj = {x: set() for x in nodes}
        for u, v in undirected_edges:
            if u != v:
                adj.setdefault(u, set()).add(v)
                adj.setdefault(v, set()).add(u)
        for u in adj:
            nbrs = sorted(adj[u])
            for i, v in enumerate(nbrs):
                if v <= u:
                    continue
                triangles += sum(1 for w in nbrs[i + 1 :] if w > v and w in adj.get(v, set()))
    return {
        "node_count": n,
        "edge_count": m,
        "edge_density": density,
        "avg_degree": avg_degree,
        "component_count": component_count,
        "largest_connected_component_ratio": lcc_ratio,
        "degree_hist": Counter(degree.values()),
        "clustering_proxy": triangles / max(1, n),
        "signature": json.dumps({"n": sorted(nodes), "e": sorted([sorted(e) for e in edges])}, sort_keys=True),
    }


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def median(xs):
    if not xs:
        return None
    ys = sorted(xs)
    mid = len(ys) // 2
    if len(ys) % 2:
        return ys[mid]
    return (ys[mid - 1] + ys[mid]) / 2


def w1(a, b):
    if not a or not b:
        return None
    xs = sorted(a)
    ys = sorted(b)
    n = max(len(xs), len(ys))
    if len(xs) != n:
        xs = [xs[min(len(xs) - 1, int(i * len(xs) / n))] for i in range(n)]
    if len(ys) != n:
        ys = [ys[min(len(ys) - 1, int(i * len(ys) / n))] for i in range(n)]
    return sum(abs(x - y) for x, y in zip(xs, ys)) / n


def tv(a: Counter, b: Counter):
    ta, tb = sum(a.values()), sum(b.values())
    if ta == 0 or tb == 0:
        return None
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0) / ta - b.get(k, 0) / tb) for k in keys)


def gaussian_mmd(a, b):
    if not a or not b:
        return None
    vals = a + b
    if len(set(vals)) <= 1:
        return 0.0
    sigma = median([abs(x - y) for x in vals[: min(len(vals), 200)] for y in vals[: min(len(vals), 200)] if x != y]) or 1.0
    gamma = 1.0 / (2 * sigma * sigma)

    def kernel_sum(x, y):
        return sum(math.exp(-gamma * (i - j) ** 2) for i in x for j in y)

    return kernel_sum(a, a) / (len(a) ** 2) + kernel_sum(b, b) / (len(b) ** 2) - 2 * kernel_sum(a, b) / (len(a) * len(b))


def summarize(method: str, ref_stats: list[dict], gen_stats: list[dict], note: str = "") -> dict:
    if not gen_stats:
        return {
            "method_name": method,
            "reference_set": "GC_FULL test split sample",
            "generated_graph_count": 0,
            "availability_status": "unavailable",
            "unavailable_reason": note or "generated graph artifacts unavailable",
        }
    ref_degree = Counter()
    gen_degree = Counter()
    for s in ref_stats:
        ref_degree.update(s["degree_hist"])
    for s in gen_stats:
        gen_degree.update(s["degree_hist"])
    out = {
        "method_name": method,
        "reference_set": "GC_FULL test split sample",
        "generated_graph_count": len(gen_stats),
        "node_count_mean_real": mean([s["node_count"] for s in ref_stats]),
        "node_count_mean_generated": mean([s["node_count"] for s in gen_stats]),
        "node_count_median_real": median([s["node_count"] for s in ref_stats]),
        "node_count_median_generated": median([s["node_count"] for s in gen_stats]),
        "node_count_W1": w1([s["node_count"] for s in ref_stats], [s["node_count"] for s in gen_stats]),
        "edge_count_mean_real": mean([s["edge_count"] for s in ref_stats]),
        "edge_count_mean_generated": mean([s["edge_count"] for s in gen_stats]),
        "edge_count_median_real": median([s["edge_count"] for s in ref_stats]),
        "edge_count_median_generated": median([s["edge_count"] for s in gen_stats]),
        "edge_count_W1": w1([s["edge_count"] for s in ref_stats], [s["edge_count"] for s in gen_stats]),
        "edge_density_mean_real": mean([s["edge_density"] for s in ref_stats]),
        "edge_density_mean_generated": mean([s["edge_density"] for s in gen_stats]),
        "edge_density_W1": w1([s["edge_density"] for s in ref_stats], [s["edge_density"] for s in gen_stats]),
        "avg_degree_mean_real": mean([s["avg_degree"] for s in ref_stats]),
        "avg_degree_mean_generated": mean([s["avg_degree"] for s in gen_stats]),
        "avg_degree_W1": w1([s["avg_degree"] for s in ref_stats], [s["avg_degree"] for s in gen_stats]),
        "degree_hist_TV": tv(ref_degree, gen_degree),
        "degree_MMD": gaussian_mmd([s["avg_degree"] for s in ref_stats[:512]], [s["avg_degree"] for s in gen_stats[:512]]),
        "clustering_coeff_MMD_if_available": gaussian_mmd([s["clustering_proxy"] for s in ref_stats[:512]], [s["clustering_proxy"] for s in gen_stats[:512]]),
        "connected_component_count_mean_real": mean([s["component_count"] for s in ref_stats]),
        "connected_component_count_mean_generated": mean([s["component_count"] for s in gen_stats]),
        "connected_component_count_W1": w1([s["component_count"] for s in ref_stats], [s["component_count"] for s in gen_stats]),
        "largest_connected_component_ratio_mean_real": mean([s["largest_connected_component_ratio"] for s in ref_stats]),
        "largest_connected_component_ratio_mean_generated": mean([s["largest_connected_component_ratio"] for s in gen_stats]),
        "orbit_4_MMD_if_available": None,
        "generated_unique_ratio": len({s["signature"] for s in gen_stats}) / len(gen_stats),
        "duplicate_generated_count": len(gen_stats) - len({s["signature"] for s in gen_stats}),
        "availability_status": "available",
        "unavailable_reason": "",
    }
    return out


def write_csv(path: Path, rows: list[dict]):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--autograph-dir", required=True)
    ap.add_argument("--g2pt-decoded-dir", required=True)
    ap.add_argument("--graphgpt-decoded-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reference-sample-count", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    manifest = Path(args.dataset_dir) / "full_manifest.csv"
    test_paths = []
    with manifest.open() as f:
        for row in csv.DictReader(f):
            if row.get("split") == "test" and Path(row["path"]).exists():
                test_paths.append(Path(row["path"]))
    ref_paths = rng.sample(test_paths, min(args.reference_sample_count, len(test_paths)))
    ref_stats = [graph_stats(g) for g in load_graphs(ref_paths)]

    autograph_paths = sorted(Path(args.autograph_dir).glob("*_graph.pt"))
    g2pt_paths = sorted(Path(args.g2pt_decoded_dir).glob("generated_sequence_*.json"))
    graphgpt_paths = sorted(Path(args.graphgpt_decoded_dir).glob("*.json")) if args.graphgpt_decoded_dir else []
    method_paths = {
        "AutoGraph": autograph_paths,
        "G2PT": g2pt_paths,
        "GraphGPT": graphgpt_paths,
    }
    method_graphs = {m: load_graphs(paths) for m, paths in method_paths.items()}
    method_stats = {m: [graph_stats(g) for g in gs] for m, gs in method_graphs.items()}

    full_rows = [
        {
            "method_name": "Source-Net",
            "reference_set": "GC_FULL test split sample",
            "generated_graph_count": 160,
            "availability_status": "legality_metrics_available_distribution_artifacts_unavailable",
            "unavailable_reason": "Source-Net controlled k32 selected graph artifact paths are not present in baseline workspace; no generation was rerun.",
        }
    ]
    full_rows += [summarize(m, ref_stats, stats, "completed GraphGPT 1024 decoded artifacts not found") for m, stats in method_stats.items()]

    min_n = min([160] + [len(v) for v in method_stats.values() if v])
    normalized_rows = []
    for method, stats in method_stats.items():
        if not stats:
            normalized_rows.append(summarize(method, ref_stats[:min_n], [], "completed GraphGPT decoded artifacts not found"))
            continue
        reps = []
        for rep in range(5):
            sample = rng.sample(stats, min(min_n, len(stats)))
            row = summarize(method, ref_stats[:min_n], sample)
            row["repeat"] = rep
            reps.append(row)
        numeric = {}
        for key in reps[0]:
            vals = [r.get(key) for r in reps if isinstance(r.get(key), (int, float)) and r.get(key) is not None]
            if vals:
                numeric[key + "_mean"] = sum(vals) / len(vals)
                numeric[key + "_std"] = (sum((v - numeric[key + "_mean"]) ** 2 for v in vals) / len(vals)) ** 0.5
        normalized_rows.append({"method_name": method, "normalized_sample_n": min_n, **numeric})
    normalized_rows.insert(0, {
        "method_name": "Source-Net",
        "normalized_sample_n": min_n,
        "availability_status": "legality_metrics_available_distribution_artifacts_unavailable",
    })

    ref_manifest = {
        "dataset_dir": args.dataset_dir,
        "test_count": len(test_paths),
        "sampled_test_for_distribution": len(ref_paths) < len(test_paths),
        "reference_sample_count": len(ref_paths),
        "sampling_seed": args.seed,
        "reference_paths_preview": [str(p) for p in ref_paths[:10]],
        "min_N_for_normalized_metrics": min_n,
    }
    (out / "reference_set_manifest.json").write_text(json.dumps(ref_manifest, indent=2) + "\n")
    (out / "reference_set_manifest.md").write_text(
        f"# Reference Set Manifest\n\n- dataset: `{args.dataset_dir}`\n- test_count: {len(test_paths)}\n- sampled_test_for_distribution: {len(ref_paths) < len(test_paths)}\n- reference_sample_count: {len(ref_paths)}\n- sampling_seed: {args.seed}\n- min_N_for_normalized_metrics: {min_n}\n"
    )
    (out / "final_graph_distribution_metrics_full_reference.json").write_text(json.dumps(full_rows, indent=2) + "\n")
    write_csv(out / "final_graph_distribution_metrics_full_reference.csv", full_rows)
    (out / "final_graph_distribution_metrics_normalized.json").write_text(json.dumps(normalized_rows, indent=2) + "\n")
    write_csv(out / "final_graph_distribution_metrics_normalized.csv", normalized_rows)
    print(json.dumps({"full_rows": len(full_rows), "normalized_rows": len(normalized_rows), "min_N": min_n}, indent=2))


if __name__ == "__main__":
    main()
