#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import random
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("/path/to/eda_synthesis_baselines")
OUT = ROOT / "reports/final_baseline/phase10_6_main_graph_quality_table"
SCRIPT_DIR = ROOT / "scripts"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import compute_unified_dedup11392_reference_metrics as base  # noqa: E402


def undirected_adj(graph: dict[str, Any]) -> list[set[int]]:
    n = int(graph["node_count"])
    adj = [set() for _ in range(n)]
    for u, v in graph["edges"]:
        u, v = int(u), int(v)
        if 0 <= u < n and 0 <= v < n and u != v:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def degree_hist_vector(graph: dict[str, Any], max_degree: int = 256) -> np.ndarray:
    adj = undirected_adj(graph)
    hist = np.zeros(max_degree + 1, dtype=np.float64)
    for nbrs in adj:
        hist[min(len(nbrs), max_degree)] += 1
    total = hist.sum()
    return hist / total if total else hist


def clustering_hist_vector(graph: dict[str, Any], bins: int = 50) -> np.ndarray:
    adj = undirected_adj(graph)
    hist = np.zeros(bins, dtype=np.float64)
    for nbrs in adj:
        d = len(nbrs)
        if d < 2:
            coeff = 0.0
        else:
            links = 0
            nbr_list = list(nbrs)
            for i, u in enumerate(nbr_list):
                u_nbrs = adj[u]
                for v in nbr_list[i + 1 :]:
                    if v in u_nbrs:
                        links += 1
            coeff = 2.0 * links / (d * (d - 1))
        hist[min(bins - 1, int(coeff * bins))] += 1
    total = hist.sum()
    return hist / total if total else hist


def orbit4_sample_vector(
    graph: dict[str, Any],
    rng: random.Random,
    samples: int = 2048,
    max_nodes: int = 512,
) -> np.ndarray | None:
    n = int(graph["node_count"])
    if n < 4 or n > max_nodes:
        return None
    adj = undirected_adj(graph)
    total_possible = math.comb(n, 4)
    if total_possible <= samples:
        quads = combinations(range(n), 4)
    else:
        quads = (tuple(rng.sample(range(n), 4)) for _ in range(samples))
    hist = np.zeros(7, dtype=np.float64)
    count = 0
    for quad in quads:
        edge_count = 0
        for i, u in enumerate(quad):
            for v in quad[i + 1 :]:
                if v in adj[u]:
                    edge_count += 1
        hist[edge_count] += 1
        count += 1
    return hist / count if count else hist


def gaussian_mmd2(x: list[np.ndarray], y: list[np.ndarray]) -> float | None:
    if not x or not y:
        return None
    xs = np.stack(x)
    ys = np.stack(y)
    pooled = np.concatenate([xs[: min(len(xs), 256)], ys[: min(len(ys), 256)]], axis=0)
    dists = []
    for i in range(min(len(pooled), 256)):
        delta = pooled[i + 1 :] - pooled[i]
        if len(delta):
            dists.extend(np.sum(delta * delta, axis=1).tolist())
    positive = [d for d in dists if d > 0]
    sigma2 = float(np.median(positive)) if positive else 1.0
    sigma2 = max(sigma2, 1e-12)

    def kernel(a: np.ndarray, b: np.ndarray) -> float:
        total = 0.0
        b_norm = np.sum(b * b, axis=1)
        for i in range(0, len(a), 128):
            aa = a[i : i + 128]
            dist = np.sum(aa * aa, axis=1)[:, None] + b_norm[None, :] - 2.0 * aa.dot(b.T)
            np.maximum(dist, 0.0, out=dist)
            total += float(np.exp(-dist / (2.0 * sigma2)).sum())
        return total

    return kernel(xs, xs) / (len(xs) ** 2) + kernel(ys, ys) / (len(ys) ** 2) - 2.0 * kernel(xs, ys) / (len(xs) * len(ys))


def mean_distribution(vectors: list[np.ndarray], eps: float = 1e-12) -> np.ndarray | None:
    if not vectors:
        return None
    dist = np.mean(np.stack(vectors), axis=0)
    dist = dist + eps
    return dist / dist.sum()


def kl_divergence(p: np.ndarray | None, q: np.ndarray | None) -> float | None:
    if p is None or q is None:
        return None
    return float(np.sum(p * np.log(p / q)))


def js_divergence(p: np.ndarray | None, q: np.ndarray | None) -> float | None:
    if p is None or q is None:
        return None
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def load_graphs(paths: list[str]) -> list[dict[str, Any]]:
    return [base.load_graph(Path(path)) for path in paths]


def feature_sets(graphs: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    degree = []
    cluster = []
    orbit = []
    orbit_skipped = 0
    for graph in graphs:
        degree.append(degree_hist_vector(graph))
        cluster.append(clustering_hist_vector(graph))
        orbit_vec = orbit4_sample_vector(graph, rng)
        if orbit_vec is None:
            orbit_skipped += 1
        else:
            orbit.append(orbit_vec)
    return {
        "degree": degree,
        "cluster": cluster,
        "orbit4": orbit,
        "orbit4_skipped_large_or_too_small": orbit_skipped,
    }


def retrieval_paths(ref_rows: list[dict[str, Any]]) -> list[str]:
    rows = base.rerun_retrieval(ref_rows)
    return [row["path"] for row in rows]


def summarize(name: str, ref_features: dict[str, Any], gen_features: dict[str, Any], graph_count: int, ref_count: int) -> dict[str, Any]:
    ref_degree_mean = mean_distribution(ref_features["degree"])
    gen_degree_mean = mean_distribution(gen_features["degree"])
    ref_cluster_mean = mean_distribution(ref_features["cluster"])
    gen_cluster_mean = mean_distribution(gen_features["cluster"])
    return {
        "method": name,
        "graph_count": graph_count,
        "reference_graph_count": ref_count,
        "degree_KL_ref_to_gen": kl_divergence(ref_degree_mean, gen_degree_mean),
        "degree_JS": js_divergence(ref_degree_mean, gen_degree_mean),
        "cluster_KL_ref_to_gen": kl_divergence(ref_cluster_mean, gen_cluster_mean),
        "cluster_JS": js_divergence(ref_cluster_mean, gen_cluster_mean),
        "cluster_MMD": gaussian_mmd2(ref_features["cluster"], gen_features["cluster"]),
        "orbit4_sampled_MMD": gaussian_mmd2(ref_features["orbit4"], gen_features["orbit4"]),
        "orbit4_graph_count": len(gen_features["orbit4"]),
        "reference_orbit4_graph_count": len(ref_features["orbit4"]),
    }


def render(rows: list[dict[str, Any]]) -> None:
    fields = [
        "Method",
        "Graphs",
        "Reference",
        "Degree KL",
        "Degree JS",
        "Cluster KL",
        "Cluster JS",
        "Cluster MMD",
        "Orbit-4 sampled MMD",
        "Orbit graphs",
    ]
    table_rows = []
    for row in rows:
        table_rows.append({
            "Method": row["method"],
            "Graphs": row["graph_count"],
            "Reference": row["reference_graph_count"],
            "Degree KL": f"{row['degree_KL_ref_to_gen']:.6f}",
            "Degree JS": f"{row['degree_JS']:.6f}",
            "Cluster KL": f"{row['cluster_KL_ref_to_gen']:.6f}",
            "Cluster JS": f"{row['cluster_JS']:.6f}",
            "Cluster MMD": f"{row['cluster_MMD']:.6f}",
            "Orbit-4 sampled MMD": f"{row['orbit4_sampled_MMD']:.6f}" if row["orbit4_sampled_MMD"] is not None else "N/A",
            "Orbit graphs": row["orbit4_graph_count"],
        })
    with (OUT / "unified_dedup11392_supplemental_topology_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table_rows)
    lines = [
        "| " + " | ".join(fields) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table_rows:
        lines.append("| " + " | ".join(str(row[field]) for field in fields) + " |")
    lines.extend([
        "",
        "Notes:",
        "- Lower is better for KL, JS, MMD, and Orbit-4 sampled MMD. Divergence should not be reported with an upward arrow.",
        "- AutoGraph, G2PT, DiGress, and retrieval use the 11,392 deduplicated source-clean reference view.",
        "- PANDA uses the same 11,392 reference partitions projected through Source-Net V5 decode + canonical output completion, and V5-projected PANDA outputs.",
        "- Orbit-4 sampled MMD is a sampled 4-node induced graphlet edge-count approximation, not exact ORCA orbit counts.",
    ])
    (OUT / "unified_dedup11392_supplemental_topology_metrics.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ref_paths = base.dedup_reference_paths()
    ref_rows = base.load_or_build_rows("reference_dedup11392", ref_paths, "reference", workers=16)
    generic_ref_graphs = load_graphs(ref_paths)
    generic_ref_features = feature_sets(generic_ref_graphs, seed=20260710)

    panda_ref_paths = base.project_v5_paths(ref_paths, base.V5_PROJECTION_CACHE / "reference_v5", "reference", workers=8)
    panda_gen_paths = base.project_v5_paths(
        base.panda_generated_decoded_graph_paths(),
        base.V5_PROJECTION_CACHE / "panda_generated_v5",
        "panda",
        workers=8,
    )
    panda_ref_features = feature_sets(load_graphs(panda_ref_paths), seed=20260710)

    rows = []
    for name, (_kind, paths) in base.method_paths().items():
        gen_graphs = load_graphs(paths)
        rows.append(summarize(name, generic_ref_features, feature_sets(gen_graphs, seed=20260710), len(gen_graphs), len(generic_ref_graphs)))
        print(f"[metrics] {name}", flush=True)

    panda_gen_graphs = load_graphs(panda_gen_paths)
    rows.append(
        summarize(
            "Source-Net V6.1 best7epoch topology-safe (V5 projected)",
            panda_ref_features,
            feature_sets(panda_gen_graphs, seed=20260710),
            len(panda_gen_graphs),
            len(panda_ref_paths),
        )
    )
    print("[metrics] Source-Net V6.1 best7epoch topology-safe (V5 projected)", flush=True)

    retrieval_graphs = load_graphs(retrieval_paths(ref_rows))
    rows.append(
        summarize(
            "Nearest-Profile-Retrieval structural unique (rerun on dedup targets)",
            generic_ref_features,
            feature_sets(retrieval_graphs, seed=20260710),
            len(retrieval_graphs),
            len(generic_ref_graphs),
        )
    )
    print("[metrics] Nearest-Profile-Retrieval", flush=True)

    result = {
        "schema_version": "unified_dedup11392_supplemental_topology_metrics_v1",
        "reference_policy": "11,392 deduplicated reference partitions; PANDA uses V5-projected view",
        "metric_direction": "lower is better for KL/JS/MMD/orbit divergence",
        "metrics": rows,
    }
    (OUT / "unified_dedup11392_supplemental_topology_metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    render(rows)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
