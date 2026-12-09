#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
DATASET = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
OUT = ROOT / "reports/final_baseline/supplemental_graph_mmd_20260707"


def graph_from_pt(path: Path) -> dict[str, Any]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    num_nodes = int(getattr(obj, "num_nodes", 0) or 0)
    edge_index = getattr(obj, "edge_index", None)
    edges = []
    if edge_index is not None:
        edge_index = edge_index.detach().cpu()
        for u, v in edge_index.t().tolist():
            ui, vi = int(u), int(v)
            if 0 <= ui < num_nodes and 0 <= vi < num_nodes and ui != vi:
                edges.append((ui, vi))
    return {"num_nodes": num_nodes, "edges": edges, "path": str(path)}


def graph_from_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text())
    nodes = obj.get("nodes", [])
    if isinstance(nodes, list):
        num_nodes = len(nodes)
    else:
        num_nodes = int(obj.get("node_count", 0) or 0)
    edges = []
    for e in obj.get("edges", []):
        if isinstance(e, dict):
            u = e.get("source", e.get("src", e.get("u")))
            v = e.get("target", e.get("dst", e.get("v")))
        elif isinstance(e, (list, tuple)) and len(e) >= 2:
            u, v = e[0], e[1]
        else:
            continue
        try:
            ui, vi = int(u), int(v)
        except Exception:
            continue
        if 0 <= ui < num_nodes and 0 <= vi < num_nodes and ui != vi:
            edges.append((ui, vi))
    return {"num_nodes": num_nodes, "edges": edges, "path": str(path)}


def load_graph(path: Path) -> dict[str, Any] | None:
    try:
        if path.suffix == ".pt":
            return graph_from_pt(path)
        if path.suffix == ".json":
            return graph_from_json(path)
    except Exception:
        return None
    return None


def undirected_adj(g: dict[str, Any]) -> list[set[int]]:
    n = int(g["num_nodes"])
    adj = [set() for _ in range(n)]
    for u, v in g["edges"]:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def degree_hist_vector(g: dict[str, Any], max_degree: int = 256) -> np.ndarray:
    adj = undirected_adj(g)
    hist = np.zeros(max_degree + 1, dtype=np.float64)
    for nbrs in adj:
        d = min(len(nbrs), max_degree)
        hist[d] += 1
    total = hist.sum()
    return hist / total if total else hist


def clustering_hist_vector(g: dict[str, Any], bins: int = 50) -> np.ndarray:
    adj = undirected_adj(g)
    hist = np.zeros(bins, dtype=np.float64)
    for i, nbrs in enumerate(adj):
        d = len(nbrs)
        if d < 2:
            c = 0.0
        else:
            links = 0
            nbr_list = list(nbrs)
            for a_idx, u in enumerate(nbr_list):
                nu = adj[u]
                for v in nbr_list[a_idx + 1 :]:
                    if v in nu:
                        links += 1
            c = (2.0 * links) / (d * (d - 1))
        idx = min(bins - 1, int(c * bins))
        hist[idx] += 1
    total = hist.sum()
    return hist / total if total else hist


def spectral_hist_vector(g: dict[str, Any], bins: int = 200, max_nodes: int = 512) -> np.ndarray | None:
    n = int(g["num_nodes"])
    if n == 0 or n > max_nodes:
        return None
    adj = undirected_adj(g)
    a = np.zeros((n, n), dtype=np.float64)
    for u, nbrs in enumerate(adj):
        for v in nbrs:
            a[u, v] = 1.0
    deg = a.sum(axis=1)
    inv_sqrt = np.zeros_like(deg)
    mask = deg > 0
    inv_sqrt[mask] = 1.0 / np.sqrt(deg[mask])
    norm_adj = (inv_sqrt[:, None] * a) * inv_sqrt[None, :]
    lap = np.eye(n, dtype=np.float64) - norm_adj
    vals = np.linalg.eigvalsh(lap)
    hist, _ = np.histogram(vals, bins=bins, range=(0.0, 2.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    return hist / total if total else hist


def orbit4_sample_vector(g: dict[str, Any], rng: random.Random, samples: int = 2048, max_nodes: int = 512) -> np.ndarray | None:
    n = int(g["num_nodes"])
    if n < 4 or n > max_nodes:
        return None
    adj = undirected_adj(g)
    hist = np.zeros(7, dtype=np.float64)
    total_possible = math.comb(n, 4)
    if total_possible <= samples:
        quads = combinations(range(n), 4)
    else:
        quads = (tuple(rng.sample(range(n), 4)) for _ in range(samples))
    count = 0
    for q in quads:
        q = tuple(q)
        e = 0
        for i in range(4):
            ui = q[i]
            for j in range(i + 1, 4):
                if q[j] in adj[ui]:
                    e += 1
        hist[e] += 1
        count += 1
    return hist / count if count else hist


def gaussian_mmd2(x: list[np.ndarray], y: list[np.ndarray]) -> float | None:
    if not x or not y:
        return None
    xs = np.stack(x)
    ys = np.stack(y)
    pooled = np.concatenate([xs[: min(len(xs), 256)], ys[: min(len(ys), 256)]], axis=0)
    if len(pooled) <= 1:
        sigma2 = 1.0
    else:
        dists = []
        for i in range(min(len(pooled), 256)):
            delta = pooled[i + 1 :] - pooled[i]
            if len(delta):
                dists.extend(np.sum(delta * delta, axis=1).tolist())
        positive = [d for d in dists if d > 0]
        sigma2 = float(np.median(positive)) if positive else 1.0
    if sigma2 <= 0:
        sigma2 = 1.0

    def kernel(a: np.ndarray, b: np.ndarray) -> float:
        total = 0.0
        chunk = 256
        for i in range(0, len(a), chunk):
            aa = a[i : i + chunk]
            diff = aa[:, None, :] - b[None, :, :]
            total += float(np.exp(-np.sum(diff * diff, axis=2) / (2.0 * sigma2)).sum())
        return total

    return kernel(xs, xs) / (len(xs) ** 2) + kernel(ys, ys) / (len(ys) ** 2) - 2.0 * kernel(xs, ys) / (len(xs) * len(ys))


def sample_paths(paths: list[Path], count: int, seed: int) -> list[Path]:
    if len(paths) <= count:
        return paths
    rng = random.Random(seed)
    return sorted(rng.sample(paths, count))


def dataset_test_paths(count: int = 2048, seed: int = 1337) -> list[Path]:
    paths = []
    with (DATASET / "full_manifest.csv").open() as f:
        for row in csv.DictReader(f):
            if row.get("split") == "test":
                p = Path(row["path"])
                if p.exists():
                    paths.append(p)
    return sample_paths(paths, count, seed)


def method_paths() -> dict[str, tuple[list[Path], str]]:
    retrieval_records = json.loads(
        (ROOT / "results/retrieval/nearest_profile_gc_full_n1024_structural_unique/retrieval_records.json").read_text()
    )
    retrieval = [ROOT / row["artifact_path"] for row in retrieval_records if (ROOT / row["artifact_path"]).exists()]
    return {
        "Reference-GC_FULL-test": (dataset_test_paths(), "GC_FULL test split sample"),
        "Reference-V6.1-clean-oracle": (
            sorted((ROOT / "results/source_net_v61/oracle_roundtrip_clean_n2048_strict").glob("sample_*/decoded_v61.pt")),
            "source-clean GC_FULL test projected through V6.1 decode",
        ),
        "AutoGraph-labeled-llama-s-e20-best": (
            sorted((ROOT / "results/autograph_native/phase4_full_labeled_llama_s_max2048_bf16_nw8_cyfix_v4/raw_outputs").glob("*_graph.pt")),
            "generated",
        ),
        "G2PT-labeled-e25-best": (
            sorted((ROOT / "results/g2pt/phase6_full_labeled_e25_v2_best_resample1024/decoded_graphs").glob("generated_sequence_*.json")),
            "generated",
        ),
        "DiGress-full": (
            sorted((ROOT / "results/digress/phase9_full_optional_e20/decoded_graphs").glob("digress_*.json")),
            "generated",
        ),
        "Nearest-Profile-Retrieval": (retrieval, "generated"),
        "Source-Net V6.1 best7epoch topology-safe": (
            sorted((ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts").glob("attempt_*/decoded_graph.pt")),
            "generated",
        ),
    }


def feature_sets(graphs: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    degree = []
    cluster = []
    spectral = []
    orbit = []
    spectral_skipped_large = 0
    orbit_skipped_large = 0
    for g in graphs:
        degree.append(degree_hist_vector(g))
        cluster.append(clustering_hist_vector(g))
        sp = spectral_hist_vector(g)
        if sp is None:
            spectral_skipped_large += 1
        else:
            spectral.append(sp)
        ob = orbit4_sample_vector(g, rng)
        if ob is None:
            orbit_skipped_large += 1
        else:
            orbit.append(ob)
    return {
        "degree": degree,
        "cluster": cluster,
        "spectral": spectral,
        "orbit4": orbit,
        "spectral_skipped_large_or_empty": spectral_skipped_large,
        "orbit4_skipped_large_or_too_small": orbit_skipped_large,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths_by_method = method_paths()
    loaded: dict[str, list[dict[str, Any]]] = {}
    load_counts: dict[str, dict[str, Any]] = {}
    for method, (paths, role) in paths_by_method.items():
        graphs = []
        failures = 0
        for p in paths:
            g = load_graph(p)
            if g is None:
                failures += 1
            else:
                graphs.append(g)
        loaded[method] = graphs
        load_counts[method] = {"artifact_count": len(paths), "loaded_graph_count": len(graphs), "load_failures": failures, "role": role}
        print(f"[load] {method}: {len(graphs)}/{len(paths)}", flush=True)

    ref_features_by_name = {
        "Reference-GC_FULL-test": feature_sets(loaded["Reference-GC_FULL-test"], seed=20260707),
        "Reference-V6.1-clean-oracle": feature_sets(loaded["Reference-V6.1-clean-oracle"], seed=20260707),
    }
    rows = []
    details = {"load_counts": load_counts, "methods": {}}
    for method, graphs in loaded.items():
        if method.startswith("Reference-"):
            continue
        ref_name = "Reference-V6.1-clean-oracle" if method.startswith("Source-Net V6.1") else "Reference-GC_FULL-test"
        ref_features = ref_features_by_name[ref_name]
        feats = feature_sets(graphs, seed=20260707)
        row = {
            "method_name": method,
            "reference_set": load_counts[ref_name]["role"],
            "graph_count": len(graphs),
            "degree_MMD": gaussian_mmd2(ref_features["degree"], feats["degree"]),
            "cluster_MMD": gaussian_mmd2(ref_features["cluster"], feats["cluster"]),
            "spectral_MMD": gaussian_mmd2(ref_features["spectral"], feats["spectral"]),
            "orbit4_sampled_MMD": gaussian_mmd2(ref_features["orbit4"], feats["orbit4"]),
            "reference_graph_count": len(loaded[ref_name]),
            "spectral_graph_count": len(feats["spectral"]),
            "orbit4_graph_count": len(feats["orbit4"]),
        }
        rows.append(row)
        details["methods"][method] = {
            **row,
            "skips": {
                "spectral_skipped_large_or_empty": feats["spectral_skipped_large_or_empty"],
                "orbit4_skipped_large_or_too_small": feats["orbit4_skipped_large_or_too_small"],
            },
        }
        print(f"[mmd] {method}: {row}", flush=True)

    with (OUT / "supplemental_graph_mmd_metrics.json").open("w") as f:
        json.dump(
            {
                "metric_note": "Supplemental diagnostics. Degree/cluster/spectral are histogram MMDs. Orbit is a sampled 4-node induced graphlet edge-count approximation, not exact ORCA orbit counts.",
                "reference_sets": {
                    name: {
                        "graph_count": len(loaded[name]),
                        "spectral_graph_count": len(ref_features_by_name[name]["spectral"]),
                        "orbit4_graph_count": len(ref_features_by_name[name]["orbit4"]),
                        "role": load_counts[name]["role"],
                    }
                    for name in ref_features_by_name
                },
                **details,
            },
            f,
            indent=2,
        )
        f.write("\n")

    fields = ["method_name", "reference_set", "graph_count", "reference_graph_count", "degree_MMD", "cluster_MMD", "spectral_MMD", "orbit4_sampled_MMD", "spectral_graph_count", "orbit4_graph_count"]
    with (OUT / "supplemental_graph_mmd_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| Method | Reference | Graphs | Degree MMD↓ | Cluster MMD↓ | Spectral MMD↓ | Orbit-4 sampled MMD↓ | Spectral graphs | Orbit graphs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['method_name']} | {r['reference_set']} | {r['graph_count']} | {r['degree_MMD']:.6g} | {r['cluster_MMD']:.6g} | "
            f"{r['spectral_MMD']:.6g} | {r['orbit4_sampled_MMD']:.6g} | {r['spectral_graph_count']} | {r['orbit4_graph_count']} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- Generic baselines use a fixed 2048-sample GC_FULL test split reference.",
            "- Source-Net V6.1 uses the source-clean GC_FULL test samples projected through the V6.1 oracle decode reference.",
            "- Spectral MMD uses normalized Laplacian eigenvalue histograms on graphs with <=512 nodes.",
            "- Orbit-4 is a sampled 4-node induced graphlet edge-count histogram approximation, not exact ORCA orbit counts; it is reported as a supplemental diagnostic only.",
            "- Source-Net V6.1 uses `/path/to/eda_synthesis_baselines/results/source_net_v61/topology_safe_mask_n1024_best7epoch`; this directory currently has 882 decoded graphs.",
        ]
    )
    (OUT / "supplemental_graph_mmd_metrics.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
