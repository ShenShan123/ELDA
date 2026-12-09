#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
DATASET = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
OUT = ROOT / "reports/final_baseline/gc_full_bidirectional_graph_metrics_20260711"

NET_LABELS = {-1, 139, 140}
CANONICAL_NET_LABEL = -1
FANOUT_BINS = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 16, "9-16"), (17, None, "17+")]
EXPECTED_ATTEMPTS = {
    "AutoGraph-labeled-llama-s-e20-best": 1024,
    "G2PT-labeled-e25-best": 1024,
    "DiGress-full": 1024,
    "Nearest-Profile-Retrieval structural unique": 1024,
    "Source-Net V6.1 best7epoch topology-safe": 1024,
}


def normalize_label(value: Any) -> int:
    label = int(value)
    return CANONICAL_NET_LABEL if label in NET_LABELS else label


def load_pt_raw(path: Path) -> tuple[int, list[int], list[tuple[int, int]]]:
    graph = torch.load(path, map_location="cpu", weights_only=False)
    n = int(getattr(graph, "num_nodes", 0) or 0)
    x = getattr(graph, "x", None)
    labels: list[int]
    if x is None:
        labels = [0] * n
    else:
        x = x.detach().cpu()
        if x.ndim == 1:
            labels = [normalize_label(v) for v in x.tolist()]
        elif x.ndim == 2 and x.shape[1] == 1:
            labels = [normalize_label(v[0]) for v in x.tolist()]
        elif x.ndim == 2:
            labels = [normalize_label(v) for v in x.argmax(dim=1).tolist()]
        else:
            labels = [0] * n
    if len(labels) != n:
        labels = (labels + [0] * n)[:n]
    edges: list[tuple[int, int]] = []
    edge_index = getattr(graph, "edge_index", None)
    if edge_index is not None:
        for src, dst in edge_index.detach().cpu().t().tolist():
            src, dst = int(src), int(dst)
            if 0 <= src < n and 0 <= dst < n and src != dst:
                edges.append((src, dst))
    return n, labels, edges


def load_json_raw(path: Path) -> tuple[int, list[int], list[tuple[int, int]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodes = payload.get("nodes", [])
    n = len(nodes) if isinstance(nodes, list) else int(payload.get("node_count", 0) or 0)
    node_types = payload.get("node_types") or payload.get("labels") or payload.get("x")
    if node_types is None and nodes and isinstance(nodes[0], dict):
        node_types = [node.get("type", node.get("node_type", node.get("label", 0))) for node in nodes]
    if isinstance(node_types, list) and len(node_types) == n:
        labels = [normalize_label(v) for v in node_types]
    else:
        labels = [0] * n
    edges: list[tuple[int, int]] = []
    for edge in payload.get("edges", []):
        if isinstance(edge, dict):
            src = edge.get("source", edge.get("src", edge.get("u")))
            dst = edge.get("target", edge.get("dst", edge.get("v")))
        elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
            src, dst = edge[0], edge[1]
        else:
            continue
        try:
            src, dst = int(src), int(dst)
        except Exception:
            continue
        if 0 <= src < n and 0 <= dst < n and src != dst:
            edges.append((src, dst))
    return n, labels, edges


def load_projected_graph(path_text: str) -> dict[str, Any]:
    path = Path(path_text)
    if path.suffix == ".json":
        n, labels, raw_edges = load_json_raw(path)
    else:
        n, labels, raw_edges = load_pt_raw(path)
    edges: set[tuple[int, int]] = set()
    for src, dst in raw_edges:
        if src == dst:
            continue
        edges.add((src, dst))
        edges.add((dst, src))
    return {"path": str(path), "node_count": n, "labels": labels, "edges": sorted(edges)}


def undirected_adj(graph: dict[str, Any]) -> list[set[int]]:
    n = int(graph["node_count"])
    adj = [set() for _ in range(n)]
    for src, dst in graph["edges"]:
        if 0 <= src < n and 0 <= dst < n and src != dst:
            adj[src].add(dst)
            adj[dst].add(src)
    return adj


def components(adj: list[set[int]]) -> tuple[int, float]:
    n = len(adj)
    if n == 0:
        return 0, 0.0
    seen = [False] * n
    sizes = []
    for start in range(n):
        if seen[start]:
            continue
        q = deque([start])
        seen[start] = True
        size = 0
        while q:
            cur = q.popleft()
            size += 1
            for nxt in adj[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    q.append(nxt)
        sizes.append(size)
    return len(sizes), max(sizes) / n


def h_a2(labels: list[int], adj: list[set[int]]) -> float | None:
    if len(labels) != len(adj):
        return None
    same = 0
    total = 0
    for nbrs in adj:
        nbrs = list(nbrs)
        for src in nbrs:
            for dst in nbrs:
                total += 1
                if labels[src] == labels[dst]:
                    same += 1
    return None if total == 0 else same / total


def fanout_bin(value: int) -> str:
    for lo, hi, name in FANOUT_BINS:
        if value >= lo and (hi is None or value <= hi):
            return name
    return "17+"


def graph_features(graph: dict[str, Any]) -> dict[str, Any]:
    n = int(graph["node_count"])
    labels = list(graph["labels"])
    directed_edges = sorted(set((int(u), int(v)) for u, v in graph["edges"] if int(u) != int(v)))
    adj = undirected_adj(graph)
    comp, lcc = components(adj)
    out = [0] * n
    for src, dst in directed_edges:
        if 0 <= src < n and 0 <= dst < n:
            out[src] += 1
    degrees = [len(x) for x in adj]
    cell_count = sum(1 for label in labels if label != CANONICAL_NET_LABEL)
    net_count = sum(1 for label in labels if label == CANONICAL_NET_LABEL)
    fanout_hist: Counter[tuple[str, str]] = Counter()
    for idx, label in enumerate(labels):
        if label != CANONICAL_NET_LABEL:
            continue
        fanout = sum(1 for nbr in adj[idx] if labels[nbr] != CANONICAL_NET_LABEL)
        fanout_hist[("net_source", fanout_bin(fanout))] += 1
    payload = {"n": n, "labels": labels, "edges": directed_edges}
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "node_count": n,
        "cell_count": cell_count,
        "net_count": net_count,
        "directed_edge_count": len(directed_edges),
        "undirected_edge_count": sum(degrees) // 2,
        "directed_density": (len(directed_edges) / (n * (n - 1))) if n > 1 else 0.0,
        "out_degree_mean": (sum(out) / n) if n else 0.0,
        "degrees": degrees,
        "out_degrees": out,
        "component_count": comp,
        "lcc_ratio": lcc,
        "h_a2": h_a2(labels, adj),
        "fanout_hist": {"|".join(k): int(v) for k, v in fanout_hist.items()},
        "signature": signature,
    }


def inspect_path(path_text: str) -> dict[str, Any]:
    try:
        graph = load_projected_graph(path_text)
        return {"path": path_text, "valid": True, "feature": graph_features(graph), "error": ""}
    except Exception as exc:
        return {"path": path_text, "valid": False, "feature": None, "error": repr(exc)}


def sample_paths(paths: list[str], limit: int, seed: int) -> list[str]:
    if limit <= 0 or len(paths) <= limit:
        return paths
    rng = random.Random(seed)
    return sorted(rng.sample(paths, limit))


def full_manifest_paths(split: str) -> list[str]:
    rows = []
    with (DATASET / "full_manifest.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == split and Path(row["path"]).exists():
                rows.append(row["path"])
    return rows


def method_paths() -> dict[str, list[str]]:
    retrieval_records = json.loads(
        (ROOT / "results/retrieval/nearest_profile_gc_full_n1024_structural_unique/retrieval_records.json").read_text()
    )
    retrieval = [str(ROOT / row["artifact_path"]) for row in retrieval_records if (ROOT / row["artifact_path"]).exists()]
    digress_candidates = sorted((ROOT / "results/digress/phase9_full_optional_e20_epoch12/decoded_graphs").glob("digress_*.json"))
    if not digress_candidates:
        digress_candidates = sorted((ROOT / "results/digress/phase9_full_optional_e20/decoded_graphs").glob("digress_*.json"))
    return {
        "AutoGraph-labeled-llama-s-e20-best": [str(p) for p in sorted((ROOT / "results/autograph_native/phase4_full_labeled_llama_s_max2048_bf16_nw8_cyfix_v4/raw_outputs").glob("*_graph.pt"))],
        "G2PT-labeled-e25-best": [str(p) for p in sorted((ROOT / "results/g2pt/phase6_full_labeled_e25_v2_best_resample1024/decoded_graphs").glob("generated_sequence_*.json"))],
        "DiGress-full": [str(p) for p in digress_candidates],
        "Nearest-Profile-Retrieval structural unique": retrieval,
        "Source-Net V6.1 best7epoch topology-safe": [str(p) for p in sorted((ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts").glob("attempt_*/decoded_graph.pt"))],
        "Source-Net V6.1 semantic materialized": [str(p) for p in sorted((ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/gc_full_semantic_materialized/graphs").glob("attempt_*.pt"))],
    }


def load_or_build(cache_path: Path, paths: list[str], workers: int) -> list[dict[str, Any]]:
    if cache_path.exists():
        return [json.loads(line) for line in cache_path.read_text().splitlines() if line.strip()]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx, row in enumerate(pool.map(inspect_path, paths, chunksize=64), 1):
            rows.append(row)
            if idx % 10000 == 0 or idx == len(paths):
                print(f"[load] {cache_path.name}: {idx}/{len(paths)}", flush=True)
    cache_path.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n", encoding="utf-8")
    return rows


def valid_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("valid") and row.get("feature")]


def wasserstein_1d(a: list[float], b: list[float]) -> float | None:
    if not a or not b:
        return None
    xs = sorted(set(a) | set(b))
    sa = sorted(a)
    sb = sorted(b)
    ia = ib = 0
    cdfa = cdfb = 0.0
    total = 0.0
    prev = xs[0]
    for x in xs:
        total += abs(cdfa - cdfb) * (x - prev)
        while ia < len(sa) and sa[ia] <= x:
            ia += 1
        while ib < len(sb) and sb[ib] <= x:
            ib += 1
        cdfa = ia / len(sa)
        cdfb = ib / len(sb)
        prev = x
    return total


def hist_vector(values: list[int], max_value: int) -> np.ndarray:
    hist = np.zeros(max_value + 1, dtype=np.float64)
    for value in values:
        hist[min(int(value), max_value)] += 1
    total = hist.sum()
    return hist / total if total else hist


def degree_hist(feature: dict[str, Any]) -> np.ndarray:
    return hist_vector(feature["degrees"], 256)


def clustering_hist(feature_row: dict[str, Any], bins: int = 50) -> np.ndarray:
    graph = load_projected_graph(feature_row["path"])
    adj = undirected_adj(graph)
    hist = np.zeros(bins, dtype=np.float64)
    for nbrs in adj:
        d = len(nbrs)
        if d < 2:
            c = 0.0
        else:
            links = 0
            nbr_list = list(nbrs)
            for i, u in enumerate(nbr_list):
                au = adj[u]
                for v in nbr_list[i + 1 :]:
                    if v in au:
                        links += 1
            c = (2.0 * links) / (d * (d - 1))
        hist[min(bins - 1, int(c * bins))] += 1
    total = hist.sum()
    return hist / total if total else hist


def spectral_hist(feature_row: dict[str, Any], bins: int = 200, max_nodes: int = 512) -> np.ndarray | None:
    graph = load_projected_graph(feature_row["path"])
    n = int(graph["node_count"])
    if n == 0 or n > max_nodes:
        return None
    adj = undirected_adj(graph)
    a = np.zeros((n, n), dtype=np.float64)
    for u, nbrs in enumerate(adj):
        for v in nbrs:
            a[u, v] = 1.0
    deg = a.sum(axis=1)
    inv = np.zeros_like(deg)
    mask = deg > 0
    inv[mask] = 1.0 / np.sqrt(deg[mask])
    lap = np.eye(n, dtype=np.float64) - (inv[:, None] * a) * inv[None, :]
    vals = np.linalg.eigvalsh(lap)
    hist, _ = np.histogram(vals, bins=bins, range=(0.0, 2.0))
    hist = hist.astype(np.float64)
    return hist / hist.sum() if hist.sum() else hist


def orbit4_hist(feature_row: dict[str, Any], rng: random.Random, samples: int = 2048, max_nodes: int = 512) -> np.ndarray | None:
    graph = load_projected_graph(feature_row["path"])
    n = int(graph["node_count"])
    if n < 4 or n > max_nodes:
        return None
    adj = undirected_adj(graph)
    hist = np.zeros(7, dtype=np.float64)
    total_possible = math.comb(n, 4)
    if total_possible <= samples:
        iterator = combinations(range(n), 4)
    else:
        iterator = (tuple(rng.sample(range(n), 4)) for _ in range(samples))
    count = 0
    for quad in iterator:
        e = 0
        for i in range(4):
            u = quad[i]
            for j in range(i + 1, 4):
                if quad[j] in adj[u]:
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
        b_norm = np.sum(b * b, axis=1)
        for i in range(0, len(a), 128):
            aa = a[i : i + 128]
            dist = np.sum(aa * aa, axis=1)[:, None] + b_norm[None, :] - 2.0 * aa.dot(b.T)
            np.maximum(dist, 0.0, out=dist)
            total += float(np.exp(-dist / (2.0 * sigma2)).sum())
        return total

    return kernel(xs, xs) / (len(xs) ** 2) + kernel(ys, ys) / (len(ys) ** 2) - 2.0 * kernel(xs, ys) / (len(xs) * len(ys))


def merged_fanout(rows: list[dict[str, Any]]) -> Counter[tuple[str, str]]:
    c: Counter[tuple[str, str]] = Counter()
    for row in rows:
        for key, value in row["feature"]["fanout_hist"].items():
            left, right = key.split("|", 1)
            c[(left, right)] += int(value)
    return c


def tv(a: Counter[tuple[str, str]], b: Counter[tuple[str, str]]) -> float | None:
    at = sum(a.values())
    bt = sum(b.values())
    if not at or not bt:
        return None
    return 0.5 * sum(abs(a.get(k, 0) / at - b.get(k, 0) / bt) for k in set(a) | set(b))


def values(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [float(row["feature"][key]) for row in rows]


def signature_set(rows: list[dict[str, Any]]) -> set[str]:
    return {row["feature"]["signature"] for row in valid_rows(rows)}


def metric_summary(name: str, attempts: int, gen_rows_all: list[dict[str, Any]], ref_rows: list[dict[str, Any]], train_sigs: set[str], supplemental_ref: list[dict[str, Any]], supplemental_limit: int, seed: int) -> dict[str, Any]:
    gen_rows = valid_rows(gen_rows_all)
    ref = valid_rows(ref_rows)
    sigs = [row["feature"]["signature"] for row in gen_rows]
    unique_sigs = set(sigs)
    novel_sigs = [sig for sig in sigs if sig not in train_sigs]
    comp_w1 = wasserstein_1d(values(ref, "component_count"), values(gen_rows, "component_count"))
    ref_comp_mean = mean(values(ref, "component_count")) if ref else 0.0
    ref_h = [float(row["feature"]["h_a2"]) for row in ref if row["feature"].get("h_a2") is not None]
    gen_h = [float(row["feature"]["h_a2"]) for row in gen_rows if row["feature"].get("h_a2") is not None]

    rng = random.Random(seed)
    supp_gen = gen_rows if len(gen_rows) <= supplemental_limit else [gen_rows[i] for i in sorted(rng.sample(range(len(gen_rows)), supplemental_limit))]
    supp_ref = supplemental_ref
    deg_mmd = gaussian_mmd2([degree_hist(r["feature"]) for r in ref], [degree_hist(r["feature"]) for r in gen_rows])
    cluster_mmd = gaussian_mmd2([clustering_hist(r) for r in supp_ref], [clustering_hist(r) for r in supp_gen])
    ref_spec = [x for x in (spectral_hist(r) for r in supp_ref) if x is not None]
    gen_spec = [x for x in (spectral_hist(r) for r in supp_gen) if x is not None]
    spectral_mmd = gaussian_mmd2(ref_spec, gen_spec)
    rng_orbit = random.Random(seed + 17)
    ref_orbit = [x for x in (orbit4_hist(r, rng_orbit) for r in supp_ref) if x is not None]
    gen_orbit = [x for x in (orbit4_hist(r, rng_orbit) for r in supp_gen) if x is not None]
    orbit_mmd = gaussian_mmd2(ref_orbit, gen_orbit)

    novel_unique = len(unique_sigs - train_sigs)
    return {
        "Method": name,
        "Attempts": int(attempts),
        "Graph valid ↑": len(gen_rows) / attempts if attempts else None,
        "Unique ↑": len(unique_sigs) / len(gen_rows) if gen_rows else None,
        "Novelty ↑": len(novel_sigs) / len(gen_rows) if gen_rows else None,
        "V.U.N. ↑": novel_unique / attempts if attempts else None,
        "#Cells W1 ↓": wasserstein_1d(values(ref, "cell_count"), values(gen_rows, "cell_count")),
        "ĥ(A²,Y) ratio →1": (mean(gen_h) / mean(ref_h)) if ref_h and gen_h and mean(ref_h) else None,
        "Density W1 ↓": wasserstein_1d(values(ref, "directed_density"), values(gen_rows, "directed_density")),
        "Degree MMD ↓": deg_mmd,
        "Out-degree W1 ↓": wasserstein_1d(values(ref, "out_degree_mean"), values(gen_rows, "out_degree_mean")),
        "Norm. Components W1 ↓": (comp_w1 / max(ref_comp_mean, 1.0)) if comp_w1 is not None else None,
        "LCC W1 ↓": wasserstein_1d(values(ref, "lcc_ratio"), values(gen_rows, "lcc_ratio")),
        "Source/Net Fanout TV ↓": tv(merged_fanout(ref), merged_fanout(gen_rows)),
        "Cluster MMD ↓": cluster_mmd,
        "Spectral MMD ↓": spectral_mmd,
        "Orbit MMD ↓": orbit_mmd,
        "Supplemental ref graphs": len(supp_ref),
        "Supplemental gen graphs": len(supp_gen),
        "Spectral ref/gen graphs": f"{len(ref_spec)}/{len(gen_spec)}",
        "Orbit ref/gen graphs": f"{len(ref_orbit)}/{len(gen_orbit)}",
        "train_exact_copy_count": len(gen_rows) - len(novel_sigs),
        "novel_unique_count": novel_unique,
    }


def fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_tables(rows: list[dict[str, Any]], out: Path) -> None:
    fields = [
        "Method", "Attempts", "Graph valid ↑", "Unique ↑", "Novelty ↑", "V.U.N. ↑",
        "#Cells W1 ↓", "ĥ(A²,Y) ratio →1", "Density W1 ↓", "Degree MMD ↓",
        "Out-degree W1 ↓", "Norm. Components W1 ↓", "LCC W1 ↓", "Source/Net Fanout TV ↓",
        "Cluster MMD ↓", "Spectral MMD ↓", "Orbit MMD ↓",
        "Supplemental ref graphs", "Supplemental gen graphs", "Spectral ref/gen graphs", "Orbit ref/gen graphs",
        "train_exact_copy_count", "novel_unique_count",
    ]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "gc_full_bidirectional_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: fmt(row.get(field)) for field in fields})
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(fields))) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(field)) for field in fields) + " |")
    lines.extend([
        "",
        "Notes:",
        "- This diagnostic table does not overwrite the main paper table.",
        "- Every graph is projected to a GC_FULL-style directed bidirectional incidence view before metric computation.",
        "- Labels 139 and 140 are normalized to the GC_FULL net/source label -1.",
        "- Novelty is exact-copy novelty against projected GC_FULL train fingerprints under the same view.",
        "- Cluster/Spectral/Orbit MMD are supplemental diagnostics computed on deterministic subsets for cost control.",
    ])
    (out / "gc_full_bidirectional_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-limit", type=int, default=2048)
    parser.add_argument("--supplemental-limit", type=int, default=512)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--out-dir", default=str(OUT))
    args = parser.parse_args()

    out = Path(args.out_dir)
    cache = out / "cache"
    ref_paths = sample_paths(full_manifest_paths("test"), args.reference_limit, args.seed)
    train_paths = full_manifest_paths("train")
    ref_rows = load_or_build(cache / f"reference_test_{len(ref_paths)}.jsonl", ref_paths, args.workers)
    train_rows = load_or_build(cache / f"train_all_{len(train_paths)}.jsonl", train_paths, args.workers)
    train_sigs = signature_set(train_rows)
    rng = random.Random(args.seed)
    ref_valid = valid_rows(ref_rows)
    supp_ref = ref_valid if len(ref_valid) <= args.supplemental_limit else [ref_valid[i] for i in sorted(rng.sample(range(len(ref_valid)), args.supplemental_limit))]

    rows = []
    all_method_rows = {}
    for method, paths in method_paths().items():
        rows_all = load_or_build(cache / (method.lower().replace(" ", "_").replace("/", "_") + f"_{len(paths)}.jsonl"), paths, args.workers)
        all_method_rows[method] = rows_all
        rows.append(metric_summary(method, EXPECTED_ATTEMPTS.get(method, len(paths)), rows_all, ref_rows, train_sigs, supp_ref, args.supplemental_limit, args.seed))
        print(f"[metrics] {method}", flush=True)

    result = {
        "schema_version": "gc_full_bidirectional_graph_metrics_v1",
        "reference": {
            "dataset": str(DATASET),
            "split": "test",
            "sample_count": len(ref_paths),
            "valid_count": len(ref_valid),
        },
        "train_fingerprint_count": len(train_sigs),
        "projection": {
            "net_labels_normalized_to_-1": sorted(NET_LABELS),
            "bidirectional_edges": True,
        },
        "metrics": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "gc_full_bidirectional_metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_tables(rows, out)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
