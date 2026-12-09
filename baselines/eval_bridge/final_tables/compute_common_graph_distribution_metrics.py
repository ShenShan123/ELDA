#!/usr/bin/env python3
"""Compute common graph distribution metrics for Phase 10.2 tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import deque
from pathlib import Path
from statistics import mean
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    real_group = parser.add_mutually_exclusive_group(required=True)
    real_group.add_argument("--real-test-root")
    real_group.add_argument("--real-graph-dir")
    parser.add_argument(
        "--real-pt-glob",
        default="*.pt",
        help="glob selecting graph PT files inside --real-graph-dir",
    )
    parser.add_argument("--reference-set-name", default="")
    parser.add_argument("--generated-dir", required=True)
    parser.add_argument("--generated-pt-glob", default="*.pt", help="glob selecting graph PT files inside --generated-dir")
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--reference-sample-count", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--net-node-type-id", type=int, default=139)
    parser.add_argument("--boundary-stub-node-type-id", type=int, default=140)
    parser.add_argument(
        "--canonicalize-undirected",
        action="store_true",
        help="Deduplicate reciprocal edges in both reference and generated graphs.",
    )
    return parser.parse_args()


def load_json_graph(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if "nodes" not in data or "edges" not in data:
        raise ValueError(f"not a graph JSON: {path}")
    nodes = data.get("nodes", [])
    n = int(data.get("node_count", len(nodes)))
    raw_edges = data.get("edges", [])
    edges = []
    edge_types = []
    for edge in raw_edges:
        edge_type = None
        if isinstance(edge, dict):
            u = edge.get("source", edge.get("src", edge.get("u")))
            v = edge.get("target", edge.get("dst", edge.get("v")))
            edge_type = edge.get("type", edge.get("edge_type"))
        elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
            u, v = edge[0], edge[1]
            if len(edge) >= 3:
                edge_type = edge[2]
        else:
            continue
        try:
            u, v = int(u), int(v)
        except (TypeError, ValueError):
            continue
        edges.append((u, v))
        edge_types.append(edge_type)
    node_types = data.get("node_types")
    if node_types is None and nodes and isinstance(nodes[0], dict):
        node_types = [node.get("type", node.get("node_type")) for node in nodes]
    return {
        "node_count": n,
        "edges": edges,
        "node_types": node_types,
        "edge_types": edge_types if any(v is not None for v in edge_types) else None,
        "schema_valid": bool(data.get("graph_schema_valid", n >= 0 and len(edges) >= 0)),
    }


def load_pt_graph(path: Path) -> dict[str, Any]:
    try:
        graph = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        graph = torch.load(path, map_location="cpu")
    n = int(getattr(graph, "num_nodes", 0) or 0)
    edge_index = getattr(graph, "edge_index", None)
    edges: list[tuple[int, int]] = []
    if edge_index is not None:
        edge_index = edge_index.detach().cpu()
        for u, v in edge_index.t().tolist():
            edges.append((int(u), int(v)))
    node_types = None
    if hasattr(graph, "x") and getattr(graph, "x") is not None:
        x = graph.x.detach().cpu()
        if x.dim() == 1:
            node_types = [int(v) for v in x.tolist()]
        elif x.dim() == 2 and x.shape[1] == 1:
            node_types = [int(v) for v in x[:, 0].tolist()]
        else:
            node_types = [tuple(float(x) for x in row) for row in x.tolist()]
    edge_types = None
    if hasattr(graph, "edge_attr") and getattr(graph, "edge_attr") is not None:
        edge_attr = graph.edge_attr.detach().cpu()
        if edge_attr.dim() == 1:
            edge_types = [int(v) for v in edge_attr.tolist()]
        else:
            edge_types = [tuple(float(x) for x in row) for row in edge_attr.tolist()]
    return {
        "node_count": n,
        "edges": edges,
        "node_types": node_types,
        "edge_types": edge_types,
        "schema_valid": n >= 0 and all(0 <= u < n and 0 <= v < n for u, v in edges),
    }


def scalar_node_types(graph: dict[str, Any]) -> list[int] | None:
    """Return scalar node labels only when the artifact preserves them exactly."""
    node_types = graph.get("node_types")
    if not isinstance(node_types, list) or len(node_types) != graph["node_count"]:
        return None
    try:
        return [int(value) for value in node_types]
    except (TypeError, ValueError):
        return None


def graph_features(
    graph: dict[str, Any],
    net_node_type_id: int,
    boundary_stub_node_type_id: int,
    canonicalize_undirected: bool = False,
) -> dict[str, Any]:
    if canonicalize_undirected:
        graph = {
            **graph,
            "edges": sorted(
                {(min(u, v), max(u, v)) for u, v in graph["edges"] if u != v}
            ),
        }
    n = graph["node_count"]
    edges = graph["edges"]
    degrees = [0] * max(n, 0)
    adjacency = [[] for _ in range(max(n, 0))]
    for u, v in edges:
        if 0 <= u < n and 0 <= v < n:
            degrees[u] += 1
            degrees[v] += 1
            adjacency[u].append(v)
            adjacency[v].append(u)
    out_degrees = [0] * max(n, 0)
    for u, v in edges:
        if 0 <= u < n and 0 <= v < n:
            out_degrees[u] += 1
    labels = scalar_node_types(graph)
    cell_count = None
    source_node_fanouts = None
    if labels is not None:
        excluded = {int(net_node_type_id), int(boundary_stub_node_type_id)}
        cell_count = sum(1 for label in labels if label not in excluded)
        source_node_fanouts = [
            degrees[index]
            for index, label in enumerate(labels)
            if label in excluded
        ]
    comp_count, lcc_ratio = components(adjacency)
    e = len(edges)
    return {
        "node_count": n,
        "cell_count": cell_count,
        "edge_count": e,
        "edge_density": (2 * e / (n * (n - 1))) if n > 1 else 0.0,
        "avg_degree": (2 * e / n) if n else 0.0,
        "out_degree": (e / n) if n else 0.0,
        "degrees": degrees,
        "source_node_fanouts": source_node_fanouts,
        "connected_component_count": comp_count,
        "largest_connected_component_ratio": lcc_ratio,
        "schema_valid": graph["schema_valid"],
        "structural_hash": structural_hash(graph),
    }


def components(adjacency: list[list[int]]) -> tuple[int, float]:
    n = len(adjacency)
    if n == 0:
        return 0, 0.0
    seen = [False] * n
    sizes = []
    for start in range(n):
        if seen[start]:
            continue
        q: deque[int] = deque([start])
        seen[start] = True
        size = 0
        while q:
            cur = q.popleft()
            size += 1
            for nxt in adjacency[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    q.append(nxt)
        sizes.append(size)
    return len(sizes), max(sizes) / n


def structural_hash(graph: dict[str, Any]) -> str:
    payload = {
        "n": graph["node_count"],
        "edges": sorted((min(u, v), max(u, v)) for u, v in graph["edges"]),
    }
    node_types = graph.get("node_types")
    edge_types = graph.get("edge_types")
    if node_types is not None:
        payload["node_types"] = node_types
    if edge_types is not None:
        payload["edge_types"] = edge_types
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def wasserstein_1d(a: list[float], b: list[float]) -> float | None:
    if not a or not b:
        return None
    xs = sorted(set(a) | set(b))
    ia = ib = 0
    sa = sorted(a)
    sb = sorted(b)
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


def degree_hist_tv(real: list[dict[str, Any]], gen: list[dict[str, Any]]) -> float | None:
    if not real or not gen:
        return None
    max_degree = 0
    for item in real + gen:
        if item["degrees"]:
            max_degree = max(max_degree, max(item["degrees"]))
    real_hist = [0] * (max_degree + 1)
    gen_hist = [0] * (max_degree + 1)
    for item in real:
        for deg in item["degrees"]:
            real_hist[deg] += 1
    for item in gen:
        for deg in item["degrees"]:
            gen_hist[deg] += 1
    real_total = sum(real_hist)
    gen_total = sum(gen_hist)
    if real_total == 0 or gen_total == 0:
        return None
    return 0.5 * sum(abs((r / real_total) - (g / gen_total)) for r, g in zip(real_hist, gen_hist))


def source_node_fanout_hist_tv(
    real: list[dict[str, Any]], gen: list[dict[str, Any]]
) -> float | None:
    """TV over canonical incidence degrees of typed net/source nodes."""
    real_values = [
        degree
        for item in real
        if item["source_node_fanouts"] is not None
        for degree in item["source_node_fanouts"]
    ]
    gen_values = [
        degree
        for item in gen
        if item["source_node_fanouts"] is not None
        for degree in item["source_node_fanouts"]
    ]
    if not real_values or not gen_values:
        return None
    max_fanout = max(real_values + gen_values)
    real_hist = [0] * (max_fanout + 1)
    gen_hist = [0] * (max_fanout + 1)
    for degree in real_values:
        real_hist[degree] += 1
    for degree in gen_values:
        gen_hist[degree] += 1
    return 0.5 * sum(
        abs((r / len(real_values)) - (g / len(gen_values)))
        for r, g in zip(real_hist, gen_hist)
    )


def sample_real_graphs(root: Path, sample_count: int, seed: int) -> list[Path]:
    manifest = root / "full_manifest.csv"
    paths = []
    with manifest.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("split") == "test" and row.get("path"):
                paths.append(Path(row["path"]))
    rng = random.Random(seed)
    rng.shuffle(paths)
    return paths[:sample_count]


def summarize(real: list[dict[str, Any]], gen: list[dict[str, Any]], method: str, unavailable_reason: str = "") -> dict[str, Any]:
    def values(items: list[dict[str, Any]], key: str) -> list[float]:
        return [float(item[key]) for item in items]

    unique = len({item["structural_hash"] for item in gen})
    generated_count = len(gen)
    def complete_values(items: list[dict[str, Any]], key: str) -> list[float] | None:
        vals = [item.get(key) for item in items]
        if not vals or any(value is None for value in vals):
            return None
        return [float(value) for value in vals]

    real_cells = complete_values(real, "cell_count")
    gen_cells = complete_values(gen, "cell_count")
    out = {
        "method": method,
        "reference_set": "GC_FULL test split",
        "reference_sample_count": len(real),
        "generated_graph_count": generated_count,
        "node_count_mean_real": mean(values(real, "node_count")) if real else None,
        "node_count_mean_generated": mean(values(gen, "node_count")) if gen else None,
        "node_count_W1": wasserstein_1d(values(real, "node_count"), values(gen, "node_count")) if gen else None,
        "cell_count_mean_real": mean(real_cells) if real_cells else None,
        "cell_count_mean_generated": mean(gen_cells) if gen_cells else None,
        "cell_count_W1": wasserstein_1d(real_cells, gen_cells) if real_cells and gen_cells else None,
        "cell_count_label_coverage_real": (sum(item.get("cell_count") is not None for item in real) / len(real)) if real else None,
        "cell_count_label_coverage_generated": (sum(item.get("cell_count") is not None for item in gen) / len(gen)) if gen else None,
        "edge_count_mean_real": mean(values(real, "edge_count")) if real else None,
        "edge_count_mean_generated": mean(values(gen, "edge_count")) if gen else None,
        "edge_count_W1": wasserstein_1d(values(real, "edge_count"), values(gen, "edge_count")) if gen else None,
        "edge_density_mean_real": mean(values(real, "edge_density")) if real else None,
        "edge_density_mean_generated": mean(values(gen, "edge_density")) if gen else None,
        "edge_density_W1": wasserstein_1d(values(real, "edge_density"), values(gen, "edge_density")) if gen else None,
        "avg_degree_mean_real": mean(values(real, "avg_degree")) if real else None,
        "avg_degree_mean_generated": mean(values(gen, "avg_degree")) if gen else None,
        "avg_degree_W1": wasserstein_1d(values(real, "avg_degree"), values(gen, "avg_degree")) if gen else None,
        "out_degree_mean_real": mean(values(real, "out_degree")) if real else None,
        "out_degree_mean_generated": mean(values(gen, "out_degree")) if gen else None,
        "out_degree_W1": wasserstein_1d(values(real, "out_degree"), values(gen, "out_degree")) if gen else None,
        "degree_hist_TV": degree_hist_tv(real, gen),
        "source_node_fanout_hist_TV": source_node_fanout_hist_tv(real, gen),
        "source_node_fanout_coverage_real": (
            sum(item["source_node_fanouts"] is not None for item in real) / len(real)
        ) if real else None,
        "source_node_fanout_coverage_generated": (
            sum(item["source_node_fanouts"] is not None for item in gen) / len(gen)
        ) if gen else None,
        "connected_component_count_mean_real": mean(values(real, "connected_component_count")) if real else None,
        "connected_component_count_mean_generated": mean(values(gen, "connected_component_count")) if gen else None,
        "connected_component_count_W1": wasserstein_1d(values(real, "connected_component_count"), values(gen, "connected_component_count")) if gen else None,
        "largest_connected_component_ratio_mean_real": mean(values(real, "largest_connected_component_ratio")) if real else None,
        "largest_connected_component_ratio_mean_generated": mean(values(gen, "largest_connected_component_ratio")) if gen else None,
        "largest_connected_component_ratio_W1": wasserstein_1d(values(real, "largest_connected_component_ratio"), values(gen, "largest_connected_component_ratio")) if gen else None,
        "generated_unique_ratio": (unique / generated_count) if generated_count else None,
        "duplicate_generated_count": generated_count - unique if generated_count else None,
        "graph_schema_valid_rate": (sum(1 for item in gen if item["schema_valid"]) / generated_count) if generated_count else None,
        "availability_status": "available" if generated_count else "unavailable",
        "unavailable_reason": unavailable_reason,
        "distribution_interpretation": "Common metrics recomputed with the unified Phase 10.2 script.",
    }
    return out


def main() -> None:
    args = parse_args()
    if args.real_graph_dir:
        real_paths = sorted(Path(args.real_graph_dir).glob(args.real_pt_glob))
        rng = random.Random(args.seed)
        rng.shuffle(real_paths)
        real_paths = real_paths[: args.reference_sample_count]
        reference_set = args.reference_set_name or "explicit projected reference graph directory"
    else:
        real_paths = sample_real_graphs(Path(args.real_test_root), args.reference_sample_count, args.seed)
        reference_set = args.reference_set_name or "GC_FULL test split"
    real = [
        graph_features(
            load_pt_graph(path),
            args.net_node_type_id,
            args.boundary_stub_node_type_id,
            args.canonicalize_undirected,
        )
        for path in real_paths
    ]
    gen = []
    for path in sorted(Path(args.generated_dir).glob("*.json")):
        try:
            gen.append(
                graph_features(
                    load_json_graph(path),
                    args.net_node_type_id,
                    args.boundary_stub_node_type_id,
                    args.canonicalize_undirected,
                )
            )
        except ValueError:
            continue
    for path in sorted(Path(args.generated_dir).glob(args.generated_pt_glob)):
        try:
            gen.append(
                graph_features(
                    load_pt_graph(path),
                    args.net_node_type_id,
                    args.boundary_stub_node_type_id,
                    args.canonicalize_undirected,
                )
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            continue
    out = summarize(real, gen, args.method_name)
    out["reference_set"] = reference_set
    out["reference_seed"] = args.seed
    out["generated_dir"] = str(Path(args.generated_dir))
    out["edge_representation"] = (
        "canonical_undirected_unique_edges"
        if args.canonicalize_undirected
        else "artifact_native"
    )
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
