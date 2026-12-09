#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import networkx as nx
import torch
from networkx.algorithms.graph_hashing import weisfeiler_lehman_graph_hash


ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
GENERIC_DATASET = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
V61_DATASET = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD")
OUT = ROOT / "reports/final_baseline/phase10_8_endpoint_fidelity_main_table"
TRIAL_DIR = OUT / "directed_typed_fingerprint_trial"
GENERIC_TRAIN_CACHE = TRIAL_DIR / "generic_train_directed_typed_wl_fingerprints.txt"
V61_TRAIN_CACHE = TRIAL_DIR / "v61_train_directed_typed_wl_fingerprints.txt"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(AUTOGRAPH))
sys.path.insert(0, str(AUTOGRAPH / "tools"))

from compute_table1_canonical_novelty import artifact_paths_for_method  # noqa: E402
from compute_v61_dedup_reference_sensitivity import worker_tokenizer  # noqa: E402


GENERIC_METHODS = {
    "AutoGraph-labeled": "AutoGraph",
    "G2PT-labeled": "G2PT-full-e20-best",
    "DiGress-full": "DiGress-full",
}

V61_METHODS = {
    "Frequency sampler": ROOT / "results/source_net_v61/d2_policy_main_n1024/field_frequency/attempts",
    "ELDA_Unconstrained": ROOT / "results/source_net_v61/d2_policy_main_n1024/unconstrained_lm/attempts",
    "ELDA_Syntax": ROOT / "results/source_net_v61/d2_policy_main_n1024/syntax_only_lm/attempts",
    "ELDA": ROOT / "results/source_net_v61/topology_safe_mask_n1024_best7epoch/attempts",
}


def _hash_graph(graph: nx.DiGraph) -> str:
    # WL is deterministic and typed/directed, but is not a complete GI-canonical form.
    wl = weisfeiler_lehman_graph_hash(
        graph,
        node_attr="label",
        edge_attr="label",
        iterations=5,
        digest_size=32,
    )
    size_payload = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "wl": wl,
    }
    return hashlib.sha256(
        json.dumps(size_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _scalar_labels_from_pt(graph: Any) -> list[str]:
    n = int(getattr(graph, "num_nodes", 0) or 0)
    x = getattr(graph, "x", None)
    if x is None:
        return ["node:unknown"] * n
    x = x.detach().cpu()
    if x.ndim == 1:
        vals = [int(v) for v in x.tolist()]
    elif x.ndim == 2 and x.shape[1] == 1:
        vals = [int(v[0]) for v in x.tolist()]
    elif x.ndim == 2 and x.shape[0] > 0:
        vals = [int(v) for v in x.argmax(dim=1).tolist()]
    else:
        vals = [0] * n
    vals = (vals + [0] * n)[:n]
    return [f"node_type:{v}" for v in vals]


def _generic_json_labels(obj: dict[str, Any], n: int) -> list[str]:
    labels = obj.get("node_types") or obj.get("labels") or obj.get("x")
    if labels is None and isinstance(obj.get("nodes"), list):
        labels = [
            node.get("type", node.get("node_type", node.get("label", "unknown")))
            if isinstance(node, dict)
            else "unknown"
            for node in obj["nodes"]
        ]
    if isinstance(labels, list) and len(labels) == n:
        return [f"node_type:{v}" for v in labels]
    return ["node:unknown"] * n


def generic_directed_typed_hash(path_text: str) -> dict[str, Any]:
    path = Path(path_text)
    try:
        if path.suffix == ".pt":
            obj = torch.load(path, map_location="cpu", weights_only=False)
            n = int(getattr(obj, "num_nodes", 0) or 0)
            labels = _scalar_labels_from_pt(obj)
            edge_index = getattr(obj, "edge_index", None)
            raw_edges = []
            if edge_index is not None:
                raw_edges = [(int(u), int(v)) for u, v in edge_index.detach().cpu().t().tolist()]
        else:
            obj = json.loads(path.read_text(encoding="utf-8"))
            nodes = obj.get("nodes", [])
            n = len(nodes) if isinstance(nodes, list) else int(obj.get("node_count", 0) or 0)
            labels = _generic_json_labels(obj, n)
            raw_edges = []
            for edge in obj.get("edges", []):
                if isinstance(edge, dict):
                    u = edge.get("source", edge.get("src", edge.get("u")))
                    v = edge.get("target", edge.get("dst", edge.get("v")))
                    etype = edge.get("type", edge.get("edge_type", "edge"))
                elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
                    u, v = edge[0], edge[1]
                    etype = "edge"
                else:
                    continue
                raw_edges.append((int(u), int(v), str(etype)))
        graph = nx.DiGraph()
        for i in range(n):
            graph.add_node(i, label=labels[i] if i < len(labels) else "node:unknown")
        for item in raw_edges:
            if len(item) == 2:
                u, v = item
                etype = "edge"
            else:
                u, v, etype = item
            if 0 <= u < n and 0 <= v < n and u != v:
                graph.add_edge(u, v, label=f"dir:{etype}")
        return {"path": path_text, "hash": _hash_graph(graph), "error": ""}
    except Exception as exc:
        return {"path": path_text, "hash": "", "error": f"{type(exc).__name__}: {exc}"}


def _payload_directed_typed_hash(payload: dict[str, Any]) -> str:
    cells = list(payload.get("cells", []))
    demands = list(payload.get("demands", []))
    sources = list(payload.get("sources", []))
    cell_node_by_id: dict[str, str] = {}
    graph = nx.DiGraph()
    for idx, cell in enumerate(cells):
        cell_node = f"C{idx}"
        cell_node_by_id[str(cell.get("cell_id", idx))] = cell_node
        cell_node_by_id[str(cell.get("cell_dense_id", idx))] = cell_node
        graph.add_node(
            cell_node,
            label=f"cell:{cell.get('cell_type', 'unknown')}",
        )
    demand_by_id = {}
    for idx, demand in enumerate(demands):
        did = str(demand.get("demand_id", idx))
        demand_by_id[did] = f"D{idx}"
        pin = demand.get("load_pin", demand.get("pin", "unknown"))
        load_cell = demand.get("load_cell_id")
        load_cell_node = cell_node_by_id.get(str(load_cell))
        cell_type = "unknown"
        if load_cell_node is not None:
            cell_idx = int(load_cell_node[1:])
            if 0 <= cell_idx < len(cells):
                cell_type = cells[cell_idx].get("cell_type", "unknown")
        graph.add_node(f"D{idx}", label=f"demand:{cell_type}|pin:{pin}")
        if load_cell_node is not None:
            graph.add_edge(f"D{idx}", load_cell_node, label="loads_cell")
    source_by_id = {}
    for idx, source in enumerate(sources):
        sid = str(source.get("source_id", idx))
        source_by_id[sid] = f"S{idx}"
        kind = source.get("source_kind", source.get("source_role", "unknown"))
        spin = source.get("source_pin", "unknown")
        graph.add_node(f"S{idx}", label=f"source:{kind}|pin:{spin}")
        source_cell = source.get("source_cell_id")
        source_cell_node = cell_node_by_id.get(str(source_cell))
        if source_cell_node is not None:
            graph.add_edge(source_cell_node, f"S{idx}", label=f"drives_output:{spin}")
    for record in payload.get("source_nets", []):
        sid = str(record.get("source_id"))
        snode = source_by_id.get(sid)
        if snode is None:
            continue
        demand_ids: list[Any] = []
        for chunk in record.get("chunks", []) or []:
            if isinstance(chunk.get("demand_ids"), list):
                demand_ids.extend(chunk["demand_ids"])
        if isinstance(record.get("demand_ids"), list):
            demand_ids.extend(record["demand_ids"])
        for did in demand_ids:
            dnode = demand_by_id.get(str(did))
            if dnode is not None:
                graph.add_edge(snode, dnode, label="assigns")
    return _hash_graph(graph)


def v61_payload_hash_from_attempt(attempt: Path) -> dict[str, Any]:
    try:
        payload_path = attempt / "payload.json"
        if not payload_path.is_file():
            return {"path": str(attempt), "hash": "", "error": "missing payload.json"}
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        return {"path": str(attempt), "hash": _payload_directed_typed_hash(payload), "error": ""}
    except Exception as exc:
        return {"path": str(attempt), "hash": "", "error": f"{type(exc).__name__}: {exc}"}


def v61_payload_hash_from_reference(path_text: str) -> dict[str, Any]:
    try:
        tokenizer = worker_tokenizer()
        graph = torch.load(Path(path_text), map_location="cpu", weights_only=False)
        sequence = tokenizer(graph)
        payload, _report = tokenizer.parse_tokens(sequence)
        return {"path": path_text, "hash": _payload_directed_typed_hash(payload), "error": ""}
    except Exception as exc:
        return {"path": path_text, "hash": "", "error": f"{type(exc).__name__}: {exc}"}


def read_generic_train_paths() -> list[str]:
    paths = []
    with (GENERIC_DATASET / "full_manifest.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == "train" and Path(row.get("path", "")).is_file():
                paths.append(row["path"])
    return paths


def read_v61_train_paths() -> list[str]:
    return [
        line.strip()
        for line in (V61_DATASET / "train_source_clean.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_or_build_hashes(cache: Path, paths: list[str], worker, workers: int, chunksize: int) -> set[str]:
    if cache.is_file():
        return {line.strip() for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx, row in enumerate(pool.map(worker, paths, chunksize=chunksize), start=1):
            rows.append(row)
            if idx % 10000 == 0 or idx == len(paths):
                ok = sum(1 for r in rows if r.get("hash"))
                print(f"[fingerprint] {cache.name}: {idx}/{len(paths)} ok={ok}", flush=True)
    hashes = sorted({row["hash"] for row in rows if row.get("hash")})
    cache.write_text("\n".join(hashes) + "\n", encoding="utf-8")
    cache.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "input_count": len(paths),
                "fingerprinted_count": sum(1 for row in rows if row.get("hash")),
                "unique_count": len(hashes),
                "failure_count": sum(1 for row in rows if row.get("error")),
                "failure_examples": [row for row in rows if row.get("error")][:10],
                "definition": "directed typed WL fingerprint, networkx Weisfeiler-Lehman graph hash iterations=5 digest_size=32 plus node/edge count",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return set(hashes)


def summarize_hashes(method: str, valid_hashes: list[str], train_hashes: set[str]) -> dict[str, Any]:
    unique_hashes = set(valid_hashes)
    novel = [h for h in valid_hashes if h not in train_hashes]
    novel_unique = unique_hashes - train_hashes
    return {
        "Method": method,
        "Attempts": 1024,
        "Graph valid ↑": len(valid_hashes) / 1024,
        "Valid fingerprints": len(valid_hashes),
        "Unique ↑": (len(unique_hashes) / len(valid_hashes)) if valid_hashes else None,
        "Novelty ↑": (len(novel) / len(valid_hashes)) if valid_hashes else None,
        "V.U.N. ↑": len(novel_unique) / 1024,
        "Train exact-copy attempts": len(valid_hashes) - len(novel),
        "Duplicate valid attempts": len(valid_hashes) - len(unique_hashes),
    }


def attempt_dirs(root: Path) -> list[Path]:
    return sorted(path for path in root.glob("attempt_*") if path.is_dir())


def main() -> None:
    TRIAL_DIR.mkdir(parents=True, exist_ok=True)
    generic_train = load_or_build_hashes(
        GENERIC_TRAIN_CACHE,
        read_generic_train_paths(),
        generic_directed_typed_hash,
        workers=16,
        chunksize=128,
    )
    v61_train = load_or_build_hashes(
        V61_TRAIN_CACHE,
        read_v61_train_paths(),
        v61_payload_hash_from_reference,
        workers=16,
        chunksize=64,
    )
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "definition": "Trial directed typed WL fingerprint. Generic graphs preserve stored edge direction and node type labels. ELDA-native graphs preserve cell types, source kind/pin, demand load cell type/pin, source-to-demand direction, and demand-to-cell grouping. WL hash is deterministic but not a complete graph-isomorphism canonical form.",
        "train": {
            "generic_train_unique": len(generic_train),
            "v61_train_unique": len(v61_train),
        },
        "methods": {},
    }
    for method, legacy in GENERIC_METHODS.items():
        paths = [str(path) for path in artifact_paths_for_method(legacy)]
        with ProcessPoolExecutor(max_workers=8) as pool:
            out = list(pool.map(generic_directed_typed_hash, paths, chunksize=32))
        hashes = [row["hash"] for row in out if row.get("hash")]
        summary = summarize_hashes(method, hashes, generic_train)
        rows.append(summary)
        details["methods"][method] = {"summary": summary, "failures": [r for r in out if r.get("error")][:10]}
    for method, root in V61_METHODS.items():
        attempts = attempt_dirs(root)
        with ProcessPoolExecutor(max_workers=8) as pool:
            out = list(pool.map(v61_payload_hash_from_attempt, attempts, chunksize=32))
        hashes = [row["hash"] for row in out if row.get("hash")]
        summary = summarize_hashes(method, hashes, v61_train)
        rows.append(summary)
        details["methods"][method] = {"summary": summary, "failures": [r for r in out if r.get("error")][:10]}
    json_path = TRIAL_DIR / "directed_typed_wl_novelty_trial.json"
    json_path.write_text(json.dumps(details, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fields = [
        "Method",
        "Attempts",
        "Graph valid ↑",
        "Valid fingerprints",
        "Unique ↑",
        "Novelty ↑",
        "V.U.N. ↑",
        "Train exact-copy attempts",
        "Duplicate valid attempts",
    ]
    with (TRIAL_DIR / "directed_typed_wl_novelty_trial.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Directed typed WL novelty trial",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "---|" * len(fields),
    ]
    for row in rows:
        vals = []
        for field in fields:
            value = row[field]
            vals.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(vals) + " |")
    lines.extend([
        "",
        "Definition: deterministic directed typed WL fingerprint, not a complete graph-isomorphism canonical form. Generic rows preserve stored edge direction and node labels. ELDA-native rows preserve source kind/pin, load cell type/pin, source-to-demand direction, and demand-to-cell grouping.",
    ])
    md_path = TRIAL_DIR / "directed_typed_wl_novelty_trial.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(md_path)


if __name__ == "__main__":
    main()
