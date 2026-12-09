#!/usr/bin/env python3
"""Recompute Phase 10.5 Fanout TV with a source-load incidence definition.

The metric is TV over P(source_type, fanout_bin), where fanout counts only
load/demand endpoints. V6.1 payloads expose this relation exactly. Generic
graph baselines expose only graph incidence, so internal net fanout is
approximated as incidence degree minus one driver endpoint, and boundary
source fanout is its incidence degree.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
GC_FULL = Path("/path/to/elda_data/CIRCUIT_PIN_SLOT_PARTITION_V2_1_GC_FULL")
OUT = ROOT / "reports/final_baseline/phase10_5_structure_main_table"
METRICS = OUT / "metrics"

NET_NODE_TYPE = 139
BOUNDARY_NODE_TYPE = 140
FANOUT_BINS = [
    (0, 0, "0"),
    (1, 1, "1"),
    (2, 2, "2"),
    (3, 4, "3-4"),
    (5, 8, "5-8"),
    (9, 16, "9-16"),
    (17, None, "17+"),
]


def fanout_bin(value: int) -> str:
    for lo, hi, label in FANOUT_BINS:
        if value >= lo and (hi is None or value <= hi):
            return label
    raise ValueError(value)


def tv(real: Counter[tuple[str, str]], gen: Counter[tuple[str, str]]) -> float | None:
    real_total = sum(real.values())
    gen_total = sum(gen.values())
    if real_total == 0 or gen_total == 0:
        return None
    keys = set(real) | set(gen)
    return 0.5 * sum(
        abs(real.get(key, 0) / real_total - gen.get(key, 0) / gen_total)
        for key in keys
    )


def load_json_graph(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if "nodes" not in data or "edges" not in data:
        raise ValueError(f"not a graph JSON: {path}")
    nodes = data.get("nodes", [])
    node_count = int(data.get("node_count", len(nodes)))
    node_types = data.get("node_types")
    if node_types is None and nodes and isinstance(nodes[0], dict):
        node_types = [node.get("type", node.get("node_type")) for node in nodes]
    edges: list[tuple[int, int]] = []
    for edge in data.get("edges", []):
        if isinstance(edge, dict):
            u = edge.get("source", edge.get("src", edge.get("u")))
            v = edge.get("target", edge.get("dst", edge.get("v")))
        elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
            u, v = edge[0], edge[1]
        else:
            continue
        try:
            edges.append((int(u), int(v)))
        except (TypeError, ValueError):
            continue
    return {"node_count": node_count, "node_types": node_types, "edges": edges}


def load_pt_graph(path: Path) -> dict[str, Any]:
    try:
        graph = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        graph = torch.load(path, map_location="cpu")
    node_count = int(getattr(graph, "num_nodes", 0) or 0)
    edges: list[tuple[int, int]] = []
    edge_index = getattr(graph, "edge_index", None)
    if edge_index is not None:
        for u, v in edge_index.detach().cpu().t().tolist():
            edges.append((int(u), int(v)))
    node_types = None
    x = getattr(graph, "x", None)
    if x is not None:
        x = x.detach().cpu()
        if x.dim() == 1:
            node_types = [int(v) for v in x.tolist()]
        elif x.dim() == 2 and x.shape[1] == 1:
            node_types = [int(v) for v in x[:, 0].tolist()]
    return {"node_count": node_count, "node_types": node_types, "edges": edges}


def graph_source_load_hist(path: Path) -> tuple[Counter[tuple[str, str]], bool]:
    graph = load_json_graph(path) if path.suffix == ".json" else load_pt_graph(path)
    n = graph["node_count"]
    raw_labels = graph.get("node_types")
    if not isinstance(raw_labels, list) or len(raw_labels) != n:
        return Counter(), False
    try:
        labels = [int(value) for value in raw_labels]
    except (TypeError, ValueError):
        return Counter(), False

    source_labels = {NET_NODE_TYPE, BOUNDARY_NODE_TYPE}
    adjacency: list[set[int]] = [set() for _ in range(n)]
    for u, v in graph["edges"]:
        if 0 <= u < n and 0 <= v < n and u != v:
            a, b = min(u, v), max(u, v)
            adjacency[a].add(b)
            adjacency[b].add(a)

    hist: Counter[tuple[str, str]] = Counter()
    for idx, label in enumerate(labels):
        if label not in source_labels:
            continue
        load_incidence = sum(
            1 for neighbor in adjacency[idx] if labels[neighbor] not in source_labels
        )
        if label == NET_NODE_TYPE:
            # Generic net nodes include one driver endpoint in the incidence graph.
            fanout = max(load_incidence - 1, 0)
            source_type = "cell_output_or_internal_net"
        else:
            fanout = load_incidence
            source_type = "boundary_source"
        hist[(source_type, fanout_bin(fanout))] += 1
    return hist, True


def normalize_v61_source_type(source: dict[str, Any]) -> str:
    kind = str(source.get("source_kind") or source.get("endpoint_type") or "UNKNOWN")
    role = str(source.get("source_role") or "")
    kind_upper = kind.upper()
    role_upper = role.upper()
    if "BOUNDARY" in kind_upper or "BOUNDARY" in role_upper:
        return "boundary_source"
    if "CONST" in kind_upper or "CONST" in role_upper:
        return "constant_source"
    if "CELL_OUTPUT" in kind_upper or "OUTPUT" in role_upper:
        return "cell_output_source"
    return kind.lower()


def v61_payload_source_load_hist(path: Path) -> tuple[Counter[tuple[str, str]], bool]:
    data = json.loads(path.read_text())
    sources = data.get("sources")
    source_nets = data.get("source_nets")
    if not isinstance(sources, list) or not isinstance(source_nets, list):
        return Counter(), False
    source_type_by_id = {
        str(source.get("source_id")): normalize_v61_source_type(source)
        for source in sources
    }
    fanout_by_id = {source_id: 0 for source_id in source_type_by_id}
    for record in source_nets:
        source_id = str(record.get("source_id"))
        count = 0
        chunks = record.get("chunks")
        if isinstance(chunks, list):
            for chunk in chunks:
                demand_ids = chunk.get("demand_ids", [])
                if isinstance(demand_ids, list):
                    count += len(demand_ids)
        elif isinstance(record.get("demand_ids"), list):
            count = len(record["demand_ids"])
        elif record.get("fanout") is not None:
            count = int(record["fanout"])
        fanout_by_id[source_id] = count
    hist: Counter[tuple[str, str]] = Counter()
    for source_id, source_type in source_type_by_id.items():
        hist[(source_type, fanout_bin(int(fanout_by_id.get(source_id, 0))))] += 1
    return hist, True


def sample_gc_full_test_paths(sample_count: int, seed: int) -> list[Path]:
    paths = []
    with (GC_FULL / "full_manifest.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == "test" and row.get("path"):
                paths.append(Path(row["path"]))
    rng = random.Random(seed)
    rng.shuffle(paths)
    return paths[:sample_count]


def collect_graph_hist(paths: list[Path]) -> tuple[Counter[tuple[str, str]], int, int]:
    hist: Counter[tuple[str, str]] = Counter()
    valid = 0
    for path in paths:
        try:
            item, ok = graph_source_load_hist(path)
        except Exception:
            ok = False
            item = Counter()
        if ok:
            valid += 1
            hist.update(item)
    return hist, valid, len(paths)


def collect_v61_hist(paths: list[Path]) -> tuple[Counter[tuple[str, str]], int, int]:
    hist: Counter[tuple[str, str]] = Counter()
    valid = 0
    for path in paths:
        try:
            item, ok = v61_payload_source_load_hist(path)
        except Exception:
            ok = False
            item = Counter()
        if ok:
            valid += 1
            hist.update(item)
    return hist, valid, len(paths)


def distribution(counter: Counter[tuple[str, str]]) -> dict[str, float]:
    total = sum(counter.values())
    if total == 0:
        return {}
    return {f"{kind}|{bucket}": value / total for (kind, bucket), value in sorted(counter.items())}


def main() -> None:
    METRICS.mkdir(parents=True, exist_ok=True)
    common_reference = sample_gc_full_test_paths(2048, 20260623)
    common_real_hist, common_real_valid, common_real_total = collect_graph_hist(common_reference)

    source_view = (
        ROOT
        / "results/source_net_v6_practical/phase3_raw_source_net_continuation_exhaustedclose_audit1024"
        / "metrics/v5_output_completed_1024/projected"
    )
    specs = [
        {
            "name": "AutoGraph-labeled-llama-s-e20-best",
            "kind": "graph",
            "generated": sorted(
                (
                    ROOT
                    / "results/autograph_native/phase4_full_labeled_llama_s_max2048_bf16_nw8_cyfix_v4/raw_outputs"
                ).glob("*_graph.pt")
            ),
            "real_hist": common_real_hist,
            "real_valid": common_real_valid,
            "real_total": common_real_total,
            "reference": "GC_FULL test source/load incidence proxy",
        },
        {
            "name": "G2PT-labeled-e25-best",
            "kind": "graph",
            "generated": sorted(
                (ROOT / "results/g2pt/phase6_full_labeled_e25_v2_best_resample1024/decoded_graphs").glob("*.json")
            )
            + sorted(
                (ROOT / "results/g2pt/phase6_full_labeled_e25_v2_best_resample1024/decoded_graphs").glob("*.pt")
            ),
            "real_hist": common_real_hist,
            "real_valid": common_real_valid,
            "real_total": common_real_total,
            "reference": "GC_FULL test source/load incidence proxy",
        },
        {
            "name": "DiGress-full",
            "kind": "graph",
            "generated": sorted((ROOT / "results/digress/phase9_full_optional/decoded_graphs").glob("*.json"))
            + sorted((ROOT / "results/digress/phase9_full_optional/decoded_graphs").glob("*.pt")),
            "real_hist": common_real_hist,
            "real_valid": common_real_valid,
            "real_total": common_real_total,
            "reference": "GC_FULL test source/load incidence proxy",
        },
        {
            "name": "Source-Net V5 conditioned",
            "kind": "graph",
            "generated": sorted((source_view / "generated_v5_output_completed").glob("*.pt")),
            "real_paths": sorted((source_view / "reference_v5_output_completed").glob("*.pt"))[:2048],
            "reference": "V5 output-completed source/load incidence proxy",
        },
        {
            "name": "Nearest-Profile-Retrieval (structural unique)",
            "kind": "graph",
            "generated": sorted(
                (
                    ROOT
                    / "results/retrieval/nearest_profile_gc_full_n1024_structural_unique/retrieved_graphs"
                ).glob("*.pt")
            ),
            "real_hist": common_real_hist,
            "real_valid": common_real_valid,
            "real_total": common_real_total,
            "reference": "GC_FULL test source/load incidence proxy",
        },
        {
            "name": "Source-Net V6.1 best4epoch topology-safe",
            "kind": "v61",
            "generated": sorted(
                (
                    ROOT
                    / "results/source_net_v61/topology_safe_mask_n1024_best4epoch_deadendfix_v2/free_run/attempts"
                ).glob("attempt_*/payload.json")
            ),
            "real_paths": sorted(
                (ROOT / "results/source_net_v61/oracle_roundtrip_clean_n2048_strict").glob("sample_*/serialized_v61.json")
            )[:2048],
            "reference": "V6.1 exact source/load demand incidence",
        },
    ]

    results: dict[str, Any] = {}
    for spec in specs:
        if "real_paths" in spec:
            if spec["kind"] == "v61":
                real_hist, real_valid, real_total = collect_v61_hist(spec["real_paths"])
            else:
                real_hist, real_valid, real_total = collect_graph_hist(spec["real_paths"])
        else:
            real_hist = spec["real_hist"]
            real_valid = spec["real_valid"]
            real_total = spec["real_total"]

        if spec["kind"] == "v61":
            gen_hist, gen_valid, gen_total = collect_v61_hist(spec["generated"])
            policy = "exact_v61_source_net_load_demand_incidence"
        else:
            gen_hist, gen_valid, gen_total = collect_graph_hist(spec["generated"])
            policy = (
                "graph_proxy_boundary_degree_and_internal_net_degree_minus_one_driver"
            )

        results[spec["name"]] = {
            "source_load_fanout_TV": tv(real_hist, gen_hist),
            "fanout_bins": [label for _, _, label in FANOUT_BINS],
            "type_policy": policy,
            "reference": spec["reference"],
            "reference_artifact_count": real_total,
            "reference_coverage": real_valid / real_total if real_total else None,
            "generated_artifact_count": gen_total,
            "generated_coverage": gen_valid / gen_total if gen_total else None,
            "reference_source_count": sum(real_hist.values()),
            "generated_source_count": sum(gen_hist.values()),
            "reference_distribution": distribution(real_hist),
            "generated_distribution": distribution(gen_hist),
        }

    out = METRICS / "source_load_fanout_tv_v2.json"
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")

    table_path = OUT / "table2_structure_distribution_comparison.csv"
    rows = list(csv.DictReader(table_path.open()))
    for row in rows:
        metric = results.get(row["method_name"], {})
        value = metric.get("source_load_fanout_TV")
        if value is not None:
            row["Fanout TV↓"] = str(value)
    with table_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    md_path = OUT / "table2_structure_distribution_comparison.md"
    fields = list(rows[0].keys())
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row[field] for field in fields) + " |")
    md_path.write_text("\n".join(lines) + "\n")

    provenance_path = OUT / "metric_provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
    else:
        provenance = {}
    for name, metric in results.items():
        provenance.setdefault(name, {})
        provenance[name]["source_load_fanout_TV_v2"] = metric
        if metric.get("source_load_fanout_TV") is not None:
            provenance[name]["source_node_fanout_hist_TV"] = metric["source_load_fanout_TV"]
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")

    readme = OUT / "README.md"
    text = readme.read_text() if readme.exists() else "# Structure Main Table\n"
    old = (
        "`Fanout TV` is the pooled canonical incidence-degree histogram TV over nodes typed as net/source (139) or boundary source (140). "
        "It is a graph-level fanout proxy shared by labeled baselines, not the pin-level electrical fanout metric from strict raw-netlist audit. "
        "The per-method generated label coverage is recorded in `metric_provenance.json`."
    )
    new = (
        "`Fanout TV` is recomputed as TV over the joint distribution P(source_type, fanout_bin). "
        "Fanout counts only source/net-to-load endpoints. For V6.1 this uses exact SOURCE_NET demand assignments; "
        "for generic graph baselines it uses the available canonical incidence proxy: boundary-source degree and internal-net degree minus one driver endpoint. "
        "Per-method coverage and distributions are recorded in `metrics/source_load_fanout_tv_v2.json` and `metric_provenance.json`."
    )
    if old in text:
        text = text.replace(old, new)
    elif "source_load_fanout_tv_v2.json" not in text:
        text += "\n\n" + new + "\n"
    readme.write_text(text)

    print(json.dumps({k: v["source_load_fanout_TV"] for k, v in results.items()}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
