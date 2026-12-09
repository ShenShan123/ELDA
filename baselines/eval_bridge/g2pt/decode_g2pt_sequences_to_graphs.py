#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import re
import ast
from pathlib import Path

import networkx as nx


IDX_RE = re.compile(r"^IDX_(\d+)$")


def idx_value(token: str) -> int | None:
    match = IDX_RE.match(token)
    if match is None:
        return None
    return int(match.group(1))


def load_type_mapping(path: Path | None) -> dict[str, int]:
    if path is None:
        return {}
    _, rhs = path.read_text(encoding="utf-8").split("=", 1)
    mapping = ast.literal_eval(rhs.strip())
    reverse = {str(cell): int(label) for cell, label in mapping.items()}
    max_cell_label = max(reverse.values())
    reverse["NET"] = max_cell_label + 1
    reverse["BOUNDARY_STUB"] = max_cell_label + 2
    return reverse


def decode_sequence(
    seq: str, type_mapping: dict[str, int] | None = None
) -> tuple[nx.Graph, dict, dict[int, int]]:
    tokens = seq.split()
    graph = nx.Graph()

    context_tokens = tokens
    edge_start = 0
    for marker in ("<bog>", "<eoc>"):
        if marker in tokens:
            marker_idx = tokens.index(marker)
            context_tokens = tokens[:marker_idx]
            edge_start = marker_idx + 1
            if marker == "<eoc>" and "<bog>" in tokens[marker_idx + 1:]:
                edge_start = tokens.index("<bog>", marker_idx + 1) + 1
            break

    context_ids = set()
    node_types = {}
    for pos, token in enumerate(context_tokens[:-1]):
        if token == "NODE":
            node_id = idx_value(context_tokens[pos + 1])
            if node_id is not None:
                context_ids.add(node_id)
                if (
                    type_mapping
                    and pos + 3 < len(context_tokens)
                    and context_tokens[pos + 2] == "TYPE"
                    and context_tokens[pos + 3] in type_mapping
                ):
                    node_types[node_id] = type_mapping[context_tokens[pos + 3]]

    edge_ids = set()
    edges = set()
    edge_tokens = tokens[edge_start:]
    for pos in range(len(edge_tokens) - 2):
        src = idx_value(edge_tokens[pos])
        dst = idx_value(edge_tokens[pos + 1])
        if src is not None and dst is not None and edge_tokens[pos + 2] == "EDGE" and src != dst:
            edges.add(tuple(sorted((src, dst))))
            edge_ids.add(src)
            edge_ids.add(dst)

    if context_ids:
        graph.add_nodes_from(sorted(context_ids))
        valid_edges = [(u, v) for u, v in edges if u in context_ids and v in context_ids]
    else:
        graph.add_nodes_from(sorted(edge_ids))
        valid_edges = sorted(edges)
    graph.add_edges_from(valid_edges)

    meta = {
        "num_tokens": len(tokens),
        "context_node_count": len(context_ids),
        "raw_edge_triple_count": len(edges),
        "decoded_node_count": graph.number_of_nodes(),
        "decoded_edge_count": graph.number_of_edges(),
        "has_eoc": "<eoc>" in tokens,
        "has_bog": "<bog>" in tokens,
        "has_eog": "<eog>" in tokens,
        "decode_method": "g2pt_token_tolerant_edge_triple_parse",
        "node_type_count": len(node_types),
        "node_type_complete": bool(
            context_ids and len(node_types) == len(context_ids)
        ),
    }
    return graph, meta, node_types


def main() -> None:
    ap = argparse.ArgumentParser(description="Decode G2PT generated token sequences into graph JSON artifacts")
    ap.add_argument("--sequences", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-edges", type=int, default=1)
    ap.add_argument("--mapping", default=None)
    args = ap.parse_args()

    sequences_path = Path(args.sequences)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    type_mapping = load_type_mapping(
        Path(args.mapping) if args.mapping else None
    )
    for stale in out_dir.glob("generated_sequence_*.json"):
        stale.unlink()
    for stale_name in ("generated_graphs.pkl", "decode_report.json"):
        stale = out_dir / stale_name
        if stale.exists():
            stale.unlink()

    decoded = []
    records = []
    lines = sequences_path.read_text().splitlines()
    for idx, line in enumerate(lines):
        graph, meta, node_types = decode_sequence(line, type_mapping)
        sample_id = f"generated_sequence_{idx:04d}"
        graph_path = out_dir / f"{sample_id}.json"
        if graph.number_of_edges() >= args.min_edges:
            payload = {
                "sample_id": sample_id,
                "nodes": sorted(int(n) for n in graph.nodes()),
                "edges": [[int(u), int(v)] for u, v in sorted(graph.edges())],
                "node_types": [
                    int(node_types[node])
                    for node in sorted(graph.nodes())
                ] if meta["node_type_complete"] else [],
                "decode_metadata": meta,
                "adapter_notes": "G2PT token-tolerant graph decode only; no Source-Net, strict/Yosys, or assembly repair.",
            }
            graph_path.write_text(json.dumps(payload, indent=2) + "\n")
            decoded.append(graph)
            meta["graph_path"] = str(graph_path)
        else:
            meta["graph_path"] = ""
        meta["sample_id"] = sample_id
        records.append(meta)

    (out_dir / "generated_graphs.pkl").write_bytes(pickle.dumps(decoded))
    report = {
        "input_sequences": str(sequences_path),
        "out_dir": str(out_dir),
        "generated_count": len(lines),
        "decoded_graph_count": len(decoded),
        "decode_success_rate": len(decoded) / len(lines) if lines else 0.0,
        "min_edges": args.min_edges,
        "decode_method": "g2pt_token_tolerant_edge_triple_parse",
        "source_net_repair_used": False,
        "strict_yosys_repair_used": False,
        "controlled_assembly_used": False,
        "records": records,
    }
    (out_dir / "decode_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ["generated_count", "decoded_graph_count", "decode_success_rate"]}, indent=2))


if __name__ == "__main__":
    main()
