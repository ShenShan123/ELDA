#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def decode_sequence(seq: str) -> dict:
    chunks = [c.strip() for c in seq.strip().split("<sep>") if c.strip()]
    nodes = set()
    edges = []
    for chunk in chunks:
        toks = chunk.split()
        if len(toks) == 2 and toks[0] == "N":
            nodes.add(int(toks[1]))
        elif len(toks) == 3 and toks[0] == "E":
            u, v = int(toks[1]), int(toks[2])
            if u != v:
                nodes.add(u)
                nodes.add(v)
                edges.append((u, v))
    return {"nodes": sorted(nodes), "edges": [[u, v] for u, v in edges]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-edges", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("generated_sequence_*.json"):
        stale.unlink()
    seqs = [line.strip() for line in Path(args.sequences).read_text().splitlines() if line.strip()]
    records = []
    decoded = 0
    for i, seq in enumerate(seqs):
        sample_id = f"generated_sequence_{i:04d}"
        try:
            graph = decode_sequence(seq)
            if len(graph["edges"]) < args.min_edges:
                raise ValueError("too_few_edges")
            path = out / f"{sample_id}.json"
            path.write_text(json.dumps(graph) + "\n")
            decoded += 1
            records.append({"sample_id": sample_id, "decoded": True, "graph_path": str(path), "num_nodes": len(graph["nodes"]), "num_edges": len(graph["edges"])})
        except Exception as exc:
            records.append({"sample_id": sample_id, "decoded": False, "failure_reason": str(exc)})
    report = {
        "generated_count": len(seqs),
        "decoded_graph_count": decoded,
        "decode_success_rate": decoded / len(seqs) if seqs else 0.0,
        "decode_method": "graphgpt_edge_list_token_parse",
        "source_net_repair_used": False,
        "strict_yosys_repair_used": False,
        "controlled_assembly_used": False,
        "records": records,
    }
    (out / "decode_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ["generated_count", "decoded_graph_count", "decode_success_rate"]}, indent=2))


if __name__ == "__main__":
    main()
