#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FIELDS = [
    "method_name", "sample_id", "graph_path", "sequence_path", "verilog_path", "generation_mode",
    "adapter_used", "adapter_notes", "can_run_decode", "can_run_strict", "can_run_yosys",
    "can_run_assembly_eval", "failure_reason",
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert G2PT outputs to shared eval format without repair")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--generation-mode", default="phase5_tiny_smoke")
    ap.add_argument("--decoded-graph-dir", default="")
    args = ap.parse_args()
    raw = Path(args.raw_dir)
    decoded_graph_dir = Path(args.decoded_graph_dir) if args.decoded_graph_dir else None
    rows = []
    has_aggregate_sequences = (raw / "generated_sequences.txt").exists()
    for path in sorted(raw.glob("*")):
        if path.name == "generated_sequences.txt":
            for idx, line in enumerate(path.read_text().splitlines()):
                if line.strip():
                    seq_path = raw / f"generated_sequence_{idx:04d}.txt"
                    seq_path.write_text(line.strip() + "\n")
                    graph_path = ""
                    failure_reason = "cannot_recover_circuit_graph"
                    if decoded_graph_dir is not None:
                        candidate_graph = decoded_graph_dir / f"generated_sequence_{idx:04d}.json"
                        if candidate_graph.exists():
                            graph_path = str(candidate_graph)
                            failure_reason = ""
                    rows.append({
                        "method_name": "g2pt",
                        "sample_id": f"generated_sequence_{idx:04d}",
                        "graph_path": graph_path,
                        "sequence_path": str(seq_path),
                        "verilog_path": "",
                        "generation_mode": args.generation_mode,
                        "adapter_used": True,
                        "adapter_notes": "G2PT output conversion only; no repair or Verilog synthesis injected.",
                        "can_run_decode": bool(graph_path),
                        "can_run_strict": False,
                        "can_run_yosys": False,
                        "can_run_assembly_eval": False,
                        "failure_reason": failure_reason,
                    })
        elif path.name == "generated_graphs.pkl":
            continue
        elif has_aggregate_sequences and path.name.startswith("generated_sequence_") and path.suffix == ".txt":
            continue
        elif path.is_file():
            rows.append({
                "method_name": "g2pt",
                "sample_id": path.stem,
                "graph_path": "",
                "sequence_path": str(path),
                "verilog_path": "",
                "generation_mode": args.generation_mode,
                "adapter_used": True,
                "adapter_notes": "G2PT output conversion only; no repair or Verilog synthesis injected.",
                "can_run_decode": False,
                "can_run_strict": False,
                "can_run_yosys": False,
                "can_run_assembly_eval": False,
                "failure_reason": "cannot_recover_circuit_graph",
            })
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
