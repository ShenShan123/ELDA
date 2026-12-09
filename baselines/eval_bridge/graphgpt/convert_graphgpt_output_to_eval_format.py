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
    ap = argparse.ArgumentParser(description="Convert GraphGPT outputs to shared eval format without repair")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--decoded-graph-dir", default="")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--generation-mode", default="phase5_tiny_smoke")
    args = ap.parse_args()
    raw = Path(args.raw_dir)
    decoded = Path(args.decoded_graph_dir) if args.decoded_graph_dir else None
    rows = []
    for path in sorted(raw.glob("generated_sequence_*.txt")):
        if path.is_file():
            graph_path = ""
            failure_reason = "cannot_recover_circuit_graph"
            can_run_decode = False
            if decoded is not None:
                candidate_graph = decoded / f"{path.stem}.json"
                if candidate_graph.exists():
                    graph_path = str(candidate_graph)
                    failure_reason = ""
                    can_run_decode = True
            rows.append({
                "method_name": "graphgpt",
                "sample_id": path.stem,
                "graph_path": graph_path,
                "sequence_path": str(path),
                "verilog_path": "",
                "generation_mode": args.generation_mode,
                "adapter_used": True,
                "adapter_notes": "GraphGPT output conversion only; no repair or Verilog synthesis injected.",
                "can_run_decode": can_run_decode,
                "can_run_strict": False,
                "can_run_yosys": False,
                "can_run_assembly_eval": False,
                "failure_reason": failure_reason,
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
