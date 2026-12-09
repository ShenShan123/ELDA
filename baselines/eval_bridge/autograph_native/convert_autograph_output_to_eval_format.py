#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

FIELDS = [
    "method_name", "sample_id", "graph_path", "sequence_path", "verilog_path",
    "source_design_context", "skeleton_class", "partition_id", "generation_mode",
    "adapter_used", "adapter_notes", "can_run_decode", "can_run_strict",
    "can_run_yosys", "can_run_assembly_eval",
]


def main():
    ap = argparse.ArgumentParser(description="Convert AutoGraph Native output to shared eval format")
    ap.add_argument("--prepared-json")
    ap.add_argument("--generation-manifest")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--generation-mode", default="phase3a_tiny_training_smoke")
    args = ap.parse_args()
    rows = []
    if args.generation_manifest:
        manifest = json.loads(Path(args.generation_manifest).read_text())
        for item in manifest.get("samples", []):
            rows.append({
                "method_name": "autograph_native",
                "sample_id": item.get("sample_id"),
                "graph_path": item.get("graph_path", ""),
                "sequence_path": item.get("token_path", ""),
                "verilog_path": "",
                "source_design_context": "",
                "skeleton_class": "",
                "partition_id": "",
                "generation_mode": args.generation_mode,
                "adapter_used": True,
                "adapter_notes": "Evaluation-format conversion only; generated graph is not repaired.",
                "can_run_decode": bool(item.get("decode_success")),
                "can_run_strict": False,
                "can_run_yosys": False,
                "can_run_assembly_eval": False,
            })
    elif args.prepared_json:
        prepared = json.loads(Path(args.prepared_json).read_text())
        for item in prepared:
            rows.append({
                "method_name": "autograph_native",
                "sample_id": item.get("sample_id"),
                "graph_path": "",
                "sequence_path": "",
                "verilog_path": "",
                "source_design_context": item.get("source_design_context", ""),
                "skeleton_class": item.get("skeleton_class", ""),
                "partition_id": item.get("partition_id", ""),
                "generation_mode": "adapter_only_no_generation",
                "adapter_used": True,
                "adapter_notes": "Evaluation-format conversion only; no generated candidate available.",
                "can_run_decode": False,
                "can_run_strict": False,
                "can_run_yosys": False,
                "can_run_assembly_eval": False,
            })
    else:
        raise SystemExit("--prepared-json or --generation-manifest is required")
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
