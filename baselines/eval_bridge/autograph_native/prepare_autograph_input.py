#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Prepare AutoGraph Native adapter input")
    ap.add_argument("--subset-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--phase", default="phase2a")
    args = ap.parse_args()
    subset = json.loads(Path(args.subset_json).read_text())
    items = subset
    if isinstance(subset, dict):
        items = []
        for key in ("selected_train_graphs", "selected_val_graphs", "selected_test_graphs", "subset"):
            items.extend(subset.get(key, []))
    records = []
    for item in items[:48]:
        graph_path = item.get("graph_path") or item.get("path") or item.get("source_graph_path") or ""
        sample_id = item.get("sample_id") or Path(graph_path).stem
        records.append({
            "method_name": "autograph_native",
            "sample_id": sample_id,
            "source_graph_path": graph_path,
            "source_design_context": item.get("source_design_context", ""),
            "skeleton_class": item.get("skeleton_class", ""),
            "partition_id": item.get("partition_id", ""),
            "native_input_format": "AutoGraph Graph2TrailTokenizer-compatible PyG graph reference",
            "adapter_used": True,
            "adapter_notes": f"{args.phase} input format conversion only; no Source-Net guidance or repair injected.",
            "can_run_generation": args.phase.startswith("phase3a"),
            "reason_generation_not_run": "" if args.phase.startswith("phase3a") else "Adapter dry-run only; no checkpoint/full generation.",
        })
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
