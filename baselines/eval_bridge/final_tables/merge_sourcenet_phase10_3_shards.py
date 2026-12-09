#!/usr/bin/env python3
"""Merge Source-Net Phase 10.3 shard graph candidates into one 1024 set."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


ROOT = Path("/path/to/eda_synthesis_baselines/results/source_net/phase10_3_graph1024")
SHARDS = ROOT / "shards"
GRAPH_DIR = ROOT / "graph_candidates"
METRICS = ROOT / "metrics"
REPORTS = ROOT / "reports"


def main() -> None:
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    for old in GRAPH_DIR.glob("*.json"):
        old.unlink()

    inputs = sorted(SHARDS.glob("shard_*/graph_candidates/sourcenet_*.json"))
    rows = []
    hashes = set()
    schema_valid = 0
    for new_id, src in enumerate(inputs[:1024]):
        data = json.loads(src.read_text())
        data["candidate_id"] = new_id
        data["phase10_3_shard_source"] = str(src)
        dst = GRAPH_DIR / f"sourcenet_{new_id:04d}.json"
        dst.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        schema_valid += int(bool(data.get("graph_schema_valid", False)))
        hashes.add(json.dumps(
            {
                "n": data.get("node_count"),
                "e": data.get("edges"),
                "x": data.get("node_types"),
                "ea": data.get("edge_types"),
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ))
        rows.append({"new_candidate_id": new_id, "source": str(src), "dst": str(dst)})

    count = len(rows)
    report = {
        "generated_count": count,
        "graph_candidate_count": count,
        "graph_schema_valid_count": schema_valid,
        "graph_schema_valid_rate": schema_valid / max(1, count),
        "unique_ratio": len(hashes) / max(1, count),
        "duplicate_count": count - len(hashes),
        "shard_json_count": len(inputs),
        "training_used": False,
        "repair_used": False,
        "verilog_used": False,
        "yosys_used": False,
        "assembly_used": False,
        "output_written_to_baseline_workspace": True,
        "output_written_to_autograph_logs": False,
        "graph_candidates_dir": str(GRAPH_DIR),
    }
    (METRICS / "candidate_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (REPORTS / "sourcenet_1024_generation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (REPORTS / "sourcenet_1024_generation_report.md").write_text(
        "# Source-Net 1024 Graph Candidate Export\n\n"
        f"- generated_count: `{count}`\n"
        f"- graph_schema_valid_rate: `{report['graph_schema_valid_rate']}`\n"
        f"- unique_ratio: `{report['unique_ratio']}`\n"
        f"- duplicate_count: `{report['duplicate_count']}`\n"
        f"- graph_candidates_dir: `{GRAPH_DIR}`\n"
        "- training/repair/verilog/yosys/assembly used: `false/false/false/false/false`\n"
    )
    (REPORTS / "sourcenet_1024_merge_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
