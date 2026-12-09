"""Report size/timing context for all pilot attempts; never select samples."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit_frozen import HF, complete, read, sha, write, write_csv
from correct_evaluation_views import NATIVE
from gru_endpoint_pilot import OUT


def run():
    p = read(OUT / "frozen_protocol.json")
    refs = [json.loads(line)["feature"] for line in (NATIVE / "native_v61_reference_rows_dedup11390.jsonl").read_text().splitlines()]
    details, summary, timings = [], [], []
    for method in ("ELDA", "FrequencySampler", "GRU_SD"):
        payloads, reports = [], []
        for index in range(128):
            directory = (OUT if method == "GRU_SD" else HF / "attempts" / method) / "attempts" / f"attempt_{index:04d}"
            report = read(directory / "report.json")
            reports.append(report)
            if not complete(report):
                continue
            payload = read(directory / "payload.json")
            payloads.append(payload)
            details.append({"method": method, "attempt": index, "cells": len(payload["cells"]),
                "demands": len(payload["demands"]), "sources": len(payload["sources"]),
                "cell_types": len({r["cell_type"] for r in payload["cells"]}),
                "source_demand_assignments": sum(len(c["demand_ids"]) for n in payload["source_nets"] for c in n.get("chunks", []))})
        part = [r for r in details if r["method"] == method]
        row = {"method": method, "attempts": 128, "complete_objects": len(part),
               "length_limit_hits": sum(r.get("sequence_length", 0) == 24576 for r in reports),
               "max_token_budget": 24576}
        for key in ("cells", "demands", "sources", "cell_types"):
            values = [r[key] for r in part]
            row[f"{key}_mean"] = float(np.mean(values)) if values else None
            row[f"{key}_median"] = float(np.median(values)) if values else None
            row[f"{key}_minimum"] = min(values) if values else None
            row[f"{key}_maximum"] = max(values) if values else None
        summary.append(row)
        records = [r.get("seconds", 0) if method == "GRU_SD" else r.get("generation_seconds", 0) for r in reports]
        timings.append({"method": method, "median_recorded_seconds": float(np.median(records)),
             "timing_scope": "generation+export+Yosys; per-attempt timeout covers generation only" if method == "GRU_SD" else "archived generation-only time",
             "hardware": "Current CPU environment" if method == "GRU_SD" else "Historical archived generation environment",
             "matched_hardware_and_scope": False})
    write_csv(OUT / "size_diagnostics.csv", summary)
    write_csv(OUT / "per_object_size_diagnostics.csv", details)
    write_csv(OUT / "timing_scope.csv", timings)
    write(OUT / "diagnostic_notes.json", {"size_summary": summary, "timing": timings,
          "reference_n": len(refs), "native_reference_node_mean": float(np.mean([r["node_count"] for r in refs])),
          "scope": "All completed objects, no favorable filtering. Original summary median_generation_seconds has heterogeneous timing scopes; use timing_scope.csv for interpretation. No cross-hardware speedup claim.",
          "sources": {"reports": "all128 per method", "protocol_sha256": sha(OUT / "frozen_protocol.json"),
                      "analysis_sha256": sha(Path(__file__))}})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
