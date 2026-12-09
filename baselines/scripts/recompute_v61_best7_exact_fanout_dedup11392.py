#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import torch


ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
for path in (ROOT / "scripts", AUTOGRAPH):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from compute_unified_dedup11392_reference_metrics import (  # noqa: E402
    dedup_reference_paths,
    worker_tokenizer,
)
from recompute_phase10_5_source_load_fanout_tv import (  # noqa: E402
    fanout_bin,
    normalize_v61_source_type,
    tv,
    v61_payload_source_load_hist,
)


GENERATED = (
    ROOT
    / "results/source_net_v61/topology_safe_mask_n1024_best7epoch"
    / "attempts"
)
OUT = (
    ROOT
    / "reports/final_baseline/phase10_6_main_graph_quality_table"
    / "v61_best7_source_load_fanout_tv.json"
)


def payload_hist(payload: dict) -> Counter[tuple[str, str]]:
    source_types = {
        str(source["source_id"]): normalize_v61_source_type(source)
        for source in payload["sources"]
    }
    fanouts = {source_id: 0 for source_id in source_types}
    for record in payload["source_nets"]:
        demand_ids = record.get("demand_ids")
        if isinstance(demand_ids, list):
            count = len(demand_ids)
        else:
            count = sum(
                len(chunk.get("demand_ids", []))
                for chunk in record.get("chunks", [])
            )
        fanouts[str(record["source_id"])] = count
    histogram: Counter[tuple[str, str]] = Counter()
    for source_id, source_type in source_types.items():
        histogram[(source_type, fanout_bin(fanouts[source_id]))] += 1
    return histogram


def distribution(histogram: Counter[tuple[str, str]]) -> dict[str, float]:
    total = sum(histogram.values())
    return {
        f"{kind}|{bucket}": count / total
        for (kind, bucket), count in sorted(histogram.items())
    }


def main() -> None:
    tokenizer = worker_tokenizer()
    reference_histogram: Counter[tuple[str, str]] = Counter()
    paths = dedup_reference_paths()
    for index, path_text in enumerate(paths, start=1):
        graph = torch.load(path_text, map_location="cpu", weights_only=False)
        reference_histogram.update(payload_hist(tokenizer._serialize_payload(graph)))
        if index % 1000 == 0 or index == len(paths):
            print(f"[exact-fanout-reference] {index}/{len(paths)}", flush=True)

    generated_histogram: Counter[tuple[str, str]] = Counter()
    generated_paths = sorted(GENERATED.glob("attempt_*/payload.json"))
    if len(generated_paths) != 1024:
        raise RuntimeError(
            f"expected 1,024 generated payloads, got {len(generated_paths)} "
            f"under {GENERATED}"
        )
    valid = 0
    for path in generated_paths:
        histogram, ok = v61_payload_source_load_hist(path)
        if ok:
            generated_histogram.update(histogram)
            valid += 1

    result = {
        "Source-Net V6.1 best7epoch topology-safe": {
            "generated_artifact_count": len(generated_paths),
            "generated_coverage": valid / len(generated_paths),
            "generated_distribution": distribution(generated_histogram),
            "generated_source_count": sum(generated_histogram.values()),
            "reference": (
                "11,392 source-clean test partitions after removing exact "
                "train compact-load object-sequence matches"
            ),
            "reference_artifact_count": len(paths),
            "reference_coverage": 1.0,
            "reference_distribution": distribution(reference_histogram),
            "reference_source_count": sum(reference_histogram.values()),
            "source_load_fanout_TV": tv(
                reference_histogram, generated_histogram
            ),
            "type_policy": "exact_v61_source_net_load_demand_incidence",
        }
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
