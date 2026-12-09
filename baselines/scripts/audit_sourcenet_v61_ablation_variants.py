#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch


AUTOGRAPH = Path("/path/to/ELDA")
if str(AUTOGRAPH) not in sys.path:
    sys.path.insert(0, str(AUTOGRAPH))

from autograph.datamodules.graph_dataset import GraphDataset  # noqa: E402
from autograph.datamodules.data.circuit_source_net_v61_ablation_tokenizers import (  # noqa: E402
    CircuitSourceNetV61R1NoBoundaryIdentityTokenizer,
    CircuitSourceNetV61R2NoPerSourceBudgetTokenizer,
    CircuitSourceNetV61R3NoFullLoadAssignmentTokenizer,
    CircuitSourceNetV61R4CellLevelDemandTokenizer,
)


ROOT = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD")
LENGTH_CSV = Path(
    "/path/to/eda_synthesis_baselines/results/source_net_v61/"
    "phase4h_clean_split_compact_lengths/v61_clean_compact_load_lengths.csv"
)
OUT = Path(
    "/path/to/eda_synthesis_baselines/results/source_net_v61/"
    "ablation_variant_preflight"
)
CLASSES = {
    "R1": CircuitSourceNetV61R1NoBoundaryIdentityTokenizer,
    "R2": CircuitSourceNetV61R2NoPerSourceBudgetTokenizer,
    "R3": CircuitSourceNetV61R3NoFullLoadAssignmentTokenizer,
    "R4": CircuitSourceNetV61R4CellLevelDemandTokenizer,
}


def summarize(values: list[int]) -> dict:
    ordered = sorted(values)
    percentile = lambda q: ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))]
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": max(values),
        "over_12288": sum(value > 12288 for value in values),
        "over_16384": sum(value > 16384 for value in values),
        "over_24576": sum(value > 24576 for value in values),
    }


def length_audit() -> dict:
    by_variant = {
        variant: {"train": [], "val": [], "test": []}
        for variant in CLASSES
    }
    with LENGTH_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            split = row["split"]
            base = int(row["sequence_length"])
            sources = int(row["source_count"])
            demands = int(row["demand_count"])
            boundary_sources = int(row["boundary_source_count"])
            lengths = {
                # One generic boundary source replaces all boundary identities:
                # 22-token source records + 5-token load-record overhead.
                "R1": base - 27 * max(0, boundary_sources - 1),
                "R2": base - 8 * sources,
                "R3": base - 5 * sources - demands,
                "R4": base - 2 * demands,
            }
            for variant, length in lengths.items():
                by_variant[variant][split].append(length)
    return {
        variant: {
            split: summarize(values)
            for split, values in splits.items()
        }
        for variant, splits in by_variant.items()
    }


def initialized_tokenizers():
    dm = GraphDataset(
        root=str(ROOT),
        dataset_names="CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD",
        tokenizer_type="source_net_v61",
        max_length=24576,
        truncation_length=None,
        no_silent_truncate=True,
        cell_mapping_path=str(ROOT / "mapping_v61.txt"),
        batch_size=1,
        num_workers=0,
    )
    dm.prepare_data()
    dm.setup("fit")
    base = dm.tokenizer
    result = {}
    for variant, cls in CLASSES.items():
        tokenizer = cls(
            max_length=24576,
            net_id=base.net_id,
            boundary_stub_id=base.boundary_stub_id,
            label_to_cell=base.label_to_cell,
            pin_specs=base.pin_specs,
        )
        tokenizer.set_num_nodes(base.max_num_nodes)
        tokenizer.set_pin_name_vocab(base.pin_names)
        tokenizer.set_num_node_and_edge_types(base.num_node_types, 0)
        result[variant] = tokenizer
    return result


def oracle_audit(sample_count: int) -> dict:
    tokenizers = initialized_tokenizers()
    rows = []
    with LENGTH_CSV.open(newline="", encoding="utf-8") as handle:
        paths = [
            Path(row["path"])
            for row in csv.DictReader(handle)
            if row["split"] == "test"
        ][:sample_count]
    for index, path in enumerate(paths):
        graph = torch.load(path, map_location="cpu", weights_only=False)
        for variant, tokenizer in tokenizers.items():
            row = {
                "index": index,
                "variant": variant,
                "path": str(path),
                "token_parse": False,
                "strict_decode": False,
                "expected_information_insufficient": variant in {"R3", "R4"},
            }
            try:
                sequence = tokenizer(graph)
                _payload, report = tokenizer.parse_tokens(sequence)
                row.update({
                    "sequence_length": int(sequence.numel()),
                    "token_parse": bool(report["token_decode_valid"]),
                    "source_load_full_coverage": bool(
                        report["source_load_full_coverage"]
                    ),
                })
                if tokenizer.information_sufficient_for_strict_decode:
                    tokenizer.decode(sequence)
                    row["strict_decode"] = True
            except Exception as exc:
                row["error"] = repr(exc)
            rows.append(row)
        if (index + 1) % 64 == 0:
            print(f"oracle {index + 1}/{len(paths)}", flush=True)
    summary = {}
    for variant in CLASSES:
        selected = [row for row in rows if row["variant"] == variant]
        summary[variant] = {
            "sample_count": len(selected),
            "token_parse_count": sum(row["token_parse"] for row in selected),
            "strict_decode_count": sum(row["strict_decode"] for row in selected),
            "expected_information_insufficient": variant in {"R3", "R4"},
            "unexpected_error_count": sum("error" in row for row in selected),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "oracle_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2048)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "oracle": oracle_audit(args.samples),
        "length": length_audit(),
        "context_length": 24576,
    }
    (OUT / "ablation_variant_preflight.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result["oracle"], indent=2))


if __name__ == "__main__":
    main()
