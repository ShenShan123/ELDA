#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch


BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
DATA_ROOT = Path(
    "/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD"
)
LENGTH_CSV = (
    BASE / "results/source_net_v61/phase4h_clean_split_compact_lengths/"
    "v61_clean_compact_load_lengths.csv"
)
for root in (AUTOGRAPH,):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from autograph.datamodules.data.circuit_source_net_v61_ablation_tokenizers import (  # noqa: E402
    CircuitSourceNetV61R1NoBoundaryIdentityTokenizer,
    CircuitSourceNetV61R2NoPerSourceBudgetTokenizer,
    CircuitSourceNetV61R3NoFullLoadAssignmentTokenizer,
    CircuitSourceNetV61R4CellLevelDemandTokenizer,
)
from autograph.datamodules.graph_dataset import GraphDataset  # noqa: E402
from autograph.models.seq_models import SourceNetV61Grammar  # noqa: E402


VARIANTS = {
    "R1": CircuitSourceNetV61R1NoBoundaryIdentityTokenizer,
    "R2": CircuitSourceNetV61R2NoPerSourceBudgetTokenizer,
    "R3": CircuitSourceNetV61R3NoFullLoadAssignmentTokenizer,
    "R4": CircuitSourceNetV61R4CellLevelDemandTokenizer,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tokenizers():
    dm = GraphDataset(
        root=str(DATA_ROOT),
        dataset_names=DATA_ROOT.name,
        tokenizer_type="source_net_v61",
        max_length=24576,
        truncation_length=None,
        no_silent_truncate=True,
        cell_mapping_path=str(DATA_ROOT / "mapping_v61.txt"),
        batch_size=1,
        num_workers=0,
    )
    dm.prepare_data()
    dm.setup("fit")
    base = dm.tokenizer
    result = {}
    for variant, tokenizer_class in VARIANTS.items():
        tokenizer = tokenizer_class(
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


def replay(tokenizer, sequence: torch.Tensor) -> dict:
    grammar = SourceNetV61Grammar(
        tokenizer, batch_size=1, device="cpu", mask_mode="v61_d0_full"
    )
    state = grammar.states[0]
    values = sequence.detach().cpu().reshape(-1).tolist()
    for position, token in enumerate(values[1:], start=1):
        allowed = grammar._allowed(state)
        if int(token) not in allowed:
            return {
                "pass": False,
                "position": position,
                "token": int(token),
                "expect": state["expect"],
                "allowed_count": len(allowed),
            }
        grammar._advance(state, int(token))
        if state["expect"] == "invalid":
            return {
                "pass": False,
                "position": position,
                "token": int(token),
                "expect": "invalid",
                "allowed_count": len(allowed),
            }
    return {
        "pass": state["expect"] == "done",
        "position": len(values) - 1,
        "expect": state["expect"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument(
        "--out",
        default=str(
            BASE / "results/source_net_v61/ablation_variant_preflight/"
            "variant_grammar_replay_n128.json"
        ),
    )
    args = parser.parse_args()
    with LENGTH_CSV.open(newline="", encoding="utf-8") as handle:
        paths = [
            Path(row["path"])
            for row in csv.DictReader(handle)
            if row["split"] == "test"
        ][: args.samples]
    toks = tokenizers()
    rows = []
    for sample_index, path in enumerate(paths):
        graph = torch.load(path, map_location="cpu", weights_only=False)
        for variant, tokenizer in toks.items():
            sequence = tokenizer(graph)
            result = replay(tokenizer, sequence)
            rows.append({
                "sample_index": sample_index,
                "path": str(path),
                "variant": variant,
                "sequence_length": int(sequence.numel()),
                **result,
            })
        if (sample_index + 1) % 16 == 0:
            print(f"grammar replay {sample_index + 1}/{len(paths)}", flush=True)
    summary = {
        variant: {
            "samples": len([row for row in rows if row["variant"] == variant]),
            "pass_count": sum(
                row["pass"] for row in rows if row["variant"] == variant
            ),
        }
        for variant in VARIANTS
    }
    output = {
        "status": (
            "pass"
            if all(value["samples"] == value["pass_count"] for value in summary.values())
            else "fail"
        ),
        "sample_count": len(paths),
        "grammar_mode": "v61_d0_full",
        "length_csv": str(LENGTH_CSV),
        "length_csv_sha256": sha256(LENGTH_CSV),
        "summary": summary,
        "failures": [row for row in rows if not row["pass"]],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output["summary"], indent=2))
    if output["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
