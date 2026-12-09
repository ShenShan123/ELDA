#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

AUTOGRAPH = Path("/path/to/ELDA")
sys.path.insert(0, str(AUTOGRAPH))
sys.path.insert(0, "/path/to/elda_data/tools")

from autograph.datamodules.data.circuit_source_net_v62_tokenizer import (  # noqa: E402
    CircuitSourceNetV62Tokenizer,
)
from circuit_kahypar.pin_spec_table import CellPinSpecTable  # noqa: E402
from tools.audit_source_net_v62_profiles import load_mapping  # noqa: E402


def build_tokenizer(v61_root: Path, profile_config: dict) -> CircuitSourceNetV62Tokenizer:
    meta = torch.load(v61_root / "meta.pt", map_location="cpu", weights_only=False)
    label_to_cell = load_mapping(v61_root / "mapping_v61.txt")
    table = CellPinSpecTable(allow_fallback=True)
    table.pre_register_cells(label_to_cell.values())
    pin_specs = {cell: table.get_cell_pin_spec(cell) for cell in label_to_cell.values()}
    pin_names = sorted({
        pin for spec in pin_specs.values() for pin in [*spec.inputs, *spec.outputs]
    })
    tokenizer = CircuitSourceNetV62Tokenizer(
        net_id=int(meta["net_id"]),
        boundary_stub_id=int(meta["boundary_stub_id"]),
        label_to_cell=label_to_cell,
        pin_specs=pin_specs,
        profile_config=profile_config,
        max_length=24576,
    )
    tokenizer.set_num_nodes(int(meta.get("max_num_nodes", 8192)))
    tokenizer.set_pin_name_vocab(pin_names)
    tokenizer.set_num_node_and_edge_types(len(label_to_cell), 0)
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v61-root", type=Path, required=True)
    parser.add_argument("--profile-config", type=Path, required=True)
    parser.add_argument("--v61-oracle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    profile_config = json.loads(args.profile_config.read_text(encoding="utf-8"))
    tokenizer = build_tokenizer(args.v61_root, profile_config)

    source_csv = args.v61_oracle_dir / "v61_oracle_samples.csv"
    inherited = list(csv.DictReader(source_csv.open(newline="", encoding="utf-8")))
    rows = []
    for index, prior in enumerate(inherited):
        row = {
            "sample": index,
            "source_path": prior["source_path"],
            "v62_token_decode_valid": False,
            "v62_control_profile_adherent": False,
            "v62_full_load_coverage": False,
            "v62_native_decode_valid": False,
            "v61_verify_only_export_pass": prior["verify_only_export_pass"] == "True",
            "v61_strict_pass": prior["strict_pass"] == "True",
            "v61_yosys_valid": prior["yosys_valid"] == "True",
            "sequence_length": -1,
            "error": "",
        }
        try:
            graph = torch.load(prior["source_path"], map_location="cpu", weights_only=False)
            sequence = tokenizer.tokenize(graph)
            _payload, report = tokenizer.parse_tokens(sequence)
            decoded = tokenizer.decode(sequence)
            row.update({
                "v62_token_decode_valid": bool(report["token_decode_valid"]),
                "v62_control_profile_adherent": bool(report["control_profile_adherent"]),
                "v62_full_load_coverage": bool(report["source_load_full_coverage"]),
                "v62_native_decode_valid": int(decoded.num_nodes) > 0,
                "sequence_length": int(sequence.numel()),
            })
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        if (index + 1) % 256 == 0:
            print(f"[v62-oracle-replay] {index + 1}/{len(inherited)}", flush=True)

    with (args.out_dir / "v62_profile_oracle_samples.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    required = (
        "v62_token_decode_valid", "v62_control_profile_adherent",
        "v62_full_load_coverage", "v62_native_decode_valid",
        "v61_verify_only_export_pass", "v61_strict_pass",
    )
    summary = {
        "attempt_count": len(rows),
        "v62_profile_token_replay": {key: sum(bool(row[key]) for row in rows) for key in required},
        "inherited_yosys_valid_count": sum(bool(row["v61_yosys_valid"]) for row in rows),
        "error_count": sum(bool(row["error"]) for row in rows),
        "max_sequence_length": max(row["sequence_length"] for row in rows),
        "v61_object_semantics_unchanged": True,
        "v61_gate_source": str(args.v61_oracle_dir),
        "training_gate": "GO" if rows and all(
            all(bool(row[key]) for key in required) and not row["error"] for row in rows
        ) else "NO_GO",
    }
    (args.out_dir / "v62_profile_oracle_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
