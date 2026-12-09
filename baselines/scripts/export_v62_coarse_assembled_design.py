#!/usr/bin/env python3
"""Export and evaluate a V6.2 coarse-conditioned real-scaffold assembly."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH = Path("/path/to/ELDA")
for path in (ROOT, AUTOGRAPH):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.evaluate_real_scaffold_assembly_complete import (  # noqa: E402
    graph_features,
    normalized_tv,
    practical_export,
    write_json,
)
from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    load_mapping,
    parse_liberty_pin_specs,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--source-graph", required=True)
    ap.add_argument("--assembly-report", required=True)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reference-export-report")
    ap.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    args = ap.parse_args()

    graph = torch.load(args.graph, map_location="cpu", weights_only=False)
    source = torch.load(args.source_graph, map_location="cpu", weights_only=False)
    assembly = json.loads(Path(args.assembly_report).read_text(encoding="utf-8"))
    out = Path(args.out_dir)
    liberty_path = Path(default_nangate45_liberty())
    export = practical_export(
        "V6.2",
        graph,
        out / "verilog",
        label_to_cell=load_mapping(args.mapping),
        liberty=parse_liberty_pin_specs(liberty_path),
        liberty_path=liberty_path,
        yosys_bin=args.yosys_bin,
        # V6.2 generated partitions natively carry Liberty pin roles/identities.
        # Retained role-0 scaffold incidence falls back to the same deterministic
        # materializer policy; any such fallback remains explicitly reported.
        use_edge_roles=True,
    )
    reference_export_repairs = None
    if args.reference_export_report:
        reference_export = json.loads(Path(args.reference_export_report).read_text(encoding="utf-8"))
        reference_export_repairs = int(reference_export.get("materializer_repair_ops", 0))
    got = graph_features(graph)
    ref = graph_features(source)
    repairs = dict(assembly.get("repair_totals", {}))
    payload = {
        "version": "v62_coarse_assembled_design_export_v1",
        "method": "V6.2 Profile LM (training-frozen coarse ranges)",
        "reference_graph": args.source_graph,
        "assembled_graph": args.graph,
        "target_internal_information_accessed_by_generation_or_selection": bool(
            assembly.get("target_internal_information_accessed_by_generation_or_selection", True)
        ),
        "candidate_selection": assembly.get("candidate_selection"),
        "graph_assembly_success": int(
            got["node_count"] > 0 and int(repairs.get("missing_import_identities", 0)) == 0
        ),
        "boundary_count_mismatch": int(assembly.get("native_boundary_count_mismatch", 0)),
        "adapter_repair_ops": int(assembly.get("repair_ops_total", 0)),
        "exporter_repair_ops": int(export["materializer_repair_ops"]),
        "reference_graph_exporter_repair_ops": reference_export_repairs,
        "exporter_excess_repair_ops_over_reference": (
            int(export["materializer_repair_ops"]) - reference_export_repairs
            if reference_export_repairs is not None else None
        ),
        "assembled_verilog": int(bool(export["verilog_emitted"])),
        "yosys_check": int(bool(export["yosys"].get("yosys_check_pass"))),
        "cell_count": got["cell_count"],
        "reference_cell_count": ref["cell_count"],
        "cell_count_relative_error": abs(got["cell_count"] - ref["cell_count"]) / max(ref["cell_count"], 1),
        "degree_TV": normalized_tv(got["degree_hist"], ref["degree_hist"]),
        "fanout_TV": normalized_tv(got["fanout_hist"], ref["fanout_hist"]),
        "lcc_abs_distance": abs(got["lcc_ratio"] - ref["lcc_ratio"]),
        "relative_components_distance": abs(got["component_count"] - ref["component_count"]) / max(ref["component_count"], 1),
        "component_count": got["component_count"],
        "reference_component_count": ref["component_count"],
        "lcc_ratio": got["lcc_ratio"],
        "reference_lcc_ratio": ref["lcc_ratio"],
        "assembly_report": assembly,
        "export_report": export,
    }
    write_json(out / "v62_coarse_assembled_design_report.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
