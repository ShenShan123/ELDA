#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
import signal
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import torch
from omegaconf import OmegaConf


BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_ROOT = Path("/path/to/ELDA")
V61_DATASET = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD")
for path in (BASE, BASE / "scripts", AUTOGRAPH_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from autograph.models.seq_models import SequenceModel  # noqa: E402
from autograph.models.seq_models import SourceNetV61Grammar  # noqa: E402
from tools.export_assembled_graph_netlist import (  # noqa: E402
    default_nangate45_liberty,
    parse_liberty_pin_specs,
    run_yosys_flow,
)
from tools.export_v2_pin_slot_strict import build_strict_records, emit_strict  # noqa: E402
from tools.validate_exported_netlist_structure import validate_verilog  # noqa: E402


class GenerationTimeout(RuntimeError):
    pass


def _timeout_handler(_signum, _frame):
    raise GenerationTimeout("one-shot generation exceeded timeout_sec")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Constrained V6.1 free-run pilot.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--attempt-indices",
        default="",
        help="Optional comma-separated exact attempt indices; overrides samples/start-index.",
    )
    parser.add_argument("--seed", type=int, default=20260629)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=24576)
    parser.add_argument(
        "--timeout-sec", type=int, default=0,
        help="Per-attempt wall timeout; timeout is recorded and never retried.",
    )
    parser.add_argument(
        "--decode-policy",
        default="panda",
        choices=[
            "panda",
            "unconstrained_lm",
            "syntax_only_lm",
            "field_frequency",
        ],
        help=(
            "panda uses the requested grammar-mode; unconstrained_lm disables "
            "all decoding masks; syntax_only_lm uses v61_syntax_only; "
            "field_frequency uses train-set field-conditioned frequencies inside "
            "the full PANDA grammar without LM logits."
        ),
    )
    parser.add_argument("--frequency-train-limit", type=int, default=20000)
    parser.add_argument(
        "--v62-profile-mode", choices=["auto", "free", "coarse"], default="auto",
        help="V6.2_PROFILE prefix mode. free never reads a test/reference profile.",
    )
    parser.add_argument(
        "--v62-profile-json", default="",
        help="Path to an explicit coarse profile JSON; required for --v62-profile-mode coarse.",
    )
    parser.add_argument(
        "--v62-profile-schedule", default="",
        help="JSONL mapping attempt IDs to frozen coarse/PROFILE_FREE requests.",
    )
    parser.add_argument(
        "--grammar-mode",
        default="v61_d0_full",
        choices=[
            "v61_d0_full", "v61_d0_topology_safe",
            "v61_d6_no_topology_safety",
            "v61_d1_no_gale_ryser",
            "v61_d2_no_same_cell_exclusion", "v61_d3_no_source_budget_mask",
            "v61_d4_no_demand_exactly_once_mask",
            "v61_d5_no_completion_eos_gate",
            "v61_syntax_only",
            "v61_d6_no_output_source_coverage", "v61_d7_no_pointer_mask",
            "v61_r2_basic",
            "v61_scaffold_conditioned",
            "v61_scaffold_reuse_tables",
            "v62_profile_full",
            "v62_profile_feasible_lm",
            "v62_profile_only_lm",
        ],
    )
    parser.add_argument(
        "--target-manifest",
        default="",
        help="Optional design manifest used by v61_scaffold_conditioned.",
    )
    parser.add_argument(
        "--target-partition-id",
        type=int,
        default=-1,
        help="Target partition id used by v61_scaffold_conditioned.",
    )
    parser.add_argument(
        "--target-cell-count-tolerance",
        type=int,
        default=4,
        help="Allowed +/- cell count tolerance for scaffold-conditioned decoding.",
    )
    parser.add_argument(
        "--reuse-target-tables",
        action="store_true",
        help=(
            "Use the target partition's oracle CELL/DEMAND/SOURCE table as a "
            "generation prefix; the model generates only SOURCE_LOAD records."
        ),
    )
    parser.add_argument("--run-yosys", action="store_true")
    parser.add_argument("--yosys-bin", default="/opt/OpenROAD/oss-cad-suite/bin/yosys")
    return parser.parse_args()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def topology_audit(payload: dict) -> dict:
    cell_types = {
        cell["cell_id"]: str(cell["cell_type"]) for cell in payload["cells"]
    }
    sequential = {
        cell_id
        for cell_id, cell_type in cell_types.items()
        if cell_type.startswith(("DFF", "SDFF", "LATCH", "DLH", "DLL"))
    }
    demands = {
        demand["demand_id"]: demand for demand in payload["demands"]
    }
    sources = {
        source["source_id"]: source for source in payload["sources"]
    }
    edges = []
    for source_net in payload["source_nets"]:
        source_cell = sources[source_net["source_id"]].get("source_cell_id")
        if source_cell is None:
            continue
        for chunk in source_net.get("chunks", []):
            for demand_id in chunk.get("demand_ids", []):
                edges.append(
                    (source_cell, demands[demand_id]["load_cell_id"])
                )

    combinational_cells = set(cell_types) - sequential
    graph = nx.DiGraph()
    graph.add_nodes_from(combinational_cells)
    graph.add_edges_from(
        (source, load)
        for source, load in edges
        if source in combinational_cells and load in combinational_cells
    )
    cyclic_sccs = [
        component
        for component in nx.strongly_connected_components(graph)
        if len(component) > 1
        or graph.has_edge(next(iter(component)), next(iter(component)))
    ]
    return {
        "self_drive_count": sum(source == load for source, load in edges),
        "combinational_self_drive_count": sum(
            source == load
            for source, load in edges
            if source in combinational_cells and load in combinational_cells
        ),
        "combinational_cyclic_scc_count": len(cyclic_sccs),
        "combinational_largest_cyclic_scc_size": max(
            (len(component) for component in cyclic_sccs), default=0
        ),
        "combinational_cycle_free": not cyclic_sccs,
    }


def load_target_profile(args: argparse.Namespace) -> dict | None:
    if args.grammar_mode not in {"v61_scaffold_conditioned", "v61_scaffold_reuse_tables"}:
        return None
    if not args.target_manifest or int(args.target_partition_id) < 0:
        raise ValueError(
            "v61_scaffold_conditioned requires --target-manifest and "
            "--target-partition-id"
        )
    manifest_path = Path(args.target_manifest)
    manifest = torch.load(manifest_path, map_location="cpu", weights_only=False)
    if not isinstance(manifest, dict):
        raise TypeError(f"expected dict manifest: {manifest_path}")
    records = {
        int(row["partition_id"]): row
        for row in manifest.get("partition_records", [])
    }
    if int(args.target_partition_id) not in records:
        raise KeyError(
            f"partition {int(args.target_partition_id)} not found in {manifest_path}"
        )
    row = records[int(args.target_partition_id)]
    metrics = row.get("metrics", {}) or {}
    target_cell_count = int(
        metrics.get("num_gates", len(row.get("original_gate_node_ids", [])))
    )
    target_internal_net_count = int(
        metrics.get("num_internal_nets", len(row.get("internal_net_node_ids", [])))
    )
    target_boundary_count = int(len(row.get("boundary_records", [])))
    target_core_count = int(
        len(row.get("original_gate_node_ids", []))
        + len(row.get("internal_net_node_ids", []))
    )
    return {
        "manifest_path": str(manifest_path),
        "design_id": str(manifest.get("design_id", "")),
        "target_partition_id": int(args.target_partition_id),
        "target_cell_count": target_cell_count,
        "target_internal_net_count": target_internal_net_count,
        "target_boundary_count": target_boundary_count,
        "target_core_count": target_core_count,
        "cell_count_tolerance": int(args.target_cell_count_tolerance),
        "boundary_roles": dict(Counter(
            str(item.get("netlist_role", "unknown"))
            for item in row.get("boundary_records", [])
        )),
    }


def target_partition_graph_path(target_profile: dict) -> Path:
    manifest = torch.load(
        target_profile["manifest_path"],
        map_location="cpu",
        weights_only=False,
    )
    records = {
        int(row["partition_id"]): row
        for row in manifest.get("partition_records", [])
    }
    record = records[int(target_profile["target_partition_id"])]
    graph_rel = str(record["graph_rel_path"])
    partition_root = Path(
        "/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/"
        "partitions/graphs"
    )
    return partition_root / graph_rel.split("partitions/graphs/")[-1]


def _fanout_bucket_token(tokenizer, value: int) -> int:
    value = int(value)
    if value <= 0:
        return int(tokenizer.fanout_0)
    if value == 1:
        return int(tokenizer.fanout_1)
    if value <= 4:
        return int(tokenizer.fanout_2_4)
    if value <= 8:
        return int(tokenizer.fanout_5_8)
    if value <= 16:
        return int(tokenizer.fanout_9_16)
    return int(tokenizer.fanout_17_plus)


def _normalize_budgets(budgets: list[int], target_sum: int) -> list[int]:
    budgets = [max(0, int(value)) for value in budgets]
    target_sum = max(0, int(target_sum))
    if not budgets:
        return budgets
    diff = target_sum - sum(budgets)
    cursor = 0
    while diff > 0:
        budgets[cursor % len(budgets)] += 1
        cursor += 1
        diff -= 1
    cursor = 0
    while diff < 0 and any(value > 0 for value in budgets):
        index = max(range(len(budgets)), key=lambda idx: budgets[idx])
        if budgets[index] <= 0:
            break
        budgets[index] -= 1
        diff += 1
        cursor += 1
        if cursor > target_sum + len(budgets) + 1024:
            break
    return budgets


def _build_cell_output_sources(cell_types: list[str], pin_specs: dict) -> tuple[list[dict], dict[int, list[int]]]:
    sources: list[dict] = []
    cell_source_indices: dict[int, list[int]] = {}
    for dense, cell_type in enumerate(cell_types):
        spec = pin_specs.get(cell_type)
        outputs = list(getattr(spec, "outputs", [])) if spec is not None else []
        source_pins = [str(pin) for pin in outputs] or ["__UNKNOWN__"]
        cell_source_indices[dense] = []
        for source_pin in source_pins:
            cell_source_indices[dense].append(len(sources))
            sources.append({
                "kind": "CELL_OUTPUT",
                "cell": dense,
                "pin": source_pin,
                "boundary": False,
                "budget": 0,
            })
    return sources, cell_source_indices


def build_synthetic_reuse_table_prefix(tokenizer, target_profile: dict) -> torch.Tensor:
    """Build a scaffold-conditioned prefix for legacy partition graphs.

    The scaffold partition graphs used for full-design stitching are enriched
    with boundary roles but do not carry V6.1 edge_pin_id.  This fallback keeps
    CELL/DEMAND/SOURCE tables tied to the real target partition: cells are read
    from the target graph, demands are Liberty required input pins, and boundary
    sources come from manifest boundary records.  Per-source budgets are a
    deterministic proxy from internal incidence and boundary load counts, then
    normalized to exactly cover all demands so the D0 topology-safe grammar can
    generate SOURCE_LOAD records.
    """
    graph_path = target_partition_graph_path(target_profile)
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    manifest = torch.load(
        target_profile["manifest_path"],
        map_location="cpu",
        weights_only=False,
    )
    records = {
        int(row["partition_id"]): row
        for row in manifest.get("partition_records", [])
    }
    record = records[int(target_profile["target_partition_id"])]

    labels = graph.x.reshape(-1).to(torch.long)
    cell_nodes = [
        int(index) for index, label in enumerate(labels.tolist())
        if int(label) not in {int(tokenizer.net_id), int(tokenizer.boundary_stub_id)}
    ]
    cell_dense = {node: dense for dense, node in enumerate(cell_nodes)}
    cell_types = []
    for node in cell_nodes:
        label = int(labels[node].item())
        cell_type = tokenizer.label_to_cell.get(label)
        if cell_type is None:
            raise ValueError(f"target partition has unmapped cell label {label}: {graph_path}")
        cell_types.append(str(cell_type))

    demands: list[tuple[int, str]] = []
    for dense, cell_type in enumerate(cell_types):
        spec = tokenizer.pin_specs.get(cell_type)
        inputs = list(getattr(spec, "inputs", [])) if spec is not None else []
        for pin in inputs:
            demands.append((dense, str(pin)))

    # Materialize every Liberty output pin.  The legacy scaffold graph does not
    # carry edge_pin_id, so only the first output receives the old cell-level
    # incidence proxy below.  Additional outputs remain zero-fanout sources.
    # This preserves dangling secondary outputs (for example DFF_X1/QN,
    # HA_X1/CO and FA_X1/CO) instead of silently dropping their net incidence.
    sources, cell_source_indices = _build_cell_output_sources(
        cell_types, tokenizer.pin_specs
    )

    cell_output_source_count = len(sources)
    boundary_records = list(record.get("boundary_records", []))
    for _boundary in boundary_records:
        sources.append({
            "kind": "BOUNDARY_SOURCE",
            "cell": None,
            "pin": "__BOUNDARY__",
            "boundary": True,
            "budget": 0,
        })

    # Proxy budgets from undirected incidence: pick one neighboring cell as the
    # internal-net driver and count the remaining neighbors as loads.
    neighbor_cells: dict[int, set[int]] = {}
    for src, dst in graph.edge_index.t().tolist():
        src = int(src)
        dst = int(dst)
        if src in cell_dense and int(labels[dst].item()) == int(tokenizer.net_id):
            neighbor_cells.setdefault(dst, set()).add(cell_dense[src])
        elif dst in cell_dense and int(labels[src].item()) == int(tokenizer.net_id):
            neighbor_cells.setdefault(src, set()).add(cell_dense[dst])
    for cells in neighbor_cells.values():
        if not cells:
            continue
        driver = min(cells)
        sources[cell_source_indices[driver][0]]["budget"] += max(0, len(cells) - 1)

    first_boundary_source = cell_output_source_count
    for offset, boundary in enumerate(boundary_records):
        source_idx = first_boundary_source + offset
        role = str(boundary.get("netlist_role", ""))
        local_loads = int(boundary.get("netlist_local_load_gate_count", 0) or 0)
        if role in {"load", "bidir"}:
            sources[source_idx]["budget"] += max(0, local_loads)

    budgets = _normalize_budgets(
        [int(source["budget"]) for source in sources],
        target_sum=len(demands),
    )
    for source, budget in zip(sources, budgets):
        source["budget"] = int(budget)

    t = tokenizer
    tokens = [int(t.sos), int(t.cell_section_begin)]
    for dense, cell_type in enumerate(cell_types):
        tokens.extend([
            int(t.cell_begin), int(t.cell_id), int(t._gate(dense)),
            int(t.cell_type), int(t._cell_type(cell_type)), int(t.cell_end),
        ])
    tokens.extend([int(t.cell_section_end), int(t.demand_section_begin)])
    for demand_id, (cell, pin) in enumerate(demands):
        tokens.extend([
            int(t.demand_begin), int(t.demand_id), int(t._demand(demand_id)),
            int(t.load_cell), int(t._gate(cell)),
            int(t.load_pin), int(t._pin(pin)), int(t.demand_end),
        ])
    tokens.extend([int(t.demand_section_end), int(t.source_section_begin)])
    for source_id, source in enumerate(sources):
        source_ptr = int(t._source(source_id))
        if source["kind"] == "CELL_OUTPUT":
            kind = int(t.cell_output)
            source_cell = int(t._gate(source["cell"]))
            source_pin = int(t._pin(source["pin"]))
            boundary_pin = int(t.none)
            role = int(t.output_pin)
        else:
            kind = int(t.boundary_source)
            source_cell = int(t.none)
            source_pin = int(t._pin("__BOUNDARY__"))
            boundary_pin = source_ptr
            role = int(t.boundary_pin)
        budget = int(source["budget"])
        tokens.extend([
            int(t.source_begin), int(t.source_id), source_ptr,
            int(t.source_kind), kind,
            int(t.source_cell), source_cell,
            int(t.source_pin), source_pin,
            int(t.boundary_pin_id), boundary_pin,
            int(t.source_role), role,
            int(t.fanout_bucket), int(_fanout_bucket_token(t, budget)),
            int(t.max_fanout), int(t._count(budget)),
            int(t.used_fanout), int(t._count(budget)),
            int(t.remaining_fanout), int(t._count(0)),
            int(t.source_end),
        ])
    tokens.extend([int(t.source_section_end), int(t.source_net_section_begin)])

    prefix = torch.tensor(tokens, dtype=torch.long)
    tokenizer.last_scaffold_reuse_table_prefix = {
        "target_graph_path": str(graph_path),
        "prefix_builder": "synthetic_scaffold_table_from_liberty_and_manifest",
        "prefix_length": int(prefix.numel()),
        "oracle_length": None,
        "cell_count": len(cell_types),
        "demand_count": len(demands),
        "source_count": len(sources),
        "cell_output_source_count": int(cell_output_source_count),
        "secondary_output_source_count": int(cell_output_source_count - len(cell_types)),
        "zero_fanout_secondary_output_source_count": int(sum(
            int(sources[source_id]["budget"] == 0)
            for source_ids in cell_source_indices.values()
            for source_id in source_ids[1:]
        )),
        "boundary_source_count": len(boundary_records),
        "cell_type_histogram": dict(Counter(cell_types)),
        "demand_pin_histogram": dict(Counter(pin for _cell, pin in demands)),
        "source_output_pin_histogram": dict(Counter(
            str(source["pin"])
            for source in sources
            if source["kind"] == "CELL_OUTPUT"
        )),
        "source_budget_histogram": dict(Counter(
            str(int(source["budget"])) for source in sources
        )),
        "boundary_role_histogram": dict(Counter(
            str(boundary.get("netlist_role", "unknown"))
            for boundary in boundary_records
        )),
        "budget_sum": int(sum(source["budget"] for source in sources)),
        "prefix_ends_with": int(prefix[-1].item()) if prefix.numel() else None,
    }
    return prefix


def build_reuse_table_prefix(tokenizer, target_profile: dict) -> torch.Tensor:
    graph_path = target_partition_graph_path(target_profile)
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    try:
        tokens = tokenizer.tokenize(graph)
    except ValueError as exc:
        if "edge_role and edge_pin_id" not in str(exc):
            raise
        return build_synthetic_reuse_table_prefix(tokenizer, target_profile)
    toks = [int(value) for value in tokens.reshape(-1).tolist()]
    try:
        cut = toks.index(int(tokenizer.source_net_section_begin)) + 1
    except ValueError as exc:
        raise RuntimeError(
            f"target oracle tokens do not contain SOURCE_NET_SECTION_BEGIN: {graph_path}"
        ) from exc
    prefix = torch.tensor(toks[:cut], dtype=torch.long)
    tokenizer.last_scaffold_reuse_table_prefix = {
        "target_graph_path": str(graph_path),
        "prefix_length": int(prefix.numel()),
        "oracle_length": int(tokens.numel()),
        "prefix_ends_with": int(prefix[-1].item()) if prefix.numel() else None,
    }
    return prefix


def _frequency_cache_path(out: Path, limit: int) -> Path:
    return out / f"field_frequency_table_trainlimit{int(limit)}.json"


def build_field_frequency_table(tokenizer, out: Path, limit: int) -> dict:
    cache = _frequency_cache_path(out, limit)
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    train_list = V61_DATASET / "train_source_clean.txt"
    paths = [
        Path(line.strip())
        for line in train_list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: int(limit)]
    by_expect: dict[str, Counter] = defaultdict(Counter)
    global_counter: Counter = Counter()
    replay_failures = 0
    for idx, path in enumerate(paths, start=1):
        try:
            graph = torch.load(path, map_location="cpu", weights_only=False)
            tokens = [
                int(value)
                for value in tokenizer.tokenize(graph).detach().cpu().reshape(-1).tolist()
                if int(value) != int(tokenizer.pad)
            ]
            if tokens and tokens[-1] == int(tokenizer.eos):
                tokens = tokens[:-1]
            grammar = SourceNetV61Grammar(
                tokenizer,
                batch_size=1,
                device="cpu",
                mask_mode="v61_d0_topology_safe",
            )
            state = grammar.states[0]
            for token in tokens[1:] + [int(tokenizer.eos)]:
                key = str(state.get("expect", "unknown"))
                by_expect[key][int(token)] += 1
                global_counter[int(token)] += 1
                grammar._advance(state, int(token))
        except Exception:
            replay_failures += 1
        if idx % 5000 == 0 or idx == len(paths):
            print(
                f"[field-frequency] replay {idx}/{len(paths)} failures={replay_failures}",
                flush=True,
            )
    payload = {
        "train_list": str(train_list),
        "train_limit": int(limit),
        "replayed_paths": len(paths),
        "replay_failures": int(replay_failures),
        "by_expect": {
            key: {str(tok): int(count) for tok, count in counter.items()}
            for key, counter in by_expect.items()
        },
        "global": {str(tok): int(count) for tok, count in global_counter.items()},
    }
    write_json(cache, payload)
    return payload


def sample_field_frequency_sequence(tokenizer, args: argparse.Namespace, table: dict, seed: int) -> torch.Tensor:
    rng = random.Random(int(seed))
    device = torch.device("cpu")
    grammar = SourceNetV61Grammar(
        tokenizer,
        batch_size=1,
        device=device,
        mask_mode="v61_d0_topology_safe",
    )
    ids = [int(tokenizer.sos)]
    by_expect = {
        key: {int(tok): int(count) for tok, count in value.items()}
        for key, value in dict(table.get("by_expect", {})).items()
    }
    global_counter = {
        int(tok): int(count) for tok, count in dict(table.get("global", {})).items()
    }
    vocab = int(len(tokenizer))
    for _step in range(int(args.max_length) - 1):
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        scores = torch.zeros((1, vocab), dtype=torch.float32, device=device)
        masked = grammar(input_ids, scores)
        allowed = torch.isfinite(masked[0]).nonzero(as_tuple=False).reshape(-1).tolist()
        if not allowed:
            break
        key = str(grammar.states[0].get("expect", "unknown"))
        field_counts = by_expect.get(key, {})
        weights = [
            float(field_counts.get(int(tok), 0) or global_counter.get(int(tok), 0) or 1)
            for tok in allowed
        ]
        token = int(rng.choices(allowed, weights=weights, k=1)[0])
        ids.append(token)
        if token == int(tokenizer.eos):
            break
    return torch.tensor(ids, dtype=torch.long)


def summarize(rows: list[dict], requested: int) -> dict:
    bool_fields = [
        "token_decode_valid", "section_complete", "cell_table_valid",
        "demand_table_valid", "source_table_valid", "source_load_full_coverage",
        "demand_exactly_once", "EOS_validity", "verify_only_export_pass",
        "strict_pass", "yosys_valid", "control_profile_adherent",
    ]
    count = len(rows)
    profile_fields = (
        "cell_count_bin", "demand_count_bin", "source_count_bin",
        "seq_ratio_bin", "pin_complexity_bin", "rare_cell_enriched",
        "has_mux", "has_aoi_oai", "has_multi_output_cell",
    )
    profile_adherence_counts = {
        field: sum(
            bool((row.get("profile_field_adherence") or {}).get(field, False))
            for row in rows
        )
        for field in profile_fields
    }
    profile_conditioned_attempts = sum(
        (row.get("requested_profile") or {}).get("profile_mode") == "PROFILE_COARSE"
        for row in rows
    )
    return {
        "status": "complete" if count == requested else "running",
        "requested_samples": requested,
        "completed_samples": count,
        "counts": {field: sum(bool(row.get(field)) for row in rows) for field in bool_fields},
        "rates": {
            field: sum(bool(row.get(field)) for row in rows) / count if count else 0.0
            for field in bool_fields
        },
        "profile_conditioned_attempts": profile_conditioned_attempts,
        "profile_field_adherence_counts": profile_adherence_counts,
        "profile_field_adherence_rates_all_conditioned_attempts": {
            field: (
                value / profile_conditioned_attempts
                if profile_conditioned_attempts else None
            )
            for field, value in profile_adherence_counts.items()
        },
        "source_budget_violation_count": sum(
            int(row.get("source_budget_violation") or 0) for row in rows
        ),
        "same_cell_same_net_reuse_count": sum(
            int(row.get("same_cell_same_net_reuse") or 0) for row in rows
        ),
        "self_drive_count": sum(
            int((row.get("topology") or {}).get("self_drive_count", 0))
            for row in rows
        ),
        "combinational_cyclic_scc_count": sum(
            int(
                (row.get("topology") or {}).get(
                    "combinational_cyclic_scc_count", 0
                )
            )
            for row in rows
        ),
        "combinational_cycle_free_count": sum(
            bool(
                (row.get("topology") or {}).get(
                    "combinational_cycle_free", False
                )
            )
            for row in rows
        ),
        "failure_classes": dict(Counter(
            row.get("failure_stage", "unknown") for row in rows if not row.get("strict_pass")
        )),
        "max_length_termination_count": sum(
            int(row.get("sequence_length", 0)) >= int(row.get("max_length", 10**18))
            and not bool(row.get("EOS_validity"))
            for row in rows
        ),
        "timeout_count": sum(bool(row.get("timeout")) for row in rows),
        "mask_failure_count": sum(bool(row.get("mask_failure")) for row in rows),
        "no_retry_attempt_count": sum(bool(row.get("no_retry")) for row in rows),
        "no_repair_attempt_count": sum(bool(row.get("no_repair")) for row in rows),
        "sequence_length": {
            "mean": sum(row["sequence_length"] for row in rows) / count if count else None,
            "max": max((row["sequence_length"] for row in rows), default=None),
        },
        "generation_seconds": sum(float(row.get("generation_seconds", 0.0)) for row in rows),
    }


def main() -> None:
    args = parse_args()
    indices = (
        [int(value) for value in args.attempt_indices.split(",") if value.strip()]
        if args.attempt_indices
        else list(range(args.start_index, args.start_index + args.samples))
    )
    if not indices or len(indices) != len(set(indices)) or min(indices) < 0:
        raise ValueError("attempt indices must be a non-empty unique list of nonnegative integers")
    requested = len(indices)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loaded_cfg = OmegaConf.load(args.config)
    cfg = loaded_cfg.cfg if "cfg" in loaded_cfg else loaded_cfg
    cfg.sampling.num_samples = 1
    cfg.sampling.batch_size = 1
    cfg.sampling.max_length = args.max_length
    cfg.sampling.top_k = args.top_k
    cfg.sampling.temperature = args.temperature
    active_grammar_mode = str(args.grammar_mode)
    active_pin_slot_mask = True
    if args.decode_policy == "unconstrained_lm":
        active_pin_slot_mask = False
    elif args.decode_policy == "syntax_only_lm":
        active_grammar_mode = "v61_syntax_only"
        active_pin_slot_mask = True
    elif args.decode_policy == "field_frequency":
        active_grammar_mode = "v61_d0_topology_safe"
        active_pin_slot_mask = True
    cfg.sampling.pin_slot_mask = bool(active_pin_slot_mask)
    cfg.sampling.pin_slot_mask_mode = active_grammar_mode
    cfg.sampling.disable_metric_init = True

    model = SequenceModel.load_from_checkpoint(
        args.checkpoint, cfg=cfg, weights_only=False, map_location="cpu"
    )
    model.eval()
    if args.decode_policy != "field_frequency":
        model.to(args.device)
    tokenizer = model.tokenizer
    profile_prefix = None
    requested_v62_profile = None
    scheduled_v62_profiles = {}
    if args.v62_profile_schedule:
        if args.v62_profile_json or args.v62_profile_mode != "auto":
            raise ValueError(
                "--v62-profile-schedule is exclusive with --v62-profile-json/mode"
            )
        with Path(args.v62_profile_schedule).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                attempt = int(row["attempt"])
                if attempt in scheduled_v62_profiles:
                    raise ValueError(f"duplicate V6.2 schedule attempt: {attempt}")
                scheduled_v62_profiles[attempt] = dict(row["requested_profile"])
        missing = sorted(set(indices) - set(scheduled_v62_profiles))
        if missing:
            raise ValueError(f"V6.2 profile schedule missing attempts: {missing[:8]}")
    if (
        getattr(tokenizer, "is_source_net_v62_tokenizer", False)
        and args.v62_profile_mode == "auto"
        and not scheduled_v62_profiles
    ):
        raise ValueError(
            "V6.2_PROFILE generation requires explicit --v62-profile-mode free|coarse; "
            "auto-generated or test-derived profile prefixes are forbidden"
        )
    if args.v62_profile_mode != "auto":
        if not getattr(tokenizer, "is_source_net_v62_tokenizer", False):
            raise ValueError("--v62-profile-mode requires a V6.2_PROFILE checkpoint")
        if args.v62_profile_mode == "free":
            if args.v62_profile_json:
                raise ValueError("PROFILE_FREE must not receive --v62-profile-json")
            requested_v62_profile = {"profile_mode": "PROFILE_FREE"}
        else:
            if not args.v62_profile_json:
                raise ValueError("coarse mode requires --v62-profile-json")
            requested_v62_profile = json.loads(
                Path(args.v62_profile_json).read_text(encoding="utf-8")
            )
            requested_v62_profile["profile_mode"] = "PROFILE_COARSE"
        if not getattr(tokenizer, "include_target_profile", False):
            if args.v62_profile_mode != "free":
                raise ValueError("this V6.2 checkpoint was trained without a profile prefix")
            profile_prefix = None
        else:
            profile_prefix = tokenizer.encode_profile_prefix(requested_v62_profile)
    frequency_table = (
        build_field_frequency_table(tokenizer, out, args.frequency_train_limit)
        if args.decode_policy == "field_frequency" else None
    )
    target_profile = load_target_profile(args)
    if target_profile is not None:
        tokenizer.source_net_v61_target_profile = dict(target_profile)
    reuse_table_prefix = None
    reuse_table_prefix_info = None
    if args.reuse_target_tables or args.grammar_mode == "v61_scaffold_reuse_tables":
        if target_profile is None:
            raise ValueError("--reuse-target-tables requires target profile arguments")
        reuse_table_prefix = build_reuse_table_prefix(tokenizer, target_profile)
        reuse_table_prefix_info = dict(tokenizer.last_scaffold_reuse_table_prefix)
    write_json(out / "run_config.json", {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "config": str(Path(args.config).resolve()),
        "samples": args.samples,
        "start_index": args.start_index,
        "attempt_indices": indices,
        "seed": args.seed,
        "top_k": args.top_k,
        "temperature": args.temperature,
        "max_length": args.max_length,
        "timeout_sec": int(args.timeout_sec),
        "decode_policy": args.decode_policy,
        "requested_grammar_mode": args.grammar_mode,
        "active_grammar_mode": active_grammar_mode,
        "active_pin_slot_mask": bool(active_pin_slot_mask),
        "frequency_train_limit": int(args.frequency_train_limit),
        "target_profile": target_profile,
        "requested_v62_profile": requested_v62_profile,
        "v62_profile_schedule": (
            str(Path(args.v62_profile_schedule).resolve())
            if args.v62_profile_schedule else None
        ),
        "v62_profile_prefix_length": (
            int(profile_prefix.numel()) if profile_prefix is not None else 0
        ),
        "reuse_target_tables": bool(reuse_table_prefix is not None),
        "reuse_table_prefix": reuse_table_prefix_info,
        "run_yosys": args.run_yosys,
        "tokenizer_version": getattr(tokenizer, "tokenizer_version", None),
        "serializer_version": getattr(tokenizer, "serializer_version", None),
    })
    liberty_path = default_nangate45_liberty()
    liberty = parse_liberty_pin_specs(liberty_path)
    rows = []

    for index in indices:
        attempt = out / "attempts" / f"attempt_{index:04d}"
        report_path = attempt / "report.json"
        if report_path.exists():
            rows.append(json.loads(report_path.read_text(encoding="utf-8")))
            continue
        attempt.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(args.seed + index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + index)
        started = time.monotonic()
        attempt_requested_profile = scheduled_v62_profiles.get(
            index, requested_v62_profile
        )
        attempt_profile_prefix = profile_prefix
        if attempt_requested_profile is not None and scheduled_v62_profiles:
            if not getattr(tokenizer, "include_target_profile", False):
                if attempt_requested_profile.get("profile_mode") != "PROFILE_FREE":
                    raise ValueError("prefix-free V6.2 checkpoint cannot use coarse schedule")
                attempt_profile_prefix = None
            else:
                attempt_profile_prefix = tokenizer.encode_profile_prefix(
                    attempt_requested_profile
                )
        try:
            if args.timeout_sec > 0:
                signal.signal(signal.SIGALRM, _timeout_handler)
                signal.setitimer(signal.ITIMER_REAL, float(args.timeout_sec))
            if args.decode_policy == "field_frequency":
                if reuse_table_prefix is not None:
                    raise ValueError("field_frequency does not support reuse_table_prefix")
                sequence = sample_field_frequency_sequence(
                    tokenizer,
                    args,
                    frequency_table,
                    seed=args.seed + index,
                )
                sequences = [sequence]
            else:
                if reuse_table_prefix is not None and attempt_profile_prefix is not None:
                    raise ValueError("V6.2 profile prefix cannot be combined with scaffold table reuse")
                active_prefix = (
                    reuse_table_prefix
                    if reuse_table_prefix is not None else attempt_profile_prefix
                )
                prefix = active_prefix.reshape(1, -1) if active_prefix is not None else None
                sequences, _seconds = model.generate(
                    num_samples=1,
                    input_ids=prefix,
                    return_sent=True,
                )
        except Exception as exc:
            generation_seconds = time.monotonic() - started
            error_text = str(exc)
            is_mask_failure = any(
                marker in error_text.lower()
                for marker in ("no legal token", "empty legal", "all logits", "mask failure")
            )
            row = {
                "attempt": index,
                "sequence_length": 0,
                "max_length": int(args.max_length),
                "generation_seconds": generation_seconds,
                "token_decode_valid": False,
                "section_complete": False,
                "cell_table_valid": False,
                "demand_table_valid": False,
                "source_table_valid": False,
                "source_load_full_coverage": False,
                "demand_exactly_once": False,
                "EOS_validity": False,
                "verify_only_export_pass": False,
                "strict_pass": False,
                "yosys_valid": False,
                "failure_stage": (
                    "timeout" if isinstance(exc, GenerationTimeout)
                    else "mask_failure" if is_mask_failure
                    else "generation_error"
                ),
                "mask_failure": is_mask_failure,
                "timeout": isinstance(exc, GenerationTimeout),
                "generation_error_type": type(exc).__name__,
                "generation_traceback": traceback.format_exc(),
                "generation_error": error_text,
                "requested_profile": attempt_requested_profile,
                "no_retry": True,
                "no_repair": True,
            }
            write_json(report_path, row)
            rows.append(row)
            write_json(out / "generation_report.partial.json", summarize(rows, requested))
            print(
                f"[v61-free-run] {len(rows)}/{requested} "
                f"generation_error={type(exc).__name__} time={generation_seconds:.1f}s",
                flush=True,
            )
            continue
        finally:
            if args.timeout_sec > 0:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
        sequence = sequences[0].detach().cpu()
        generation_seconds = time.monotonic() - started
        torch.save(sequence, attempt / "tokens.pt")
        audit = tokenizer.audit_tokens(sequence)
        row = {
            "attempt": index,
            "sequence_length": int(sequence.numel()),
            "max_length": int(args.max_length),
            "generation_seconds": generation_seconds,
            **audit,
            "requested_profile": attempt_requested_profile,
            "no_retry": True,
            "no_repair": True,
            "timeout": False,
            "mask_failure": False,
            "verify_only_export_pass": False,
            "strict_pass": False,
            "yosys_valid": False,
            "failure_stage": "",
        }
        if not audit.get("token_decode_valid"):
            row["failure_stage"] = "token_decode"
        elif not audit.get("source_load_full_coverage"):
            row["failure_stage"] = "source_load_full_coverage"
        elif audit.get("source_budget_violation"):
            row["failure_stage"] = "source_budget"
        elif audit.get("same_cell_same_net_reuse"):
            row["failure_stage"] = "same_cell_same_net_reuse"
        else:
            try:
                payload, _ = tokenizer.parse_tokens(sequence)
                graph = tokenizer.decode(sequence)
                write_json(attempt / "payload.json", payload)
                row["topology"] = topology_audit(payload)
                torch.save(graph, attempt / "decoded_graph.pt")
                records, drivers, loads, strict_summary, multi = build_strict_records(
                    graph,
                    net_id=int(tokenizer.net_id),
                    boundary_stub_id=int(tokenizer.boundary_stub_id),
                    label_to_cell=tokenizer.label_to_cell,
                    liberty=liberty,
                    multidriver_policy="error",
                )
                verilog = attempt / "candidate.verify_only.v"
                module_name = f"v61_free_{index:04d}"
                emit_strict(
                    records, drivers, loads,
                    output_path=verilog,
                    module_name=module_name,
                    liberty=liberty,
                    multidriver_policy="error",
                )
                structural = validate_verilog(
                    verilog,
                    module_name=module_name,
                    liberty_path=liberty_path,
                    generated_gate_count=len(records),
                )
                row["strict_summary"] = strict_summary
                row["structural"] = structural
                strict_ok = bool(
                    not multi
                    and int(strict_summary.get("strict_missing_required_input_pins", 0)) == 0
                    and int(strict_summary.get("strict_missing_min_output_count", 0)) == 0
                    and int(strict_summary.get("deterministic_split_count", 0)) == 0
                    and not structural.get("hard_failure", False)
                    and int(structural.get("same_net_reused_within_cell_count", 0)) == 0
                )
                row["verify_only_export_pass"] = strict_ok
                row["strict_pass"] = strict_ok
                if strict_ok and args.run_yosys:
                    yosys = run_yosys_flow(
                        verilog_path=verilog,
                        module_name=module_name,
                        output_dir=attempt,
                        liberty_path=liberty_path,
                        yosys_bin=args.yosys_bin,
                    )
                    row["yosys"] = yosys
                    row["yosys_valid"] = bool(
                        yosys.get("yosys_read_verilog_pass")
                        and yosys.get("yosys_check_pass")
                        and yosys.get("yosys_synth_pass")
                    )
                row["failure_stage"] = "" if strict_ok else "verify_only_export"
            except Exception as exc:
                row["failure_stage"] = "export_exception"
                row["export_error"] = repr(exc)

        write_json(report_path, row)
        rows.append(row)
        summary = summarize(rows, requested)
        write_json(out / "generation_report.partial.json", summary)
        print(
            f"[v61-free-run] {len(rows)}/{requested} length={row['sequence_length']} "
            f"decode={row['token_decode_valid']} strict={row['strict_pass']} "
            f"yosys={row['yosys_valid']} time={generation_seconds:.1f}s",
            flush=True,
        )

    summary = summarize(rows, requested)
    write_json(out / "generation_report.json", summary)
    with (out / "attempts.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = sorted({key for row in rows for key in row if not isinstance(row[key], (dict, list))})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


if __name__ == "__main__":
    main()
