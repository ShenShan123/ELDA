#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch


def load_vocab(path: Path) -> tuple[dict[int, str], dict[str, int]]:
    id_to_token = {0: "<pad>"}
    with path.open() as handle:
        for line in handle:
            token, raw_id = line.rstrip("\n").rsplit(" ", 1)
            id_to_token[int(raw_id)] = token
    return id_to_token, {token: idx for idx, token in id_to_token.items()}


def load_lengths(path: Path | None, fixed_length: int, count: int, seed: int) -> list[int]:
    if path is None:
        if fixed_length <= 0:
            raise ValueError("--fixed-length must be positive when --lengths-json is absent")
        return [fixed_length] * count
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        values = payload.get("token_lengths", payload.get("lengths", []))
    else:
        values = payload
    values = [int(value) for value in values if int(value) > 0]
    if not values:
        raise ValueError(f"no positive token lengths found in {path}")
    rng = random.Random(seed)
    return [rng.choice(values) for _ in range(count)]


def node_type_from_token(token: str) -> int | None:
    if "#node#" not in token:
        return None
    tail = token.rsplit("#", 1)[-1]
    try:
        return int(tail)
    except ValueError:
        return None


def decode_rows(
    rows: list[list[int]],
    id_to_token: dict[int, str],
    eos_id: int,
) -> tuple[dict, dict]:
    path_nodes: list[int] = []
    node_types: dict[int, int] = {}
    invalid_rows = 0
    conflicting_node_types = 0
    eos_seen = False

    for structure_id, semantic_id in rows:
        if structure_id == eos_id or semantic_id == eos_id:
            eos_seen = True
            break
        structure_token = id_to_token.get(structure_id, "<unk>")
        semantic_token = id_to_token.get(semantic_id, "<unk>")
        try:
            node_id = int(structure_token)
        except ValueError:
            invalid_rows += 1
            continue
        node_type = node_type_from_token(semantic_token)
        if node_type is None:
            invalid_rows += 1
            continue
        old_type = node_types.get(node_id)
        if old_type is not None and old_type != node_type:
            conflicting_node_types += 1
        else:
            node_types[node_id] = node_type
        path_nodes.append(node_id)

    edges = []
    seen_edges = set()
    for src, dst in zip(path_nodes[:-1], path_nodes[1:]):
        if src == dst:
            continue
        edge = (src, dst)
        if edge not in seen_edges:
            seen_edges.add(edge)
            edges.append([src, dst])

    nodes = sorted(set(path_nodes))
    contiguous = nodes == list(range(min(nodes), max(nodes) + 1)) if nodes else False
    strict_valid = (
        eos_seen
        and invalid_rows == 0
        and conflicting_node_types == 0
        and contiguous
        and bool(nodes)
        and bool(edges)
    )
    graph = {
        "nodes": nodes,
        "node_types": [node_types.get(node, -1) for node in nodes],
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "decode_success": bool(nodes) and bool(edges),
        "strict_decode_valid": strict_valid,
    }
    audit = {
        "eos_seen": eos_seen,
        "invalid_row_count": invalid_rows,
        "conflicting_node_type_count": conflicting_node_types,
        "contiguous_node_ids": contiguous,
        "path_node_count": len(path_nodes),
    }
    return graph, audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unconditional all-mask sampling from an official GraphGPT checkpoint"
    )
    parser.add_argument("--graphgpt-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--fixed-length", type=int, default=0)
    parser.add_argument("--lengths-json")
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    graphgpt_root = Path(args.graphgpt_root).resolve()
    sys.path.insert(0, str(graphgpt_root))
    from src.conf.generation import GenerationConfig
    from src.models import GraphGPTConfig, GraphGPTPretrainBase
    from src.utils.generation_utils import sample_per_batch

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    id_to_token, token_to_id = load_vocab(Path(args.vocab))
    mask_id = token_to_id["<mask>"]
    eos_id = token_to_id["<eos>"]
    pad_id = token_to_id.get("<pad>", 0)
    lengths = load_lengths(
        Path(args.lengths_json) if args.lengths_json else None,
        args.fixed_length,
        args.num_samples,
        args.seed,
    )

    model_config = GraphGPTConfig.from_pretrained(args.model_config)
    model = GraphGPTPretrainBase(model_config)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = {(key[7:] if key.startswith("module.") else key): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(args.device)
    model.eval()

    generation_config = GenerationConfig(
        alg="maskgit_plus",
        alg_temp=1.0,
        steps=args.steps,
        temperature=args.temperature,
        top_k=args.top_k,
        mask_token_id=mask_id,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )

    output_dir = Path(args.output_dir)
    raw_dir = output_dir / "raw_tokens"
    graph_dir = output_dir / "decoded_graphs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for start in range(0, args.num_samples, args.batch_size):
        batch_lengths = lengths[start : start + args.batch_size]
        # Grouping equal lengths avoids padding tokens participating in diffusion.
        for length, multiplicity in Counter(batch_lengths).items():
            if length > model_config.max_position_embeddings:
                raise ValueError(
                    f"sample length {length} exceeds model max_position_embeddings "
                    f"{model_config.max_position_embeddings}"
                )
            input_ids = torch.full(
                (multiplicity, length, model_config.next_n_token),
                mask_id,
                dtype=torch.long,
                device=args.device,
            )
            attention_mask = torch.ones(
                (multiplicity, length), dtype=torch.long, device=args.device
            )
            generated, _ = sample_per_batch(
                model,
                generation_config,
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_raw_embeds=None,
            )
            generated = generated.view(multiplicity, length, model_config.next_n_token).cpu()
            for rows_tensor in generated:
                sample_id = len(records)
                rows = rows_tensor.tolist()
                graph, audit = decode_rows(rows, id_to_token, eos_id)
                graph.update(
                    {
                        "method_name": "official_graphgpt_unconditional",
                        "sample_id": sample_id,
                        "unconditional_generation": True,
                        "source_is_conditioned": False,
                    }
                )
                raw_path = raw_dir / f"graphgpt_{sample_id:05d}.json"
                graph_path = graph_dir / f"graphgpt_{sample_id:05d}.json"
                raw_path.write_text(json.dumps({"token_ids": rows}, indent=2) + "\n")
                graph_path.write_text(json.dumps(graph, indent=2) + "\n")
                records.append(
                    {
                        "sample_id": sample_id,
                        "requested_length": length,
                        "graph_path": str(graph_path),
                        **audit,
                        "decode_success": graph["decode_success"],
                        "strict_decode_valid": graph["strict_decode_valid"],
                    }
                )
                print(
                    f"sample={sample_id + 1}/{args.num_samples} "
                    f"decode={graph['decode_success']} strict={graph['strict_decode_valid']}",
                    flush=True,
                )

    total = len(records)
    report = {
        "method_name": "official_graphgpt_unconditional",
        "generated_count": total,
        "decoded_graph_count": sum(record["decode_success"] for record in records),
        "strict_decode_valid_count": sum(record["strict_decode_valid"] for record in records),
        "decode_valid_rate": (
            sum(record["decode_success"] for record in records) / total if total else 0.0
        ),
        "strict_decode_valid_rate": (
            sum(record["strict_decode_valid"] for record in records) / total
            if total
            else 0.0
        ),
        "eos_rate": sum(record["eos_seen"] for record in records) / total if total else 0.0,
        "unconditional_generation": True,
        "source_is_conditioned": False,
        "statistical_graph_fallback_used": False,
        "retry_used": False,
        "repair_used": False,
        "records": records,
    }
    (output_dir / "generation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
