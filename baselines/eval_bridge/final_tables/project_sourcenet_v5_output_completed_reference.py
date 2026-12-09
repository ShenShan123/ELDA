#!/usr/bin/env python3
"""Project Source-Net V5 test graphs and candidates into one graph view.

The V5 tokenizer/decoder is a lossy graph representation relative to raw
GC_FULL.  This script makes a fair representation-level reference by applying
``tokenize -> decode -> canonical output completion`` to V5 test partitions.
Candidates that are already V5-decoded receive the same output completion;
other representations can opt into the complete V5 codec with
``--retokenize-generated``.  It does not alter attempt success, decode status,
or Yosys status.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch


BASE = Path("/path/to/eda_synthesis_baselines")
AUTOGRAPH_ROOT = Path("/path/to/ELDA")
if str(AUTOGRAPH_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTOGRAPH_ROOT))

from tools.run_source_net_v5_output_repair_autopsy import _complete_output_nets  # noqa: E402
from tools.v5_source_net_common import build_v5_tokenizer, iter_partition_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v5-root", default="/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V5_0_ROLE3FIX_DUALVIEW")
    parser.add_argument("--generated-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--reference-count", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260623)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retokenize-generated",
        action="store_true",
        help="Apply V5 tokenize->decode to generated graphs before output completion.",
    )
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def save_projected(graph: object, tokenizer: object, path: Path) -> dict[str, int]:
    completed, stats = _complete_output_nets(graph, tokenizer)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(completed, path)
    return {key: int(value) for key, value in stats.items() if isinstance(value, int)}


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    reference_dir = out / "reference_v5_output_completed"
    generated_dir = out / "generated_v5_output_completed"
    for directory in (reference_dir, generated_dir):
        directory.mkdir(parents=True, exist_ok=True)

    tokenizer, _meta = build_v5_tokenizer(Path(args.v5_root), max_length=int(args.max_length))
    source_paths = list(iter_partition_paths(Path(args.v5_root), split=str(args.split)))
    if not source_paths:
        raise RuntimeError(f"no V5 partitions found for split={args.split!r}")
    import random
    rng = random.Random(int(args.seed))
    rng.shuffle(source_paths)
    source_paths = source_paths[: int(args.reference_count)]

    reference_rows = []
    for idx, source_path in enumerate(source_paths):
        raw = torch.load(source_path, map_location="cpu", weights_only=False)
        target = reference_dir / f"reference_{idx:05d}.pt"
        if bool(args.resume) and target.exists():
            projected = torch.load(target, map_location="cpu", weights_only=False)
            decoded_nodes = None
            decoded_edges = None
            completion = {"resumed_existing_projection": 1}
        else:
            tokens = tokenizer.tokenize(raw)
            decoded = tokenizer.decode(tokens)
            completion = save_projected(decoded, tokenizer, target)
            decoded_nodes = int(getattr(decoded, "num_nodes", 0) or 0)
            decoded_edges = int(decoded.edge_index.size(1)) if getattr(decoded, "edge_index", None) is not None else 0
        reference_rows.append({
            "index": idx,
            "source_path": str(source_path),
            "target_path": str(target),
            "raw_num_nodes": int(getattr(raw, "num_nodes", 0) or 0),
            "raw_num_edges": int(raw.edge_index.size(1)) if getattr(raw, "edge_index", None) is not None else 0,
            "decoded_num_nodes": decoded_nodes,
            "decoded_num_edges": decoded_edges,
            **completion,
        })

    candidate_rows = []
    for source_path in sorted(Path(args.generated_dir).glob("*.pt")):
        target = generated_dir / source_path.name
        if bool(args.resume) and target.exists():
            completion = {"resumed_existing_projection": 1}
        else:
            graph = torch.load(source_path, map_location="cpu", weights_only=False)
            if bool(args.retokenize_generated):
                graph = tokenizer.decode(tokenizer.tokenize(graph))
            completion = save_projected(graph, tokenizer, target)
        candidate_rows.append({"source_path": str(source_path), "target_path": str(target), **completion})

    candidate_projection = (
        "V5 tokenize->decode plus canonical output-net completion"
        if bool(args.retokenize_generated)
        else "canonical output-net completion of an already V5-decoded graph"
    )
    manifest = {
        "projection": (
            "Reference: V5 tokenize->decode plus canonical output-net completion; "
            f"candidates: {candidate_projection}"
        ),
        "generated_retokenized_with_v5": bool(args.retokenize_generated),
        "not_a_generation_repair": True,
        "reference_source": "V5 test partitions corresponding to the GC_FULL-derived Source-Net dataset",
        "reference_count": len(reference_rows),
        "candidate_count": len(candidate_rows),
        "reference_rows": reference_rows,
        "candidate_rows": candidate_rows,
    }
    (out / "projection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    import subprocess
    cmd = [
        sys.executable,
        str(BASE / "eval_bridge/final_tables/compute_common_graph_distribution_metrics.py"),
        "--real-graph-dir", str(reference_dir),
        "--reference-set-name", "GC_FULL test projected through Source-Net V5 decode + canonical output completion",
        "--generated-dir", str(generated_dir),
        "--method-name", str(args.method_name),
        "--output-json", str(args.output_json),
        "--reference-sample-count", str(len(reference_rows)),
        "--seed", str(args.seed),
    ]
    subprocess.run(cmd, check=True)
    metrics = json.loads(Path(args.output_json).read_text())
    metrics.update({
        "comparison_view": "Source-Net V5 decoded + canonical output-completed",
        "raw_gc_full_not_directly_compared": True,
        "projection_manifest": str(out / "projection_manifest.json"),
    })
    Path(args.output_json).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: metrics[key] for key in ["reference_sample_count", "generated_graph_count", "node_count_mean_real", "node_count_mean_generated", "edge_count_mean_real", "edge_count_mean_generated", "node_count_W1", "edge_count_W1"]}, indent=2))


if __name__ == "__main__":
    main()
