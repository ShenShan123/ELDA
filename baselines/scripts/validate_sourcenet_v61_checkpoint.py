#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf


AUTOGRAPH_ROOT = Path("/path/to/ELDA")
if str(AUTOGRAPH_ROOT) not in sys.path:
    sys.path.insert(0, str(AUTOGRAPH_ROOT))

from autograph.models.seq_models import SequenceModel  # noqa: E402


BOOL_FIELDS = [
    "token_decode_valid",
    "section_complete",
    "cell_table_valid",
    "demand_table_valid",
    "source_table_valid",
    "source_load_full_coverage",
    "demand_exactly_once",
    "EOS_validity",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full validation audit for Source-Net V6.1.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint).resolve()
    loaded_cfg = OmegaConf.load(args.config)
    cfg = loaded_cfg.cfg if "cfg" in loaded_cfg else loaded_cfg
    cfg.trainer.limit_val_batches = 1.0
    cfg.sampling.num_samples = 0
    cfg.sampling.disable_metric_init = True

    model = SequenceModel.load_from_checkpoint(
        str(checkpoint),
        cfg=cfg,
        weights_only=False,
        map_location="cpu",
    )
    model.eval()
    model.to(args.device)
    datamodule = model._datamodule
    datamodule.setup("fit")
    loader = datamodule.val_dataloader()
    tokenizer = model.tokenizer

    target_count = len(datamodule.val_dataset)
    if args.limit > 0:
        target_count = min(target_count, args.limit)

    total_nll = 0.0
    total_tokens = 0
    correct_tokens = 0
    eos_total = 0
    eos_correct = 0
    audited = 0
    structural = Counter()
    numeric = Counter()
    errors = Counter()

    for batch_index, batch in enumerate(loader):
        if audited >= target_count:
            break
        if isinstance(batch, (tuple, list)):
            batch = batch[0]
        batch = batch.to(args.device, non_blocking=True)
        x = batch[:, :-1]
        y = batch[:, 1:]
        with torch.inference_mode(), torch.autocast(
            device_type="cuda" if str(args.device).startswith("cuda") else "cpu",
            dtype=torch.bfloat16,
            enabled=str(args.device).startswith("cuda"),
        ):
            logits = model.model(x)
            flat_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=int(tokenizer.pad),
                reduction="none",
            ).reshape_as(y)

        valid = y != int(tokenizer.pad)
        predictions = logits.argmax(dim=-1)
        total_nll += float(flat_loss[valid].float().sum().item())
        total_tokens += int(valid.sum().item())
        correct_tokens += int(((predictions == y) & valid).sum().item())
        eos_mask = y == int(tokenizer.eos)
        eos_total += int(eos_mask.sum().item())
        eos_correct += int(((predictions == y) & eos_mask).sum().item())

        for row in batch.detach().cpu():
            if audited >= target_count:
                break
            report = tokenizer.audit_tokens(row)
            for field in BOOL_FIELDS:
                structural[field] += int(bool(report.get(field)))
            for field in ("source_budget_violation", "same_cell_same_net_reuse"):
                value = report.get(field)
                if value is not None:
                    numeric[field] += int(value)
            if report.get("error"):
                errors[str(report["error"]).split(":", 1)[0]] += 1
            audited += 1

        if audited % max(1, args.progress_every) == 0 or audited == target_count:
            partial = {
                "status": "running" if audited < target_count else "complete",
                "checkpoint": str(checkpoint),
                "audited_samples": audited,
                "target_samples": target_count,
                "full_val_token_weighted_loss": total_nll / max(1, total_tokens),
                "perplexity": math.exp(min(50.0, total_nll / max(1, total_tokens))),
                "teacher_forced_token_accuracy": correct_tokens / max(1, total_tokens),
                "teacher_forced_EOS_accuracy": eos_correct / max(1, eos_total),
                "structural_counts": dict(structural),
                "structural_rates": {
                    field: structural[field] / max(1, audited) for field in BOOL_FIELDS
                },
                "structural_violation_totals": dict(numeric),
                "error_classes": dict(errors),
            }
            write_json(out / "full_val_audit.partial.json", partial)
            print(
                f"[v61-full-val] {audited}/{target_count} "
                f"loss={partial['full_val_token_weighted_loss']:.6f} "
                f"acc={partial['teacher_forced_token_accuracy']:.6f}",
                flush=True,
            )

    summary = json.loads((out / "full_val_audit.partial.json").read_text())
    summary["status"] = "complete"
    write_json(out / "full_val_audit.json", summary)


if __name__ == "__main__":
    main()
