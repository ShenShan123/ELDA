#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import WordPiece
from tokenizers.models import WordLevel
from tokenizers.normalizers import Sequence
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast


SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[MASK]"]
G2PT_TOKENS = ["<boc>", "<eoc>", "<sepc>", "<bog>", "<eog>", "<sepg>", "NODE", "EDGE"]


def iter_tokens(prepared_dir: Path):
    for split in ("train", "val", "test"):
        path = prepared_dir / f"{split}_g2pt_sequences.jsonl"
        if not path.exists():
            continue
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                for token in rec["native_sequence"].split():
                    yield token


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the gc_full_tiny G2PT tokenizer from prepared JSONL sequences")
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--model-max-length", type=int, default=4096)
    ap.add_argument("--dataset-name", default="gc_full_tiny")
    args = ap.parse_args()

    prepared_dir = Path(args.prepared_dir)
    tokenizer_dir = Path(args.tokenizer_dir)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    ordered_tokens = []
    seen = set()
    for token in G2PT_TOKENS + SPECIAL_TOKENS + sorted(set(iter_tokens(prepared_dir))):
        if token not in seen:
            seen.add(token)
            ordered_tokens.append(token)
    vocab = {token: idx for idx, token in enumerate(ordered_tokens)}

    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.normalizer = Sequence([])
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.decoder = WordPiece(prefix="##")

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        mask_token="[MASK]",
        bos_token="<boc>",
        eos_token="<eoc>",
        model_max_length=args.model_max_length,
        clean_up_tokenization_spaces=False,
    )
    fast.save_pretrained(str(tokenizer_dir))
    (tokenizer_dir / "vocab.json").write_text(json.dumps(vocab, indent=2, sort_keys=False) + "\n")
    report = {
        "dataset_name": args.dataset_name,
        "prepared_dir": str(prepared_dir),
        "tokenizer_dir": str(tokenizer_dir),
        "vocab_size": len(vocab),
        "model_max_length": args.model_max_length,
        "format_conversion_only": True,
        "source_net_guidance_injected": False,
        "strict_yosys_repair_injected": False,
        "controlled_assembly_injected": False,
    }
    (tokenizer_dir / "gc_full_tiny_tokenizer_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
