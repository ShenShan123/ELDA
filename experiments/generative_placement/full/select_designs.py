#!/usr/bin/env python3
"""Frozen design selection for the full ChipDiffusion augmentation study (test split; 8k-30k cells).

Source: ELDA dataset manifests (family-disjoint train/val/test). Cells = sum of partition gate counts.
  base       : 16 train designs, one per family, drawn with SEED.
  extra_real : 60 further train designs, one per remaining family.
  test       : every test design in range (22 designs, 13 families); bootstrap resamples families.
No validation design is needed: every setting is fixed before training (FULL_PROTOCOL.md). Refuses to overwrite."""
import json
from pathlib import Path
import random
import re

HERE = Path(__file__).resolve().parent
INVENTORY = HERE.parents[1] / "scaffold_splice_ablation_20261112/manifest_inventory.json"
MANIFESTS = Path("/path/to/elda_data/circuit_1025pt_k320_meta_semantic_v4_semcut_contract_nohuge/manifests")
SEED, LO, HI = 20261113, 8000, 30000


def family(design):
    return re.sub(r"(__area\d+|_area\d+)$", "", design)


def main():
    out = HERE / "selection.json"
    if out.exists():
        raise SystemExit(f"{out} already frozen")
    rows = json.loads(INVENTORY.read_text())
    entry = lambda r: dict(design=r[3], cells=r[1], partitions=r[2], split=r[0], family=family(r[3]),
                           manifest=str(MANIFESTS / f"{r[3]}.pt"))
    train = sorted([r for r in rows if r[0] == "train" and LO <= r[1] < HI], key=lambda r: r[3])
    random.Random(SEED).shuffle(train)
    used, base, extra = set(), [], []
    for r in train:
        f = family(r[3])
        if f in used:
            continue
        used.add(f)
        (base if len(base) < 16 else extra).append(entry(r))
    extra = extra[:60]
    test = [entry(r) for r in sorted([r for r in rows if r[0] == "test" and LO <= r[1] < HI], key=lambda r: r[3])]
    assert len(base) == 16 and len(extra) == 60, (len(base), len(extra))
    assert not ({d["family"] for d in base + extra} & {d["family"] for d in test})
    out.write_text(json.dumps(dict(seed=SEED, cell_range=[LO, HI], groups=dict(base=base, extra_real=extra, test=test)), indent=1))
    for k, v in dict(base=base, extra_real=extra, test=test).items():
        print(k, len(v), "families", len({d["family"] for d in v}), "cells median", sorted(d["cells"] for d in v)[len(v) // 2])


if __name__ == "__main__":
    main()
