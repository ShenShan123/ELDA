#!/usr/bin/env python3
"""Real-partition control pool for the full study: 1,024 real training partitions (ELDA's own v6.1 training data, same
graph schema as ELDA candidates) assembled later with the identical v7 procedure.

Rules (frozen before any training):
  * source: CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD train_source_clean.txt (real partitions);
  * exclude partitions of any design whose family is a base-design family or a test-design family (selection_final.json),
    so a scaffold is never refilled with its own (or a sibling variant's) original partitions;
  * sample 1,024 partitions matching the ELDA pool's cell-count histogram (10-cell bins), seed SEED;
  * profiles by the paper's run_scaffold_matching_protocol_v2.candidate_profile; cache layout as the v61 cache.
Writes realpart_pool/cache/candidate_profiles.pt and realpart_pool/pool.json."""
import collections
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
SB = Path("/path/to/eda_synthesis_baselines")
DATA = Path("/path/to/elda_data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD")
ELDA_CACHE = SB / "results/source_net_v61/full_design_stitch/random100_medium_n1900_3500_strict_20260724/cache/candidate_profiles.pt"
OUT = HERE / "realpart_pool"
SEED, N, BIN = 20261114, 1024, 10


def family(design):
    return re.sub(r"(__area\d+|_area\d+)$", "", design)


def main():
    if (OUT / "pool.json").exists():
        raise SystemExit("pool already frozen")
    sys.path[:0] = [str(SB / "scripts"), "/path/to/ELDA", "/path/to/ELDA"]
    import torch
    import prepare_random100_medium_scaffold_experiment as prepare
    import run_scaffold_matching_protocol_v2 as proto
    arities = prepare.load_pin_arities(prepare.load_label_to_cell(prepare.MAPPING))
    sel = json.loads((HERE / "selection_final.json").read_text())["groups"]
    banned = {d["family"] for d in sel["base"] + sel["test"]}
    files = [l.strip() for l in (DATA / "train_source_clean.txt").read_text().splitlines() if l.strip()]
    design_of = lambda f: re.sub(r"__p\d+$", "", Path(f).stem)
    eligible = [f for f in files if family(design_of(f)) not in banned]
    elda = torch.load(ELDA_CACHE, map_location="cpu", weights_only=False)["v61"]["profiles"]
    want = collections.Counter(int(p["cell_count"]) // BIN for p in elda)
    rng = random.Random(SEED); rng.shuffle(eligible)
    chosen, have, profiles = [], collections.Counter(), []
    for f in eligible:  # profile lazily until every bin is filled to the ELDA proportion
        if len(chosen) == N:
            break
        p = proto.candidate_profile(Path(f), arities)
        b = int(p["cell_count"]) // BIN
        if have[b] < want.get(b, 0):
            have[b] += 1; p["candidate_index"] = len(chosen); chosen.append(f); profiles.append(p)
    assert len(chosen) == N, f"only {len(chosen)} partitions matched"
    OUT.joinpath("cache").mkdir(parents=True, exist_ok=True)
    torch.save({"v61": dict(paths_seen=N, profiles=profiles, failures=[])}, OUT / "cache/candidate_profiles.pt")
    (OUT / "pool.json").write_text(json.dumps(dict(seed=SEED, source=str(DATA), excluded_families=sorted(banned),
        eligible=len(eligible), files=chosen, designs=len({design_of(f) for f in chosen})), indent=1))
    import statistics as st
    print(f"pool {N} from {len({design_of(f) for f in chosen})} designs; cells median {st.median(p['cell_count'] for p in profiles)}"
          f" (ELDA {st.median(p['cell_count'] for p in elda)}); boundary median {st.median(p['boundary_count'] for p in profiles)}"
          f" (ELDA {st.median(p['boundary_count'] for p in elda)})")


if __name__ == "__main__":
    main()
