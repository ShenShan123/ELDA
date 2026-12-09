#!/usr/bin/env python3
"""Within-set diversity of ELDA circuits vs real test circuits (2026-11-16). Defined before any result:

Per circuit, a profile = (normalized library-cell histogram, normalized cell out-degree histogram with bins 0..7, 8+).
Distance between two circuits = mean of the total-variation distances of the two histograms (range 0..1).
Diversity of a set = mean distance over 20,000 random pairs of distinct circuits (RNG 20261116).
Reported: ELDA (all 1,024), real test circuits (11,390 deduplicated), and ELDA-to-real cross pairs.
Output: results.json"""
import importlib.util, json, random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fid", HERE.parent / "fidelity_celltype_depth_20261116/compute.py")
fid = importlib.util.module_from_spec(spec); spec.loader.exec_module(fid)
PAIRS, RNG = 20000, 20261116


def profile(job):
    kind, path = job
    payload = json.loads(Path(path).read_text()) if kind == "payload" else fid.real_payload(path)
    cells, edges = fid.from_payload(payload)
    outdeg = Counter(a for a, _ in edges)
    deg = Counter(min(outdeg.get(c, 0), 8) for c in cells)
    n = len(cells)
    return ({k: v / n for k, v in Counter(cells.values()).items()}, {k: v / n for k, v in deg.items()})


def tv(p, q):
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))


def dist(a, b):
    return 0.5 * (tv(a[0], b[0]) + tv(a[1], b[1]))


def mean_within(xs, rng):
    return sum(dist(*rng.sample(xs, 2)) for _ in range(PAIRS)) / PAIRS


def main():
    import sys
    sys.path.insert(0, str(fid.BASE / "scripts"))
    from compute_unified_dedup11392_reference_metrics import dedup_reference_paths
    elda_jobs = [("payload", str(p / "payload.json")) for p in sorted(fid.ELDA_RUN.iterdir())]
    real_jobs = [("real", p) for p in dedup_reference_paths()]
    with Pool(16) as pool:
        elda = pool.map(profile, elda_jobs, chunksize=16)
        real = pool.map(profile, real_jobs, chunksize=32)
    rng = random.Random(RNG)
    res = {"elda_within": mean_within(elda, rng), "real_within": mean_within(real, rng),
           "elda_to_real": sum(dist(rng.choice(elda), rng.choice(real)) for _ in range(PAIRS)) / PAIRS,
           "n_elda": len(elda), "n_real": len(real), "pairs": PAIRS}
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
