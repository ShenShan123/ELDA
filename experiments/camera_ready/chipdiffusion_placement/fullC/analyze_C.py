#!/usr/bin/env python3
"""Study C analysis, fixed in C_PROTOCOL.md before any test result was read.

Primary: for each fine-tuned arm, the design-equal geometric mean over the 28 test designs of
(lgdp final HPWL of arm / lgdp final HPWL of real_only, same seed), averaged over seeds 0-2 (as a mean of log ratios).
95% CI: paired percentile bootstrap resampling design families (16) and seeds (3) with replacement, 10,000 draws, RNG 20261115.
Secondary (same estimator): elda vs synthetic, elda vs extra_real, each arm vs pretrained, gp mode for all, and cluster-level
hpwl_ratio (ChipDiffusion metrics.csv, median over designs). Every arm and seed is reported.
Usage: analyze_C.py -> runs/C_results.json + printed table"""
import csv
import json
import math
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
ARMS, SEEDS, DRAWS, RNG = ("real_only", "elda", "extra_real", "synthetic"), (0, 1, 2), 10000, 20261115
MANIFEST = HERE.parents[0] / "chipdiffusion/datasets/graph/C_test/manifest.json"


def hpwl(model, mode):
    out = {}
    for p in (RUNS / "handoff" / model / mode).glob("*/result.json"):
        r = json.loads(p.read_text())
        if r.get("final_hpwl_um"):
            out[r["design"]] = r["final_hpwl_um"]
    return out


def cluster(model):
    f = next((RUNS / f"eval_{model}").rglob("metrics.csv"), None)
    if f is None:
        return None
    rows = list(csv.DictReader(open(f)))
    return statistics.median(float(r["hpwl_ratio"]) for r in rows)


def contrast(arm, ref, mode, families, designs):
    """log ratios L[seed][design]; effect = mean over seeds and designs; bootstrap families x seeds."""
    L = {}
    for s in SEEDS:
        a = hpwl(f"{arm}_s{s}", mode)
        b = hpwl("pretrained" if ref == "pretrained" else f"{ref}_s{s}", mode)
        if set(designs) <= set(a) and set(designs) <= set(b):
            L[s] = {d: math.log(a[d] / b[d]) for d in designs}
    if len(L) < len(SEEDS):
        return None
    fam = {}
    for d in designs:
        fam.setdefault(families[d], []).append(d)
    keys = sorted(fam)
    def eff(seeds, fams):
        vals = [statistics.mean(L[s][d] for f in fams for d in fam[f]) for s in seeds]
        return statistics.mean(vals)
    point = eff(SEEDS, keys)
    rng = random.Random(RNG)
    boots = sorted(eff([rng.choice(SEEDS) for _ in SEEDS], [rng.choice(keys) for _ in keys]) for _ in range(DRAWS))
    lo, hi = boots[int(0.025 * DRAWS)], boots[int(0.975 * DRAWS) - 1]
    per_seed = {s: math.exp(statistics.mean(L[s].values())) for s in SEEDS}
    wins = {s: sum(v < 0 for v in L[s].values()) for s in SEEDS}
    return dict(ratio=math.exp(point), ci95=[math.exp(lo), math.exp(hi)], per_seed=per_seed, designs_better=wins, designs=len(designs))


def main():
    man = json.loads(MANIFEST.read_text())
    families = {m["design"]: m["family"] for m in man}
    designs = sorted(families)
    res = dict(cluster_hpwl_ratio={}, contrasts={})
    for m in ["pretrained"] + [f"{a}_s{s}" for a in ARMS for s in SEEDS]:
        res["cluster_hpwl_ratio"][m] = cluster(m)
    pairs = [(a, "real_only") for a in ARMS if a != "real_only"] + [("elda", "synthetic"), ("elda", "extra_real")] + \
            [(a, "pretrained") for a in ARMS]
    for mode in ("lgdp", "gp"):
        for arm, ref in pairs:
            res["contrasts"][f"{mode}:{arm}_vs_{ref}"] = contrast(arm, ref, mode, families, designs)
    (RUNS / "C_results.json").write_text(json.dumps(res, indent=1))
    print("cluster hpwl_ratio (median over test designs):")
    for m, v in res["cluster_hpwl_ratio"].items():
        print(f"  {m:16s} {v if v is None else round(v, 4)}")
    print("contrasts: geometric-mean final HPWL ratio (<1 = arm better), 95% CI over families x seeds")
    for k, v in res["contrasts"].items():
        if v is None:
            print(f"  {k:30s} incomplete"); continue
        ps = ", ".join(f"s{s} {r:.4f} ({v['designs_better'][s]}/{v['designs']})" for s, r in v["per_seed"].items())
        print(f"  {k:30s} {v['ratio']:.4f}  CI [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]  {ps}")


if __name__ == "__main__":
    main()
