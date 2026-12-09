#!/usr/bin/env python3
"""Study C analysis, amendment 1 (C_AMENDMENTS.md): primary metric aligned with the ChipDiffusion paper's evaluation.

Primary: ChipDiffusion's own cluster-level placement quality, hpwl_ratio (HPWL of the guided, legalized cluster placement
relative to the reference placement), as in the paper's Tables 3-4. For each arm vs real_only: per design and seed,
log(hpwl_ratio_arm / hpwl_ratio_real_only); effect = mean over seeds and the 28 test designs, reported as a ratio
(< 1 = arm better); 95% paired bootstrap CI over design families (16) x seeds (3), 10,000 draws, RNG 20261115.
Also reported: mean hpwl_ratio and legality per model, and the same contrasts for elda vs synthetic / extra_real / pretrained.
Secondary (unchanged from analyze_C.py): final cell-level HPWL after DREAMPlace legalization + detailed placement (lgdp).
DREAMPlace global placement (gp) is not part of the paper's protocol for macro-free designs; it is computed by the frozen
runner and reported only in the supplementary output. Usage: analyze_C_v2.py -> runs/C_results_v2.json"""
import csv
import json
import math
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_C as base  # noqa: E402  (frozen; reused for the secondary lgdp/gp contrasts)

RUNS = HERE / "runs"
ARMS, SEEDS, DRAWS, RNG = base.ARMS, base.SEEDS, base.DRAWS, base.RNG


def cluster_per_design(model, idx2d):
    f = next((RUNS / f"eval_{model}").rglob("metrics.csv"), None)
    if f is None:
        return {}, {}
    rows = list(csv.DictReader(open(f)))
    hp = {idx2d[int(r["idx"])]: float(r["hpwl_ratio"]) for r in rows}
    lg = {idx2d[int(r["idx"])]: float(r["legality_2"]) for r in rows}
    return hp, lg


def contrast(L, families, designs):
    fam = {}
    for d in designs:
        fam.setdefault(families[d], []).append(d)
    keys = sorted(fam)
    eff = lambda seeds, fams: statistics.mean(statistics.mean(L[s][d] for f in fams for d in fam[f]) for s in seeds)
    point = eff(SEEDS, keys)
    rng = random.Random(RNG)
    boots = sorted(eff([rng.choice(SEEDS) for _ in SEEDS], [rng.choice(keys) for _ in keys]) for _ in range(DRAWS))
    lo, hi = boots[int(0.025 * DRAWS)], boots[int(0.975 * DRAWS) - 1]
    return dict(ratio=math.exp(point), ci95=[math.exp(lo), math.exp(hi)],
                per_seed={s: math.exp(statistics.mean(L[s].values())) for s in SEEDS},
                designs_better={s: sum(v < 0 for v in L[s].values()) for s in SEEDS}, designs=len(designs))


def main():
    man = json.loads(base.MANIFEST.read_text())
    idx2d = {m["index"]: m["design"] for m in man}
    families = {m["design"]: m["family"] for m in man}
    designs = sorted(families)
    models = ["pretrained"] + [f"{a}_s{s}" for a in ARMS for s in SEEDS]
    hp, lg = {}, {}
    for m in models:
        hp[m], lg[m] = cluster_per_design(m, idx2d)
    res = dict(primary_metric="cluster hpwl_ratio (ChipDiffusion paper, Tables 3-4)", models={}, primary={}, secondary_lgdp={})
    for m in models:
        if hp[m]:
            res["models"][m] = dict(mean_hpwl_ratio=statistics.mean(hp[m].values()), mean_legality=statistics.mean(lg[m].values()),
                                    designs=len(hp[m]))
    pairs = [(a, "real_only") for a in ARMS if a != "real_only"] + [("elda", "synthetic"), ("elda", "extra_real")] + \
            [(a, "pretrained") for a in ARMS]
    for arm, ref in pairs:
        L = {}
        for s in SEEDS:
            a = hp.get(f"{arm}_s{s}", {}); b = hp.get("pretrained" if ref == "pretrained" else f"{ref}_s{s}", {})
            if set(designs) <= set(a) and set(designs) <= set(b):
                L[s] = {d: math.log(a[d] / b[d]) for d in designs}
        res["primary"][f"{arm}_vs_{ref}"] = contrast(L, families, designs) if len(L) == len(SEEDS) else None
    for arm, ref in pairs:
        res["secondary_lgdp"][f"{arm}_vs_{ref}"] = base.contrast(arm, ref, "lgdp", families, designs)
        res.setdefault("supplementary_gp", {})[f"{arm}_vs_{ref}"] = base.contrast(arm, ref, "gp", families, designs)
    (RUNS / "C_results_v2.json").write_text(json.dumps(res, indent=1))
    print("per model (mean over test designs): cluster hpwl_ratio, legality")
    for m, v in res["models"].items():
        print(f"  {m:16s} {v['mean_hpwl_ratio']:.4f}  {v['mean_legality']:.4f}  (n={v['designs']})")
    for title, key in (("PRIMARY cluster hpwl_ratio", "primary"), ("secondary lgdp final HPWL", "secondary_lgdp"),
                       ("supplementary gp", "supplementary_gp")):
        print(title + " (ratio vs reference; <1 = better; 95% CI families x seeds)")
        for k, v in res[key].items():
            if v is None:
                print(f"  {k:24s} incomplete"); continue
            ps = ", ".join(f"s{s} {r:.4f} ({v['designs_better'][s]}/{v['designs']})" for s, r in v["per_seed"].items())
            print(f"  {k:24s} {v['ratio']:.4f}  CI [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]  {ps}")


if __name__ == "__main__":
    main()
