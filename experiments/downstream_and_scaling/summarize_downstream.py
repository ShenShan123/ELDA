"""Complete, paired family-cluster statistics; no seed or subgroup selection."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_frozen import HERE, read, sha, write
from build_downstream import load_jsonl


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE / "run_20261025")
    p.add_argument("--bootstrap", type=int, default=5000)
    args = p.parse_args()
    out = args.root / "training"
    raw = read(out / "results.json")
    groups = defaultdict(list)
    for row in raw:
        groups[(row["real_budget"], row["group"], row["model"])].append(row)
    summary = []
    for (budget, group, model), rows in sorted(groups.items()):
        a = np.asarray([r["MAE_ns"] for r in rows])
        summary.append({"real_budget": budget, "group": group, "model": model, "seeds": len(rows),
                        "MAE_ns_mean": float(a.mean()), "MAE_ns_seed_std": float(a.std(ddof=1)) if len(a) > 1 else 0.,
                        "family_macro_MAE_ns_mean": float(np.mean([r["family_macro_MAE_ns"] for r in rows])),
                        "Spearman_mean": float(np.mean([r["Spearman"] for r in rows])),
                        "R2_mean": float(np.mean([r["R2"] for r in rows])),
                        "training_seconds_total": sum(r["training_seconds"] or 0 for r in rows)})
    write_csv(out / "summary.csv", summary)
    predictions = list(csv.DictReader((out / "test_predictions.csv").open()))
    errors, families, ids = defaultdict(dict), {}, set()
    for row in predictions:
        if row["model"] != "PinGNN":
            continue
        key = (int(row["real_budget"]), row["group"], row["id"])
        errors[key][int(row["seed"])] = abs(float(row["prediction_ns"]) - float(row["y_ns"]))
        families[row["id"]] = row["family"]
        ids.add(row["id"])
    ids = sorted(ids)
    family_names = sorted(set(families.values()))
    family_index = [np.asarray([i for i, sid in enumerate(ids) if families[sid] == fam]) for fam in family_names]
    rng = np.random.default_rng(20261025)
    bootstrap_families = rng.integers(0, len(family_names), size=(args.bootstrap, len(family_names)))
    comparisons = []
    for budget in sorted({r["real_budget"] for r in raw}):
        ours = np.asarray([np.mean(list(errors[(budget, "elda_stitch", sid)].values())) for sid in ids])
        for control in ("real_only", "real_stitch", "frequency_stitch", "extra_real"):
            other = np.asarray([np.mean(list(errors[(budget, control, sid)].values())) for sid in ids])
            delta = other - ours
            sums = np.asarray([delta[ix].sum() for ix in family_index])
            counts = np.asarray([len(ix) for ix in family_index])
            boot = sums[bootstrap_families].sum(1) / counts[bootstrap_families].sum(1)
            lo, hi = np.quantile(boot, [.025, .975])
            comparisons.append({"real_budget": budget, "control": control, "positive_favors_ELDA": True,
                "control_MAE_ns": float(other.mean()), "ELDA_MAE_ns": float(ours.mean()),
                "MAE_reduction_ns": float(delta.mean()), "MAE_reduction_percent": float(100 * delta.mean() / other.mean()),
                "paired_family_CI95_low_ns": float(lo), "paired_family_CI95_high_ns": float(hi),
                "test_families": len(family_names), "test_samples": len(ids), "bootstrap_replicates": args.bootstrap})
    write_csv(out / "paired_comparisons.csv", comparisons)
    write(out / "paired_comparisons.json", {"comparisons": comparisons,
          "scope": "Cluster bootstrap over held-out families, conditional on the fixed candidate pool and three predictor seeds. Not adjusted for multiple secondary comparisons."})
    data = load_jsonl(args.root / "dataset/dataset.jsonl")
    distribution = []
    usage = {}
    for source_split in sorted({(r["source"], r["split"]) for r in data}):
        rows = [r for r in data if (r["source"], r["split"]) == source_split]
        source, split = source_split
        component_use = Counter()
        component_families = set()
        for row in rows:
            recipe = read(row["recipe"])
            for component in recipe["components"]:
                component_use[component["sha256"]] += 1
                if component.get("family"):
                    component_families.add(component["family"])
        usage[source + ":" + split] = {"unique_component_files": len(component_use), "component_uses": sum(component_use.values()),
              "maximum_component_reuse": max(component_use.values()), "component_family_n": len(component_families),
              "unique_feature_graph_fingerprints": len({r["graph"]["structure_fingerprint"] for r in rows})}
        distribution.append({"source": source, "split": split, "n": len(rows),
            "cells_mean": float(np.mean([r["graph"]["globals"][0] for r in rows])),
            "cells_min": min(r["graph"]["globals"][0] for r in rows), "cells_max": max(r["graph"]["globals"][0] for r in rows),
            "depth_mean": float(np.mean([r["graph"]["globals"][4] for r in rows])),
            "PI_mean": float(np.mean([r["graph"]["globals"][2] for r in rows])),
            "PO_mean": float(np.mean([r["graph"]["globals"][3] for r in rows])),
            "arrival_ns_mean": float(np.mean([r["max_arrival_ns"] for r in rows])),
            "cross_stage_critical_fraction": float(np.mean([r.get("critical_path_stages", 0) > 1 for r in rows]))})
    write_csv(out / "data_distributions.csv", distribution)
    write(out / "component_reuse_audit.json", usage)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["real_only", "real_stitch", "frequency_stitch", "elda_stitch", "extra_real"]
    labels = ["Real only", "+ Real stitch", "+ Frequency", "+ ELDA", "+ Extra real"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, budget in zip(axes, (64, 256)):
        vals = {r["group"]: r for r in summary if r["model"] == "PinGNN" and r["real_budget"] == budget}
        ax.bar(np.arange(5), [1000 * vals[g]["MAE_ns_mean"] for g in order],
               yerr=[1000 * vals[g]["MAE_ns_seed_std"] for g in order], capsize=3,
               color=["#89949f", "#89949f", "#89949f", "#2878b5", "#669a81"])
        ax.set_xticks(np.arange(5), labels, rotation=30, ha="right")
        ax.set_title(f"{budget} real training labels")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Real held-out test MAE (ps), lower is better")
    fig.suptitle("Fixed predictor and training updates; 256 added samples per augmentation arm")
    fig.text(.5, .01, "Mean of 3 predictor seeds; error bars: seed SD. Paired family bootstrap intervals are reported separately.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .94))
    fig.savefig(out / "downstream_mae.png", dpi=200)
    fig.savefig(out / "downstream_mae.pdf")
    plt.close(fig)
    print(json.dumps({"summary": summary, "paired": comparisons}, indent=2))


if __name__ == "__main__":
    main()
