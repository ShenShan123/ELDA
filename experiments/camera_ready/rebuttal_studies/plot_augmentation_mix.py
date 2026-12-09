"""Plot every mix-grid point; stars denote validation selection, not test minima."""
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/elda_rebuttal_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from audit_frozen import HERE


def main():
    root = HERE / "run_20261025"
    directory = root / "augmentation_mix_search"
    with (directory / "summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    with (root / "training/summary.csv").open() as handle:
        prior = list(csv.DictReader(handle))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True)
    colors = {"elda_stitch": "#2463a6", "frequency_stitch": "#d47727"}
    labels = {"elda_stitch": "ELDA", "frequency_stitch": "Frequency"}
    for ax, budget in zip(axes, (64, 256)):
        for group in colors:
            selected = sorted([r for r in rows if int(r["real_budget"]) == budget and r["group"] == group],
                              key=lambda r: int(r["augmentation_percent"]))
            ax.errorbar([int(r["augmentation_percent"]) for r in selected],
                        [float(r["MAE_ps_mean"]) for r in selected],
                        yerr=[float(r["MAE_ps_seed_SD"]) for r in selected],
                        color=colors[group], label=labels[group], marker="o", capsize=4)
            chosen = next(r for r in selected if r["selected_on_validation"] == "True")
            ax.scatter(int(chosen["augmentation_percent"]), float(chosen["MAE_ps_mean"]),
                       marker="*", s=185, color=colors[group], edgecolors="black", linewidths=.7, zorder=5)
        baseline = next(r for r in prior if r["model"] == "PinGNN" and r["group"] == "real_only"
                        and int(r["real_budget"]) == budget)
        ax.axhline(float(baseline["MAE_ns_mean"]) * 1000, color="#666666", linestyle="--", label="Real-only")
        ax.set_title(f"{budget} real training labels")
        ax.set_xlabel("Augmentation samples in each batch (%)")
        ax.set_xticks([25, 50, 75])
        ax.set_ylabel("Real test MAE (ps; lower is better)")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="black", marker="*", linestyle="None", markersize=10))
    names.append("Validation-selected ratio")
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.5, .08), ncol=4, frameon=False)
    fig.text(.5, .025, "Exploratory fixed-pool search; all 3 seeds retained. Error bars: seed SD, not confidence intervals.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .17, 1, 1))
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"augmentation_mix.{extension}", dpi=220)
    print(directory / "augmentation_mix.pdf")


if __name__ == "__main__":
    main()
