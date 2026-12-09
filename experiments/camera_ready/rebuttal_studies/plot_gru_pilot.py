"""Export pilot learning curves and the native-view comparison table."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audit_frozen import read, sha, write
from gru_endpoint_pilot import OUT


def plot():
    trace = read(OUT / "training_trace.json")
    results = read(OUT / "evaluation_results.json")
    rows = results["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    axes[0].plot([r["step"] for r in trace], [r["validation_NLL"] for r in trace], "o-", label="All tokens")
    axes[0].plot([r["step"] for r in trace], [r["content_token_NLL"] for r in trace], "s-", label="Content tokens")
    axes[0].set_xlabel("Training updates")
    axes[0].set_ylabel("Held-out token NLL (nats)")
    axes[0].set_title("GRU-SD validation learning curve")
    axes[0].legend()
    axes[0].grid(alpha=.2)
    values = [r["equal_n_degree_MMD2"] for r in rows]
    if all(v is not None for v in values):
        axes[1].bar(range(3), values, color=["#2378aa", "#bc8149", "#779966"])
        axes[1].set_xticks(range(3), [r["method"].replace("FrequencySampler", "Frequency").replace("GRU_SD", "GRU-SD") for r in rows])
        axes[1].set_ylabel("Fixed-kernel degree MMD² (lower is better)")
        axes[1].set_title(f"First {rows[0]['equal_completed_n']} completed outputs per method")
        axes[1].grid(axis="y", alpha=.2)
    else:
        axes[1].axis("off")
        axes[1].text(.5, .5, "No common completed-output sample\nDistribution comparison unavailable", ha="center", va="center")
    fig.text(.5, .01, "Pilot: 128 attempts each. GRU-SD uses one training seed and a smaller model/training budget; comparison is not capacity matched.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .045, 1, 1))
    fig.savefig(OUT / "gru_pilot.pdf", bbox_inches="tight")
    fig.savefig(OUT / "gru_pilot.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    body = [r"\begin{table}[t]", r"\centering", r"\small",
        r"\begin{tabular}{lrrrr}", r"\hline",
        r"Method & Native / 128 & Strict+Yosys / 128 & Degree MMD$^2$ & Equal-$n$ MMD$^2$ \\", r"\hline"]
    for row in rows:
        display = lambda v: "--" if v is None else f"{v:.4f}"
        name = row["method"].replace("FrequencySampler", "Frequency").replace("GRU_SD", "GRU-SD")
        body.append(f"{name} & {row['native_complete']} & {row['strict_yosys']} & {display(row['degree_MMD2'])} & {display(row['equal_n_degree_MMD2'])} " + r"\\")
    body += [r"\hline", r"\end{tabular}",
        r"\caption{Exploratory learned endpoint-complete baseline. All requested attempts are counted; no retry, repair, or replacement. Degree MMD$^2$ uses the same training-calibrated native kernel and reference population. Equal-$n$ takes the first common number of completed outputs in attempt order. GRU-SD has one training seed and a smaller model/data/training budget; archived ELDA/Frequency controls are not newly generated.}",
        r"\label{tab:gru_endpoint_pilot}", r"\end{table}"]
    tex = "\n".join(body) + "\n"
    assert tex.count(r"\begin{") == tex.count(r"\end{")
    (OUT / "learned_endpoint_comparison.tex").write_text(tex)
    write(OUT / "table_provenance.json", {"source_results_sha256": sha(OUT / "evaluation_results.json"),
          "source_trace_sha256": sha(OUT / "training_trace.json"), "table_sha256": sha(OUT / "learned_endpoint_comparison.tex"),
          "tex_environment_balance": True, "tex_compiled": False, "script_sha256": sha(Path(__file__))})


if __name__ == "__main__":
    plot()
