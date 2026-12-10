"""Render revised graph-view panels and one grouped manuscript table."""
from audit_frozen import HERE, read, write_csv


def main():
    out = HERE / "run_20261025/evaluation_corrections"
    report = read(out / "corrected_metrics.json")
    for panel in ("raw_graph_panel", "native_object_panel"):
        native = panel == "native_object_panel"
        table = report[panel]
        keys = ["degree_MMD2_fixed_train_sigma", "refmean_component_count_W1",
                "component_fraction_C_over_N_W1", "lcc_ratio_W1", "fanout_TV"]
        minima = {key: min(r[key] for r in table) for key in keys}
        columns = "lrr" + "r" * 5 if native else "lr" + "r" * 5
        header = r"Method & Object $n$ & Strict/Yosys $n$" if native else r"Method & Graph $n$"
        header += r" & Degree MMD$^2$ & $d_{\rm count}$ & $d_{\rm fraction}$ & LCC W1 & Fanout TV \\"
        lines = [r"\begin{table*}[t]", r"\centering", r"\small", "\\begin{tabular}{" + columns + "}", r"\hline", header, r"\hline"]
        for row in table:
            name = row["method"].replace("_", r"\_")
            values = [name, str(row["distribution_n"])]
            if native:
                values.append(str(row["strict_yosys_n"]))
            for key in keys:
                number = f"{row[key]:.6f}"
                values.append(r"\textbf{" + number + "}" if row[key] == minima[key] else number)
            lines.append(" & ".join(values) + r" \\")
        lines += [r"\hline", r"\end{tabular}"]
        if native:
            caption = ("Native Source--Demand fidelity against 11,390 native reference objects. All methods use the same training-calibrated degree kernel; distances condition on complete objects out of 1,024 attempts. Fanout TV counts explicit internal demands. The two-object unconstrained row is descriptive only. Component-count and component-fraction distances are distinct metrics; lower is better. No cross-panel ranking is intended.")
        else:
            caption = ("Raw cell/net graph fidelity against 11,390 raw reference objects. All methods use the same training-calibrated degree kernel. Graph n is the evaluable-artifact count out of 1,024 attempts, not endpoint-native validity. Fanout TV is an incidence proxy. Component-count and component-fraction distances are distinct metrics; lower is better. No cross-panel ranking is intended.")
        lines += [r"\caption{" + caption + "}", r"\label{tab:corrected-" + panel.replace("_", "-") + "}", r"\end{table*}"]
        (out / f"{panel}.tex").write_text("\n".join(lines) + "\n")
        print(out / f"{panel}.tex")

    # One table with two labeled groups; preserve the exact computed values.
    combined = []
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrrrr}", r"\hline",
             r"View & Method & $n$/1024 & Degree MMD$^2$ & $d_{\rm count}$ & $d_{\rm fraction}$ & LCC W1 & Fanout TV \\", r"\hline"]
    markdown = ["| View | Method | n / 1024 | Degree MMD² | Ref-mean component-count W1 | W1(C/N) | LCC W1 | Fanout TV |",
                "|---|---|---:|---:|---:|---:|---:|---:|"]
    for index, panel in enumerate(("raw_graph_panel", "native_object_panel")):
        view = "Raw cell/net" if index == 0 else "Source--Demand"
        table = report[panel]
        minima = {key: min(r[key] for r in table) for key in keys}
        if index:
            lines.append(r"\hline")
        for row_index, row in enumerate(table):
            combined.append(dict(row))
            values = [view if row_index == 0 else "", row["method"].replace("_", r"\_"), str(row["distribution_n"])]
            for key in keys:
                value = f"{row[key]:.6f}"
                values.append(r"\textbf{" + value + "}" if row[key] == minima[key] else value)
            lines.append(" & ".join(values) + r" \\")
            markdown.append("| " + " | ".join([view, row["method"], f"{row['distribution_n']} / 1024"] + [f"{row[key]:.6f}" for key in keys]) + " |")
    lines += [r"\hline", r"\end{tabular}",
              r"\caption{Structural fidelity grouped by graph view, following the appendix evaluation protocol. All methods within each view share one Gaussian kernel fixed from 256 training objects. Bold denotes the lowest distance within a group. $n$ counts evaluable graph artifacts (raw) or complete native objects (Source--Demand); all methods have 1,024 attempts. Fanout TV is an incidence proxy for raw graphs and an exact internal-demand statistic for native objects. The two-object unconstrained row is descriptive only.}",
              r"\label{tab:corrected-grouped-graph-quality}", r"\end{table*}"]
    (out / "combined_graph_quality.tex").write_text("\n".join(lines) + "\n")
    (out / "combined_graph_quality.md").write_text("\n".join(markdown) + "\n")
    write_csv(out / "combined_graph_quality.csv", combined)
    print(out / "combined_graph_quality.tex")


if __name__ == "__main__":
    main()
