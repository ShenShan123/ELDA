"""Describe archived ELDA generation timings; no new profiling or generation."""
import csv
import json
import statistics
from pathlib import Path

from audit_frozen import HERE, sha, write


def main():
    ledger = HERE.parents[2] / "ELDA_HF/artifacts/attempts/ELDA/attempts.csv"
    # HERE is ELDA/experiments/downstream_and_scaling; its third parent is the workspace.
    assert ledger.exists(), ledger
    with ledger.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1024 and {int(r["attempt"]) for r in rows} == set(range(1024))
    assert all(r["strict_pass"] == "True" for r in rows)
    summaries = []
    for low, high in ((0, 63), (64, 79), (80, 95), (96, 111), (112, 999)):
        subset = [r for r in rows if low <= int(r["cell_count"]) <= high]
        times = [float(r["generation_seconds"]) for r in subset]
        summaries.append({
            "cell_count_bin": f"{low}-{high}" if high < 999 else f">={low}",
            "attempts": len(subset),
            "cell_count_min": min(int(r["cell_count"]) for r in subset),
            "cell_count_max": max(int(r["cell_count"]) for r in subset),
            "sequence_length_median": statistics.median(int(r["sequence_length"]) for r in subset),
            "generation_seconds_median": statistics.median(times),
            "generation_seconds_mean": statistics.mean(times),
            "generation_seconds_min": min(times), "generation_seconds_max": max(times),
        })
    elapsed = [float(r["generation_seconds"]) for r in rows]
    report = {
        "scope": "Descriptive archived one-shot generation timings, not a controlled CSM-overhead or memory benchmark; no new generator run",
        "ledger": str(ledger), "ledger_sha256": sha(ledger), "attempts": len(rows),
        "generation_seconds_total": sum(elapsed), "generation_hours_total": sum(elapsed) / 3600,
        "generation_seconds_median": statistics.median(elapsed),
        "generation_seconds_mean": statistics.mean(elapsed),
        "generation_seconds_max": max(elapsed),
        "peak_memory_available_in_ledger": any("memory" in k.lower() for k in rows[0]),
        "limitations": "Different sequence contents and lengths, no repeated timing trials or component-level timing attribution, no peak memory. These bins describe only observed sizes; they do not establish scaling to full designs.",
        "size_bins": summaries,
    }
    out = HERE / "run_20261025/frozen_timing"
    out.mkdir(exist_ok=True)
    write(out / "summary.json", report)
    with (out / "size_bins.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
