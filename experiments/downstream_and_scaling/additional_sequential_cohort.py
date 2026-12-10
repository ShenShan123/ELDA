"""Export a fixed fresh partition cohort for the wirelength follow-up.

Reuses the strict exporter/real sampler, excluding every previous real partition,
known benchmark-name aliases across generator train/holdout, and fingerprints of
all prior real/generated circuits. This is a new partition cohort in existing
held-out families, not an independent new source-family benchmark.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

import sequential_downstream as seq
from audit_frozen import HERE, HF, read, sha, write
from build_downstream import load_jsonl, load_specs

PARENT = HERE / "run_20261103_sequential_wirelength_followup"
OUT = PARENT / "additional_cohort"


def canonical_family(family):
    return re.sub(r"^hdl_benchmarks_min_iscas89_verilog_", "iscas89_", family)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "rows.jsonl").exists(), "Cohort already exported"
    original_data = seq.DATA
    prior = load_jsonl(seq.OUT / "dataset.jsonl")
    followup = load_jsonl(PARENT / "dataset.jsonl")
    blocked_fp = {r["graph"]["structure_fingerprint"] for r in [*prior, *followup]}
    used_stems = {Path(r["source_graph"]).stem for r in prior if r.get("source_graph")}
    # Include provenance of previous combinational evaluations too.
    for r in load_jsonl(HERE / "run_20261030_unstitched/dataset.jsonl"):
        if r["source"] != "real":
            continue
        blocked_fp.add(r["graph"]["structure_fingerprint"])
        for component in read(r["recipe"])["components"]:
            if component.get("source_graph"):
                used_stems.add(Path(component["source_graph"]).stem)
    inventory = list(csv.DictReader((HF / "manifests/design_inventory.csv").open()))
    by_design = {r["Design ID"]: r for r in inventory}
    train_canonical = {canonical_family(r["Base family"]) for r in inventory if r["Split"] == "train"}
    paths, exclusions = [], []
    for path in (original_data / "test_source_clean.txt").read_text().splitlines():
        p = Path(path)
        design = p.stem.rsplit("__p", 1)[0]
        row = by_design.get(design)
        reason = ("previous_partition" if p.stem in used_stems else
                  "unresolved_design" if row is None else
                  "benchmark_alias_to_training" if canonical_family(row["Base family"]) in train_canonical else None)
        if reason:
            exclusions.append({"path": path, "reason": reason})
        else:
            paths.append(path)
    protocol = {
        "study": "Fresh sequential partition cohort, wirelength only", "planned": 192,
        "selection": "Existing deterministic family-round-robin real sampler; at most16/family, seed20261102; first192 eligible unused strict exports, without clock-source restriction. No physical label used for eligibility.",
        "exclusions": "Prior source partition stems across sequential/combinational studies; same named ISCAS89 aliases as generator training; prior circuit fingerprints; source checkpoint-lineage cross-split duplicate audit.",
        "evaluation": "Evaluate all eight previously frozen follow-up regimes and their validation-selected checkpoints; this cohort is never used to select checkpoints, mixing ratios or pools.",
        "scope": "New physical-label/partition cohort drawn from existing held-out families, not a new-family external confirmation; alias screening by names is conservative, not functional-equivalence proof.",
        "prior_observations": "Prior original test outcomes and all-generated-pool coverage observed; no fresh-cohort placement labels observed.",
        "sources_sha256": {str(p): sha(p) for p in [Path(__file__), Path(seq.__file__), PARENT / "frozen_protocol.json", original_data / "test_source_clean.txt", HF / "manifests/design_inventory.csv"]},
    }
    write(OUT / "frozen_protocol.json", protocol)
    write(OUT / "source_exclusions.json", exclusions)
    inputs = OUT / "input_lists"
    inputs.mkdir(exist_ok=True)
    (inputs / "test_source_clean.txt").write_text("\n".join(paths) + "\n")
    for name in ("mapping_v61.txt", "meta.pt"):
        shutil.copy2(original_data / name, inputs / name)
    seen = set(blocked_fp)

    def make_row(rid, source, split, family, text, specs, folder):
        _, body, ins, outs, cells = seq.parse_module(text, specs)
        graph = seq.graph_features(ins, outs, cells, specs)
        fp = graph["structure_fingerprint"]
        if fp in seen:
            raise ValueError("prior_or_current_fingerprint")
        seen.add(fp)
        rid = rid.replace("real_test_", "fresh_test_")
        folder = OUT / "netlists" / rid
        folder.mkdir(parents=True, exist_ok=True)
        seq.write_wrapped(body, ins, outs, folder / "design.v")
        return {"id": rid, "source": "real", "split": "test", "family": family,
                "netlist": str((folder / "design.v").resolve()), "graph": graph,
                "registers": sum(t in seq.CLOCK_PINS for t in graph["cell_types"])}

    # Reuse the exact strict serializer, provenance audit and family sampler.
    seq.OUT, seq.DATA, seq.make_row = OUT, inputs, make_row
    seq.COUNTS_PER_SPLIT = {"test": 192}
    write(OUT / "STATUS.json", {"stage": "exporting", "eligible_source_paths": len(paths)})
    rows, attempts = seq.build_real("test", load_specs())
    with (OUT / "rows.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    write(OUT / "construction_audit.json", {"attempts": attempts, "rows": len(rows), "families": len({r["family"] for r in rows}), "original_source_list_sha256": sha(original_data / "test_source_clean.txt")})
    assert len(rows) == 192, "Source exhausted: report incomplete cohort, do not silently shrink"
    write(OUT / "STATUS.json", {"stage": "exported", "rows": len(rows), "families": len({r["family"] for r in rows})})
    print(json.dumps({"rows": len(rows), "attempts": attempts}), flush=True)


if __name__ == "__main__":
    main()
