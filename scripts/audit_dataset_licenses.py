#!/usr/bin/env python3
"""Create an evidence-based redistribution audit for the ELDA family inventory.

This is an engineering provenance audit, not legal advice.  A permissive status
means that the frozen local source and a redistribution-capable license were
located; it does not waive attribution, notice, patent, or third-party duties.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path


CLEAR = "CLEAR_PERMISSIVE_WITH_NOTICE"
PROVIDER = "PUBLIC_REDISTRIBUTION_CONFIRMED_BY_PROVIDER"
COPYLEFT = "CONDITIONAL_COPYLEFT_REVIEW"
HOLD = "HOLD_PROVENANCE_OR_LICENSE"

# license_id, evidence status, redistribution conditions / unresolved reason
POLICY = {
    "FPU-IEEE-754": ("MIT", CLEAR, "Retain copyright and license notice."),
    "OPDB": ("FILE-LEVEL BSD-3-Clause/ISC", CLEAR, "Retain the exact RTL-file notices; audited families use Princeton BSD-3-Clause and PicoRV32 ISC/BSD notices."),
    "R8051": ("Apache-2.0", CLEAR, "Retain license and notices; observe Apache-2.0 patent and modification terms."),
    "Simple_I2C": ("GPL-3.0", COPYLEFT, "Redistribution requires GPL compliance and corresponding-source review."),
    "VLSI-Project-AXI-to-APB-Bridge": ("NO-LICENSE-FOUND", HOLD, "No redistribution license was found in the frozen repository."),
    "aes": ("BSD-2-Clause", CLEAR, "Retain copyright and license notice."),
    "biriscv": ("Apache-2.0", CLEAR, "Retain license and notices; observe Apache-2.0 terms."),
    "blake2s": ("BSD-2-Clause", CLEAR, "Retain copyright and license notice."),
    "chacha": ("BSD-2-Clause", CLEAR, "Retain copyright and license notice."),
    "cmac": ("BSD-2-Clause", CLEAR, "Retain copyright and license notice."),
    "core_dbg_bridge": ("LGPL-2.1", COPYLEFT, "Redistribution requires LGPL compliance and corresponding-source/linking review."),
    "core_soc": ("GPL-2.0", COPYLEFT, "Redistribution requires GPL compliance and corresponding-source review."),
    "core_uriscv": ("Apache-2.0", CLEAR, "Retain license and notices; observe Apache-2.0 terms."),
    "core_usb_cdc": ("LGPL-2.1", COPYLEFT, "Redistribution requires LGPL compliance and corresponding-source/linking review."),
    "core_usb_host": ("GPL-3.0", COPYLEFT, "Redistribution requires GPL compliance and corresponding-source review."),
    "darkriscv": ("BSD-3-Clause", CLEAR, "Retain copyright and license notice."),
    "existing_30pt_or_unresolved": (
        "PROVIDER-CONFIRMED",
        PROVIDER,
        "Public redistribution was explicitly confirmed by the dataset provider on 2026-09-08; unresolved upstream provenance must remain disclosed.",
    ),
    "hdl-benchmarks-min": ("MIXED/FILE-SPECIFIC", HOLD, "Aggregate benchmark bundle contains multiple suites with distinct terms; per-family source and license audit is required."),
    "kleine-riscv": ("BSD-2-Clause", CLEAR, "Retain copyright and license notice."),
    "oc-i2c": ("CUSTOM-PERMISSIVE-NOTICE", CLEAR, "Retain the OpenCores copyright notice and disclaimer in redistributed material."),
    "picorv32": ("ISC", HOLD, "License is permissive, but the local minimized copy lacks an immutable upstream revision; establish frozen provenance first."),
    "poly1305": ("BSD-2-Clause", CLEAR, "Retain copyright and license notice."),
    "prince": ("BSD-2-Clause", CLEAR, "Retain copyright and license notice."),
    "qspiflash": ("MIXED LGPL-3.0/GPL-3.0", COPYLEFT, "Exact used-file closure and GPL/LGPL corresponding-source obligations require review."),
    "sdspi": ("GPL-3.0", COPYLEFT, "Redistribution requires GPL compliance and corresponding-source review."),
    "serv": ("ISC", CLEAR, "Retain copyright and permission notice."),
    "sha1": ("BSD-2-Clause", CLEAR, "Retain copyright and license notice."),
    "sha256": ("BSD-2-Clause", CLEAR, "Retain copyright and license notice."),
    "spi-master": ("MIT", CLEAR, "Retain copyright and license notice."),
    "uart16550": ("LGPL-2.1", COPYLEFT, "Redistribution requires LGPL compliance and corresponding-source/linking review."),
    "ulixxe_usb_cdc": ("MIT", CLEAR, "Retain copyright and license notice."),
    "ultraembedded-cores": ("MIXED GPL/LGPL FILE-LEVEL", COPYLEFT, "Audit the exact RTL closure per family and satisfy the applicable copyleft terms."),
    "ultraembedded-riscv": ("BSD-3-Clause", CLEAR, "Retain copyright and license notice."),
    "usbcorev": ("MIT", CLEAR, "Retain copyright and license notice."),
    "verilog-axi": ("MIT", CLEAR, "Retain copyright and license notice."),
    "verilog-axis": ("MIT", CLEAR, "Retain copyright and license notice."),
    "verilog-ethernet": ("MIT", CLEAR, "Retain copyright and license notice."),
    "verilog-i2c": ("MIT", CLEAR, "Retain copyright and license notice."),
    "verilog-wishbone": ("MIT", CLEAR, "Retain copyright and license notice."),
    "verilog_spi": ("LGPL-2.1", COPYLEFT, "Redistribution requires LGPL compliance and corresponding-source/linking review."),
    "vtr-verilog-to-routing-min": ("MIXED/FILE-SPECIFIC", HOLD, "VTR states that benchmark files retain their individual terms; per-family evidence is required."),
    "wb2axip": ("Apache-2.0", CLEAR, "Retain license and notices; observe Apache-2.0 terms."),
    "wbscope": ("GPL-3.0", COPYLEFT, "Redistribution requires GPL compliance and corresponding-source review."),
    "wbuart32": ("GPL-3.0", COPYLEFT, "Redistribution requires GPL compliance and corresponding-source review."),
    "zipcpu": ("GPL-3.0", COPYLEFT, "Redistribution requires GPL compliance and corresponding-source review."),
}

FALLBACK_URL = {
    "hdl-benchmarks-min": "local minimized aggregate; upstream records required",
    "picorv32": "https://github.com/YosysHQ/picorv32",
    "vtr-verilog-to-routing-min": "https://github.com/verilog-to-routing/vtr-verilog-to-routing",
    "existing_30pt_or_unresolved": "",
}


def git_value(repo: Path, *args: str) -> str:
    if not (repo / ".git").exists():
        return ""
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except subprocess.CalledProcessError:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family-inventory", type=Path, required=True)
    ap.add_argument("--downloads-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.family_inventory.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bundles = sorted({r["Public source bundle/repo"] for r in rows})
    missing = sorted(set(bundles) - set(POLICY))
    if missing:
        raise SystemExit(f"Missing policy entries: {missing}")

    bundle_meta = {}
    for bundle in bundles:
        repo = args.downloads_root / bundle
        remote = git_value(repo, "remote", "get-url", "origin") or FALLBACK_URL.get(bundle, "")
        commit = git_value(repo, "rev-parse", "HEAD")
        license_id, status, requirements = POLICY[bundle]
        bundle_meta[bundle] = {
            "source_bundle": bundle,
            "source_url": remote,
            "frozen_commit": commit,
            "license_id": license_id,
            "evidence_status": status,
            "requirements_or_blocker": requirements,
        }

    family_fields = list(rows[0]) + [
        "Source URL", "Frozen commit", "License ID", "Redistribution evidence status",
        "Requirements or blocker",
    ]
    family_out = args.output_dir / "family_license_audit.csv"
    with family_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=family_fields)
        w.writeheader()
        for row in rows:
            m = bundle_meta[row["Public source bundle/repo"]]
            out = dict(row)
            out.update({
                "Source URL": m["source_url"],
                "Frozen commit": m["frozen_commit"],
                "License ID": m["license_id"],
                "Redistribution evidence status": m["evidence_status"],
                "Requirements or blocker": m["requirements_or_blocker"],
            })
            w.writerow(out)

    grouped = defaultdict(lambda: {"families": 0, "design_ids": 0, "subcircuits": 0})
    totals = defaultdict(lambda: {"families": 0, "design_ids": 0, "subcircuits": 0})
    for row in rows:
        b = row["Public source bundle/repo"]
        n_designs = len([x for x in row["Design IDs"].split(";") if x])
        n_sub = int(row["Gate-level subcircuits"])
        grouped[b]["families"] += 1
        grouped[b]["design_ids"] += n_designs
        grouped[b]["subcircuits"] += n_sub
        status = bundle_meta[b]["evidence_status"]
        totals[status]["families"] += 1
        totals[status]["design_ids"] += n_designs
        totals[status]["subcircuits"] += n_sub

    bundle_fields = [
        "source_bundle", "families", "design_ids", "gate_level_subcircuits",
        "source_url", "frozen_commit", "license_id", "evidence_status",
        "requirements_or_blocker",
    ]
    with (args.output_dir / "source_bundle_license_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=bundle_fields)
        w.writeheader()
        for b in bundles:
            w.writerow({
                **bundle_meta[b],
                "families": grouped[b]["families"],
                "design_ids": grouped[b]["design_ids"],
                "gate_level_subcircuits": grouped[b]["subcircuits"],
            })

    summary = {
        "scope": {"families": len(rows), "source_bundles": len(bundles)},
        "status_totals": dict(totals),
        "interpretation": {
            CLEAR: "Source/revision and permissive redistribution evidence located; notices and license conditions still apply.",
            PROVIDER: "The dataset provider explicitly confirmed public redistribution; this records authorization, not an inferred upstream license.",
            COPYLEFT: "Do not publish until exact used-file closure and copyleft compliance are reviewed.",
            HOLD: "Do not redistribute; provenance or license evidence is incomplete.",
        },
        "not_legal_advice": True,
    }
    (args.output_dir / "license_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    total_sub = sum(x["subcircuits"] for x in totals.values())
    lines = [
        "# ELDA upstream-family redistribution evidence audit", "",
        "This is a reproducible provenance and license-evidence audit, not legal advice.",
        "A `CLEAR_PERMISSIVE_WITH_NOTICE` row still requires preservation of the applicable notices.",
        "Copyleft rows require compliance review; `HOLD` rows must not be redistributed.", "",
        "| Evidence status | Families | Design IDs | Gate-level subcircuits | Share |",
        "|---|---:|---:|---:|---:|",
    ]
    for status in (CLEAR, PROVIDER, COPYLEFT, HOLD):
        x = totals[status]
        lines.append(f"| `{status}` | {x['families']} | {x['design_ids']} | {x['subcircuits']:,} | {x['subcircuits']/total_sub:.2%} |")
    lines += ["", f"Total audited: {len(rows)} families and {total_sub:,} gate-level subcircuits.", "",
              "The full corpus is therefore **not cleared for unrestricted public redistribution**.",
              "See `family_license_audit.csv` for all 520 decisions and `source_bundle_license_audit.csv` for source-level evidence.", ""]
    (args.output_dir / "LICENSE_AUDIT_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
