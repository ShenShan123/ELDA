#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
import time
import glob
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/eda_synthesis_baselines")
DATA = Path("/path/to/elda_data")
OUT = ROOT / "reports/final_baseline/appendix_dataset_split_inventory_20260726"
FAMILY_AUDIT = OUT / "table_A3_base_family_function_audit_520.csv"
SCALE_REPORT = DATA / "expanded_raw_graph_scale_report_synth_variants_2026-04-13.csv"
YOSYS = Path("/opt/OpenROAD/oss-cad-suite/bin/yosys")
SLANG_PLUGIN = Path("/opt/OpenROAD/oss-cad-suite/share/yosys/plugins/slang.so")

EXPECTED_FAMILIES = 520
CATEGORY_ORDER = [
    "Processor and SoC",
    "Hardware accelerator",
    "Cryptography",
    "DSP and multimedia",
    "Memory subsystem",
    "Interconnect and bus",
    "Communication and I/O",
    "Arithmetic datapath",
    "Control and miscellaneous",
]
META_ROOTS = [
    DATA / "external_benchmarks_nangate45_expand",
    DATA / "external_benchmarks_nangate45_expand_area",
    DATA / "orfs_nangate45_expand",
    DATA / "orfs_nangate45_expand_area",
]
ORFS_FLOW = Path("/path/to/openroad/OpenROAD-flow-scripts/flow")
ORFS_DESIGN_HOME = ORFS_FLOW / "designs"
HDL_BENCH = Path("/path/to/third_party_rtl/hdl-benchmarks-min/iwls05/opencores/rtl")
FROZEN_LEGACY_RTL = OUT / "premap_rtl_cell_audit_sources"
LEGACY_SOURCE_SPECS = {
    "aes_xcrypt": (FROZEN_LEGACY_RTL / "aes_xcrypt", "aes128_core"),
    "aes_secworks-": (Path("/path/to/third_party_rtl/secworks_aes/src/rtl"), "aes_core"),
    "des": (HDL_BENCH / "des/area_opt", "des"),
    "fifo": (ORFS_DESIGN_HOME / "src/fifo", "fifo"),
    "fir": (FROZEN_LEGACY_RTL / "fir", "FIR_filter"),
    "i2c_verilog": (HDL_BENCH / "i2c", "i2c_master_top"),
    "mem_ctrl": (HDL_BENCH / "mem_ctrl", "mc_top"),
    "pci-": (HDL_BENCH / "pci", "pci_bridge32"),
    "riscv32i": (ORFS_DESIGN_HOME / "src/riscv32i", "riscv_top"),
    "sha256": (Path("/path/to/third_party_rtl/sha256/src/rtl"), "sha256"),
    "simple_spi_top": (HDL_BENCH / "simple_spi", "simple_spi_top"),
    "spi_top": (HDL_BENCH / "spi", "spi_top"),
    "ss_pcm": (HDL_BENCH / "ss_pcm", "pcm_slv_top"),
    "tv80": (HDL_BENCH / "tv80", "tv80_core"),
    "usbf_top": (HDL_BENCH / "usb_funct", "usbf_top"),
    "vga_enh_top": (HDL_BENCH / "vga_lcd", "vga_enh_top"),
    "wb_conmax": (HDL_BENCH / "wb_conmax", "wb_conmax_top"),
    "wb_dma_top": (HDL_BENCH / "wb_dma", "wb_dma_top"),
}
PASS_SEQUENCE = [
    "hierarchy -check -top <top>",
    "synth -top <top> -flatten -run :fine -extra-map <ORFS lcu_kogge_stone.v>",
    "synth -top <top> -flatten -run fine: -extra-map <ORFS lcu_kogge_stone.v>",
    "chformal -remove",
    "delete t:$print",
    "opt -purge",
    "delete t:$scopeinfo",
    "opt_clean -purge",
    "stat -json",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_design(row: dict[str, str]) -> str:
    ids = [item.strip() for item in row["Design IDs"].split(";") if item.strip()]
    base = row["Base family"]
    if base in ids:
        return base
    non_area = [item for item in ids if "__area" not in item]
    return sorted(non_area or ids)[0]


def find_meta(design: str) -> Path | None:
    return next(
        (root / design / "design_meta.json" for root in META_ROOTS if (root / design / "design_meta.json").exists()),
        None,
    )


def find_orfs_config(design: str, scale_source_path: str = "") -> Path | None:
    for item in scale_source_path.split(";"):
        source = Path(item.strip())
        if item.strip() and source.suffix == ".mk" and source.is_file():
            return source.resolve()
    candidates = [
        ORFS_DESIGN_HOME / "nangate45" / design / "config.mk",
        ORFS_DESIGN_HOME / "nangate45" / design / "config" / "config.mk",
    ]
    return next((path for path in candidates if path.exists()), None)


def expand_make_variable(config: Path, variable: str) -> str:
    rule = f'print:;@printf "%s\\n" "$({variable})"'
    completed = subprocess.run(
        [
            "make",
            "-s",
            "-f",
            str(config),
            f"--eval={rule}",
            "print",
            f"DESIGN_HOME={ORFS_DESIGN_HOME}",
            "PLATFORM=nangate45",
            f"PLATFORM_DIR={ORFS_FLOW / 'platforms/nangate45'}",
            f"DESIGN_DIR={config.parent}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def meta_from_orfs_config(config: Path) -> dict[str, Any]:
    top = expand_make_variable(config, "DESIGN_NAME")
    raw_files = shlex.split(expand_make_variable(config, "VERILOG_FILES"))
    rtl_files: list[str] = []
    for raw in raw_files:
        matches = sorted(glob.glob(raw)) if any(char in raw for char in "*?[") else [raw]
        rtl_files.extend(str(Path(path).resolve()) for path in matches if Path(path).is_file())
    if not top or not rtl_files:
        raise RuntimeError(f"cannot expand ORFS config {config}")
    frontend = expand_make_variable(config, "SYNTH_HDL_FRONTEND") or None
    include_dirs = [
        str(Path(path).resolve())
        for path in shlex.split(expand_make_variable(config, "VERILOG_INCLUDE_DIRS"))
        if Path(path).is_dir()
    ]
    liberty_files = [
        path
        for pattern in shlex.split(expand_make_variable(config, "ADDITIONAL_LIBS"))
        for path in sorted(glob.glob(pattern))
        if Path(path).is_file()
    ]
    raw_params = shlex.split(expand_make_variable(config, "VERILOG_TOP_PARAMS"))
    top_parameters = dict(zip(raw_params[0::2], raw_params[1::2]))
    return {
        "top": top,
        "rtl_files": rtl_files,
        "design_config": str(config),
        "synth_frontend": frontend,
        "top_parameters": top_parameters,
        "extra_include_dirs": include_dirs,
        "liberty_files": liberty_files,
        "orfs_config_fallback": True,
    }


def meta_from_legacy_source(design: str) -> dict[str, Any] | None:
    spec = LEGACY_SOURCE_SPECS.get(design)
    if spec is None:
        return None
    source_dir, top = spec
    rtl_files = sorted(source_dir.glob("*.v")) + sorted(source_dir.glob("*.sv"))
    if not rtl_files:
        raise RuntimeError(f"empty recovered legacy source bundle: {source_dir}")
    return {
        "design": design,
        "top": top,
        "rtl_files": [str(path.resolve()) for path in rtl_files],
        "design_config": "",
        "synth_frontend": None,
        "top_parameters": {},
        "extra_include_dirs": [str(source_dir.resolve())],
        "legacy_source_recovery": True,
    }


def resolve_rtl_path(raw: str) -> Path:
    path = Path(raw)
    if path.exists():
        return path.resolve()
    replacements = [
        (
            "/path/to/workspace/vtr-verilog-to-routing-min/",
            "/path/to/third_party_rtl/vtr-verilog-to-routing-min/",
        ),
        (
            "/path/to/workspace/hdl-benchmarks-min/",
            "/path/to/third_party_rtl/hdl-benchmarks-min/",
        ),
    ]
    for old, new in replacements:
        candidate = Path(raw.replace(old, new))
        if candidate.exists():
            return candidate.resolve()
    matches = sorted(Path("/path/to/third_party_rtl").rglob(path.name))
    if len(matches) == 1:
        return matches[0].resolve()
    raise FileNotFoundError(raw)


def parse_absolute_include_dirs(
    config: Path | None,
    rtl_files: list[Path],
    extra_dirs: list[str] | None = None,
) -> list[Path]:
    include_dirs = {path.parent for path in rtl_files}
    include_dirs.update(
        Path(path).resolve() for path in (extra_dirs or []) if Path(path).is_dir()
    )
    if config and config.exists():
        text = config.read_text(encoding="utf-8", errors="ignore")
        match = re.search(
            r"(?ms)^export\s+VERILOG_INCLUDE_DIRS\s*=\s*(.*?)(?=\n(?:export\s+)?[A-Za-z_][A-Za-z0-9_]*\s*=|\Z)",
            text,
        )
        if match:
            value = match.group(1).replace("\\\n", " ")
            for token in shlex.split(value):
                if "$" not in token and Path(token).is_dir():
                    include_dirs.add(Path(token).resolve())
    return sorted(include_dirs)


def build_yosys_script(meta: dict[str, Any], stat_path: Path) -> tuple[str, list[Path]]:
    rtl_files = [resolve_rtl_path(item) for item in meta["rtl_files"]]
    config = Path(meta["design_config"]) if meta.get("design_config") else None
    include_dirs = parse_absolute_include_dirs(
        config, rtl_files, meta.get("extra_include_dirs")
    )
    frontend = meta.get("synth_frontend")
    if not frontend and any(path.suffix.lower() == ".sv" for path in rtl_files):
        frontend = "slang"

    include_args = " ".join(f"-I{shlex.quote(str(path))}" for path in include_dirs)
    file_args = " ".join(shlex.quote(str(path)) for path in rtl_files)
    parameter_args = " ".join(
        f"-G {key}={value}"
        for key, value in sorted((meta.get("top_parameters") or {}).items())
    )
    if frontend == "slang":
        read_command = (
            f"read_slang --top {meta['top']} --ignore-assertions -D SYNTHESIS "
            f"{parameter_args} "
            f"{include_args} {file_args}"
        )
    else:
        read_command = f"read_verilog -defer -sv {include_args} {file_args}"

    commands = []
    if meta.get("orfs_config_fallback"):
        clkgate = ORFS_FLOW / "platforms/nangate45/cells_clkgate.v"
        commands.append(f"read_verilog -lib {clkgate}")
        for liberty in meta.get("liberty_files", []):
            commands.append(f"read_liberty -lib {liberty}")
    commands.append(read_command)
    if frontend != "slang":
        for key, value in sorted((meta.get("top_parameters") or {}).items()):
            commands.append(f"chparam -set {key} {value} {meta['top']}")
    commands.extend(
        [
            f"hierarchy -check -top {meta['top']}",
            f"synth -top {meta['top']} -flatten -run :fine "
            f"-extra-map {ORFS_FLOW / 'platforms/common/lcu_kogge_stone.v'}",
            f"synth -top {meta['top']} -flatten -run fine: "
            f"-extra-map {ORFS_FLOW / 'platforms/common/lcu_kogge_stone.v'}",
            "chformal -remove",
            "delete t:$print",
            "opt -purge",
            "delete t:$scopeinfo",
            "opt_clean -purge",
            f"tee -o {shlex.quote(str(stat_path))} stat -json",
        ]
    )
    return "; ".join(commands), rtl_files


def run_one(task: dict[str, Any], result_dir: Path, timeout: int) -> dict[str, Any]:
    started = time.monotonic()
    design = task["canonical_design"]
    meta_path = find_meta(design)
    config_path = find_orfs_config(design, task.get("scale_source_path", ""))
    legacy_meta = meta_from_legacy_source(design)
    base_result = {
        **task,
        "status": "unresolved",
        "pre_mapping_rtl_cells": None,
        "top": task.get("top", ""),
        "meta_path": str(meta_path) if meta_path else "",
        "config_path": str(config_path) if config_path else "",
    }
    if meta_path is None and config_path is None and legacy_meta is None:
        base_result["reason"] = "no_frozen_design_meta"
        return base_result

    if meta_path:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    elif config_path:
        meta = meta_from_orfs_config(config_path)
    else:
        meta = legacy_meta
    stat_path = result_dir / f"{design}.stat.json"
    log_path = result_dir / f"{design}.log"
    script_path = result_dir / f"{design}.ys"
    try:
        script, rtl_files = build_yosys_script(meta, stat_path)
        script_path.write_text(script + "\n", encoding="utf-8")
        if stat_path.exists():
            stats = json.loads(stat_path.read_text(encoding="utf-8"))
            design_stats = stats["design"]
            return {
                **base_result,
                "status": "success",
                "reason": "cached_stat",
                "pre_mapping_rtl_cells": int(design_stats["num_cells"]),
                "elapsed_seconds": time.monotonic() - started,
                "top": meta["top"],
                "rtl_file_count": len(rtl_files),
                "rtl_sha256": hashlib.sha256(
                    "".join(sha256(path) for path in rtl_files).encode("ascii")
                ).hexdigest(),
                "cell_type_histogram": design_stats["num_cells_by_type"],
            }
        yosys_command = [str(YOSYS)]
        if "read_slang " in script:
            yosys_command.extend(["-m", str(SLANG_PLUGIN)])
        yosys_command.extend(["-q", "-s", str(script_path)])
        completed = subprocess.run(
            yosys_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        log_path.write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0 or not stat_path.exists():
            return {
                **base_result,
                "status": "failed",
                "reason": f"yosys_exit_{completed.returncode}",
                "elapsed_seconds": time.monotonic() - started,
                "top": meta["top"],
                "rtl_file_count": len(rtl_files),
            }
        stats = json.loads(stat_path.read_text(encoding="utf-8"))
        design_stats = stats["design"]
        return {
            **base_result,
            "status": "success",
            "reason": "",
            "pre_mapping_rtl_cells": int(design_stats["num_cells"]),
            "elapsed_seconds": time.monotonic() - started,
            "top": meta["top"],
            "rtl_file_count": len(rtl_files),
            "rtl_sha256": hashlib.sha256(
                "".join(sha256(path) for path in rtl_files).encode("ascii")
            ).hexdigest(),
            "cell_type_histogram": design_stats["num_cells_by_type"],
        }
    except subprocess.TimeoutExpired:
        return {
            **base_result,
            "status": "failed",
            "reason": "timeout",
            "elapsed_seconds": time.monotonic() - started,
            "top": meta["top"],
        }
    except Exception as exc:  # Preserve per-family failure evidence.
        return {
            **base_result,
            "status": "failed",
            "reason": f"{type(exc).__name__}: {exc}",
            "elapsed_seconds": time.monotonic() - started,
            "top": meta.get("top", ""),
        }


def write_outputs(results: list[dict[str, Any]], result_dir: Path) -> None:
    result_json = OUT / "table_A3_base_family_premap_rtl_cells_v2.json"
    result_csv = OUT / "table_A3_base_family_premap_rtl_cells_v2.csv"
    result_json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fields = [
        "base_family",
        "primary_function",
        "confidence",
        "canonical_design",
        "top",
        "status",
        "pre_mapping_rtl_cells",
        "reason",
        "elapsed_seconds",
        "rtl_file_count",
        "rtl_sha256",
        "meta_path",
        "config_path",
    ]
    with result_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[result["primary_function"]].append(result)
    summary = []
    for category in CATEGORY_ORDER:
        rows = grouped[category]
        values = [row["pre_mapping_rtl_cells"] for row in rows if row["status"] == "success"]
        summary.append(
            {
                "Primary function": category,
                "Base families": len(rows),
                "Measured families": len(values),
                "Pre-mapping RTL cells min": min(values) if values else None,
                "Pre-mapping RTL cells max": max(values) if values else None,
            }
        )
    summary_csv = OUT / "table_A3_functional_premap_rtl_cell_ranges_v2.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    version = subprocess.run(
        [str(YOSYS), "-V"], capture_output=True, text=True, check=True
    ).stdout.strip()
    manifest = {
        "schema_version": "elda_base_family_premap_rtl_cells_v2",
        "unit": "one frozen canonical RTL variant per base family",
        "counting_point": (
            "after the frozen ORFS two-stage Yosys generic lowering "
            "(synth -run :fine, then synth -run fine:); before Liberty dfflibmap "
            "and Nangate45 ABC technology mapping; $scopeinfo metadata excluded"
        ),
        "pass_sequence": PASS_SEQUENCE,
        "yosys": str(YOSYS),
        "yosys_version": version,
        "family_count": len(results),
        "success_count": sum(row["status"] == "success" for row in results),
        "failure_count": sum(row["status"] == "failed" for row in results),
        "unresolved_count": sum(row["status"] == "unresolved" for row in results),
        "input_sha256": {
            FAMILY_AUDIT.name: sha256(FAMILY_AUDIT),
            SCALE_REPORT.name: sha256(SCALE_REPORT),
        },
        "frozen_legacy_rtl_sha256": {
            str(path.relative_to(FROZEN_LEGACY_RTL)): sha256(path)
            for path in sorted(FROZEN_LEGACY_RTL.rglob("*"))
            if path.is_file()
        },
        "outputs": {
            path.name: sha256(path) for path in (result_json, result_csv, summary_csv)
        },
        "work_dir": str(result_dir),
        "script": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256(Path(__file__).resolve()),
        },
    }
    manifest_path = OUT / "table_A3_premap_rtl_cell_reproducibility_manifest_v2.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--only-missing", action="store_true")
    args = parser.parse_args()

    families = read_csv(FAMILY_AUDIT)
    scales = {row["design"]: row for row in read_csv(SCALE_REPORT)}
    if len(families) != EXPECTED_FAMILIES:
        raise RuntimeError(f"expected {EXPECTED_FAMILIES} base families")
    tasks = []
    for row in families:
        design = canonical_design(row)
        tasks.append(
            {
                "base_family": row["Base family"],
                "primary_function": row["Primary function"],
                "confidence": row["Confidence"],
                "canonical_design": design,
                "top": scales.get(design, {}).get("top", ""),
                "scale_source_path": scales.get(design, {}).get("source_path", ""),
            }
        )

    result_dir = OUT / "premap_rtl_cell_audit_work_v2"
    result_dir.mkdir(parents=True, exist_ok=True)
    previous_path = OUT / "table_A3_base_family_premap_rtl_cells_v2.json"
    previous = {}
    if args.only_missing and previous_path.exists():
        previous = {
            row["base_family"]: row
            for row in json.loads(previous_path.read_text(encoding="utf-8"))
            if row["status"] == "success"
        }

    results: list[dict[str, Any]] = []
    pending = []
    for task in tasks:
        if task["base_family"] in previous:
            results.append(previous[task["base_family"]])
        else:
            pending.append(task)

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, task, result_dir, args.timeout): task for task in pending
        }
        for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            print(
                f"[{index}/{len(pending)}] {result['base_family']} "
                f"status={result['status']} cells={result.get('pre_mapping_rtl_cells')} "
                f"reason={result.get('reason', '')}",
                flush=True,
            )

    results.sort(key=lambda row: row["base_family"])
    write_outputs(results, result_dir)


if __name__ == "__main__":
    main()
