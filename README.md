# ELDA: Endpoint-Level Demand Assignment for Gate-Level Generation

ELDA generates materializable gate-level subcircuits with explicit Liberty
input-pin demands, typed driver endpoints, source-to-demand assignments, and
state-constrained autoregressive decoding.

This repository contains the complete ELDA model and constrained decoder,
training configurations, dataset-construction and license-auditing tooling,
generic graph-generation baseline adapters and patches, camera-ready additional
study scripts, evaluation drivers, compact result tables, and a real-sample
minimal reproduction.

## Resources

- **Source code**: [ShenShan123/ELDA](https://github.com/ShenShan123/ELDA)
- **Pretrained checkpoints**: [yuey1801/ELDA-Checkpoints](https://huggingface.co/yuey1801/ELDA-Checkpoints)
  (`ELDA`, `R1`--`R4`, capacity ablations `GRU-SD` / `ELDA-small` / `ELDA-tiny`,
  and generic baselines `AutoGraph`, `G2PT`, `DiGress`, `GraphGPT`)
- **Frozen evaluation outputs & tables**: [yuey1801/ELDA-Artifacts](https://huggingface.co/datasets/yuey1801/ELDA-Artifacts)
  (14 × 1,024 frozen ELDA/control/ablation attempts, baseline 1,024 outputs,
  camera-ready study summaries, and paper tables)
- **Public license-cleared dataset (81.53%)**: [yuey1801/ELDA-Dataset](https://huggingface.co/datasets/yuey1801/ELDA-Dataset)
  (399 cleared families, 765 design variants, 156,456 gate-level subcircuits;
  excludes 10.57% copyleft-review and 7.91% hold families)

Full artifact layout and download/extraction commands are documented in
[ARTIFACTS.md](ARTIFACTS.md).

## What is included

- `elda/`: model, dataset, serializer, output-binding utilities, and
  state-constrained decoder (`ELDAGrammar`, `SafeGenerationLogits`).
- `circuit_kahypar/` and `tools/`: gate-level subcircuit extraction, strict
  Verilog netlist exporter, and structural netlist validation tools.
- `configs/experiment/elda_*.yaml`: reference and `R1`--`R4` configurations.
- `scripts/`: guarded reference training (`run_elda_reference_train.sh`),
  portable dataset builder/verifier (`build_portable_dataset.py`,
  `verify_portable_dataset.py`), license auditor (`audit_dataset_licenses.py`),
  and public 81.53% subset builder (`build_public_cleared_dataset.py`).
- `baselines/`: pinned upstream commits, exact `git diff` patches, custom
  `gc_full` dataset overlays/tokenizers, evaluation bridges, and scripts for
  `AutoGraph`, `G2PT`, `DiGress`, and `GraphGPT` (see
  [baselines/README.md](baselines/README.md)).
- `experiments/camera_ready/`: scripts for capacity ablations (`GRU-SD`,
  `ELDA-small`, `ELDA-tiny`), 2k--32k design scaling, cross-library transfer
  (Nangate45 / SKY130 HD / IHP SG13G2), downstream physical-design prediction,
  ChipDiffusion generative placement, and consistency audits (see
  [experiments/camera_ready/README.md](experiments/camera_ready/README.md)).
- `repair_audit/` and `paper/`: deterministic realization/repair burden audits
  and supported final-table drivers (`paper/reproduce_tables.sh`).
- `data_manifests/elda/`: path-independent frozen split counts and hashes.
- `release/ELDA_Code_Data_Supplement/`: portable real-sample smoke reproduction
  and compact paper tables.
- `release/verify_release.py`: integrity audit for an installed artifact bundle.

The public Python namespace is `elda`. `AutoGraph` appears only where it names
the upstream project or the external generic graph-generation comparator under
`baselines/`.

## Installation

The tested full environment is defined by `environment.yaml`:

```bash
git clone https://github.com/ShenShan123/ELDA.git
cd ELDA
conda env create -f environment.yaml
conda activate elda
pip install -e . --no-build-isolation
```

Yosys is required for Verilog read/check. OpenROAD-flow-scripts is required
only for routed-GDS and downstream physical-design reproduction. The
lightweight supplement has its own environment and can be validated
independently.

## Fast public smoke test

This uses one frozen real paper attempt and does not require the full corpus or
checkpoint bundle:

```bash
bash release/ELDA_Code_Data_Supplement/scripts/run_tests.sh
bash release/ELDA_Code_Data_Supplement/scripts/run_minimal_reproduction.sh
```

The second command reconstructs the ELDA object, validates it, emits Verilog,
and runs Yosys when Yosys is available. Expected outputs and checksums are
included in the supplement.

Run the source unit tests with:

```bash
python -m pytest -q tests
```

Data-backed tests skip when the external corpus is absent. To enable them, set
`ELDA_DATA_ROOT` as described below.

## Download checkpoints, evaluation outputs, and public dataset

```bash
hf download yuey1801/ELDA-Checkpoints \
  --local-dir /path/to/ELDA-Checkpoints

hf download yuey1801/ELDA-Artifacts \
  --repo-type dataset \
  --local-dir /path/to/ELDA-Artifacts

hf download yuey1801/ELDA-Dataset \
  --repo-type dataset \
  --local-dir /path/to/ELDA-Dataset
```

See [ARTIFACTS.md](ARTIFACTS.md) for unpacking the sharded `.tar.zst` graph
archives in `ELDA-Dataset` and verifying SHA-256 checksums.

## Data and split identity

Point ELDA at a materialized corpus and Nangate45 Liberty file:

```bash
export ELDA_DATA_ROOT=/path/to/elda_dataset
export ELDA_NANGATE45_LIBERTY=/path/to/NangateOpenCellLibrary_typical.lib
```

The complete audited paper corpus contains 520 base families (1,003 design
variants; 170,940 / 9,396 / 11,574 train / validation / test objects; 11,390
development-deduplicated test reference objects). To ensure strict upstream
license compliance, `yuey1801/ELDA-Dataset` publicly redistributes the **81.53%
license-cleared subset** (399 families, 765 design variants, 156,456 objects:
136,468 train / 8,771 val / 11,217 test / 11,033 test reference — covering
96.9% of the test reference) together with `NOTICE.md` and `R1`--`R4` views.
Families classified as `CONDITIONAL_COPYLEFT_REVIEW` (10.57%) or
`HOLD_PROVENANCE_OR_LICENSE` (7.91%) are excluded from public redistribution;
exact full-corpus paper numbers are directly reproducible from the frozen
outputs in `yuey1801/ELDA-Artifacts`.

The selected main checkpoint predates the final family audit and retains its
recorded 171,192 / 9,639 / 11,574 split lineage. Exact counts and split hashes
for both views are recorded in `data_manifests/elda/split_summary.json`.

`OPENROAD_FLOW_ROOT` may be used instead of `ELDA_NANGATE45_LIBERTY` when it
points to an OpenROAD-flow-scripts `flow/` directory containing Nangate45.

## Train ELDA

The entry point is deliberately guarded against accidental long jobs:

```bash
START_ELDA_TRAINING=1 \
ELDA_DATA_ROOT=/path/to/elda_dataset \
ELDA_PYTHON=/path/to/python \
scripts/run_elda_reference_train.sh \
trainer.max_epochs=4 \
trainer.max_steps=85596 \
trainer.accumulate_grad_batches=8 \
train.periodic_checkpoint_steps=0
```

`R1`--`R4` use the corresponding experiment configs and `ELDA_R1_DATA_ROOT`
through `ELDA_R4_DATA_ROOT`. Final paper hyperparameters and decoder-mask
switches are frozen under `release/ELDA_Code_Data_Supplement/configs/`.

## Reproduce paper tables

The quickest result check uses the compact tables in `ELDA-Artifacts`:

```bash
cp /path/to/ELDA-Artifacts/results/paper_tables/* \
  release/ELDA_Code_Data_Supplement/paper_results/
python release/ELDA_Code_Data_Supplement/scripts/recompute_paper_audits.py
```

For a complete rerun of the supported table drivers, prepare the paper result
overlay described in [ARTIFACTS.md](ARTIFACTS.md), then run:

```bash
ELDA_DATA_ROOT=/path/to/elda_dataset \
ELDA_PROJECTION_DATA_ROOT=/path/to/elda_dataset \
ELDA_COMMON_DATA_ROOT=/path/to/elda_dataset \
ELDA_ORFS_ROOT=/path/to/OpenROAD-flow-scripts/flow \
ELDA_PYTHON=/path/to/python \
paper/reproduce_tables.sh
```

`ELDA_REPRO_SCOPE=core` reruns attempt-only ablation, repair, and assembly
audits without recomputing dataset-dependent reference metrics.

## Upstream attribution

ELDA was developed from the BSD-3-Clause AutoGraph codebase (“Flatten Graphs
as Sequences: Transformers are Scalable Graph Generators”). The original
license is retained. ELDA adds the gate-level representation, corpus pipeline,
stateful circuit constraints, materialization/evaluation tools, baseline
comparison suite, downstream physical-design studies, and publication artifacts
described in the paper.
