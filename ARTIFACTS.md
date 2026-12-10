# ELDA Checkpoints, Evaluation Artifacts, and Dataset

The GitHub repository contains the source code, baseline patches/adapters,
extended experiment scripts, and lightweight smoke supplement. Multi-gigabyte
checkpoints, frozen evaluation outputs, and the gate-level subcircuit dataset
are distributed via three public Hugging Face repositories:

- **Checkpoints**: [yuey1801/ELDA-Checkpoints](https://huggingface.co/yuey1801/ELDA-Checkpoints)
- **Evaluation artifacts**: [yuey1801/ELDA-Artifacts](https://huggingface.co/datasets/yuey1801/ELDA-Artifacts)
- **Dataset**: [yuey1801/ELDA-Dataset](https://huggingface.co/datasets/yuey1801/ELDA-Dataset)

## Lightweight supplement (in-repo)

`release/ELDA_Code_Data_Supplement/` is committed directly. It contains a real
frozen paper attempt, expected reconstructed objects and Verilog, a negative
case, compact frozen tables, tests, and content checksums.

## Download

```bash
hf download yuey1801/ELDA-Checkpoints   --local-dir /path/to/ELDA-Checkpoints

hf download yuey1801/ELDA-Artifacts   --repo-type dataset   --local-dir /path/to/ELDA-Artifacts

hf download yuey1801/ELDA-Dataset   --repo-type dataset   --local-dir /path/to/ELDA-Dataset
```

## Repository Contents

### 1. `yuey1801/ELDA-Checkpoints`
- `ELDA/model.ckpt`: Selected ELDA inference-only checkpoint (164M params; shared
  by `ELDA`, `ELDA_Unconstrained`, `ELDA_Syntax`, and decoder ablations `D1`--`D6`).
- `R1/model.ckpt` through `R4/model.ckpt`: Independently trained representation-ablation checkpoints.
- `ablations/`: Architecture and capacity ablation checkpoints:
  - `ablations/gru_sd/seed_{20261027,20261028,20261029}/best.pt` (4.45M GRU-SD × 3 seeds)
  - `ablations/elda_small/best.pt` (13.4M ELDA-small)
  - `ablations/elda_tiny/best.pt` (413K ELDA-tiny)
- `baselines/`: Final trained checkpoints for generic graph-generation baselines:
  - `baselines/autograph_native/best.pt` (AutoGraph-labeled, 121M, inference-only)
  - `baselines/g2pt/ckpt_best.pt` (G2PT-labeled, 13.45M, inference-only)
  - `baselines/digress/epoch=12.ckpt` and `digress/last-v1.ckpt` (DiGress-full, 413K)
  - `baselines/graphgpt/epoch_2_model.pt` (GraphGPT masked-eval baseline)

The `FrequencySampler` control uses no language-model checkpoint.

### 2. `yuey1801/ELDA-Artifacts`
- `attempts/`: 14 final 1,024-attempt populations (`ELDA`, `FrequencySampler`,
  `ELDA_Unconstrained`, `ELDA_Syntax`, `R1`--`R4`, `D1`--`D6`).
- `results/`: Compact paper tables (`paper_tables/`) and reproduction inputs (`reproduction_inputs/`).
- `manifests/`: Run, decoder, split, and design manifests.
- `data/`: Corpus source and preprocessing metadata.
- `baselines/`: Frozen 1,024-sample outputs and final comparison tables for
  `AutoGraph`, `G2PT`, `DiGress`, and `GraphGPT` (packed as `.tar.zst` archives
  with SHA-256 checksums).
- `studies/`: Frozen outputs and summary archives for extended studies:
  - `studies/capacity_ablation_attempts.tar.zst`: 256-attempt sets for `ELDA-small`, `ELDA-tiny`, and `GRU-SD` (3 seeds).
  - `studies/extended_study_results.tar.zst`: Frozen summary tables/JSONs/CSVs for capacity ablations, 2k--32k design scaling, cross-library transfer, downstream physical-design prediction, generative placement, and consistency audits.
  - `studies/downstream_labeled_datasets.tar.zst`: 28 pre-labeled `dataset.jsonl` files for retraining downstream physical-design prediction GNNs without re-running EDA tools.
  - `studies/generation_cost_profile.tar.zst`: Paired generation-time and GPU-memory replay profiles.

### 3. `yuey1801/ELDA-Dataset`
- `shards/graphs_shard_*.tar.zst`: Sharded gate-level `.pt` subcircuit graphs
  covering **399 base families, 765 design variants, and 156,456 subcircuits**.
- `metadata.tar.zst` (plus top-level `MANIFEST.json`, `NOTICE.md`, `splits/`,
  `license_audit/`, `ablations/R1..R4`, `meta.pt`, `mapping.txt`): Split lists
  (`train`: 136,468; `validation`: 8,771; `test_full`: 11,217;
  `test_reference`: 11,033) and upstream license notices.
- `SHA256SUMS.txt` and `RESTORE.md`: Integrity checksums and one-command unpack
  instructions.

Unpack the dataset shards after downloading:

```bash
cd /path/to/ELDA-Dataset
sha256sum -c SHA256SUMS.txt
mkdir -p /path/to/elda_dataset
tar --zstd -xf metadata.tar.zst -C /path/to/elda_dataset
for shard in shards/graphs_shard_*.tar.zst; do
  tar --zstd -xf "${shard}" -C /path/to/elda_dataset
done
```

## Compact result reproduction

```bash
cd /path/to/ELDA
cp /path/to/ELDA-Artifacts/results/paper_tables/*   release/ELDA_Code_Data_Supplement/paper_results/
python release/ELDA_Code_Data_Supplement/scripts/recompute_paper_audits.py
```

## Full table drivers

```bash
ELDA_DATA_ROOT=/path/to/elda_dataset ELDA_PROJECTION_DATA_ROOT=/path/to/elda_dataset ELDA_COMMON_DATA_ROOT=/path/to/elda_dataset ELDA_ORFS_ROOT=/path/to/OpenROAD-flow-scripts/flow ELDA_PYTHON=/path/to/python paper/reproduce_tables.sh
```

Third-party RTL sources, Nangate45 Liberty/PDK files, and OpenROAD binaries are
not distributed in the Hugging Face repositories. See `ELDA-Artifacts/data/`
and `ELDA-Dataset/NOTICE.md` for upstream source provenance and license terms.

## Portable dataset transfer

For authorized internal reconstruction or server-to-server handoff of a local
corpus, use `scripts/build_portable_dataset.py` and verify with
`scripts/verify_portable_dataset.py --check-all-files`. To regenerate the
public dataset deterministically from a portable bundle, run:

```bash
python scripts/build_public_cleared_dataset.py   --portable-root /path/to/ELDA_Dataset_Portable   --output-root /path/to/ELDA_Dataset_Public   --materialization copy
```
