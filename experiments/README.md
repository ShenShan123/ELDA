# Extended Experiments and Verification Scripts

This directory collects the experiment scripts for capacity ablations,
design-scale generalization, cross-library portability, downstream
physical-design prediction, generative placement, and consistency audits.
Frozen checkpoints and evaluation archives are hosted in
`yuey1801/ELDA-Checkpoints` and `yuey1801/ELDA-Artifacts`.

## Directory Layout

### 1. `downstream_and_scaling/`
- **Architecture & capacity ablations** (`GRU-SD` 4.45M × 3 seeds, `ELDA-small` 13.4M, `ELDA-tiny` 413K):
  `gru_sd_extended.py`, `run_gru_streaming.py`, `elda_gpu_p1_capacity.py`,
  `elda_tiny_capacity.py`, `elda_tiny_factorized_model.py`, `elda_tiny_followup.py`,
  `unified_capacity_eval.py`, `small_g2pt_repeat.py`.
  Corresponding checkpoints are under `yuey1801/ELDA-Checkpoints/ablations/`.
- **Design-scale generalization (20 larger designs, 2k--32k nodes)**:
  `assembly_scaling_study.py`, `review_assembly_scaling.py`, `summarize_scalability_evidence.py`.
- **Cross-library portability (Nangate45, SKY130 HD, IHP SG13G2)**:
  `multilib_transfer_study.py`, `review_multilib_transfer.py`.
- **Downstream physical-design prediction (5 combinational + 3 sequential tasks & data-efficiency curves)**:
  `downstream_protocol.yaml`, `build_downstream.py`, `train_downstream.py`,
  `pin_timing_downstream.py`, `placement_downstream.py`, `power_downstream.py`,
  `activity_labels.py`, `activity_prediction.py`, `sequential_downstream.py`,
  `sequential_wirelength_followup.py`, `data_efficiency.py`,
  `data_efficiency_graphgen_v3.py`, `graphgen_augmentation_control_v3.py`,
  `summarize_downstream_r2.py`.
- **Evaluation view & generation-cost audits**:
  `correct_evaluation_views.py`, `render_corrected_tables.py`,
  `fresh_generation_profile.py`, `frequency_syntax_control.py`.

### 2. `generative_placement/`
- Generative placement fine-tuning with upstream ChipDiffusion
  (commit `6973e90ee1afc345b56da486bbf7dc9772ada1a4`) and DREAMPlace handoff:
  `full/` (assembly and OpenROAD placement scripts), `fullC/` (3-seed held-out
  28-design fine-tuning and DREAMPlace evaluation), and `notes/REPRODUCTION_20261112.md`.

### 3. `audits/`
- `table1_consistency/recompute.py`: Table 1 consistency verification.
- `diversity/diversity.py`: Pairwise structural diversity check.
- `celltype_depth_fidelity/compute.py`: Cell-type histogram and combinational depth fidelity.
- `internal_wiring/check_internal_wiring.py`: Internal wiring integrity audit after assembly.

Host-specific paths have been replaced with `/path/to/...` placeholders for portability.
