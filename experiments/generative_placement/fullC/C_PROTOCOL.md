# Study C: ChipDiffusion augmentation on the test split (frozen before any test result)

* **Training:** identical to the pilot (pilot/PILOT_PROTOCOL.md).
  * Same data folders: pilot_real_only, pilot_elda (v7 splice), pilot_extra_real, pilot_synthetic.
  * Same settings: large-v2 checkpoint, finetune mode, 5,000 steps, final checkpoint only.
  * Seeds 0 and 1 are the pilot models, reused unchanged. Seed 2 is new, with the same command (run_C.py train).
* **Test designs:** every test-split design with 1k-8k cells (28 designs, 16 families; selection_test.json).
  * Families are disjoint from all training data.
  * None was used before this study.
* **Pipeline for test designs:** placement and conversion identical to the pilot (pilot/flow, pilot/to_chipdiffusion.py).
* **Evaluation (13 models):** pretrained + 4 arms x 3 seeds. ChipDiffusion eval_guided (seed 300, default guidance and
  legalizer), one sample per design.
* **DREAMPlace:** handoff_C.py with the pilot settings.
  * Modes: lgdp (legalization + detailed placement) and gp (global placement from the sample).
  * Model-free references: random and reference.
* **Primary:** each arm vs real_only, lgdp final HPWL. Design-equal geometric mean over the 28 designs, averaged over the
  3 seeds; 95% paired bootstrap CI over families x seeds (analyze_C.py).
* **Key secondary:**
  * elda vs synthetic (ChipDiffusion's own data);
  * elda vs extra_real;
  * all arms vs pretrained;
  * gp mode;
  * cluster-level hpwl_ratio.
* **Reporting:** every arm, seed and contrast is reported. No arm, design or seed is dropped after results are seen.
* **Known limitations:**
  * DREAMPlace alone matches OpenROAD at these sizes, so gp differences are expected to be small.
  * The ELDA designs have about 1.86x real primary inputs.
