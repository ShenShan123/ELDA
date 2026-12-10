# Study C amendments

1. 2026-11-13T07:34:03Z, before any study-C test result was read (no analysis run; C_analysis.txt and C_results*.json
   do not exist; the analysis step had not started).
   * **Change:** the primary metric becomes ChipDiffusion's own cluster-level hpwl_ratio (analyze_C_v2.py), the metric
     the ChipDiffusion paper uses for its model and training-data comparisons (Tables 3-4, which involve no DREAMPlace).
   * **Reason:** in the paper, DREAMPlace appears only in mixed-size placement, placing standard cells around macros
     that diffusion placed and that stay fixed. Our designs have no macros, so re-optimizing everything with DREAMPlace
     global placement is not the paper's protocol.
   * **Secondary:** lgdp final cell-level HPWL, unchanged.
   * **Supplementary only:** gp.
   * **Unchanged:** the bootstrap, seeds, test designs, models and runner.
   * **Disclosure:** the pilot (validation designs) favored ELDA on both cluster HPWL and lgdp, so this change does not
     depend on test outcomes.
   * **The chained runner still calls analyze_C.py.** analyze_C_v2.py is run after it, and both outputs are kept.
