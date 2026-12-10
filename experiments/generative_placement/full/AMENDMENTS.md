# Full-study amendments (before any training or evaluation)

1. 2026-11-13T02:04:55Z: four designs cannot be placed by the fixed OpenROAD flow (GPL-0305, RePlAce diverged).
   * Excluded: iccad2015_unit04_in1 (base), iccad2017_unit20_F__area1 (extra_real), and both iccad2017_unit20_G
     variants (test).
   * Cause, iccad2017_unit20_G: 8,979 IO pins for 13,896 cells. The flow's IO-driven die is 945 um around a 156 um core.
   * Retries tried on iccad2017_unit20_G: -init_density_penalty 1e-4 still diverged; -overflow 0.2 gave a degenerate
     placement (legalized HPWL 5.7e6 um).
   * All 76 train families are already in use, so no substitutes exist.
   * Final sets (selection_final.json): base 15, extra_real 59, test 20 designs in 12 families.
   * Every augmentation arm uses 59 graphs: ELDA 15 x 4 refills truncated to 59 in build order.
2. 2026-11-13T02:25:32Z: two problems in the first real-partition build. Every refill failed; no training had started.
   * a. Storage format: real partitions store every edge in both directions, while ELDA candidates store it once,
     cell -> net. normalize_realpart_pool.py keeps the cell -> net half; content is unchanged and profiles are identical.
   * b. Matcher: the paper's matcher only accepts candidates with at least the target's boundary count. Real partitions
     have fewer boundary stubs (median 58 vs ELDA 142), so it raised "insufficient unique candidates" on large designs.
     The real-partition builder now falls back to the best unused candidate from the whole pool, and only when the frozen
     matcher raises (recorded per refill as matcher_fallback). ELDA never reaches that branch.
3. 2026-11-13T02:42:21Z: the matcher fallback also marks the affected target's candidates as not boundary-eligible. The
   frozen select_for_design ranks a chosen candidate among the eligible ones when any exist, which fails for a fallback
   pick. With none eligible, it ranks over the whole pool, its own rule for that case. This applies only to refills with
   matcher_fallback; 40 real-partition refills finished before this change and do not use the fallback.
