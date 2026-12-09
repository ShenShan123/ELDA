# AutoGraph Native Adapter Notes

Scope: Phase 2A small-scale adapter construction and candidate-level dry-run.

The adapter only performs format conversion and manifest normalization. It does not inject Source-Net guided generation, source-design-context guidance, closure-aware C3/C3_long recipe, strict/Yosys repair, or controlled assembly planning into baseline generation.

Native format target: `networkx-compatible graph manifest plus optional graph_path reference`

Adapter complexity: `medium`

Generation status: not run in Phase 2A. Candidate-level metrics therefore record prepared inputs and zero generated candidates until a valid tiny training/checkpoint setup is available.
