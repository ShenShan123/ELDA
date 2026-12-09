# eval_bridge

eval_bridge is for evaluation-format conversion only. It must not modify baseline generation logic or inject Source-Net-specific guidance into baseline generation.

Adapters may map baseline outputs into graph, sequence, Verilog, and metadata paths for candidate-level or assembly-level evaluation. They must not add source-design-context guidance, closure-aware repair, strict/Yosys recovery, or controlled k32 assembly to baseline generation.
