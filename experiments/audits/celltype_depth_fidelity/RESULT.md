# Cell-type TV and logic-depth W1 (metrics fixed in compute.py before any result)

Reference: 11,390 deduplicated real test circuits. Every attempt of every method included (1,024 each).

| Method | Cell-type TV | Logic-depth W1 | Depth median / p90 | Combinational loops |
|---|---|---|---|---|
| Real (test) | - | - | 4 / 6 | 0 of 11,390 |
| ELDA | 0.208 | 0.256 | 4 / 6 | 0 of 1,024 |
| AutoGraph (after repair) | 0.353 | 5.76* | 9 / 15* | 658 of 1,024 (64%) |
| G2PT (after repair) | 0.233 | 5.55* | 9 / 15* | 711 of 1,024 (69%) |
| DiGress (after repair) | 0.265 | 3.94* | 7 / 12* | 611 of 1,024 (60%) |

*Depth is undefined for netlists with a combinational loop; baseline depth statistics use only their acyclic netlists.

Checks:
* ELDA measured from its exported Verilog and from its payload agree on all 1,024 circuits (cell types and depth).
* A first run had a Verilog instance-regex bug (first pin of every cell dropped); its outputs are kept as
  run_v1_parser_bug.log / results_v1_parser_bug.json and must not be used.
* Loops verified by hand, e.g. DiGress attempt_0001: MUX2 u_66 -> NAND2 u_87 -> NOR2 u_151 -> u_66 (input B).

Finding about the repair procedure (eda_synthesis_baselines/scripts/evaluate_deterministic_repair_burden.py):
it removes self-loops (a cell driving itself) but never breaks multi-cell combinational loops. Yosys read/check passes
because the library cells are black boxes. So 60-69% of repaired baseline netlists violate rule (iv), acyclicity.
