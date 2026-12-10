# Internal-wiring check, 100-design flow (2026-11-13, read-only)

Script: check_internal_wiring.py -> results.json. Compares every edge of the assembled graph
(common_k1024/v61/hybrid_generated_replace_all.pt) with the Verilog that entered OpenROAD
(openroad/v61/assembled.port_fixed.v).

* Assembly itself: the assembled graph keeps every generated edge (assembly report: dropped_generated_edge_count = 0).
* Materializer (export): 132,995 of 133,102 internal connections (99.92%) keep their exact pin.
  107 (0.08%), in 54 of 100 designs, move to another input pin of the same cell.
* All 107 are on cells where boundary merging put two inputs on one scaffold net. Untying that duplicate shifts the
  cell's pin assignment, so the internal net lands on a different pin. No internal connection is lost: the internal
  source still drives the same cell in all 107 cases.
* Boundary/scaffold connections: 2,169 of 124,285 changed (the 20.8 per-design materializer repairs).
