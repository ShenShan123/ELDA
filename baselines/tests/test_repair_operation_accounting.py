from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from repair_operation_accounting import post_stitch_operation_breakdown


class PostStitchAccountingTest(unittest.TestCase):
    def test_explicit_pin_overlay_excludes_heuristic_proposals(self) -> None:
        result = post_stitch_operation_breakdown(
            {
                "reused_inputs": 14,
                "dropped_extra_incident": 47,
            },
            {
                "synthetic_input_count": 0,
                "practical_legalization": {
                    "self_loop_fixed_by_input_remap": 1,
                    "same_net_reuse_reduced": 32,
                    "undriven_load_promoted_to_pi": 2,
                },
            },
            explicit_pin_overlay_complete=True,
        )
        self.assertEqual(result["input_reuses"], 0)
        self.assertEqual(result["dropped_extra_incidence"], 0)
        self.assertEqual(
            result["diagnostic_heuristic_input_reuse_proposals"], 14
        )
        self.assertEqual(
            result["diagnostic_heuristic_extra_incidence_proposals"], 47
        )
        self.assertEqual(result["total_ops"], 35)

    def test_generic_graph_counts_effective_heuristic_operations(self) -> None:
        result = post_stitch_operation_breakdown(
            {
                "reused_inputs": 14,
                "dropped_extra_incident": 47,
            },
            {
                "synthetic_input_count": 0,
                "practical_legalization": {
                    "same_net_reuse_reduced": 32,
                },
            },
            explicit_pin_overlay_complete=False,
        )
        self.assertEqual(result["input_reuses"], 14)
        self.assertEqual(result["dropped_extra_incidence"], 47)
        self.assertEqual(
            result["diagnostic_heuristic_input_reuse_proposals"], 0
        )
        self.assertEqual(result["total_ops"], 93)


if __name__ == "__main__":
    unittest.main()
