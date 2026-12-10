"""Checks against unit mistakes and silently accepted tool errors in new labels."""
import unittest

from power_downstream import parse_power, rename_units


class PowerLabelChecks(unittest.TestCase):
    def test_watts_to_microwatts_and_dynamic_excludes_leakage(self):
        r = parse_power("Power (Watts)\nTotal 1e-6 2e-6 3e-6 6e-6 100%\n")
        self.assertAlmostEqual(r["dynamic_power_uW"], 3)
        self.assertAlmostEqual(r["leakage_power_uW"], 3)
        self.assertAlmostEqual(r["total_power_uW"], 6)

    def test_reject_missing_units_or_power_row(self):
        for log in ("Total 1 2 3 6", "Power (Watts)\n"):
            with self.assertRaises(AssertionError):
                parse_power(log)

    def test_reject_tool_error_even_with_numeric_row(self):
        with self.assertRaises(ValueError):
            parse_power("Error: library failed\nPower (Watts)\nTotal 1 2 3 6\n")

    def test_reject_nonfinite_negative_and_inconsistent_components(self):
        for row in ("nan 2 3 5", "-1 2 3 4", "1 2 3 7"):
            with self.assertRaises(AssertionError):
                parse_power("Power (Watts)\nTotal " + row + "\n")

    def test_legacy_metric_keys_rename_without_rescaling_values(self):
        self.assertEqual(rename_units({"MAE_ns": .3, "nested": [{"validation_MAE_ns": .2}]}),
                         {"MAE_uW": .3, "nested": [{"validation_MAE_uW": .2}]})


if __name__ == "__main__":
    unittest.main()
