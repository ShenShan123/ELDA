import unittest

from activity_labels import count_responses


class ActivityCountingChecks(unittest.TestCase):
    def test_known_transition_and_active_bit_counts(self):
        r = count_responses(["00", "ff", "0f"], 8)
        self.assertEqual(r["transitions"], 12)
        self.assertEqual(r["denominator"], 16)
        self.assertEqual(r["toggle_fraction"], .75)
        self.assertEqual(r["observed_active_output_fraction"], 1)

    def test_wide_vectors_have_no_padding_bit_counts(self):
        value = (1 << 100) | 1
        r = count_responses(["0", f"{value:x}", "0"], 101)
        self.assertEqual(r["transitions"], 4)
        self.assertAlmostEqual(r["observed_active_output_fraction"], 2 / 101)

    def test_constant_nonzero_output_is_inactive(self):
        r = count_responses(["ff", "ff", "ff"], 8)
        self.assertEqual(r["toggle_fraction"], 0)
        self.assertEqual(r["observed_active_output_fraction"], 0)
        self.assertEqual(r["mean_output_one_fraction"], 1)

    def test_unknown_or_out_of_width_outputs_are_rejected(self):
        for lines, width in ((["0", "xx"], 8), (["0", "z"], 1), (["0", "8"], 3)):
            with self.assertRaises(AssertionError):
                count_responses(lines, width)


if __name__ == "__main__":
    unittest.main()
