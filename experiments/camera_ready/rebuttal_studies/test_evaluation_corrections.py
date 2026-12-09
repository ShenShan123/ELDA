"""Meaningful metric-contract checks for the revised evaluation protocol."""
import math
import unittest

import numpy as np

from audit_frozen import w1
from correct_evaluation_views import degree_vector, mmd2, train_sigma2


class CorrectedMetricTests(unittest.TestCase):
    def test_component_count_normalization_is_not_bounded(self):
        self.assertAlmostEqual(w1([1, 1], [20, 20]) / 1, 19.)
        self.assertAlmostEqual(w1([1 / 100, 1 / 100], [20 / 100, 20 / 100]), .19)

    def test_degree_histogram_overflow_bin_and_unit_mass(self):
        vector = degree_vector({"degrees": [0, 1, 256, 300]})
        self.assertEqual(len(vector), 257)
        self.assertAlmostEqual(vector.sum(), 1.)
        self.assertAlmostEqual(vector[256], .5)

    def test_mmd_matches_analytic_two_point_case(self):
        a, b = np.array([[0.]]), np.array([[2.]])
        self.assertAlmostEqual(mmd2(a, b, 2.), 2 * (1 - math.exp(-1)))

    def test_fixed_kernel_symmetry_and_identical_population(self):
        a = np.array([[0., 1.], [.2, .8]])
        b = np.array([[.9, .1], [.8, .2], [.7, .3]])
        self.assertAlmostEqual(mmd2(a, b, .3), mmd2(b, a, .3))
        self.assertAlmostEqual(mmd2(a, a, .3), 0.)

    def test_bandwidth_all_unordered_training_pairs(self):
        # The 3 squared distances are 1/2, 2, 1/2; median is 1/2.
        training = [{"degrees": [0, 0]}, {"degrees": [0, 1]}, {"degrees": [1, 1]}]
        self.assertAlmostEqual(train_sigma2(training), .5)


if __name__ == "__main__":
    unittest.main()
