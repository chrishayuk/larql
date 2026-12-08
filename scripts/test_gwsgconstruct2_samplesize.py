"""GW-SG-CONSTRUCT-2 sample-size simulation: behaviour on small, fast settings."""
import unittest

import numpy as np

import gwsgconstruct2_samplesize as samplesize


class Simulation(unittest.TestCase):
    def probability(self, gate, subjects, rho=0.0, simulations=60):
        rng = np.random.default_rng(3)
        return samplesize.pass_probability(rng, subjects, rho, gate, simulations)

    def test_more_subjects_help_an_equal_candidate_against_the_oracle(self):
        gate = ("non_inferiority", 0.10, 0.0)
        self.assertGreater(self.probability(gate, 150), self.probability(gate, 15) + 0.3)

    def test_a_candidate_at_the_margin_almost_never_passes(self):
        self.assertLess(self.probability(("non_inferiority", 0.10, 0.10), 100), 0.1)

    def test_an_absolute_bar_is_cleared_when_the_rate_is_well_above_it(self):
        self.assertGreater(self.probability(("absolute_bar", 0.50, 0.76), 60), 0.9)
        self.assertLess(self.probability(("absolute_bar", 0.50, 0.45), 60), 0.1)

    def test_a_split_has_the_planned_shape_and_a_shortfall_lowers_the_candidate(self):
        rng = np.random.default_rng(0)
        oracle, candidate, eligible = samplesize.split(rng, 400, 0.0, 0.76, 0.2)
        self.assertEqual(oracle.shape, (400, 4))
        self.assertAlmostEqual(oracle.mean(), 0.76, delta=0.04)
        self.assertAlmostEqual(candidate.mean(), 0.56, delta=0.04)
        self.assertAlmostEqual(eligible.mean(), 0.80, delta=0.04)


if __name__ == "__main__":
    unittest.main()
