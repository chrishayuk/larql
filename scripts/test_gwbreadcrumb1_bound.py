"""GW-BREADCRUMB-1: the registered two-way bound against independent arithmetic."""
import math
import unittest

import numpy as np

import gwbreadcrumb1_bound as bound


def reference_variance(values, first, second):
    """Independent implementation: explicit indicator matrices, no shared code.

    V(labels) = G/(G-1) * u' K u / n^2, where K[i, j] = 1 when rows i and j
    share a cluster and u is the residual vector.
    """
    u = np.asarray(values, float) - np.mean(values)
    n = len(u)

    def v(same, groups):
        return groups / (groups - 1) * float(u @ same @ u) / n ** 2

    k1 = np.array([[a == b for b in first] for a in first], float)
    k2 = np.array([[a == b for b in second] for a in second], float)
    k12 = k1 * k2
    g1, g2 = len(set(first)), len(set(second))
    g12 = len(set(zip(first, second)))
    v1, v2, v12 = v(k1, g1), v(k2, g2), v(k12, g12)
    return max(v1 + v2 - v12, v1, v2), min(g1, g2), (v1, v2, v12)


class TQuantile(unittest.TestCase):
    def test_it_matches_published_one_sided_95_percent_values(self):
        for df, expected in ((1, 6.3138), (2, 2.9200), (5, 2.0150), (10, 1.8125),
                             (29, 1.6991), (34, 1.6909), (60, 1.6706), (120, 1.6577)):
            with self.subTest(df=df):
                self.assertAlmostEqual(bound.t_quantile(df), expected, places=3)
        with self.assertRaises(ValueError):
            bound.t_quantile(0)


class TwoWay(unittest.TestCase):
    def test_a_hand_worked_example(self):
        # Four rows, two target countries, two donor countries, fully crossed.
        values = np.array([1.0, 0.0, 1.0, 0.0])           # mean 0.5; residuals +.5 -.5 +.5 -.5
        target = ["a", "a", "b", "b"]                     # sums 0, 0        -> V_T = 0
        donor = ["x", "y", "x", "y"]                      # sums +1, -1      -> V_D = 2*(2)/16
        variance, groups = bound.two_way_variance(values, target, donor)
        # V_both: four singletons, each .25, factor 4/3 -> (4/3)*1/16
        self.assertAlmostEqual(variance, max(0 + 0.25 - (4 / 3) / 16, 0, 0.25))
        self.assertEqual(groups, 2)
        self.assertAlmostEqual(bound.two_way_bound(values, target, donor),
                               0.5 - 6.3138 * math.sqrt(0.25), places=3)

    def test_it_equals_an_independent_implementation_on_crossed_labels_with_reuse(self):
        rng = np.random.default_rng(11)
        for trial in range(20):
            n = int(rng.integers(30, 120))
            target = [f"t{rng.integers(0, 15)}" for _ in range(n)]
            # Donor countries overlap target countries by name, and donors repeat.
            donor = [f"t{rng.integers(0, 25)}" for _ in range(n)]
            values = rng.integers(-1, 2, n).astype(float)
            expected, groups, _ = reference_variance(values, target, donor)
            got, got_groups = bound.two_way_variance(values, target, donor)
            with self.subTest(trial=trial):
                self.assertAlmostEqual(got, expected, places=12)
                self.assertEqual(got_groups, groups)
                self.assertAlmostEqual(
                    bound.two_way_bound(values, target, donor),
                    values.mean() - bound.t_quantile(groups - 1) * math.sqrt(expected),
                    places=12)

    def test_singleton_intersections_reduce_to_the_two_one_way_terms(self):
        # Every (target, donor) pair occurs once: V_both is the row-level variance.
        target = ["a", "a", "b", "b", "c", "c"]
        donor = ["x", "y", "y", "z", "z", "x"]
        values = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        expected, _, (v1, v2, v12) = reference_variance(values, target, donor)
        u = values - values.mean()
        self.assertAlmostEqual(v12, 6 / 5 * float(u @ u) / 36)
        self.assertAlmostEqual(bound.two_way_variance(values, target, donor)[0], expected)

    def test_the_floor_holds_when_the_two_way_term_would_fall_below_a_one_way_term(self):
        # One clustering is the rows themselves, so V_both = V_rows > V_target is possible.
        target = ["a", "a", "b", "b", "c", "c"]
        donor = ["1", "2", "3", "4", "5", "6"]
        values = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
        v1, _ = bound.cluster_variance(values, target)
        v2, _ = bound.cluster_variance(values, donor)
        variance, _ = bound.two_way_variance(values, target, donor)
        self.assertGreaterEqual(variance, max(v1, v2) - 1e-15)
        self.assertAlmostEqual(variance, reference_variance(values, target, donor)[0])

    def test_one_clustering_alone_gives_the_one_way_bound(self):
        rng = np.random.default_rng(5)
        labels = [f"c{i % 9}" for i in range(63)]
        values = rng.random(63)
        v, groups = bound.cluster_variance(values, labels)
        self.assertAlmostEqual(bound.two_way_bound(values, labels, labels),
                               values.mean() - bound.t_quantile(groups - 1) * math.sqrt(v))

    def test_stronger_clustering_gives_a_lower_bound_and_refusals_are_explicit(self):
        values = np.array([1.0] * 10 + [0.0] * 10)
        spread = [f"c{i % 10}" for i in range(20)]         # each country half and half
        lumped = [f"c{i // 2}" for i in range(20)]         # each country all one value
        other = [f"d{i % 7}" for i in range(20)]
        self.assertLess(bound.two_way_bound(values, lumped, other),
                        bound.two_way_bound(values, spread, other))
        with self.assertRaisesRegex(ValueError, "two clusters"):
            bound.two_way_bound(values, ["a"] * 20, other)
        with self.assertRaisesRegex(ValueError, "differ in length"):
            bound.two_way_bound(values, spread[:-1], other)


class Diagnostics(unittest.TestCase):
    def test_bootstrap_bounds_lie_below_the_point_and_the_pigeonhole_is_the_widest(self):
        rng = np.random.default_rng(3)
        target = [f"t{i % 20}" for i in range(100)]
        donor = [f"d{(i * 7) % 23}" for i in range(100)]
        effect = {t: rng.normal(0, 0.2) for t in set(target)}
        values = np.array([0.4 + effect[t] for t in target]) + rng.normal(0, 0.1, 100)
        by_target = bound.one_way_bootstrap(values, target, np.random.default_rng(1))
        both = bound.pigeonhole_bootstrap(values, target, donor, np.random.default_rng(1))
        self.assertLess(by_target, values.mean())
        self.assertLess(both, by_target)

    def test_a_constant_has_no_width(self):
        values = np.full(12, 0.3)
        labels = [f"c{i % 4}" for i in range(12)]
        self.assertAlmostEqual(
            bound.one_way_bootstrap(values, labels, np.random.default_rng(0)), 0.3)
        self.assertAlmostEqual(bound.two_way_bound(values, labels, labels[::-1]), 0.3)


if __name__ == "__main__":
    unittest.main()
