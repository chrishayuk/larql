#!/usr/bin/env python3
"""Tests for scripts/gwbreadcrumb2_bound.py. No model is run."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwbreadcrumb1_bound as b1  # noqa: E402
import gwbreadcrumb2_bound as b2  # noqa: E402


def sample(seed=0, n=120, shift=0.0):
    rng = np.random.default_rng(seed)
    first = [f"T{i % 30}" for i in range(n)]
    second = [f"D{(i * 7) % 25}" for i in range(n)]
    effect = {f"T{i}": rng.normal(0, 0.5) for i in range(30)}
    values = np.array([shift + effect[f] + rng.normal(0, 1) for f in first])
    return values, first, second


class Bound(unittest.TestCase):
    def test_equals_breadcrumb1_at_005(self):
        v, f, s = sample()
        self.assertAlmostEqual(b2.bound(v, f, s, 0.05), b1.two_way_bound(v, f, s), places=9)

    def test_stricter_level_lowers_bound(self):
        v, f, s = sample()
        self.assertLess(b2.bound(v, f, s, 0.05 / 3), b2.bound(v, f, s, 0.05))

    def test_p_value_agrees_with_bound(self):
        for seed in range(20):
            v, f, s = sample(seed, shift=0.4)
            for delta in (0.0, 0.2, 0.5):
                for level in (0.05, 0.025, 0.05 / 3):
                    self.assertEqual(b2.p_value(v, f, s, delta) <= level,
                                     b2.bound(v, f, s, level) > delta, (seed, delta, level))

    def test_membership_reduces_to_two_way_with_single_memberships(self):
        v, f, s = sample()
        a, ga = b1.two_way_variance(v, f, s)
        m, gm = b2.two_way_membership_variance(v, f, [[x] for x in s])
        self.assertAlmostEqual(a, m, places=12)
        self.assertEqual(ga, gm)
        self.assertAlmostEqual(b2.bound_membership(v, f, [[x] for x in s]),
                               b2.bound(v, f, s), places=9)

    def test_membership_counts_a_row_in_both_clusters(self):
        values = np.array([1.0, -1.0, 2.0, -2.0])
        sets = [["X", "Y"], ["X"], ["Y"], ["Z"]]
        v, g = b2.membership_variance(values, sets)
        c = values - values.mean()
        sums = {"X": c[0] + c[1], "Y": c[0] + c[2], "Z": c[3]}
        expected = 3 / 2 * sum(x ** 2 for x in sums.values()) / 16
        self.assertAlmostEqual(v, expected)
        self.assertEqual(g, 3)

    def test_wild_bootstrap_is_deterministic_and_sensible(self):
        v, f, s = sample(shift=0.0)
        p1 = b2.wild_p_value(v, f, s, 0.0, draws=999)
        self.assertEqual(p1, b2.wild_p_value(v, f, s, 0.0, draws=999))
        strong, f2, s2 = sample(shift=2.0)
        self.assertLess(b2.wild_p_value(strong, f2, s2, 0.0, draws=999), 0.01)
        self.assertGreater(b2.wild_p_value(strong, f2, s2, 4.0, draws=999), 0.5)

    def test_wild_null_imposed(self):
        # Values exactly at delta: every replicate is delta, t* = 0.
        v, f, s = sample()
        weights = np.ones((5, len(set(f))))
        _, stats = b2.wild_statistics(np.full(len(v), 1.0), f, s, 1.0, weights)
        self.assertTrue(np.all(stats == 0.0))

    def test_country_membership_against_an_independent_reference(self):
        """Reference: an explicit row × cluster indicator matrix Z, so that
        V = G/(G−1) · (Zᵀc)ᵀ(Zᵀc) / n², with c the centred values. No code
        shared with `membership_variance`."""
        rng = np.random.default_rng(13)
        n = 90
        countries = [f"K{i}" for i in range(17)]
        memberships = []
        for _ in range(n):
            picks = rng.choice(len(countries), size=3, replace=False)
            memberships.append([countries[j] for j in picks])
        values = rng.standard_normal(n) + 0.3
        names = sorted({g for m in memberships for g in m})
        Z = np.zeros((n, len(names)))
        for i, m in enumerate(memberships):
            for g in m:
                Z[i, names.index(g)] = 1.0
        c = values - values.mean()
        s = Z.T @ c
        G = len(names)
        reference = G / (G - 1) * float(s @ s) / n ** 2
        v, groups = b2.membership_variance(values, memberships)
        self.assertAlmostEqual(v, reference, places=12)
        self.assertEqual(groups, G)
        se = reference ** 0.5
        # The same rows as three roles; degrees of freedom are role-aware:
        # the smallest per-role distinct count, minus one.
        roles = [[m[k] for m in memberships] for k in range(3)]
        df = min(len(set(r)) for r in roles) - 1
        from math import isclose
        self.assertTrue(isclose(b2.bound_country(values, roles, 0.05),
                                values.mean() - b2.t_quantile(df, 0.05) * se,
                                rel_tol=1e-12))

    def test_role_df_counts_the_smallest_role(self):
        roles = [["A", "A", "B", "B"], ["X", "Y", "Z", "W"]]
        self.assertEqual(b2.role_df(roles), 1)

    def test_country_membership_one_role_is_one_way(self):
        v, f, s = sample()
        a, ga = b1.cluster_variance(v, f)
        m, gm = b2.membership_variance(v, [[x] for x in f])
        self.assertAlmostEqual(a, m, places=12)

    def test_country_p_value_not_read_below_two_clusters(self):
        # The target role has a single country: not read, however many donors.
        self.assertIsNone(b2.p_value_country([1.0, 2.0, 0.5], [["X", "X", "X"], ["Y", "Z", "W"]], 0.0))
        self.assertIsNotNone(b2.p_value_country([1.0, 2.0, 0.5, 0.1],
                                                [["X", "Y", "X", "Y"], ["Z", "W", "W", "Z"]], 0.0))

    def test_level_range(self):
        with self.assertRaises(ValueError):
            b2.t_quantile(10, 0.6)


QUALIFIED = {"status": "qualified", "runner_sha256": "sha256:" + "a" * 64}
FACTORS = {"weakening": {"1.0": 0.7}, "direction": {"1.0": 0.85}}


class DecidePrimary(unittest.TestCase):
    def test_fixed_sequence_at_the_frozen_factors(self):
        out = b2.decide_primary(0.034, 0.042, True, FACTORS, QUALIFIED)
        self.assertTrue(out["S-in"] and out["S-in-dir"])
        self.assertAlmostEqual(out["levels"]["weakening"], 0.035)
        self.assertAlmostEqual(out["levels"]["direction"], 0.0425)
        # Weakening above 0.035 fails, and direction is then not read.
        out = b2.decide_primary(0.036, 0.0001, True, FACTORS, QUALIFIED)
        self.assertFalse(out["S-in"] or out["S-in-dir"])
        # Direction above 0.0425 fails on its own.
        out = b2.decide_primary(0.01, 0.043, True, FACTORS, QUALIFIED)
        self.assertTrue(out["S-in"])
        self.assertFalse(out["S-in-dir"])

    def test_gate_and_unreadable_p_values(self):
        out = b2.decide_primary(1e-9, 1e-9, False, FACTORS, QUALIFIED)
        self.assertFalse(out["S-in"] or out["S-in-dir"])
        out = b2.decide_primary(None, 1e-9, True, FACTORS, QUALIFIED)
        self.assertFalse(out["S-in"] or out["S-in-dir"])
        out = b2.decide_primary(0.001, None, True, FACTORS, QUALIFIED)
        self.assertTrue(out["S-in"])
        self.assertFalse(out["S-in-dir"])

    def test_flat_record_form(self):
        out = b2.decide_primary(0.034, 0.042, True, {"weakening": 0.7, "direction": 0.85},
                                QUALIFIED)
        self.assertTrue(out["S-in-dir"])

    def test_fails_closed_on_factors(self):
        bad = [None, {}, {"weakening": 0.7}, {"weakening": 0.7, "direction": 0.85, "x": 1},
               {"weakening": 0.73, "direction": 0.85}, {"weakening": 1.2, "direction": 0.85},
               {"weakening": 0.45, "direction": 0.85}, {"weakening": "0.7", "direction": 0.85},
               {"weakening": True, "direction": 0.85},
               {"weakening": {"0.5": 0.7}, "direction": {"1.0": 0.85}}]
        for record in bad:
            with self.assertRaises(ValueError, msg=repr(record)):
                b2.decide_primary(0.001, 0.001, True, record, QUALIFIED)

    def test_fails_closed_on_runner(self):
        for runner in (None, {}, {"status": "qualified"},
                       {"status": "pending", "runner_sha256": QUALIFIED["runner_sha256"]},
                       {"status": "qualified", "runner_sha256": "sha256:abc"}):
            with self.assertRaises(ValueError, msg=repr(runner)):
                b2.decide_primary(0.001, 0.001, True, FACTORS, runner)

    def test_constants(self):
        self.assertEqual((b2.DELTA_REL, b2.DELTA_DIR, b2.K_FLOOR, b2.RETAINED_FLOOR),
                         (0.25, 0.5, 0.70, 0.75))

    def test_primary_inputs_end_to_end(self):
        rng = np.random.default_rng(3)
        rows = []
        for i in range(120):
            rows.append({"target_country": f"T{i % 36}", "b_country": f"B{(i * 7) % 30}",
                         "b2_country": f"C{(i * 11) % 30}",
                         "D_rel": 0.6 + 0.1 * rng.standard_normal(),
                         "Dir": 1.5 + 0.3 * rng.standard_normal(),
                         "outcome": {"K": "target"}, "retained_K": 0.95})
        got = b2.primary_inputs(rows)
        self.assertTrue(got["gate_in"])
        self.assertAlmostEqual(got["p_in"], b2.p_value_country(
            [r["D_rel"] for r in rows],
            [[r["target_country"] for r in rows], [r["b_country"] for r in rows]], 0.25))
        out = b2.decide_primary(got["p_in"], got["p_dir"], got["gate_in"], FACTORS, QUALIFIED)
        self.assertTrue(out["S-in-dir"])
        # A failing same-country control blocks the decision.
        for r in rows[:50]:
            r["outcome"] = {"K": "none"}
        self.assertFalse(b2.primary_inputs(rows)["gate_in"])

    def test_gate_must_be_boolean(self):
        with self.assertRaises(ValueError):
            b2.decide_primary(0.001, 0.001, 1, FACTORS, QUALIFIED)


if __name__ == "__main__":
    unittest.main()
