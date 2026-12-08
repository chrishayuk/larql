#!/usr/bin/env python3
"""Tests for the final pre-freeze calibration in
scripts/gwbreadcrumb2_calibration.py: factor choice, readiness, envelope,
structure extremes, and the vectorised estimator. Small synthetic data; no
model."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwbreadcrumb2_bound as b  # noqa: E402
import gwbreadcrumb2_calibration as c  # noqa: E402


def size_table(rate_at):
    """A minimal size table: rate_at(f) for every grid factor, both kinds."""
    return {f"s|{stat}|normal|normal|none": {
        "outside_estimand": False,
        "rates": {str(f): rate_at(f) for f in c.FACTOR_GRID}} for stat in ("D", "Dir")}


class Choice(unittest.TestCase):
    def test_largest_passing_factor_and_ready(self):
        size = size_table(lambda f: 0.055 if f <= 0.8 else 0.07)
        chosen = c.choose(size)
        self.assertEqual(chosen["weakening"]["factor"], 0.8)
        ready = c.readiness(chosen)
        self.assertEqual(ready["primary"], b.PRIMARY_READY)
        # The record the decision reads parses and validates.
        self.assertEqual(b.parse_primary_factors(ready["primary_factors"]),
                         {"weakening": 0.8, "direction": 0.8})

    def test_outside_estimand_cases_do_not_count(self):
        size = size_table(lambda f: 0.05)
        size["s|D|normal|normal|continent_random"] = {
            "outside_estimand": True, "rates": {str(f): 0.5 for f in c.FACTOR_GRID}}
        self.assertEqual(c.choose(size)["weakening"]["factor"], 1.0)

    def test_none_passing_is_stop(self):
        ready = c.readiness(c.choose(size_table(lambda f: 0.2)))
        self.assertEqual(ready["primary"], b.STOP)
        self.assertIsNone(ready["primary_factors"])


class Structures(unittest.TestCase):
    def cohort(self, n, countries, seed):
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(n):
            t = f"T{i % countries}"
            rows.append({"target": f"R{seed}.{i}", "target_country": t,
                         "b_country": f"D{rng.integers(40)}", "b2_country": f"E{rng.integers(40)}"})
        return rows

    def test_extremes_and_envelope(self):
        cohorts = [self.cohort(120, 36, 1), self.cohort(150, 40, 2), self.cohort(170, 35, 3)]
        ext = c.extremes(cohorts, "constructed")
        self.assertEqual(len(ext["constructed_fewest_targets"]), 120)
        self.assertEqual(len({r["target_country"] for r in
                              ext["constructed_fewest_target_countries"]}), 35)
        found = {k: c.describe(v, {}) for k, v in ext.items()}
        env = c.envelope(found)
        for s in found.values():
            for key, frac in (("target", "target_fraction"), ("donor", "donor_fraction")):
                a, bb = s[frac]
                cc, d = env[key]
                self.assertLessEqual(a * d, cc * bb)

    def test_vectorised_estimator_matches_module(self):
        s = c.describe(self.cohort(130, 36, 4), {})
        c.check_fast(s, np.random.default_rng(0))     # raises on a mismatch


if __name__ == "__main__":
    unittest.main()
