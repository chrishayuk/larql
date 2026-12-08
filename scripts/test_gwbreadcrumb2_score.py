#!/usr/bin/env python3
"""Tests for scripts/gwbreadcrumb2_score.py. No model is run."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwbreadcrumb2_score as s  # noqa: E402

CAND = [10, 11, 20, 30, 40]           # A: {10, 11}; B: {20}; B2: {30}; other: {40}
TOK = {"A": {10, 11}, "B": {20}, "B2": {30}}


def rec(a, b, b2, other=-5.0, lse=0.0, nxt=10):
    return {"candidate_logits": [a, a - 1, b, b2, other], "log_normalizer": lse, "next": nxt}


class Score(unittest.TestCase):
    def test_best_uses_the_normalizer(self):
        self.assertAlmostEqual(s.best(rec(3, 1, 0, lse=2.0), CAND, {10, 11}), 1.0)

    def test_quantities(self):
        arms = {"N": rec(10, 0, 0), "K": rec(9, 0, 0), "K2": rec(9.5, 0, 0),
                "T": rec(6, 2, 0, lse=0.5), "T2": rec(7, 0, 1, lse=0.2)}
        q = s.per_target(arms, CAND, TOK)
        t = {k: arms[k]["candidate_logits"][0] - arms[k]["log_normalizer"] for k in arms}
        b = {k: arms[k]["candidate_logits"][2] - arms[k]["log_normalizer"] for k in arms}
        b2 = {k: arms[k]["candidate_logits"][3] - arms[k]["log_normalizer"] for k in arms}
        M = {k: t[k] - b[k] for k in arms}
        self.assertAlmostEqual(q["D"], M["K"] - M["T"])
        self.assertAlmostEqual(q["D_rel"], (M["K"] - M["T"]) / M["N"])
        self.assertAlmostEqual(q["D"], q["Tgt"] + q["Don"])
        self.assertAlmostEqual(q["Dir"], 0.5 * (b["T"] - b["T2"]) + 0.5 * (b2["T2"] - b2["T"]))
        self.assertAlmostEqual(q["Neg"], (M["K"] - M["K2"]) / M["N"])
        self.assertAlmostEqual(q["Neg_abs"], M["K"] - M["K2"])
        self.assertAlmostEqual(q["retained_K"], M["K"] / M["N"])

    def test_t2_classified_against_b2_and_redirection(self):
        arms = {"N": rec(10, 0, 0), "K": rec(10, 0, 0, nxt=10),
                "T": rec(1, 9, 0, nxt=20), "T2": rec(1, 0, 9, nxt=30)}
        q = s.per_target(arms, CAND, TOK)
        self.assertEqual(q["outcome"]["T"], "donor")
        self.assertEqual(q["outcome"]["T2"], "donor")      # 30 is B2's token
        self.assertEqual(q["K_vs_B2"], "target")
        r = s.redirection([q, {**q, "outcome": {**q["outcome"], "T": "target"}}])
        self.assertAlmostEqual(r["R_T_minus_R_K"], 0.5)
        self.assertAlmostEqual(r["R2_T2_minus_R2_K"], 1.0)

    def test_roles(self):
        rows = [{"target_country": "FR", "b_country": "JP", "b2_country": "BR"},
                {"target_country": "DE", "b_country": "FR", "b2_country": "JP"}]
        self.assertEqual(s.roles(rows, "weakening"), [["FR", "DE"], ["JP", "FR"]])
        self.assertEqual(s.roles(rows, "direction")[2], ["BR", "JP"])
        self.assertEqual(s.roles(rows, "negative_control"), s.roles(rows, "weakening"))
        with self.assertRaises(ValueError):
            s.roles([{"target_country": "FR", "b_country": "JP"}], "direction")
        with self.assertRaises(ValueError):
            s.memberships("FR", "JP", None, "direction")

    def test_variance_shares_recover_a_target_effect_and_flag_missing_relations(self):
        import random
        rng = random.Random(4)
        rows = []
        for t in range(30):
            e = rng.gauss(0, 1)
            for _ in range(6):
                rows.append({"target_country": f"T{t}", "b_country": f"X{rng.randrange(1000)}",
                             "v": (0.5 ** 0.5) * e + (0.5 ** 0.5) * rng.gauss(0, 1)})
        out = s.variance_shares(rows, "v", ("b_country",))
        self.assertTrue(out["target"]["identifiable"])
        self.assertAlmostEqual(out["target"]["estimate"], 0.5, delta=0.15)
        self.assertFalse(out["cross_role"]["identifiable"])     # no target is a donor
        self.assertIsNone(out["cross_role"]["estimate"])

    def test_eligibility_rules_1_to_4(self):
        located_in = [5628, 528]
        cand = CAND
        own = {10, 11}
        ok = rec(5, 4, 1, other=3.9)          # A best 5 vs best non-A 4.0: gap 1.0
        # Rules 1-3 hold (k = 1), rule 4 holds at exactly 1.0.
        out = s.eligible(located_in + [999, 10], own, cand, ok)
        self.assertEqual((out["eligible"], out["k"]), (True, 1))
        self.assertAlmostEqual(out["gap"], 1.0)
        # Rule 4 fails below 1.0.
        out = s.eligible(located_in + [999, 10], own, cand, rec(5, 4.5, 1))
        self.assertEqual((out["eligible"], out["failed"]), (False, "rule_4_gap"))
        # Rule 3 (immediate token), rule 1 (no prefix), rule 2 (another country first).
        self.assertFalse(s.eligible(located_in + [10], own, cand, ok)["eligible"])
        self.assertFalse(s.eligible([1, 2, 999, 10], own, cand, ok)["eligible"])
        self.assertFalse(s.eligible(located_in + [999, 20, 10], own, cand, ok)["eligible"])
        self.assertEqual(s.GAP_MIN, 1.0)

    def test_memberships(self):
        self.assertEqual(s.memberships("FR", "JP", "BR", "weakening"), ["FR", "JP"])
        self.assertEqual(s.memberships("FR", "JP", "BR", "direction"), ["BR", "FR", "JP"])

    def test_crossover_cancels_a_shared_foreign_shift(self):
        # Both foreign arms lower the target and lift every foreign country by
        # the same amount: no direction.
        arms = {"N": rec(10, 0, 0), "K": rec(10, 0, 0),
                "T": rec(7, 2, 2), "T2": rec(7, 2, 2)}
        self.assertAlmostEqual(s.per_target(arms, CAND, TOK)["Dir"], 0.0)
        # Each donor lifts its own country by 1 more: Dir = 1.
        arms["T"], arms["T2"] = rec(7, 3, 2), rec(7, 2, 3)
        self.assertAlmostEqual(s.per_target(arms, CAND, TOK)["Dir"], 1.0)

    def test_crossover_invariant_to_each_runs_normalizer(self):
        base = {"N": rec(10, 0, 0), "K": rec(10, 0, 0), "T": rec(7, 3, 2), "T2": rec(7, 2, 3)}
        shifted = dict(base, T=rec(7 + 4, 3 + 4, 2 + 4, other=-1, lse=4.0))
        self.assertAlmostEqual(s.per_target(base, CAND, TOK)["Dir"],
                               s.per_target(shifted, CAND, TOK)["Dir"])

    def test_gap_ignores_tokens_shared_with_the_target(self):
        r = rec(5, 4, 1, other=4.5)
        self.assertAlmostEqual(s.gap(r, CAND, {10, 11}), 0.5)

    def test_classify_and_refusals(self):
        self.assertEqual(s.classify(20, {10}, {20}, CAND), "donor")
        self.assertEqual(s.classify(40, {10}, {20}, CAND), "other_country")
        self.assertEqual(s.classify(99, {10}, {20}, CAND), "none")
        with self.assertRaises(ValueError):
            s.per_target({"N": rec(0, 1, 0), "K": rec(0, 0, 0), "T": rec(0, 0, 0),
                          "T2": rec(0, 0, 0)}, CAND, TOK)
        with self.assertRaises(ValueError):
            s.per_target({"N": rec(1, 0, 0)}, CAND, {"A": {10}, "B": {10}, "B2": {30}})

    def test_median_even_and_gate(self):
        self.assertEqual(s.median([1, 2, 3, 4]), 2.5)
        rows = [{"outcome": {"K": "target"}, "retained_K": x} for x in (0.7, 0.8, 0.9, 1.0)]
        self.assertTrue(s.gate(rows))
        rows[0]["outcome"]["K"] = rows[1]["outcome"]["K"] = "none"
        self.assertFalse(s.gate(rows))                 # share 0.5 < 0.70
        self.assertTrue(math.isclose(s.median([0.7, 0.8]), 0.75))


if __name__ == "__main__":
    unittest.main()
