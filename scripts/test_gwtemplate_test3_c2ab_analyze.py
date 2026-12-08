"""Synthetic tests for the C2AB-1 analysis (verdict rule, estimand, deterministic bootstrap)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_test3_c2ab_analyze as an  # noqa: E402
import gwtemplate_test3_stage2_analyze as s2  # noqa: E402

INC = "incomplete: B2 not measured"
B3F = "axis B fail: b3_mean_pass, b3_max_pass"


def groups(ci_cap, ci_cur):
    g = {}
    for rel, ci in (("capital", ci_cap), ("currency_code_iso4217", ci_cur)):
        g[f"C2|{rel}|{s2.POOLED}|L1|validation"] = {"b2_M": {"mean": 0.0 if ci else None, "ci95": ci}}
    return g


S2 = {"C2|capital": {"verdict": INC}, "C2|currency_code_iso4217": {"verdict": B3F}}


class VerdictTests(unittest.TestCase):
    def test_pass_completes_incomplete_only(self):
        v = an.verdicts(groups([-0.1, 0.2], [-0.1, 0.2]), S2)
        self.assertEqual(v["C2|capital"]["final_verdict"], "pass")
        self.assertEqual(v["C2|currency_code_iso4217"]["final_verdict"], B3F)
        self.assertFalse(v["C2|currency_code_iso4217"]["changed_by_amendment"])

    def test_interval_crossing_bound_fails(self):
        v = an.verdicts(groups([-0.1, 0.51], [0, 0]), S2)
        self.assertEqual(v["C2|capital"]["final_verdict"], "axis B fail: b2_pass")
        v = an.verdicts(groups([-0.5, 0.5], [0, 0]), S2)
        self.assertEqual(v["C2|capital"]["final_verdict"], "pass")

    def test_missing_interval_fails(self):
        v = an.verdicts(groups(None, None), S2)
        self.assertEqual(v["C2|capital"]["final_verdict"], "axis B fail: b2_pass")

    def test_never_rescues_b3_fail(self):
        s = {"C2|capital": {"verdict": B3F}, "C2|currency_code_iso4217": {"verdict": B3F}}
        v = an.verdicts(groups([0, 0.1], [0, 0.1]), s)
        self.assertTrue(all(x["final_verdict"] == B3F for x in v.values()))


class Ro:
    pass


class EstimandTests(unittest.TestCase):
    def test_b2_cells_matches_hand_value(self):
        class Cl:
            pos = {1: 0, 2: 1, 3: 2, 4: 3, 9: 4, 8: 5}
            tok = {}

            def t(self, rel, ph, z):
                return {"capital": {"Y": 9, "a1": 90, "b1": 91}, "currency_code_iso4217": {"Y": 8, "a1": 1, "a2": 2, "b1": 3, "b2": 4}}[rel][z]
        ro = lambda xs: {"candidate_logits": xs, "log_normalizer": 0.0}  # noqa: E731
        t = {"id": "x", "run": "capital|P2|Y", "halves": [["a1", "a2"], ["b1", "b2"]]}
        row = {"id": "x", "arms": {"C2A-window-L1": {"readout": ro([5, 4, 1, 1, 0, 0])},
                                   "C2B-window-L1": {"readout": ro([3, 3, 2, 0, 0, 0])}}}
        (c,) = an.b2_cells([t], [row], Cl(), {"a1", "a2", "b1", "b2"}, ("C2A", "C2B"))
        dA = ((5 - 3) + (4 - 3)) / 2
        dB = ((2 - 1) + (0 - 1)) / 2
        self.assertEqual((c["dA"], c["dB"], c["M"]), (dA, dB, (dA + dB) / 2))

    def test_summarise_deterministic(self):
        cells = [{"target": f"T{i}", "relation": r, "phrasing": p, "population": "validation", "M": 0.01 * i, "dA": 0.1, "dB": -0.1}
                 for i in range(20) for r in s2.RELATIONS for p in ("P2", "P3")]
        self.assertEqual(an.summarise(cells), an.summarise(cells))


if __name__ == "__main__":
    unittest.main()
