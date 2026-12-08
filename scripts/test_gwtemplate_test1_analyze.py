"""Tests for the test 1 analysis on synthetic records."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_test1_analyze as a  # noqa: E402

PH = a.PH
CANDS = [10, 20, 30, 40]
ACC = {"Y": 10, "Z": 20, "X1": 30, "X2": 40}


def ro(best):
    logits = [5.0 if t == ACC[best] else 0.0 for t in CANDS]
    lse = 5.0 + math.log(1 + 3 * math.exp(-5.0))
    return {"next": ACC[best], "candidate_logits": logits, "log_normalizer": lse}


def build(redirect_rule):
    """redirect_rule(i, j) -> whether an x arm from Pi into Pj redirects."""
    bcells, brec, targets, rows = [], {}, [], []
    countries = {"Y": ["X1", "X2"], "Z": ["X1", "X2"]}
    for c in ("Y", "Z", "X1", "X2"):
        for p in PH:
            bcells.append({"id": f"r|{p}|{c}", "accepted_first_tokens": [ACC[c]]})
            brec[f"r|{p}|{c}"] = ro(c)
    for y, ds in countries.items():
        for pj in PH:
            arms, rec = [{"name": "identity"}], {"identity": {"readout": ro(y)}}
            for k, x in enumerate(ds, 1):
                for pi in PH:
                    arms.append({"name": f"x{k}-{pi}"})
                    rec[f"x{k}-{pi}"] = {"readout": ro(x if redirect_rule(pi, pj) else y)}
            for pi in PH:
                if pi != pj:
                    arms.append({"name": f"self-{pi}"})
                    rec[f"self-{pi}"] = {"readout": ro(y)}
                    for k, x in enumerate(ds, 1):
                        arms.append({"name": f"nm{k}-{pi}"})
                        rec[f"nm{k}-{pi}"] = {"readout": ro(x)}
            tid = f"t1|r|{pj}|{y}"
            targets.append({"id": tid, "relation": "r", "phrasing": pj, "country": y, "donors": ds,
                            "candidate_set": "r", "arms": arms})
            rows.append({"id": tid, "natural": {"readout": ro(y)}, "arms": rec})
    plan = {"targets": targets, "candidate_sets": {"r": CANDS}}
    return plan, rows, {"cells": bcells}, brec


class Test(unittest.TestCase):
    def setUp(self):
        a.BOOT = 200

    def test_measures(self):
        m = a.arm_measures(ro("X1"), ro("Y"), ro("X1"), CANDS, {30}, {10})
        self.assertTrue(m["redirect"])
        self.assertFalse(m["retain"])
        self.assertAlmostEqual(m["donor_gain"], 5.0, places=6)
        self.assertAlmostEqual(m["target_loss"], 5.0, places=6)
        self.assertAlmostEqual(m["kl_to_intended"], 0.0, places=9)

    def test_asymmetric_matrix(self):
        rule = lambda i, j: i == j or (i, j) == ("P2", "P3")
        plan, rows, bp, br = build(rule)
        rep = a.summarise(a.per_arm(plan, rows, bp, br))["r"]
        self.assertEqual(rep["matrix_redirect"]["P2->P3"]["redirect"], 1.0)
        self.assertEqual(rep["matrix_redirect"]["P3->P2"]["redirect"], 0.0)
        self.assertEqual(rep["matrix_redirect"]["P1->P1"]["n"], 4)
        self.assertEqual(rep["primary_P2_P3"]["asymmetry"]["mean"], 1.0)
        self.assertEqual(rep["cross_minus_diagonal"]["P3->P2 minus P2->P2"]["mean"], -1.0)
        self.assertEqual(rep["same_entity"]["P1->P2"]["retain"], 1.0)
        self.assertEqual(rep["magnitude"]["P3->P2 nm minus x"]["mean"], 1.0)

    def test_symmetric_matrix(self):
        plan, rows, bp, br = build(lambda i, j: True)
        rep = a.summarise(a.per_arm(plan, rows, bp, br))["r"]
        for k, v in rep["asymmetry"].items():
            self.assertEqual(v["mean"], 0.0, k)
        self.assertEqual(rep["matrix_redirect"]["P1->P3"]["ci95"], [1.0, 1.0])

    def test_order_enforced(self):
        plan, rows, bp, br = build(lambda i, j: True)
        with self.assertRaises(ValueError):
            a.per_arm(plan, rows[::-1], bp, br)


if __name__ == "__main__":
    unittest.main()
