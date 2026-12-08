"""Tests for the test 2 analysis on synthetic records (written before execution)."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_test2_analyze as an  # noqa: E402

RELS = ("capital", "currency_code_iso4217")
PH = ("P2", "P3")
COUNTRIES = ("A", "B", "C")
DONORS = {"A": ["B", "C"], "B": ["C", "A"], "C": ["A", "B"]}
TOK = {(r, c): 100 + 10 * i + j for i, r in enumerate(RELS) for j, c in enumerate(COUNTRIES)}
CANDS = sorted(TOK.values()) + [999]


def other(r):
    return RELS[1 - RELS.index(r)]


def ro(tok):
    logits = [5.0 if t == tok else 0.0 for t in CANDS]
    lse = 5.0 + math.log(1 + (len(CANDS) - 1) * math.exp(-5.0))
    return {"next": tok, "candidate_logits": logits, "log_normalizer": lse}


def names():
    out = ["identity"]
    for a in ("L1", "L16"):
        for m in ("window", "word"):
            out += [f"S-{m}-{a}", f"D1-{m}-{a}", f"D2-{m}-{a}", f"E1-{m}-{a}", f"E2-{m}-{a}"]
    return out


def build(rule):
    """rule(kind, map, layer) -> one of 'rY', 'r2Y', 'rX', 'r2X', 'other'."""
    bcells = [{"id": f"{r}|{p}|{c}", "accepted_first_tokens": [TOK[(r, c)]]}
              for r in RELS for p in PH for c in COUNTRIES]
    targets, rows = [], []
    for y in COUNTRIES:
        for r in RELS:
            for p in PH:
                arms, rec = [], {}
                for n in names():
                    arms.append({"name": n})
                    if n == "identity":
                        rec[n] = {"readout": ro(TOK[(r, y)])}
                        continue
                    kind, k, m, layer = an.parse(n)
                    x = y if kind == "S" else DONORS[y][int(k) - 1]
                    o = rule(kind, m, layer)
                    tok = {"rY": TOK[(r, y)], "r2Y": TOK[(other(r), y)], "rX": TOK[(r, x)],
                           "r2X": TOK[(other(r), x)], "other": 999}[o]
                    rec[n] = {"readout": ro(tok)}
                tid = f"t2|{r}|{p}|{y}"
                targets.append({"id": tid, "run": f"{r}|{p}|{y}", "relation": r, "other_relation": other(r),
                                "phrasing": p, "country": y, "donors": DONORS[y], "candidate_set": "u",
                                "arms": arms})
                rows.append({"id": tid, "natural": {"readout": ro(TOK[(r, y)])}, "arms": rec})
    return {"targets": targets, "candidate_sets": {"u": CANDS}}, rows, {"cells": bcells}


class Test(unittest.TestCase):
    def setUp(self):
        an.BOOT = 200

    def test_separable_at_L1_window_only(self):
        def rule(kind, m, layer):
            if kind == "E":
                return "rY"
            if layer == 1 and m == "window":
                return "r2Y"
            if kind == "D" and layer == 16:
                return "r2X"
            return "rY"
        plan, rows, bp = build(rule)
        arms = an.per_arm(plan, rows, bp)
        self.assertEqual(len(arms), 3 * 2 * 2 * 20)
        g = an.summarise(arms)["groups"]
        k = "capital|P2|window|L1"
        self.assertEqual(g[k]["D"]["shares"]["r'(Y)"]["mean"], 1.0)
        self.assertEqual(g[k]["decisive_D_rY_minus_D_rX"]["mean"], 1.0)
        self.assertEqual(g[k]["S"]["shares"]["r'(Y)"]["mean"], 1.0)
        self.assertEqual(g[k]["S_minus_D_rY"]["mean"], 0.0)
        self.assertEqual(g[k]["E"]["shares"]["r(Y)"]["mean"], 1.0)
        k16 = "currency_code_iso4217|P2+P3|window|L16"
        self.assertEqual(g[k16]["D"]["shares"]["r'(X')"]["mean"], 1.0)
        self.assertEqual(g[k16]["decisive_D_rY_minus_D_rX"]["mean"], -1.0)
        self.assertEqual(g[k16]["S"]["shares"]["r(Y)"]["mean"], 1.0)
        ww = g["capital|P3|window_minus_word|L1"]
        self.assertEqual(ww["D r'(Y)"]["mean"], 1.0)
        self.assertEqual(ww["S r'(Y)"]["mean"], 1.0)
        self.assertEqual(ww["E r(X')"]["mean"], 0.0)

    def test_measures_and_references(self):
        plan, rows, bp = build(lambda kind, m, layer: "r2Y")
        arms = an.per_arm(plan, rows, bp)
        d = next(a for a in arms if a["kind"] == "D")
        self.assertEqual(d["outcome"], "r'(Y)")
        self.assertAlmostEqual(d["kl_separable"], 0.0, places=12)
        self.assertGreater(d["kl_carried"], 1.0)
        self.assertAlmostEqual(d["lp_rel"]["r'(Y)"], 5.0, places=6)
        self.assertAlmostEqual(d["lp_rel"]["r(Y)"], -5.0, places=6)
        s = next(a for a in arms if a["kind"] == "S")
        self.assertEqual(set(s["lp_rel"]), {"r(Y)", "r'(Y)"})

    def test_entity_leak_and_other(self):
        plan, rows, bp = build(lambda kind, m, layer: "rX" if kind == "E" else "other")
        g = an.summarise(an.per_arm(plan, rows, bp))["groups"]
        k = "capital|P2+P3|word|L16"
        self.assertEqual(g[k]["E"]["shares"]["r(X')"]["mean"], 1.0)
        self.assertEqual(g[k]["D"]["shares"]["other"]["mean"], 1.0)
        self.assertEqual(g[k]["S"]["shares"]["other"]["mean"], 1.0)
        self.assertEqual(g[k]["E"]["shares"]["r(X')"]["ci95"], [1.0, 1.0])

    def test_order_enforced(self):
        plan, rows, bp = build(lambda *a: "rY")
        with self.assertRaises(ValueError):
            an.per_arm(plan, rows[::-1], bp)


if __name__ == "__main__":
    unittest.main()
