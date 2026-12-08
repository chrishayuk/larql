"""Synthetic tests for CP3c spans, span admission and analysis bookkeeping (no model)."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwcompress_cp3c as cc  # noqa: E402
import gwcompress_cp3c_analyze as an  # noqa: E402
import gwcompress_cp3c_spans as sp  # noqa: E402
import gwcompress_span_admit as spadm  # noqa: E402

DEC = {236764: ",", 506: " the", 5279: " capital", 3207: " city", 2: "<bos>", 902: "In", 2542: "For", 9: " X", 563: " is"}
RUN2 = {"tokens": [2, 2542, 9, 9, 236764, 506, 5279, 563], "window": [4, 5, 6]}
RUN3 = {"tokens": [2, 902, 9, 236764, 506, 5279, 3207, 563], "window": [3, 4, 5, 6]}


def decode(ids):
    return "".join(DEC[i] for i in ids)


class Spans(unittest.TestCase):
    def test_enumeration(self):
        self.assertEqual(sp.span_tags("P2"), ["W00", "W01", "W02", "W11", "W12", "W22"])
        self.assertEqual(len(sp.span_tags("P3")), 10)
        s = sp.spans(RUN3, "P3")
        self.assertEqual(s["W12"], [4, 5])
        self.assertEqual(s["W03"], [3, 4, 5, 6])
        self.assertEqual(sp.label("P3", "W13"), " the capital city")

    def test_cp3b_map_consistent(self):
        import gwcompress_cp3b_positions as pos
        for run, ph in ((RUN2, "P2"), (RUN3, "P3")):
            a, b = sp.spans(run, ph), pos.spans(run, ph)
            for tag, set_ in sp.CP3B_SET[ph].items():
                self.assertEqual(a[tag], b[set_])

    def test_pairs(self):
        self.assertEqual(len(sp.extension_pairs("P2")), 6)
        self.assertEqual(len(sp.extension_pairs("P3")), 12)
        tm = sp.token_matched()
        self.assertEqual([x[0] for x in tm], sp.span_tags("P2"))
        self.assertEqual(dict((a, b) for a, b, _ in tm)["W02"], "W02")

    def test_inventory(self):
        self.assertEqual(len(cc.arm_names("P2")), 18)
        self.assertEqual(len(cc.arm_names("P3")), 30)
        self.assertEqual(cc.EXPECTED_CANDIDATES, 640)


def plan_for(run, ph):
    run = copy.deepcopy(run)
    t = {"arms": [{"name": f"{k}-window-L1", "vectors": {f"{l}|{p}": f"{k}{l}.{p}" for l in range(34) for p in run["window"]}}
                  for k in ("ID", "C2", "S")]}
    arms = cc.target_arms(t, run, ph)
    return {"layers": 34, "runs": {f"capital|{ph}|X": run}, "targets": [{"id": "t", "run": f"capital|{ph}|X", "arms": arms}]}, arms


def admit(p, ph):
    return spadm.admit_span_plan(p, decode, {ph: cc.arm_names(ph)}, cc.labels(), ("ID", "C2", "S"))


class SpanPlan(unittest.TestCase):
    def test_clean(self):
        for run, ph in ((RUN2, "P2"), (RUN3, "P3")):
            p, _ = plan_for(run, ph)
            self.assertEqual(admit(p, ph), [])

    def test_shifted_span(self):
        p, arms = plan_for(RUN3, "P3")
        a = next(x for x in arms if x["name"] == "C2-W12-L4")
        b = next(x for x in arms if x["name"] == "C2-W23-L4")
        a["target_span"], a["vectors"] = list(b["target_span"]), dict(b["vectors"])
        f = admit(p, "P3")
        self.assertTrue(any("is not window[1..2]" in x for x in f))
        self.assertTrue(any("duplicate of" in x for x in f))

    def test_missing_and_wrong_layer(self):
        p, arms = plan_for(RUN2, "P2")
        arms[:] = [x for x in arms if x["name"] != "S-W01-L4"]
        f = admit(p, "P2")
        self.assertTrue(any("spans missing" in x for x in f))
        p, arms = plan_for(RUN2, "P2")
        a = next(x for x in arms if x["name"] == "S-W11-L4")
        a["vectors"] = {"5|5": "S5.5"}
        self.assertTrue(any("cover exactly" in x for x in admit(p, "P2")))

    def test_wrong_window(self):
        p, _ = plan_for(RUN3, "P3")
        p["runs"]["capital|P3|X"]["tokens"][6] = 563
        self.assertTrue(admit(p, "P3"))


class Analysis(unittest.TestCase):
    def rec(self, ph, tag, Y, out, m):
        return {"kind": "C2", "tag": tag, "layer": 4, "phrasing": ph, "target": Y, "outcome": out, "m_switch": m}

    def test_paired_and_minimal(self):
        A = [self.rec("P2", "W12", "A", "r'(Y)", 3.0), self.rec("P2", "W12", "B", "r(Y)", 1.0)]
        B = [self.rec("P3", "W12", "A", "r(Y)", -1.0), self.rec("P3", "W12", "B", "r(Y)", 0.0)]
        d = an.paired(A, B, lambda a: a["target"])
        self.assertEqual(d, [{"target": "A", "d_switch": 1.0, "d_margin": 4.0}, {"target": "B", "d_switch": 0.0, "d_margin": 1.0}])
        self.assertTrue(an._contains("W03", "W12"))
        self.assertFalse(an._contains("W12", "W12"))
        self.assertFalse(an._contains("W12", "W23"))

    def test_bootstrap_determinism(self):
        D = [{"target": c, "d_switch": float(i % 2), "d_margin": float(i)} for i, c in enumerate("ABCDEF")]
        x = an._boot(D, np.random.default_rng(1))
        y = an._boot(D, np.random.default_rng(1))
        self.assertEqual(x, y)


if __name__ == "__main__":
    unittest.main()
