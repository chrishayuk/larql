"""Synthetic tests for CP3b positions, sub-window admission and analysis bookkeeping (no model)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwcompress_cp3b as cp  # noqa: E402
import gwcompress_cp3b_analyze as an  # noqa: E402
import gwcompress_cp3b_positions as pos  # noqa: E402
import gwcompress_subspan_admit as sadm  # noqa: E402

DEC = {236764: ",", 506: " the", 5279: " capital", 3207: " city", 2: "<bos>", 902: "In", 2542: "For", 9: " X", 563: " is"}
RUN2 = {"tokens": [2, 2542, 9, 9, 236764, 506, 5279, 563], "window": [4, 5, 6]}
RUN3 = {"tokens": [2, 902, 9, 236764, 506, 5279, 3207, 563], "window": [3, 4, 5, 6]}


def decode(ids):
    return "".join(DEC[i] for i in ids)


class Positions(unittest.TestCase):
    def test_p2(self):
        sp = pos.spans(RUN2, "P2")
        self.assertEqual(sp, {"REL": [6], "LAST": [6], "LAST2": [5, 6], "FULL": [4, 5, 6], "CTRL": [4]})
        self.assertEqual(pos.executed_sets("P2"), ["REL", "LAST2", "FULL", "CTRL"])

    def test_p3(self):
        sp = pos.spans(RUN3, "P3")
        self.assertEqual(sp, {"REL": [5], "LAST": [6], "LAST2": [5, 6], "FULL": [3, 4, 5, 6], "CTRL": [3]})
        self.assertEqual(pos.executed_sets("P3"), list(pos.SETS))

    def test_wrong_window_refused(self):
        with self.assertRaises(ValueError):
            pos.spans(RUN3, "P2")

    def test_inventory_counts(self):
        self.assertEqual(len(cp.arm_names("P2")) - 1, 40)
        self.assertEqual(len(cp.arm_names("P3")) - 1, 50)
        self.assertEqual(20 * 40 + 20 * 50, cp.EXPECTED_CANDIDATES)


def plan_for(run, ph):
    t = {"arms": [{"name": f"{k}-window-L1", "vectors": {f"{l}|{p}": f"{k}{l}.{p}" for l in range(34) for p in run["window"]}}
                  for k in ("ID", "C2", "S")]}
    arms = cp.target_arms(t, run, ph)
    return {"layers": 34, "runs": {f"capital|{ph}|X": run}, "targets": [{"id": "t", "run": f"capital|{ph}|X", "arms": arms}]}, arms


class SubspanPlan(unittest.TestCase):
    def test_clean(self):
        for run, ph in ((RUN2, "P2"), (RUN3, "P3")):
            p, _ = plan_for(run, ph)
            self.assertEqual(sadm.admit_subspan_plan(p, decode, {ph: cp.arm_names(ph)}), [])

    def test_duplicate_and_wrong_position(self):
        p, arms = plan_for(RUN2, "P2")
        rel = next(a for a in arms if a["name"] == "C2-REL-L4")
        arms.append(dict(rel, name="C2-LAST-L4"))
        f = sadm.admit_subspan_plan(p, decode, {"P2": cp.arm_names("P2")})
        self.assertTrue(any("duplicate of C2-REL-L4" in x for x in f))
        arms.pop()
        rel["target_span"] = [5]
        f = sadm.admit_subspan_plan(p, decode, {"P2": cp.arm_names("P2")})
        self.assertTrue(any("is not REL" in x for x in f))


class SubspanRecords(unittest.TestCase):
    def setUp(self):
        self.plan = {"layers": 34, "runs": {"capital|P3|X": RUN3}, "targets": [{"id": "t", "run": "capital|P3|X", "arms": [
            {"name": "C2-REL-L4", "from_layer": 5, "to_layer": 4, "target_span": [5], "vectors": {"4|5": "v"}}]}]}
        cap = {f"{l}|{p}": f"n{l}{p}" for l in range(34) for p in RUN3["window"]}

        class Caps:
            entries = {"capital|P3|X": {"vector_sha256": cap}}
        self.caps = Caps
        sc = dict(cap)
        for l in range(4, 34):
            sc[f"{l}|5"] = f"c{l}"
        for l in range(5, 34):
            sc[f"{l}|6"] = f"d{l}"  # after the span, above the layer: may change
        self.rows = [{"id": "t", "arms": {"C2-REL-L4": {"span_carrier_sha256": sc}}}]

    def test_clean_and_causal_allowance(self):
        self.assertEqual(sadm.admit_subspan_records(self.plan, self.rows, self.caps), [])

    def test_after_span_at_layer_refused(self):
        self.rows[0]["arms"]["C2-REL-L4"]["span_carrier_sha256"]["4|6"] = "x"
        self.assertTrue(sadm.admit_subspan_records(self.plan, self.rows, self.caps))

    def test_before_span_above_refused(self):
        self.rows[0]["arms"]["C2-REL-L4"]["span_carrier_sha256"]["20|4"] = "x"
        self.assertTrue(sadm.admit_subspan_records(self.plan, self.rows, self.caps))


class Analysis(unittest.TestCase):
    def rec(self, ph, tag, Y, out, m):
        return {"kind": "C2", "tag": tag, "layer": 4, "phrasing": ph, "target": Y, "outcome": out, "m_switch": m}

    def test_alias_relabel_and_paired(self):
        arms = [self.rec("P2", "REL", "A", "r'(Y)", 3.0), self.rec("P2", "CTRL", "A", "r(Y)", -1.0),
                self.rec("P3", "LAST", "A", "r'(Y)", 2.0)]
        full = an.with_aliases(arms)
        last = [a for a in full if a["tag"] == "LAST"]
        self.assertEqual(len(last), 2)
        self.assertEqual(sum(1 for a in last if a.get("alias_of") == "REL"), 1)
        d = an.paired(full, "C2", 4, "REL", "CTRL", "P2")
        self.assertEqual(d, [{"target": "A", "phrasing": "P2", "d_switch": 1.0, "d_margin": 4.0}])
        self.assertEqual(an.paired(full, "C2", 4, "REL", "LAST", "P2"), [])


if __name__ == "__main__":
    unittest.main()
