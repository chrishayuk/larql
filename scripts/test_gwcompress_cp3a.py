"""Synthetic tests for the CP3a screen and propagation bookkeeping (no model)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwcompress_cp3a as cp  # noqa: E402
import gwcompress_cp3a_analyze as an  # noqa: E402
import gwtemplate_test3_stage2_analyze as s2  # noqa: E402


def group(share, ci_lo, p2, p3):
    def g(sh):
        return {"shares": {"r'(Y)": {"mean": sh, "ci95": [ci_lo, 1.0]}, "other_country_r'": {"mean": 0.0}},
                "m_switch": {"mean": 1.0}, "kl_ref": {"mean": 0.1}, "b3_mean": {"mean": 0.0}, "b3_max": {"max": 0.2}}
    return {f"C2|L4|{s2.POOLED}": g(share), "C2|L4|P2": g(p2), "C2|L4|P3": g(p3)}


class Screen(unittest.TestCase):
    def test_reading(self):
        self.assertEqual(an.screen(group(0.9, 0.81, 0.9, 0.9))["C2|L4"]["reading"], "switches at this single layer (screen)")
        self.assertEqual(an.screen(group(0.9, 0.79, 0.9, 0.9))["C2|L4"]["reading"], "does not meet the switching screen")
        self.assertEqual(an.screen(group(0.9, 0.85, 0.55, 1.0))["C2|L4"]["reading"], "does not meet the switching screen")


class Bookkeeping(unittest.TestCase):
    def test_single_selects_one_layer(self):
        a = {"target_span": [5, 6], "vectors": {f"{l}|{p}": f"v{l}{p}" for l in range(34) for p in (5, 6)}}
        b = cp.single(a, 4, "C2-carrier-L4")
        self.assertEqual((b["from_layer"], b["to_layer"]), (5, 4))
        self.assertEqual(b["vectors"], {"4|5": "v45", "4|6": "v46"})
        self.assertNotIn("identity", b)
        self.assertTrue(cp.single(a, 4, "ID-carrier-L4", identity=True)["identity"])

    def test_attach_propagation(self):
        rows = [{"run": "capital|P2|AE", "arms": {
            "C2-carrier-L16": {"band": [16, 16], "target_span": [5, 6, 7], "above_band_changed": ["17|5"] * 17},
            "ID-carrier-L4": {"band": [4, 4], "target_span": [5, 6, 7], "above_band_changed": []}}}]
        arms = [{"target": "AE", "phrasing": "P2", "kind": "C2", "layer": 16}]
        an.attach_propagation(arms, rows, 34)
        self.assertAlmostEqual(arms[0]["above_band_changed_fraction"], 17 / 51)


if __name__ == "__main__":
    unittest.main()
