"""Tests for the post-hoc test 1 continuous analysis on synthetic arms."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_test1_continuous as c  # noqa: E402

PH = c.PH


def arms(gain):
    """gain(i, j) -> donor_gain of an x arm from Pi into Pj."""
    out = []
    for y in ("A", "B", "C"):
        for d in ("1", "2"):
            for i in PH:
                for j in PH:
                    out.append({"relation": "r", "target": y, "donor": y + d, "kind": "x", "donor_index": d,
                                "from": i, "to": j, "donor_gain": gain(i, j), "target_loss": 1.0,
                                "kl_to_intended": 0.1 if i == j else 0.3})
        for i in PH:
            for j in PH:
                if i != j:
                    out.append({"relation": "r", "target": y, "donor": y, "kind": "self", "donor_index": None,
                                "from": i, "to": j, "donor_gain": 0.0, "target_loss": 0.0,
                                "kl_to_intended": 0.01})
    return out


class Test(unittest.TestCase):
    def test_paired_differences(self):
        r = c.analyse(arms(lambda i, j: 10.0 if i == j else (7.0 if (i, j) == ("P2", "P3") else 10.0)), boot=200)["r"]
        cm = r["cross_minus_diagonal"]
        self.assertEqual(cm["P2->P3 minus P3->P3"]["donor_gain"]["mean"], -3.0)
        self.assertEqual(cm["P2->P3 minus P3->P3"]["donor_gain"]["ci95_mean"], [-3.0, -3.0])
        self.assertEqual(cm["P3->P2 minus P2->P2"]["donor_gain"]["mean"], 0.0)
        self.assertEqual(cm["P2->P3 minus P3->P3"]["donor_gain"]["n"], 6)
        self.assertAlmostEqual(cm["P1->P2 minus P2->P2"]["kl_to_intended"]["mean"], 0.2)
        self.assertAlmostEqual(r["same_entity_kl"]["P1->P3"]["mean"], 0.01)
        self.assertEqual(r["diagonal"]["P2->P2"]["donor_gain"]["mean"], 10.0)


if __name__ == "__main__":
    unittest.main()
