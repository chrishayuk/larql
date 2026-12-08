"""Tests for the deterministic second-relation cohort rule."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_cohort as c  # noqa: E402


def big(n_classes, per_class, prefix="K"):
    classes = {f"{prefix}{i:02d}": [f"{prefix}{i:02d}-{j}" for j in range(per_class)] for i in range(n_classes)}
    toks = {k: [i] for i, k in enumerate(classes)}
    return classes, toks


class Select(unittest.TestCase):
    def test_maximum_cardinality_beats_coverage(self):
        # A conflicts with B and C; B and C do not conflict: {B, C} wins
        # over {A} even though A covers more countries.
        classes = {"A": ["a1", "a2", "a3", "a4", "a5"], "B": ["b1"], "C": ["c1"]}
        toks = {"A": [1, 2], "B": [1], "C": [2]}
        r = c.select(classes, toks, {"a1", "a2", "a3", "a4", "a5", "b1", "c1"})
        self.assertEqual(r["selected_classes"], ["B", "C"])
        overlap = {e["class"] for e in r["ledger"] if e["reason"].startswith("answer tokens overlap")}
        self.assertEqual(overlap, {"A"})

    def test_tie_break_coverage_then_lexicographic(self):
        classes = {"A": ["a1"], "B": ["b1", "b2"], "Z": ["z1"]}
        toks = {"A": [1], "B": [1], "Z": [9]}
        self.assertEqual(c.select(classes, toks, {"a1", "b1", "b2", "z1"})["selected_classes"], ["B", "Z"])
        classes = {"B": ["b1"], "A": ["a1"], "Z": ["z1"]}
        toks = {"A": [1], "B": [1], "Z": [9]}
        self.assertEqual(c.select(classes, toks, {"a1", "b1", "z1"})["selected_classes"], ["A", "Z"])

    def test_deterministic_regardless_of_input_order(self):
        classes = {f"K{i}": [f"k{i}"] for i in range(10)}
        toks = {f"K{i}": [i // 2] for i in range(10)}
        r1 = c.select(classes, toks, {f"k{i}" for i in range(10)})
        r2 = c.select(dict(reversed(list(classes.items()))), dict(reversed(list(toks.items()))), {f"k{i}" for i in range(10)})
        self.assertEqual(r1["classes"], r2["classes"])

    def test_ineligible_countries_and_empty_classes_ignored(self):
        classes = {"A": ["a1"], "B": ["b1"]}
        toks = {"A": [1], "B": [1]}
        self.assertEqual(c.select(classes, toks, {"b1"})["selected_classes"], ["B"])

    def test_donor_rule_and_thresholds_hold_together(self):
        classes, toks = big(15, 4)
        r = c.select(classes, toks, {k for v in classes.values() for k in v})
        self.assertTrue(r["feasible"])
        self.assertEqual((r["n_countries"], r["n_classes"]), (60, 15))
        classes, toks = big(14, 5)
        self.assertFalse(c.select(classes, toks, {k for v in classes.values() for k in v})["feasible"])
        classes, toks = big(20, 2)
        self.assertFalse(c.select(classes, toks, {k for v in classes.values() for k in v})["feasible"])

    def test_donor_rule_removes_lone_class(self):
        classes = {"A": ["a1", "a2"], "B": ["b1"]}
        toks = {"A": [1], "B": [2]}
        r = c.select(classes, toks, {"a1", "a2", "b1"})
        self.assertEqual(r["countries"], [])
        self.assertTrue(any(e["reason"].startswith("fewer than") for e in r["ledger"]))


class Decide(unittest.TestCase):
    def test_first_feasible_in_order_and_stop(self):
        ok = {"feasible": True}
        no = {"feasible": False}
        self.assertEqual(c.decide([("currency_name", no), ("currency_code_iso4217", ok)])["relation"],
                         "currency_code_iso4217")
        self.assertEqual(c.decide([("currency_name", no), ("currency_code_iso4217", no),
                                   ("country_code_iso3166_alpha3", no)])["relation"], "STOP")

    def test_order_is_frozen(self):
        with self.assertRaises(ValueError):
            c.decide([("currency_code_iso4217", {"feasible": True})])


if __name__ == "__main__":
    unittest.main()
