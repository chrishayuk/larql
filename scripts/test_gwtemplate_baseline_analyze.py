"""Tests for the bound natural-baseline analysis."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_baseline_analyze as a  # noqa: E402
import gwtemplate_cohort as cohort  # noqa: E402


def row(cid, nxt, cand_logits, cont=(1,)):
    return {"id": cid, "continuation": list(cont), "readout": {"next": nxt, "candidate_logits": cand_logits}}


class Eligibility(unittest.TestCase):
    def test_gap_and_first_token(self):
        c = {"id": "x", "accepted_first_tokens": [10]}
        self.assertTrue(a.eligibility(c, row("x", 10, [5.0, 3.9]), [10, 20])["eligible"])
        self.assertFalse(a.eligibility(c, row("x", 10, [5.0, 4.1]), [10, 20])["eligible"])  # gap < 1
        self.assertTrue(a.eligibility(c, row("x", 10, [5.0, 4.0]), [10, 20])["eligible"])  # gap == 1
        e = a.eligibility(c, row("x", 99, [5.0, 1.0]), [10, 20])  # greedy outside the candidates
        self.assertFalse(e["first_token_accepted"])
        self.assertFalse(e["eligible"])

    def test_accepted_must_be_candidate(self):
        with self.assertRaises(ValueError):
            a.eligibility({"id": "x", "accepted_first_tokens": [7]}, row("x", 7, [1.0]), [10])


class Exact(unittest.TestCase):
    def test_forms(self):
        self.assertTrue(a.exact(" Paris.", ["Paris"])["exact_answer"])
        self.assertFalse(a.exact(" **Paris**", ["Paris"])["exact_answer"])
        e = a.exact(" Sri Jayawarden", ["Sri Jayawardenepura Kotte"])
        self.assertEqual((e["exact_answer"], e["continuation_exhausted"]), (False, True))
        self.assertTrue(a.exact(" euros", a.answer_forms("currency_name", {"currency_name": "Euro"}))["exact_answer"])


class Analyse(unittest.TestCase):
    def build(self, n_classes=16, per_class=4, second_ok=True):
        countries, cells, rows = {}, [], []
        cand = {}
        for rel in ("capital",) + cohort.FALLBACK_ORDER:
            cand[rel] = []
        k = 0
        for ci in range(n_classes):
            for j in range(per_class):
                iso = f"C{k:03d}"
                k += 1
                countries[iso] = {"iso": iso, "iso3": f"X{iso}", "capital": f"Cap{iso}",
                                  "currency_name": f"Cur{ci:02d}", "currency_code": f"K{ci:02d}"}
                for ri, rel in enumerate(("capital",) + cohort.FALLBACK_ORDER):
                    if rel in ("currency_name", "currency_code_iso4217"):
                        tid = 1000 * (ri + 1) + ci
                    else:
                        tid = 1000 * (ri + 1) + 100 + k
                    if tid not in cand[rel]:
                        cand[rel].append(tid)
                    for p in a.PHRASINGS:
                        cid = f"{rel}|{p}|{iso}"
                        cells.append({"id": cid, "relation_name": rel, "phrasing": p, "country": iso,
                                      "candidate_set": rel, "accepted_first_tokens": [tid]})
                        good = second_ok or rel == "capital"
                        rows.append((cid, rel, tid if good else -1))
        plan = {"cells": cells, "candidate_sets": cand}
        out = []
        for cid, rel, tid in rows:
            logits = [10.0 if t == tid else 0.0 for t in cand[rel]]
            out.append(row(cid, tid, logits))
        return plan, out, countries

    def test_feasible_currency_name_is_chosen(self):
        plan, rows, countries = self.build()
        rep = a.analyse(plan, rows, countries, lambda ids: "x")
        self.assertEqual(rep["decision"]["relation"], "currency_name")
        self.assertEqual(rep["eligibility_matrix"]["capital"]["P1"]["eligible"], 64)
        self.assertEqual(rep["intersections"]["capital"]["eligible_all_three"], 64)
        self.assertEqual(set(rep["second_relation_cohorts"]), set(cohort.FALLBACK_ORDER))

    def test_stop_when_nothing_feasible(self):
        plan, rows, countries = self.build(second_ok=False)
        rep = a.analyse(plan, rows, countries, lambda ids: "x")
        self.assertEqual(rep["decision"]["relation"], "STOP")
        self.assertEqual(rep["intersections"]["capital"]["eligible_all_three"], 64)

    def test_records_must_match_plan(self):
        plan, rows, countries = self.build()
        with self.assertRaises(ValueError):
            a.analyse(plan, rows[1:], countries, lambda ids: "x")


if __name__ == "__main__":
    unittest.main()
