#!/usr/bin/env python3
"""Tests for scripts/gwbreadcrumb2_population.py. No model is run."""
from __future__ import annotations

import collections
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwbreadcrumb2_population as pop  # noqa: E402

TOKENIZER = Path("/Users/christopherhay/chris-models/gemma3-4b-it.vindex3/tokenizer.json")


def context(units, countries=("France",), admin1=("Normandy",), prior=()):
    c = {"country_names": {pop.fold(n) for n in countries},
         "admin1_names": {pop.fold(n) for n in admin1},
         "countries_by_name": collections.defaultdict(set),
         "count_in_country": collections.Counter(), "prior": {pop.fold(n) for n in prior}}
    for u in units:
        f, cc = pop.fold(u["ascii"]), u["code"].split(".")[0]
        c["countries_by_name"][f].add(cc)
        c["count_in_country"][(cc, f)] += 1
    return c


def unit(code, name):
    return {"code": code, "name": name, "ascii": name, "geonameid": 1}


COUNTRIES = {"FR": {"name": "France", "continent": "EU"},
             "BE": {"name": "Belgium", "continent": "EU"}}
ADMIN1 = {"FR.11": {"name": "Normandy", "ascii": "Normandy"},
          "BE.02": {"name": "Flanders", "ascii": "Flanders"}}


class SourceRules(unittest.TestCase):
    def reasons(self, u, units=None, **kw):
        units = units or [u]
        return pop.reasons_from_source(u, COUNTRIES, ADMIN1, context(units, **kw))

    def test_clean_name_passes(self):
        self.assertEqual(self.reasons(unit("FR.11.76", "Calvados")), [])

    def test_unknown_country_and_parent(self):
        self.assertEqual(self.reasons(unit("XX.01.01", "Somewhere")),
                         ["country_not_in_source", "parent_admin1_not_in_source"])

    def test_plain_latin(self):
        for bad in ("", "Paris (75)", "Zone 3", "Ville/Stadt", "Ain,", "Москва"):
            self.assertIn("name_not_plain_latin", self.reasons(unit("FR.11.01", bad)), bad)
        for good in ("Saint-Lo", "L'Aigle", "St. Denis", "A"):
            self.assertNotIn("name_not_plain_latin", self.reasons(unit("FR.11.01", good)), good)

    def test_country_name_equal_and_contained(self):
        self.assertIn("name_is_a_country_name", self.reasons(unit("FR.11.01", "france")))
        self.assertIn("name_contains_a_country_name",
                      self.reasons(unit("FR.11.01", "Ile-de-France")))
        # Whole words only: "Francell" does not contain "France".
        self.assertEqual(self.reasons(unit("FR.11.01", "Francell")), [])

    def test_first_level_name(self):
        self.assertIn("name_is_a_first_level_name", self.reasons(unit("FR.11.01", "Normandy")))

    def test_shared_and_duplicated(self):
        a, b, c = unit("FR.11.01", "Orne"), unit("BE.02.01", "Orne"), unit("FR.11.02", "Orne")
        self.assertIn("name_shared_across_countries", self.reasons(a, [a, b]))
        self.assertIn("name_duplicated_within_country", self.reasons(a, [a, c]))
        self.assertNotIn("name_shared_across_countries", self.reasons(a, [a, c]))

    def test_previously_run(self):
        self.assertIn("name_previously_run",
                      self.reasons(unit("FR.11.01", "Calvados"), prior=("calvados",)))


class Phrases(unittest.TestCase):
    def test_contains_phrase(self):
        self.assertTrue(pop.contains_phrase("Papua New Guinea Highlands", "New Guinea"))
        self.assertFalse(pop.contains_phrase("Newark", "New"))
        self.assertTrue(pop.contains_phrase("Saint-Martin", "Martin"))


class CandidateSet(unittest.TestCase):
    def test_extends_breadcrumb1_with_admin2_tokens(self):
        inventory = {"entities": [{"country_code": "FR", "accepted": [5000001]},
                                  {"country_code": "FR", "accepted": [5000001]},
                                  {"country_code": "ZZ", "accepted": [5000002]}]}
        body = pop.candidate_set(inventory)
        sealed = json.loads((pop.ROOT / pop.SEALED_BREADCRUMB1).read_text())
        self.assertTrue(set(sealed["candidate_token_ids"]) <= set(body["candidate_token_ids"]))
        self.assertEqual(body["added_from_admin2"], [5000001, 5000002])
        self.assertEqual(body["admin2_country_tokens"]["FR"], [5000001])


@unittest.skipUnless(TOKENIZER.exists(), "container tokenizer not present")
class SameScoringContract(unittest.TestCase):
    """The builder's tokenisation reproduces the frozen first-level inventory."""

    def test_reproduces_construct2_cells(self):
        from tokenizers import Tokenizer

        tokens = pop.Tokens(Tokenizer.from_file(str(TOKENIZER)))
        body = json.loads((pop.ROOT / "bench/gw-sg-construct-2/population.json").read_text())
        checked = 0
        for e in body["entities"][:60]:
            cell = e["cells"]["country|canonical"]
            ids = tokens.prompt(e["region"])
            self.assertEqual(ids, cell["token_ids"], e["code"])
            prompt = pop.TEMPLATE.format(subject=e["region"])
            self.assertEqual([tokens.country(ids, prompt, e["country"])], cell["accepted"],
                             e["code"])
            self.assertEqual(ids[:4], pop.HEAD)
            self.assertEqual(ids[-1], pop.IS)
            checked += 1
        self.assertEqual(checked, 60)


if __name__ == "__main__":
    unittest.main()
