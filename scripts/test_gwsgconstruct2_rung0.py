"""GW-SG-CONSTRUCT-2 rung 0: ontology rules, scoring contract and the family simulation."""
import unittest
from types import SimpleNamespace

import numpy as np

import gwsgconstruct2_family as family
import gwsgconstruct2_ontology as ontology


class WordTokenizer:
    """One token per whitespace word; `glued` words merge with the word before."""

    def __init__(self, glued=()):
        self.ids, self.glued = {}, set(glued)

    def encode(self, text, add_special_tokens=True):
        merged = []
        for word in text.split():
            if word in self.glued and merged:
                merged[-1] += " " + word
            else:
                merged.append(word)
        return SimpleNamespace(ids=[1] + [self.ids.setdefault(w, len(self.ids) + 2)
                                          for w in merged])


COUNTRIES = {"AA": {"name": "Aland", "continent": "EU"},
             "BB": {"name": "Borduria", "continent": "AS"}}


def city(name, country, admin1, code="PPLA", population=200_000, ascii_name=None):
    return {"name": name, "ascii": ascii_name or name, "code": code, "country": country,
            "admin1": admin1, "population": population}


def region(name, country):
    return {"name": name, "ascii": name, "country": country}


def inventory(regions, cities, tokenizer=None):
    return ontology.region_inventory(COUNTRIES, regions, cities,
                                     ontology.Scorer(tokenizer or WordTokenizer()))


class Scoring(unittest.TestCase):
    def test_each_alias_contributes_its_first_token(self):
        scorer = ontology.Scorer(WordTokenizer())
        one = scorer.first_tokens("The capital of North is", ["Zed City"])
        two = scorer.first_tokens("The capital of North is", ["Zed City", "Zéd City"])
        self.assertEqual(len(one), 1)
        self.assertEqual(len(two), 2)
        self.assertIn(one[0], two)

    def test_identical_alias_spellings_give_one_token(self):
        entry = {"name": "Zed", "ascii": "Zed"}
        self.assertEqual(ontology.aliases(entry), ["Zed"])
        self.assertEqual(ontology.aliases({"name": "Zéd", "ascii": "Zed"}), ["Zéd", "Zed"])

    def test_a_retokenized_boundary_has_no_accepted_tokens(self):
        scorer = ontology.Scorer(WordTokenizer(glued={"Zed"}))
        self.assertIsNone(scorer.first_tokens("The capital of North is", ["Zed"]))


class Regions(unittest.TestCase):
    def reasons(self, regions, cities, tokenizer=None):
        result = inventory(regions, cities, tokenizer)
        return result["funnel"], result["eligible"]

    def test_a_region_with_one_distinct_seat_is_eligible(self):
        funnel, eligible = self.reasons({"AA.01": region("North", "AA")},
                                        [city("Zed", "AA", "01")])
        self.assertEqual(funnel["eligible"], 1)
        self.assertEqual((eligible[0]["seat"], eligible[0]["country"]), ("Zed", "Aland"))
        self.assertEqual(len(eligible[0]["seat_first_tokens"]), 1)

    def test_a_national_capital_counts_as_a_seat_and_other_places_do_not(self):
        funnel, _ = self.reasons({"AA.01": region("North", "AA")},
                                 [city("Zed", "AA", "01", code="PPLC"),
                                  city("Yot", "AA", "01", code="PPL")])
        self.assertEqual(funnel["eligible"], 1)

    def test_each_exclusion_is_counted(self):
        cases = {
            "seat_not_single_valued": ({"AA.01": region("North", "AA")},
                                       [city("Zed", "AA", "01"), city("Yot", "AA", "01")]),
            "region_name_not_unique": ({"AA.01": region("North", "AA"),
                                        "BB.01": region("North", "BB")},
                                       [city("Zed", "AA", "01"), city("Yot", "BB", "01")]),
            "region_name_is_a_country_name": ({"AA.01": region("Borduria", "AA")},
                                              [city("Zed", "AA", "01")]),
            "seat_shares_the_region_name": ({"AA.01": region("Zed", "AA")},
                                            [city("Zed City", "AA", "01")]),
            "answer_begins_with_a_function_word": ({"AA.01": region("North", "AA")},
                                                   [city("La Zed", "AA", "01")]),
            "country_not_in_source": ({"ZZ.01": region("North", "ZZ")},
                                      [city("Zed", "ZZ", "01")]),
        }
        for reason, (regions, cities) in cases.items():
            funnel, eligible = self.reasons(regions, cities)
            with self.subTest(reason=reason):
                self.assertGreaterEqual(funnel.get(reason, 0), 1)
                self.assertEqual(funnel["eligible"], len(eligible))
                self.assertFalse(any(e["region"] in ("Zed", "Borduria") for e in eligible))

    def test_a_missing_seat_and_a_retokenized_boundary_exclude(self):
        funnel, _ = self.reasons({"AA.01": region("North", "AA")}, [])
        self.assertEqual((funnel["seat_not_single_valued"], funnel["eligible"]), (1, 0))
        funnel, _ = self.reasons({"AA.01": region("North", "AA")}, [city("Zed", "AA", "01")],
                                 tokenizer=WordTokenizer(glued={"Zed"}))
        self.assertEqual(funnel["prompt_answer_boundary_retokenized"], 1)

    def test_a_seat_that_shares_the_countrys_first_token_is_excluded(self):
        funnel, _ = self.reasons({"AA.01": region("North", "AA")},
                                 [city("Aland Port", "AA", "01")])
        self.assertEqual(funnel["relations_share_a_first_token"], 1)


class CapAndDiversity(unittest.TestCase):
    def entries(self):
        return [{"code": f"{c}.{i:02d}", "country_code": c, "continent": "EU",
                 "seat_first_tokens": [100 + (i % 3)], "country_first_tokens": [7]}
                for c in ("AA", "BB") for i in range(14)]

    def test_the_cap_keeps_at_most_ten_per_country_and_is_deterministic(self):
        capped = ontology.cap_per_country(self.entries())
        self.assertEqual(len(capped), 20)
        self.assertEqual(capped, ontology.cap_per_country(list(reversed(self.entries()))))

    def test_diversity_counts_shared_first_tokens_and_country_share(self):
        entries = self.entries()[:4]
        summary = ontology.diversity(entries, "seat_first_tokens")
        self.assertEqual(summary["entities"], 4)
        self.assertEqual(summary["answers_whose_first_token_is_shared"], 2)
        self.assertEqual(summary["largest_country_share"], 1.0)


class Family(unittest.TestCase):
    def test_a_split_has_every_contrast_and_eligibility_never_exceeds_its_set(self):
        rng = np.random.default_rng(0)
        contrasts, donor = family.simulate(rng, 80, 0.0, 0.9)
        self.assertEqual(tuple(contrasts), family.NAMES)
        self.assertEqual(sorted(donor.tolist()), list(range(80)))
        self.assertFalse((donor == np.arange(80)).any())
        for difference, eligible, in_set in contrasts.values():
            self.assertEqual(difference.shape, (80, 4))
            self.assertFalse((eligible & ~in_set).any())

    def test_a_two_arm_contrast_keeps_fewer_rows_than_a_target_only_one(self):
        rng = np.random.default_rng(1)
        contrasts, _ = family.simulate(rng, 400, 0.0, 0.85)
        self.assertLess(contrasts["C-R"][1].sum(), contrasts["K-A"][1].sum())

    def test_perfect_natural_accuracy_makes_every_scoring_row_eligible(self):
        rng = np.random.default_rng(2)
        contrasts, _ = family.simulate(rng, 50, 0.0, 1 - 1e-9)
        for _, eligible, in_set in contrasts.values():
            self.assertTrue((eligible == in_set).all())
        self.assertTrue(all(family.covered(contrasts).values()))

    def test_bounds_sit_below_their_points_and_track_the_shortfall(self):
        rng = np.random.default_rng(3)
        equal, donor = family.simulate(rng, 300, 0.0, 0.93)
        lower, points = family.bounds(equal, donor, rng, 400)
        self.assertTrue(all(lower[n] <= points[n] + 1e-12 for n in family.NAMES))
        self.assertAlmostEqual(points["K-N"], 0.0, delta=0.06)
        worse, donor = family.simulate(rng, 300, 0.2, 0.93)
        _, points = family.bounds(worse, donor, rng, 400)
        self.assertAlmostEqual(points["K-N"], -0.2, delta=0.06)
        self.assertGreater(points["C-R"], 0.9)

    def test_low_natural_accuracy_fails_the_coverage_floor(self):
        rng = np.random.default_rng(4)
        contrasts, _ = family.simulate(rng, 100, 0.0, 0.6)
        self.assertFalse(family.covered(contrasts)["C-R"])


if __name__ == "__main__":
    unittest.main()
