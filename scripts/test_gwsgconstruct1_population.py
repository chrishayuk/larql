"""GW-SG-CONSTRUCT-1 confirmation-population feasibility: rules and the committed manifest."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import gwsgconstruct1_population as population

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "bench/gw-sg-construct-1/population.json"
GWV2 = ROOT / "bench/gw-v2/gemma3-4b-it-phase1/input.jsonl"


class WordTokenizer:
    """One token per whitespace-separated word; ids assigned on first sight."""

    def __init__(self, glued=()):
        self.ids, self.glued = {}, set(glued)

    def encode(self, text, add_special_tokens=True):
        words = text.split()
        # A glued answer merges with the word before it, as a real tokenizer
        # can when the boundary is not a clean token boundary.
        merged = []
        for word in words:
            if word in self.glued and merged:
                merged[-1] += " " + word
            else:
                merged.append(word)
        return SimpleNamespace(ids=[1] + [self.ids.setdefault(w, len(self.ids) + 2) for w in merged])


def country(cca3, name, capital=("Cap",), languages=None, independent=True, un=True):
    return {"cca3": cca3, "name": {"common": name, "official": name}, "altSpellings": [],
            "independent": independent, "unMember": un, "capital": list(capital),
            "languages": {"xx": "Lang"} if languages is None else languages}


class Rules(unittest.TestCase):
    def assess(self, entry, gwv2=None, tokenizer=None):
        return population.assess(entry, tokenizer or WordTokenizer(), gwv2 or {})

    def test_a_single_valued_sovereign_outside_gwv2_is_eligible_with_four_cells(self):
        reasons, cells = self.assess(country("AAA", "Aland"))
        self.assertEqual(reasons, [])
        self.assertEqual(sorted(cells), ["capital-canonical", "capital-question",
                                         "language-canonical", "language-question"])
        self.assertEqual(len(cells["capital-canonical"]["target_token_ids"]), 1)

    def test_every_applicable_reason_is_recorded(self):
        entry = country("AAA", "Aland", capital=("A", "B"), languages={"a": "X", "b": "Y"},
                        un=False)
        reasons, cells = self.assess(entry, gwv2={"AAA": "test"})
        self.assertEqual(reasons, [population.NOT_SOVEREIGN, population.IN_GWV2,
                                   population.IN_BRIDGE_1B, population.CAPITAL_COUNT,
                                   population.LANGUAGE_COUNT])
        self.assertIsNone(cells)

    def test_sg_discovery_and_replication_countries_are_excluded_and_precheck_only_kept(self):
        entry = country("AAA", "Aland")
        for tier, reason in population.SG_EXCLUDED.items():
            reasons, cells = population.assess(entry, WordTokenizer(), {}, {"AAA": tier})
            self.assertEqual((reasons, cells), ([reason], None))
        reasons, cells = population.assess(entry, WordTokenizer(), {}, {"AAA": "precheck_only"})
        self.assertEqual(reasons, [])
        self.assertIsNotNone(cells)

    def test_a_gwv2_train_subject_is_excluded_but_not_as_bridge_held_out(self):
        reasons, _ = self.assess(country("AAA", "Aland"), gwv2={"AAA": "train"})
        self.assertEqual(reasons, [population.IN_GWV2])

    def test_no_capital_or_no_language_is_not_single_valued(self):
        self.assertEqual(self.assess(country("AAA", "Aland", capital=()))[0],
                         [population.CAPITAL_COUNT])
        self.assertEqual(self.assess(country("AAA", "Aland", languages={}))[0],
                         [population.LANGUAGE_COUNT])

    def test_a_retokenized_boundary_excludes(self):
        reasons, _ = self.assess(country("AAA", "Aland"), tokenizer=WordTokenizer(glued={"Cap"}))
        self.assertEqual(reasons, [population.TOKENIZER])

    def test_a_shared_first_answer_token_excludes(self):
        entry = country("AAA", "Aland", capital=("Same",), languages={"xx": "Same"})
        self.assertEqual(self.assess(entry)[0], [population.SAME_FIRST_TOKEN])

    def test_sg_names_resolve_through_aliases_and_the_override(self):
        countries = [country(f"C{i:02d}", name) for i, name in enumerate(
            n for names in population.SG_SETS.values() for n in names if n != "Turkey")]
        countries.append(country("TUR", "Türkiye"))
        resolved = population.sg_membership(countries)
        self.assertEqual(resolved["TUR"], "replication")
        self.assertEqual(len(resolved), sum(len(v) for v in population.SG_SETS.values()))
        with self.assertRaises(population.PopulationError):
            population.sg_membership(countries[:-1])   # the override's target is absent
        with self.assertRaises(population.PopulationError):
            population.sg_membership(countries[1:])    # a name is absent


@unittest.skipUnless(MANIFEST.exists(), "feasibility manifest not present")
class CommittedManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.inventory = {e["country_id"]: e for e in cls.manifest["inventory"]}

    def test_no_model_was_executed(self):
        self.assertEqual(set(self.manifest["model_execution"].values()), {0})

    def test_the_inventory_accounts_for_every_source_country(self):
        counts = self.manifest["counts"]
        self.assertEqual(len(self.inventory), counts["source_countries"])
        eligible = [e for e in self.inventory.values() if e["eligible"]]
        self.assertEqual(len(eligible), counts["eligible"])
        self.assertTrue(all((not e["exclusion_reasons"]) == e["eligible"]
                            for e in self.inventory.values()))

    def test_no_eligible_subject_is_a_gwv2_subject(self):
        gwv2 = {json.loads(line)["subject_id"]
                for line in GWV2.read_text(encoding="utf-8").splitlines() if line.strip()}
        eligible = {c for c, e in self.inventory.items() if e["eligible"]}
        self.assertEqual(len(gwv2), 74)
        self.assertFalse(eligible & gwv2)
        self.assertTrue(all(self.inventory[c]["prior_populations"]["gwv2_split"] is None
                            for c in eligible))

    def by_name(self, name):
        matches = [e for e in self.inventory.values() if e["subject"] == name]
        self.assertEqual(len(matches), 1, name)
        return matches[0]

    def test_every_sg_discovery_and_replication_country_is_excluded_by_name(self):
        expected = {"arc": population.SG_EXCLUDED["arc"],
                    "replication": population.SG_EXCLUDED["replication"]}
        names = {"Turkey": "Türkiye"}
        for tier, reason in expected.items():
            for name in population.SG_SETS[tier]:
                entry = self.by_name(names.get(name, name))
                self.assertFalse(entry["eligible"], name)
                self.assertIn(reason, entry["exclusion_reasons"], name)
                self.assertEqual(entry["prior_populations"]["sg_line"], tier)
        self.assertEqual(sum(len(population.SG_SETS[t]) for t in expected), 14)

    def test_the_sg_precheck_only_countries_are_retained(self):
        for name in population.SG_SETS["precheck_only"]:
            entry = self.by_name(name)
            self.assertTrue(entry["eligible"], name)
            self.assertEqual(entry["prior_populations"]["sg_line"], "precheck_only")

    def test_every_bridge_1b_held_out_subject_is_excluded(self):
        held_out = {json.loads(line)["subject_id"]
                    for line in GWV2.read_text(encoding="utf-8").splitlines()
                    if line.strip() and json.loads(line)["split"] in ("validation", "test")}
        self.assertEqual(len(held_out), 30)
        for country_id in held_out:
            entry = self.inventory[country_id]
            self.assertFalse(entry["eligible"])
            self.assertIn(population.IN_BRIDGE_1B, entry["exclusion_reasons"])

    def test_the_approved_pool_is_thirty_two(self):
        self.assertEqual(self.manifest["counts"]["eligible"], 32)
        self.assertTrue(self.manifest["feasible"])
        self.assertEqual(self.manifest["eligible_under_other_rules"]["without_the_sg_exclusion"],
                         44)

    def test_the_split_is_fifteen_fifteen_and_two_reserve_following_the_rank(self):
        split = self.manifest["split"]
        ranked = [e["country_id"] for e in self.manifest["eligible_subjects"]]
        self.assertEqual(ranked, sorted(ranked, key=population.order))
        self.assertEqual(set(split), set(ranked))
        self.assertEqual([split[c] for c in ranked[:15]], ["validation"] * 15)
        self.assertEqual([split[c] for c in ranked[15:30]], ["test"] * 15)
        self.assertEqual([split[c] for c in ranked[30:]], ["reserve"] * 2)

    def test_the_entity_donor_map_is_a_derangement_within_each_split(self):
        donors, split = self.manifest["entity_donor"], self.manifest["split"]
        executed = {c for c, s in split.items() if s != "reserve"}
        self.assertEqual(set(donors), executed)
        self.assertEqual(len(set(donors.values())), len(donors))
        for target, donor in donors.items():
            self.assertNotEqual(target, donor)
            self.assertEqual(split[target], split[donor])

    def test_every_eligible_subject_has_single_token_short_answers_in_all_four_cells(self):
        for entry in self.manifest["eligible_subjects"]:
            self.assertEqual(len(entry["cells"]), 4)
            for cell in entry["cells"].values():
                self.assertEqual(len(cell["target_token_ids"]), 1)
                self.assertEqual(cell["target_continuation_token_ids"][0],
                                 cell["target_token_ids"][0])

    def test_prior_exposure_is_recorded_for_every_eligible_subject(self):
        counts = self.manifest["counts"]
        eligible = [e for e in self.inventory.values() if e["eligible"]]
        self.assertEqual(sum(e["prior_populations"]["gw0"] for e in eligible),
                         counts["eligible_also_in_gw0"])
        self.assertEqual(sum(e["prior_populations"]["gwcar1b"] for e in eligible),
                         counts["eligible_also_in_gwcar1b"])
        self.assertTrue(all(e["prior_populations"]["gw0"] or e["prior_populations"]["gwcar1b"]
                            for e in eligible))
        self.assertEqual(counts["eligible_with_no_prior_population"], 0)


if __name__ == "__main__":
    unittest.main()
