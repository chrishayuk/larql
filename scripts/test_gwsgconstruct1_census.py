"""GW-SG-CONSTRUCT-1 natural-only census: records, protocol and the qualification report."""
import json
import tempfile
import unittest
from pathlib import Path

import gwsgconstruct1_census as census

ROOT = Path(__file__).resolve().parents[1]
POPULATION = ROOT / "bench/gw-sg-construct-1/population.json"
PROTOCOL = ROOT / "bench/gw-sg-construct-1/census-protocol.json"


def synthetic(subjects=15, shared_language=()):
    """Two executed splits and a reserve; one distinct answer token per cell."""
    eligible, split, donor = [], {}, {}
    for s, name in enumerate(("validation", "test")):
        ids = [f"{name[0].upper()}{i:02d}" for i in range(subjects)]
        for i, country in enumerate(ids):
            split[country] = name
            donor[country] = ids[(i + 1) % len(ids)]
            cells = {}
            for r, relation in enumerate(census.RELATIONS):
                token = 1000 + 500 * s + 100 * r + i
                if relation == "language" and country in shared_language:
                    token = 9999
                for family in census.FAMILIES:
                    cells[f"{relation}-{family}"] = {
                        "token_ids": [2, 10 + r, i], "target_token_ids": [token]}
            eligible.append({"country_id": country, "cells": cells})
    split["R00"] = "reserve"
    eligible.append({"country_id": "R00", "cells": eligible[0]["cells"]})
    return {"feasible": True, "eligible_subjects": eligible, "split": split,
            "entity_donor": donor}


def natural_for(rows, wrong=()):
    return {r["edge_id"]: ([9, 9] if r["edge_id"] in wrong else list(r["candidates"]["own"]) + [5])
            for r in rows}


class Records(unittest.TestCase):
    def setUp(self):
        self.population = synthetic()
        self.rows = {r["edge_id"]: r for r in census.records(self.population)}

    def test_the_reserve_is_not_executed(self):
        self.assertEqual(len(self.rows), 2 * 15 * 2 * 2)
        self.assertFalse(any(e.startswith("R00") for e in self.rows))

    def test_donors_are_the_other_relation_and_the_frozen_entity_donor(self):
        row = self.rows["V03-capital-question"]
        self.assertEqual(row["donors"], {"R": "V03-language-question",
                                         "E": "V04-capital-question",
                                         "X": "V04-language-question"})
        self.assertEqual(row["donor_subject"], "V04")
        self.assertEqual(self.rows["V14-language-canonical"]["donors"]["E"],
                         "V00-language-canonical")

    def test_a_shared_language_removes_the_row_from_its_entity_scoring_sets(self):
        rows = {r["edge_id"]: r
                for r in census.records(synthetic(shared_language=("V03", "V04")))}
        sets = rows["V03-language-canonical"]["sets"]
        self.assertEqual(sets, {"S-R": True, "S-E": False, "S-X": False})
        self.assertFalse(rows["V03-capital-canonical"]["sets"]["S-X"])
        self.assertTrue(rows["V03-capital-canonical"]["sets"]["S-E"])


class Report(unittest.TestCase):
    def setUp(self):
        self.population = synthetic()
        self.rows = census.records(self.population)

    def test_a_cohort_the_model_answers_qualifies(self):
        result = census.report(self.population, natural_for(self.rows))
        self.assertTrue(result["qualifies"])
        self.assertEqual(result["natural_accuracy"]["test/capital/canonical"],
                         {"rows": 15, "correct": 15, "wrong_subjects": []})
        self.assertTrue(all(c["sufficient"] for c in result["contrast_coverage"].values()))

    def test_one_weak_relation_on_one_split_disqualifies_the_cohort(self):
        wrong = {r["edge_id"] for r in self.rows
                 if r["split"] == "test" and r["relation"] == "language"
                 and int(r["subject"][1:]) >= 7}
        result = census.report(self.population, natural_for(self.rows, wrong))
        self.assertFalse(result["qualifies"])
        self.assertEqual(result["natural_accuracy"]["test/language/question"]["correct"], 7)
        self.assertFalse(result["contrast_coverage"]["test/C-R"]["sufficient"])
        self.assertTrue(result["contrast_coverage"]["validation/C-R"]["sufficient"])

    def test_wrong_subjects_and_collisions_are_reported_per_cell(self):
        population = synthetic(shared_language=("T03", "T04"))
        rows = census.records(population)
        wrong = {"T05-capital-canonical"}
        result = census.report(population, natural_for(rows, wrong))
        self.assertEqual(result["natural_accuracy"]["test/capital/canonical"]["wrong_subjects"],
                         ["T05"])
        self.assertEqual(result["annotation_collisions"]["test/language/canonical"]["S-E"], 1)
        self.assertEqual(result["annotation_collisions"]["validation/language/canonical"]["S-E"],
                         0)

    def test_a_census_that_misses_or_adds_a_row_is_refused(self):
        natural = natural_for(self.rows)
        natural.pop(self.rows[0]["edge_id"])
        with self.assertRaisesRegex(ValueError, "exactly the executed rows"):
            census.report(self.population, natural)
        natural = natural_for(self.rows)
        natural["R00-capital-canonical"] = [1]
        with self.assertRaisesRegex(ValueError, "exactly the executed rows"):
            census.report(self.population, natural)


class Admission(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.population_path = root / "population.json"
        self.population_path.write_text(json.dumps(synthetic()))
        self.census = root / "census"
        self.census.mkdir()
        self.rows = census.records(synthetic())

    def write(self, **changes):
        lines = self.census / "natural.jsonl"
        with open(lines, "w", encoding="utf-8") as handle:
            for edge, continuation in natural_for(self.rows).items():
                handle.write(json.dumps({"edge_id": edge, "continuation": continuation}) + "\n")
        manifest = {"schema": census.MANIFEST_SCHEMA, "status": "complete",
                    "interventions": 0, "observers": 0,
                    "population_sha256": census.file_sha(self.population_path),
                    "lines_sha256": census.file_sha(lines)}
        manifest.update(changes)
        (self.census / "manifest.json").write_text(json.dumps(manifest))

    def test_a_complete_natural_only_census_is_read(self):
        self.write()
        natural = census.load_natural(self.census, self.population_path)
        self.assertEqual(len(natural), len(self.rows))

    def test_anything_else_is_refused(self):
        for changes, pattern in (
            ({"status": "in_progress"}, "complete census"),
            ({"interventions": 1}, "natural-only"),
            ({"observers": 1}, "natural-only"),
            ({"population_sha256": "sha256:other"}, "not run on this population"),
            ({"lines_sha256": "sha256:other"}, "do not match"),
        ):
            self.write(**changes)
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, pattern):
                    census.load_natural(self.census, self.population_path)

    def test_an_infeasible_population_has_no_census_protocol(self):
        self.population_path.write_text(json.dumps({**synthetic(), "feasible": False}))
        with self.assertRaisesRegex(ValueError, "not feasible"):
            census.protocol(self.population_path, "/models/x")


@unittest.skipUnless(POPULATION.exists() and PROTOCOL.exists(), "frozen population not present")
class Frozen(unittest.TestCase):
    def test_the_committed_protocol_is_what_the_frozen_population_gives(self):
        committed = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        population = json.loads(POPULATION.read_text(encoding="utf-8"))
        self.assertEqual(committed["population"]["sha256"], census.file_sha(POPULATION))
        self.assertEqual(committed["rows"],
                         [{"edge_id": r["edge_id"], "token_ids": r["token_ids"]}
                          for r in census.records(population)])
        self.assertEqual(len(committed["rows"]), 120)
        self.assertEqual(committed["stage"], "natural_only_census")


if __name__ == "__main__":
    unittest.main()
