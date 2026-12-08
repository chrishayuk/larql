"""GW-SG-BRIDGE-1 census report: coverage from natural continuations only."""
import json
import tempfile
import unittest
from pathlib import Path

import gwsgbridge1_census as census
import gwsgbridge1_preregister as preregister
import gwsgbridge1_population as population
from test_gwsgbridge1_population import synthetic


def write_census(directory: Path, natural: dict, status="complete", stage="census"):
    with open(directory / "natural.jsonl", "w", encoding="utf-8") as handle:
        for edge, continuation in natural.items():
            handle.write(json.dumps({"edge_id": edge, "N": {"continuation": continuation}}) + "\n")
    (directory / "manifest.json").write_text(json.dumps({
        "schema": preregister.MANIFEST_SCHEMA, "status": status, "stage": stage,
        "lines_sha256": preregister.file_sha(directory / "natural.jsonl"),
    }))


class Census(unittest.TestCase):
    def setUp(self):
        self.records = population.build(synthetic())
        self.natural = {r["edge_id"]: list(r["candidates"]["own"]) + [5] for r in self.records}

    def test_full_natural_accuracy_covers_every_contrast(self):
        report = census.report(self.records, self.natural)
        self.assertEqual(report["natural_accuracy"]["test/capital"], {"rows": 30, "correct": 30})
        self.assertTrue(all(c["sufficient"] for c in report["contrasts"].values()))

    def test_a_relation_the_model_misses_leaves_its_contrasts_short(self):
        for record in self.records:
            if record["split"] == "test" and record["relation"] == "currency":
                self.natural[record["edge_id"]] = [9, 9]
        report = census.report(self.records, self.natural)
        self.assertEqual(report["natural_accuracy"]["test/currency"]["correct"], 0)
        self.assertFalse(report["contrasts"]["test/C-R"]["sufficient"])
        self.assertTrue(report["contrasts"]["validation/C-R"]["sufficient"])

    def test_only_a_complete_census_is_read(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            write_census(directory, self.natural, status="in_progress")
            with self.assertRaisesRegex(ValueError, "complete census|not a census"):
                census.load_natural(directory)
            write_census(directory, self.natural, stage="replay")
            with self.assertRaisesRegex(ValueError, "complete census|not a census"):
                census.load_natural(directory)
            write_census(directory, self.natural)
            self.assertEqual(census.load_natural(directory), self.natural)
            with open(directory / "natural.jsonl", "a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "do not match"):
                census.load_natural(directory)


if __name__ == "__main__":
    unittest.main()
