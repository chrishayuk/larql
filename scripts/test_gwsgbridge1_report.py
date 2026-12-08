"""GW-SG-BRIDGE-1/1B evidence admission: what a replay output must be to be scored."""
import json
import unittest

import gwsgbridge1_preregister as preregister
import gwsgbridge1_report as report
from test_gwsgbridge1_preregister import PLAN, Workspace, natural_arm, write_run

SEPARABLE = {"R": "rel", "E": "own", "X": "rel", "P": None, "Z": None}


def arm(record, label):
    tokens = [9, 9] if label is None else list(record["candidates"][label]) + [5]
    return {"continuation": tokens, "logit_sha256": ["sha256:x"],
            "carrier_sha256": "sha256:injected", "firings": 1}


class Admission(unittest.TestCase):
    def setUp(self):
        self.work = Workspace()
        self.addCleanup(self.work.close)
        self.sealed = self.work.seal()
        self.replay = self.work.root / "replay"
        self.lines = []
        for record in self.work.records:
            natural = natural_arm(record)
            line = {"edge_id": record["edge_id"], "N": natural, "I": {**natural, "firings": 1}}
            line.update({name: arm(record, label) for name, label in SEPARABLE.items()})
            self.lines.append(line)

    def write(self, lines=None, **manifest):
        manifest.setdefault("protocol_sha256", preregister.file_sha(self.sealed))
        manifest.setdefault("executable_sha256", preregister.file_sha(self.work.executable))
        write_run(self.replay, "replay", "outcomes.jsonl",
                  self.lines if lines is None else lines, **manifest)

    def refused(self, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            report.admit(self.sealed, self.replay)

    def test_a_complete_sealed_replay_is_adjudicated(self):
        self.write()
        result = report.report(self.sealed, self.replay)
        self.assertEqual(result["gates"], {"G-R": "pass", "G-E": "pass", "G-X": "pass"})
        self.assertEqual(result["protocol_sha256"], preregister.file_sha(self.sealed))
        self.assertEqual(set(result["secondary"]), {"validation", "test"})

    def test_each_split_is_scored_on_its_own_rows(self):
        for line, record in zip(self.lines, self.work.records):
            if record["split"] == "test":
                line["R"] = arm(record, "own")
        self.write()
        result = report.report(self.sealed, self.replay)
        self.assertEqual(result["by_split"]["validation"]["gates"]["G-R"], "pass")
        self.assertEqual(result["by_split"]["test"]["gates"]["G-R"], "fail")
        self.assertEqual(result["gates"]["G-R"], "fail")
        self.assertEqual(result["by_split"]["test"]["split"], "test")

    def test_the_control_reads_the_permuted_arm_not_the_zero_arm(self):
        for line, record in zip(self.lines, self.work.records):
            line["Z"] = arm(record, "rel")
        self.write()
        self.assertEqual(report.report(self.sealed, self.replay)["gates"]["G-R"], "pass")
        for line, record in zip(self.lines, self.work.records):
            line["P"] = arm(record, "rel")
        self.write()
        self.assertEqual(set(report.report(self.sealed, self.replay)["gates"].values()),
                         {"invalid_control"})

    def test_rows_the_model_gets_wrong_naturally_are_left_out_of_the_score(self):
        # Rebuild the census with the test split's capital rows of most
        # subjects naturally wrong, and give exactly those rows a failing
        # relation-transfer outcome. Scored with eligibility they are
        # excluded; scored without it they would sink the gate.
        wrong = {r["edge_id"] for r in self.work.records
                 if r["split"] == "validation" and r["relation"] == "capital"
                 and int(r["subject"][1:]) < 3}
        census = []
        for line, record in zip(self.lines, self.work.records):
            if record["edge_id"] in wrong:
                line["N"]["continuation"] = [9, 9]
                line["I"]["continuation"] = [9, 9]
            census.append({"edge_id": record["edge_id"], "N": line["N"]})
        self.work.write_census(lines=census)
        self.sealed = self.work.seal_as("resealed.json")
        by_id = {r["edge_id"]: r for r in self.work.records}
        for line in self.lines:
            record = by_id[line["edge_id"]]
            failing = {"R": "own", "E": "rel", "X": "own"}
            for name, label in failing.items():
                if {record["edge_id"], record["donors"][name]} & wrong:
                    line[name] = arm(record, label)
        self.write()
        result = report.report(self.sealed, self.replay)
        contrast = result["by_split"]["validation"]["contrasts"]["C-R"]
        self.assertEqual(contrast["point"], 1.0)
        self.assertLess(contrast["coverage"]["eligible_rows"], contrast["coverage"]["set_rows"])
        self.assertEqual(result["gates"], {"G-R": "pass", "G-E": "pass", "G-X": "pass"})

    def test_an_unfinished_run_is_refused(self):
        self.replay.mkdir()
        (self.replay / "outcomes.jsonl.partial").write_text("")
        self.refused("did not complete")
        self.write(status="in_progress")
        self.refused("complete replay")

    def test_a_census_directory_is_not_a_replay(self):
        with self.assertRaisesRegex(ValueError, "not a replay manifest"):
            report.admit(self.sealed, self.work.census)

    def test_a_run_under_another_protocol_executable_or_plan_is_refused(self):
        self.write(protocol_sha256="sha256:other")
        self.refused("not run under this sealed protocol")
        self.write(executable_sha256="sha256:other")
        self.refused("not run by the sealed executable")
        self.write(plan_sha256="sha256:other")
        self.refused("different plan")

    def test_edited_rows_are_refused(self):
        self.write()
        with open(self.replay / "outcomes.jsonl", "a") as handle:
            handle.write("\n")
        self.refused("do not match their manifest")

    def test_rows_must_be_the_sealed_rows_in_order_with_exactly_the_registered_arms(self):
        self.write(lines=self.lines[1:])
        self.refused("sealed rows in order")
        self.write(lines=[self.lines[1], self.lines[0]] + self.lines[2:])
        self.refused("sealed rows in order")
        del self.lines[0]["Z"]
        self.write()
        self.refused("exactly the registered arms")
        self.lines[0]["Z"] = arm(self.work.records[0], None)
        self.lines[0]["Q"] = arm(self.work.records[0], "rel")
        self.write()
        self.refused("exactly the registered arms")

    def test_a_natural_run_that_departs_from_the_census_in_any_bound_field_is_refused(self):
        for key, value in (("continuation", [9, 9]), ("logit_sha256", ["sha256:drift"]),
                           ("carrier_sha256", "sha256:drift")):
            original = self.lines[0]["N"][key]
            self.lines[0]["N"][key] = value
            self.lines[0]["I"][key] = value
            self.write()
            with self.subTest(key=key):
                self.refused("departs from the census")
            self.lines[0]["N"][key] = original
            self.lines[0]["I"][key] = original

    def test_an_identity_replay_that_differs_in_any_bound_field_is_refused(self):
        for key, value in (("continuation", [9, 9]), ("logit_sha256", ["sha256:drift"]),
                           ("carrier_sha256", "sha256:drift")):
            original = self.lines[0]["I"][key]
            self.lines[0]["I"][key] = value
            self.write()
            with self.subTest(key=key):
                self.refused("identity replay")
            self.lines[0]["I"][key] = original

    def test_every_arm_must_fire_exactly_as_registered(self):
        for name, count in (("N", 1), ("I", 0), ("I", 2), ("R", 0), ("R", 2), ("Z", 0)):
            original = self.lines[0][name]["firings"]
            self.lines[0][name]["firings"] = count
            self.write()
            with self.subTest(arm=name, count=count):
                self.refused("did not fire exactly")
            self.lines[0][name]["firings"] = original

    def test_a_draft_protocol_admits_nothing(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "requires a sealed"):
            report.admit(self.work.draft_path, self.replay)

    def test_a_census_edited_after_the_seal_is_refused(self):
        self.write()
        with open(self.work.census / "natural.jsonl", "a") as handle:
            handle.write("\n")
        self.refused("do not match their manifest")


if __name__ == "__main__":
    unittest.main()
