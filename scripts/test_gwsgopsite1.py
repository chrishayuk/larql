"""GW-SG-OPSITE-1: token roles, measures and the registered expectations."""
import json
import unittest
from pathlib import Path

import numpy as np

import gwsgopsite1 as opsite

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "bench/gw-sg-opsite-1/protocol.json"
LAYERS, HEADS, HIDDEN = 24, 8, 6


def offsets(text):
    """Whitespace tokens with their character spans, after a start token."""
    spans, position = [(0, 0)], 0
    for word in text.split(" "):
        spans.append((position, position + len(word)))
        position += len(word) + 1
    return spans


class Roles(unittest.TestCase):
    def test_cue_subject_and_final_are_assigned_from_offsets(self):
        text = "The official language of New Zealand is"
        got = opsite.roles(text, offsets(text), "New Zealand", ("official", "language"))
        self.assertEqual(got, ["other", "other", "cue", "cue", "other", "subject", "subject",
                               "final"])

    def test_a_cue_or_subject_that_is_missing_or_repeated_is_refused(self):
        text = "The capital of Aland is"
        with self.assertRaises(ValueError):
            opsite.roles(text, offsets(text), "Bland", ("capital",))
        with self.assertRaises(ValueError):
            opsite.roles(text, offsets(text), "Aland", ("language",))
        twice = "The capital capital of Aland is"
        with self.assertRaises(ValueError):
            opsite.roles(twice, offsets(twice), "Aland", ("capital",))


class Measures(unittest.TestCase):
    def test_role_mass_sums_the_weights_on_that_role_and_respects_the_source_start(self):
        row = {"roles": ["other", "cue", "subject", "cue", "final"]}
        heads = [[0, 0, 0, [0.1, 0.2, 0.3, 0.25, 0.15]], [0, 1, 2, [0.5, 0.4, 0.1]]]
        mass = opsite.role_mass(row, heads, 1, 2, "cue")
        self.assertAlmostEqual(mass[0, 0], 0.45)
        self.assertAlmostEqual(mass[0, 1], 0.4)   # position 1 is before the window

    def test_separation_grows_with_centroid_distance_and_is_scale_free(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(size=(40, HIDDEN))
        labels = np.array([0, 1] * 20)
        near = noise + labels[:, None] * 1.0
        far = noise + labels[:, None] * 5.0
        self.assertGreater(opsite.separation(far, labels), opsite.separation(near, labels))
        self.assertAlmostEqual(opsite.separation(far * 7, labels), opsite.separation(far, labels))

    def test_accuracy_holds_a_subjects_two_carriers_out_together(self):
        # Each subject's two carriers sit together, far from every other
        # subject, with the relation nowhere in them: once both are held
        # out, nothing identifies the relation.
        subjects = np.repeat(np.arange(10), 2)
        labels = np.tile([0, 1], 10)
        x = np.zeros((20, HIDDEN))
        x[:, 0] = subjects * 100.0
        self.assertLessEqual(opsite.loso_accuracy(x, labels, subjects), 0.6)
        x[:, 1] = labels * 50.0
        self.assertEqual(opsite.loso_accuracy(x, labels, subjects), 1.0)

    def test_first_stable_is_the_layer_from_which_accuracy_never_drops(self):
        accuracy = np.array([[0.5, 0.5], [0.99, 0.99], [0.9, 0.9], [1.0, 0.96], [1.0, 1.0]])
        self.assertEqual(opsite.first_stable(accuracy), 3)
        self.assertIsNone(opsite.first_stable(accuracy[:3]))


def synthetic(cue_head=(6, 6), step_layer=7, question_cue_layer=18, question_step=19):
    """Rows, head weights and carriers with the relation written where stated."""
    rows, heads, carriers = [], [], []
    rng = np.random.default_rng(1)
    for family in opsite.FAMILIES:
        for subject in range(12):
            for k, relation in enumerate(opsite.RELATIONS):
                rows.append({"edge_id": f"{family}-{subject}-{relation}",
                             "subject_id": f"S{subject}", "relation": relation,
                             "family": family,
                             "roles": ["other", "cue", "subject", "final"]})
                site = cue_head if family == "canonical" else (question_cue_layer, 3)
                step = step_layer if family == "canonical" else question_step
                row_heads = []
                for layer in range(LAYERS):
                    for head in range(HEADS):
                        on_cue = 0.7 if (layer, head) == site else 0.05
                        row_heads.append([layer, head, 0, [0.05, on_cue, 0.1, 0.85 - on_cue]])
                heads.append(row_heads)
                x = rng.normal(scale=0.1, size=(LAYERS, 2, HIDDEN))
                x[step:, :, 0] += (1.0 if k else -1.0) * 3.0
                carriers.append(x)
    return rows, heads, np.array(carriers)


class Expectations(unittest.TestCase):
    def verdicts(self, **where):
        report = opsite.analyze(*synthetic(**where))
        return {e["id"]: e for e in report["expectations"]}, report

    def test_the_registered_sites_are_reported_consistent(self):
        verdicts, report = self.verdicts()
        self.assertEqual({k: v["verdict"] for k, v in verdicts.items()},
                         {"E1": "consistent", "E2": "consistent", "E3": "consistent",
                          "E4": "consistent"})
        top = report["templates"]["canonical"]["top_cue_heads"]["capital"][0]
        self.assertEqual((top["layer"], top["head"]), (6, 6))
        self.assertAlmostEqual(top["mass"], 0.7)
        self.assertEqual(report["templates"]["canonical"]["first_layer_accuracy_stays_at_bar"], 7)

    def test_another_head_or_layer_is_reported_different_and_named(self):
        verdicts, _ = self.verdicts(cue_head=(5, 2), step_layer=10, question_cue_layer=13,
                                    question_step=22)
        self.assertEqual({k: v["verdict"] for k, v in verdicts.items()},
                         {"E1": "different", "E2": "different", "E3": "different",
                          "E4": "different"})
        self.assertEqual(verdicts["E1"]["observed"]["capital"]["layer"], 5)
        self.assertEqual(verdicts["E1"]["observed"]["capital"]["head"], 2)
        self.assertEqual(verdicts["E2"]["observed"]["layer"], 10)
        self.assertEqual(verdicts["E3"]["observed"]["language"]["layer"], 13)
        self.assertEqual(verdicts["E4"]["observed"]["layer"], 22)

    def test_the_right_layer_with_the_wrong_head_is_different(self):
        verdicts, _ = self.verdicts(cue_head=(6, 1))
        self.assertEqual(verdicts["E1"]["verdict"], "different")


@unittest.skipUnless(PROTOCOL.exists(), "observation protocol not present")
class FrozenProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))

    def test_it_lists_only_construction_subjects_and_the_four_cells(self):
        rows = self.protocol["rows"]
        self.assertEqual(self.protocol["split"], "train")
        self.assertEqual(len(rows), 44 * 4)
        self.assertEqual(len({r["subject_id"] for r in rows}), 44)
        self.assertEqual({(r["relation"], r["family"]) for r in rows}, set(opsite.CUE_WORDS))
        held_out, train = set(), set()
        with open(ROOT / self.protocol["input"]["path"], encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                (train if row["split"] == "train" else held_out).add(row["subject_id"])
        subjects = {r["subject_id"] for r in rows}
        self.assertEqual(subjects, train)
        self.assertFalse(subjects & held_out)

    def test_every_prompt_has_cue_subject_and_a_final_role(self):
        for row in self.protocol["rows"]:
            self.assertEqual(len(row["roles"]), len(row["token_ids"]))
            self.assertEqual(row["roles"][-1], "final")
            self.assertIn("cue", row["roles"])
            self.assertIn("subject", row["roles"])
            self.assertEqual(row["roles"].count("final"), 1)


if __name__ == "__main__":
    unittest.main()
