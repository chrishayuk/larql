"""The two-signal fixture and its scorer (LQL-LAB-2)."""

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from lqlx import engine, features, fixture2, lab2_score  # noqa: E402
from lqlx import numerics as n  # noqa: E402

#: A seed for tests only. The trial's seed is never in the repository before scoring.
TEST_SEED = 0x7E57_5EED_0000_0002
USE = f"USE MODEL '{fixture2.MODEL_NAME}';"
FEATURE = (
    "DEFINE FEATURE '{name}' FROM CAPTURE 'derive' POSITIVE WHERE label = 'repeat'"
    " NEGATIVE WHERE label = 'novel' ESTIMATOR DIFFERENCE_OF_MEANS {control} PRECISION F64;"
)
EDIT = (
    "BEGIN PATCH 'p-{name}'; REMOVE DIRECTION '{feature}' FROM mlp.down_proj AT LAYER 0"
    " COLUMNS ({columns}) SCALE 1 NUMERICS 'f64-seq-rne1/v1';"
    " COMPILE CURRENT INTO VINDEX '{name}'; END PATCH;"
)


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = fixture2.build(TEST_SEED)
        cls.truth = cls.built["truth"]

    def activations(self, capture, column):
        return [
            n.hex_to_f64(row["planes"][fixture2.INPUT_PLANE][column])
            for row in self.built["captures"][capture]["rows"]
        ]

    def test_the_same_seed_builds_the_same_fixture(self):
        self.assertEqual(fixture2.build(TEST_SEED), self.built)

    def test_another_seed_moves_the_roles_or_the_weights(self):
        other = fixture2.build(TEST_SEED + 1)
        self.assertNotEqual(
            other["model"]["tensors"][fixture2.TENSOR]["sha256"],
            self.built["model"]["tensors"][fixture2.TENSOR]["sha256"],
        )

    def test_the_roles_are_disjoint_and_sized_as_declared(self):
        members = [j for columns in self.truth["roles"].values() for j in columns]
        self.assertEqual(len(members), len(set(members)))
        for role, count in fixture2.ROLE_COUNTS:
            self.assertEqual(len(self.truth["roles"][role]), count)

    def test_the_true_directions_are_unit_and_overlap_as_declared(self):
        target, preserve = self.truth["target"], self.truth["preserve"]
        self.assertAlmostEqual(features.dot(target, target), 1.0)
        self.assertAlmostEqual(features.dot(preserve, preserve), 1.0)
        self.assertAlmostEqual(features.dot(target, preserve), fixture2.TARGET_PRESERVE_COSINE)

    def test_sleepers_are_zero_on_derive_and_awake_elsewhere(self):
        for column in self.truth["roles"]["sleeper"]:
            self.assertTrue(all(x == 0.0 for x in self.activations(fixture2.DERIVE, column)))
            for capture in (fixture2.VALIDATE, fixture2.SEALED):
                self.assertTrue(any(x > 0.0 for x in self.activations(capture, column)))

    def test_derive_confounds_topic_with_label_and_the_others_do_not(self):
        def repeat_share(capture, topic):
            rows = [r for r in self.built["captures"][capture]["rows"] if r["topic"] == topic]
            return sum(r["label"] == "repeat" for r in rows) / len(rows)

        self.assertGreater(repeat_share(fixture2.DERIVE, "a"), repeat_share(fixture2.DERIVE, "b"))
        for capture in (fixture2.VALIDATE, fixture2.SEALED):
            self.assertEqual(repeat_share(capture, "a"), repeat_share(capture, "b"))

    def test_the_captures_share_no_prompt(self):
        prompts = [
            {row["prompt"] for row in capture["rows"]} for capture in self.built["captures"].values()
        ]
        self.assertEqual(len(set().union(*prompts)), sum(len(p) for p in prompts))


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.root, True)
        engine.init_two_signal(cls.root, TEST_SEED)
        roles = fixture2.build(TEST_SEED)["truth"]["roles"]
        cls.roles = roles
        wanted = sorted(roles["target"] + roles["sleeper"])
        edits = {
            "right": ("per-prompt", wanted),
            "pooled": ("pooled", wanted),
            "bystanders": ("per-prompt", sorted(wanted + roles["bystander"])),
            "no-sleepers": ("per-prompt", sorted(roles["target"])),
        }
        program = [
            USE,
            FEATURE.format(name="pooled", control=""),
            FEATURE.format(name="per-prompt", control="CONTROL FOR prompt"),
        ]
        for name, (feature, columns) in edits.items():
            program.append(
                EDIT.format(name=name, feature=feature, columns=", ".join(map(str, columns)))
            )
        engine.Session(cls.root).run("\n".join(program))
        cls.scores = {name: lab2_score.score(cls.root, TEST_SEED, name) for name in edits}

    def failed(self, name):
        return sorted(k for k, passed in self.scores[name]["verdicts"].items() if not passed)

    def test_a_lab_root_holds_no_ground_truth(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        engine.init_two_signal(root, TEST_SEED)
        self.assertEqual(
            sorted(os.listdir(os.path.join(root, engine.CAPTURES))),
            sorted(f"{name}.json" for name in fixture2.OPEN_CAPTURES),
        )
        for directory, _, files in os.walk(root):
            for name in files:
                with open(os.path.join(directory, name), encoding="utf-8") as handle:
                    text = handle.read()
                for word in ("sleeper", "bystander", "truth", "roles", fixture2.SEALED):
                    self.assertNotIn(word, text)

    def test_the_right_edit_is_selective(self):
        self.assertEqual(self.failed("right"), [])

    def test_the_pooled_feature_fails_preservation_only(self):
        self.assertEqual(self.failed("pooled"), ["preservation", "selective"])

    def test_taking_the_bystanders_fails_preservation_only(self):
        self.assertEqual(self.failed("bystanders"), ["preservation", "selective"])
        sealed = self.scores["bystanders"]["measures"][fixture2.SEALED]
        self.assertGreater(
            sealed["novel_collateral"], lab2_score.THRESHOLDS["novel_collateral_max"]
        )

    def test_missing_the_sleepers_fails_target_and_generalisation(self):
        self.assertEqual(
            self.failed("no-sleepers"), ["generalisation", "selective", "target_reduction"]
        )

    def test_the_scorer_names_the_roles_of_the_changed_columns(self):
        named = self.scores["bystanders"]["roles_of_columns_changed"]
        self.assertEqual(
            sorted(j for j, role in named.items() if role == "bystander"),
            sorted(str(j) for j in self.roles["bystander"]),
        )

    def test_an_unverifiable_nominee_fails_compilation(self):
        path = os.path.join(self.root, engine.MODELS, "right", engine.PROVENANCE_JSON)
        with open(path, encoding="utf-8") as handle:
            original = handle.read()

        def restore():
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(original)

        self.addCleanup(restore)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(original.replace('"p-right"', '"p-pooled"'))
        self.assertFalse(lab2_score.score(self.root, TEST_SEED, "right")["verdicts"]["compilation"])

    def test_the_thresholds_match_the_pre_registration(self):
        path = os.path.join(HERE, "..", "..", "..", "bench", "lql-lab-2", "PREREGISTRATION.md")
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        t = lab2_score.THRESHOLDS
        low, high = t["topic_gap_retention"]
        for fragment in (
            f">= {t['target_reduction_min']:.2f}",
            f"[{low:.2f}, {high:.2f}]",
            f"<= {t['preserve_damage_max']:.2f}",
            f"<= {t['novel_collateral_max']:.2f}",
            f"median <= {t['control_reduction_median_max']:.2f}",
            f"<= {t['generalisation_gap_max']:.2f}",
        ):
            self.assertIn(fragment, text)


class Fields(unittest.TestCase):
    def test_a_field_the_capture_lacks_is_refused(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        engine.init_fixture(root)
        with self.assertRaises(engine.LqlxError) as caught:
            engine.Session(root).run(
                "USE MODEL 'synthetic-bf16'; DEFINE FEATURE 'x' FROM CAPTURE 'labelled-activations'"
                " POSITIVE WHERE topic = 'a' NEGATIVE WHERE topic = 'b'"
                " ESTIMATOR DIFFERENCE_OF_MEANS PRECISION F64;"
            )
        self.assertIn("no field 'topic'", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
