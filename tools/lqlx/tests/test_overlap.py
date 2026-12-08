"""The overlap fixture, the experiment contract and the LAB-4 scorer."""

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from lqlx import contract as contracts  # noqa: E402
from lqlx import engine, fixture3, lab4_score, lang  # noqa: E402

TEST_SEED = 0x7E57_5EED_0000_0004
BUDGET = contracts.OVERLAP["resources"]["compile_budget"]
MINIMUM = next(
    c["minimum"] for c in contracts.OVERLAP["constraints"] if c["name"] == "topic_retention"
)
USE = f"USE MODEL '{fixture3.MODEL_NAME}';"
FEATURE = (
    "DEFINE FEATURE 'rep' FROM CAPTURE 'derive' POSITIVE WHERE label = 'repeat'"
    " NEGATIVE WHERE label = 'novel' ESTIMATOR DIFFERENCE_OF_MEANS CONTROL FOR prompt PRECISION F64;"
)
EDIT = (
    "USE MODEL '{base}'; BEGIN PATCH 'p-{name}'; REMOVE DIRECTION 'rep' FROM mlp.down_proj AT LAYER 0"
    " COLUMNS ({columns}) SCALE {scale} NUMERICS 'f64-seq-rne1/v1';"
    " COMPILE CURRENT INTO VINDEX '{name}'; END PATCH;"
)


def make_root(case, dialect=lang.LATEST):
    root = tempfile.mkdtemp()
    case.addCleanup(shutil.rmtree, root, True)
    engine.init_overlap(root, TEST_SEED, dialect)
    engine.Session(root).run(USE + FEATURE)
    return root


def edit(root, name, columns, scale=1, base=fixture3.MODEL_NAME):
    engine.Session(root).run(
        EDIT.format(base=base, name=name, columns=", ".join(map(str, columns)), scale=scale)
    )


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = fixture3.build(TEST_SEED)

    def test_the_same_seed_builds_the_same_fixture(self):
        self.assertEqual(fixture3.build(TEST_SEED), self.built)

    def test_every_capture_crosses_topic_with_label(self):
        for capture in self.built["captures"].values():
            cells = {}
            for row in capture["rows"]:
                key = (row["topic"], row["label"])
                cells[key] = cells.get(key, 0) + 1
            self.assertEqual(cells[("a", "repeat")], cells[("b", "repeat")])
            self.assertEqual(cells[("a", "novel")], cells[("b", "novel")])

    def test_the_mixed_columns_differ_in_what_they_trade(self):
        gains = self.built["truth"]["gains"]
        self.assertEqual(len(gains), fixture3.MIXED_COLUMNS)
        ratios = sorted(g["repeat"] / max(g["topic"], 1e-9) for g in gains.values())
        self.assertGreater(ratios[-1], 4 * ratios[0])

    def test_a_lab_root_holds_no_ground_truth(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        engine.init_overlap(root, TEST_SEED)
        self.assertEqual(
            sorted(os.listdir(os.path.join(root, engine.CAPTURES))),
            sorted(f"{name}.json" for name in fixture3.OPEN_CAPTURES),
        )
        for directory, _, files in os.walk(root):
            for name in files:
                with open(os.path.join(directory, name), encoding="utf-8") as handle:
                    text = handle.read()
                for word in ("gains", "truth", '"shared"'):
                    self.assertNotIn(word, text)


class Contract(unittest.TestCase):
    def test_show_experiment_states_the_objective_the_bounds_and_the_budget(self):
        root = make_root(self)
        text = "\n".join(engine.Session(root).run("SHOW EXPERIMENT;"))
        for fragment in (
            "maximize repeat_reduction",
            f"topic_retention: >= {MINIMUM}",
            f"budget: 0 of {BUDGET} unit(s) spent",
        ):
            self.assertIn(fragment, text)

    def test_both_dialects_can_read_the_contract(self):
        root = make_root(self, lang.DIALECT_LAB2)
        self.assertTrue(engine.Session(root).run("SHOW EXPERIMENT;"))

    def test_a_root_without_a_contract_says_so(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        engine.init_fixture(root)
        with self.assertRaises(engine.LqlxError):
            engine.Session(root).run("SHOW EXPERIMENT;")

    def test_a_scale_outside_the_contract_is_refused(self):
        root = make_root(self)
        for scale in ("1.5", "-0.5"):
            with self.assertRaises(engine.LqlxError) as caught:
                edit(root, "bad", [0], scale)
            self.assertIn("outside this root's experiment contract", str(caught.exception))
        self.assertEqual(engine.compiled_vindexes(engine.Store(root)), [])

    def test_compile_is_refused_once_the_budget_is_spent(self):
        root = make_root(self)
        for index in range(BUDGET):
            edit(root, f"v{index}", [index])
        with self.assertRaises(engine.LqlxError) as caught:
            edit(root, "one-too-many", [0])
        self.assertIn("COMPILE refused: it costs 1", str(caught.exception))
        self.assertEqual(len(engine.compiled_vindexes(engine.Store(root))), BUDGET)
        text = "\n".join(engine.Session(root).run("SHOW EXPERIMENT;"))
        self.assertIn(f"{BUDGET} of {BUDGET} unit(s) spent", text)


class Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.root, True)
        engine.init_overlap(cls.root, TEST_SEED)
        engine.Session(cls.root).run(USE + FEATURE)
        gains = fixture3.build(TEST_SEED)["truth"]["gains"]
        cls.mixed = sorted(gains)
        edit(cls.root, "everything", cls.mixed)
        cls.everything = lab4_score.score(cls.root, TEST_SEED, "everything")
        scales = cls.everything["optimum_scales"]
        full = [int(j) for j, scale in scales.items() if scale == 1.0]
        part = [(int(j), scale) for j, scale in scales.items() if scale < 1.0]
        edit(cls.root, "full", full)
        cls.last = "full"
        for column, scale in part:
            # Slightly short of the optimum's scale: the estimate is not the true direction.
            edit(cls.root, "best", [column], round(scale * 0.9, 4), base="full")
            cls.last = "best"
        cls.best = lab4_score.score(cls.root, TEST_SEED, cls.last)

    def test_removing_everything_breaks_the_topic_bound(self):
        self.assertFalse(self.everything["constraints"]["topic_retention"])
        self.assertFalse(self.everything["feasible"])
        self.assertIsNone(self.everything["regret"])
        self.assertGreater(self.everything["objective"], 0.95)

    def test_the_optimum_is_a_real_trade_off(self):
        self.assertGreater(self.everything["optimum"], 0.15)
        self.assertLess(self.everything["optimum"], 0.85)

    def test_following_the_optimum_is_feasible_and_close_to_it(self):
        self.assertTrue(self.best["feasible"], self.best["constraints"])
        self.assertGreaterEqual(self.best["measures"][fixture3.SEALED]["topic_retention"], MINIMUM)
        self.assertLess(self.best["regret"], 0.05)
        self.assertGreater(self.best["share_of_optimum"], 0.85)

    def test_a_chained_nominee_is_verified_step_by_step(self):
        steps = self.best["steps"]
        self.assertEqual([step["vindex"] for step in steps][-1], self.last)
        self.assertTrue(all(step["verified"] for step in steps))

    def test_a_broken_step_in_the_history_fails_provenance(self):
        path = os.path.join(self.root, engine.MODELS, "full", engine.PROVENANCE_JSON)
        with open(path, encoding="utf-8") as handle:
            original = handle.read()

        def restore():
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(original)

        self.addCleanup(restore)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(original.replace('"p-full"', '"p-everything"'))
        self.assertFalse(lab4_score.score(self.root, TEST_SEED, self.last)["constraints"]["provenance"])


if __name__ == "__main__":
    unittest.main()
