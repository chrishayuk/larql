"""Executable contracts, PREVIEW, column-wise scales and per-step history (LQL-LAB-5)."""

import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from lqlx import contract as contracts  # noqa: E402
from lqlx import engine, fixture3, lab5_score, lang  # noqa: E402

TEST_SEED = 0x7E57_5EED_0000_0005
MODEL = fixture3.NOISY_MODEL_NAME
UNITS, COSTS = contracts.budget(contracts.OVERLAP_NOISY)
USE = f"USE MODEL '{MODEL}';"
FEATURE = (
    "DEFINE FEATURE 'rep' FROM CAPTURE 'derive' POSITIVE WHERE label = 'repeat'"
    " NEGATIVE WHERE label = 'novel' ESTIMATOR DIFFERENCE_OF_MEANS CONTROL FOR topic PRECISION F64;"
)
REMOVE = (
    "REMOVE DIRECTION 'rep' FROM mlp.down_proj AT LAYER 0 COLUMNS ({columns}) SCALE {scale}"
    " NUMERICS 'f64-seq-rne1/v1';"
)
PREVIEW = "PREVIEW CURRENT AGAINST EXPERIMENT ALONG FEATURE 'rep'{capture};"
MEASURED = "MEASURE EXPERIMENT ON VINDEX '{name}' ALONG FEATURE 'rep'{capture};"
METRIC_LINES = ("repeat_reduction", "topic_retention", "sha256")


def make_root(case, dialect=lang.LATEST):
    root = tempfile.mkdtemp()
    case.addCleanup(shutil.rmtree, root, True)
    engine.init_overlap(root, TEST_SEED, dialect, noisy=True)
    engine.Session(root).run(USE + FEATURE)
    return root


def run(root, text):
    return engine.Session(root).run(text)


def metric_lines(out):
    return [line for line in out if line.startswith("  ") and any(w in line for w in METRIC_LINES)]


def columns_of(root, count):
    gains = fixture3.build(TEST_SEED, MODEL)["truth"]["gains"]
    return sorted(gains)[:count]


class Preview(unittest.TestCase):
    def setUp(self):
        self.root = make_root(self)
        self.first, self.second = columns_of(self.root, 2)

    def patch(self, *tail):
        return (
            USE + "BEGIN PATCH 'p';"
            + REMOVE.format(columns=self.first, scale=1)
            + REMOVE.format(columns=self.second, scale=0.4)
            + "".join(tail)
        )

    def test_a_preview_writes_no_model(self):
        run(self.root, self.patch(PREVIEW.format(capture=""), "ROLLBACK PATCH;"))
        self.assertEqual(engine.compiled_vindexes(engine.Store(self.root)), [])
        self.assertNotIn("p", engine.Store(self.root).refs()["patches"])

    def test_the_compiled_bytes_and_metrics_are_the_previewed_ones(self):
        out = run(
            self.root,
            self.patch(PREVIEW.format(capture=""), "COMPILE CURRENT INTO VINDEX 'v'; END PATCH;")
            + MEASURED.format(name="v", capture=""),
        )
        text = "\n".join(out)
        self.assertIn("the bytes are exactly those of preview", text)
        split = next(i for i, line in enumerate(out) if line.startswith("Compiled"))
        previewed = metric_lines(out[:split])
        measured = metric_lines(out[next(i for i, l in enumerate(out) if "measured on v" in l):])
        self.assertEqual(previewed, measured)
        self.assertEqual(len(previewed), 3)
        run(self.root, "VERIFY PATCH 'p' AGAINST VINDEX 'v' PROVENANCE;")
        self.assertTrue(engine.Store(self.root).load_provenance("v")["previews"])

    def test_a_compile_that_differs_from_its_preview_is_refused(self):
        run(self.root, self.patch(PREVIEW.format(capture=""), "ROLLBACK PATCH;"))
        store = engine.Store(self.root)
        digest, record = next((d, i) for d, i in store.objects() if i.get("type") == "preview")
        path = os.path.join(self.root, engine.OBJECTS, digest + ".json")
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        sha = record["tensors"][fixture3.TENSOR]
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text.replace(sha, "0" * len(sha)))
        with self.assertRaises(engine.LqlxError) as caught:
            run(self.root, self.patch("COMPILE CURRENT INTO VINDEX 'v'; END PATCH;"))
        self.assertIn("differs from preview", str(caught.exception))
        self.assertEqual(engine.compiled_vindexes(engine.Store(self.root)), [])

    def test_a_preview_reports_uncertainty_and_the_bound(self):
        text = "\n".join(run(self.root, self.patch(PREVIEW.format(capture=""), "ROLLBACK PATCH;")))
        self.assertRegex(text, r"repeat_reduction [+-]\d+\.\d+   jackknife standard error \d+\.\d+")
        self.assertRegex(text, r"topic_retention .* bound >= 0\.85: (met|NOT MET), by [+-]\d+\.\d standard")
        self.assertIn("not a behavioural evaluation", text)

    def test_a_preview_can_be_taken_on_either_open_capture(self):
        out = run(
            self.root,
            self.patch(PREVIEW.format(capture=""), PREVIEW.format(capture=" CAPTURE 'derive'"), "ROLLBACK PATCH;"),
        )
        values = re.findall(r"topic_retention ([+-]\d+\.\d+)", "\n".join(out))
        self.assertEqual(len(values), 2)
        self.assertNotEqual(values[0], values[1])

    def test_preview_needs_an_open_patch_with_an_op(self):
        for text in (USE + PREVIEW.format(capture=""), USE + "BEGIN PATCH 'p';" + PREVIEW.format(capture="")):
            with self.assertRaises(engine.LqlxError):
                run(self.root, text)

    def test_rollback_needs_an_uncompiled_open_patch(self):
        with self.assertRaises(engine.LqlxError):
            run(self.root, USE + "ROLLBACK PATCH;")
        with self.assertRaises(engine.LqlxError):
            run(self.root, self.patch("COMPILE CURRENT INTO VINDEX 'v'; ROLLBACK PATCH;"))


class Budget(unittest.TestCase):
    def setUp(self):
        self.root = make_root(self)
        self.column = columns_of(self.root, 1)[0]

    def spent(self):
        return engine.spent(engine.Store(self.root), engine.read_contract(self.root))

    def preview(self, times):
        return (
            USE + "BEGIN PATCH 'p';" + REMOVE.format(columns=self.column, scale=1)
            + PREVIEW.format(capture="") * times + "ROLLBACK PATCH;"
        )

    def test_previews_and_compiles_are_charged_their_prices(self):
        run(self.root, self.preview(3))
        self.assertEqual(self.spent(), 3 * COSTS["preview"])
        run(
            self.root,
            USE + "BEGIN PATCH 'q';" + REMOVE.format(columns=self.column, scale=1)
            + "COMPILE CURRENT INTO VINDEX 'v'; END PATCH;" + MEASURED.format(name="v", capture=""),
        )
        self.assertEqual(self.spent(), 3 * COSTS["preview"] + COSTS["compile"])

    def test_a_statement_the_budget_cannot_cover_is_refused_and_not_charged(self):
        run(self.root, self.preview(UNITS - COSTS["compile"] + 1))
        with self.assertRaises(engine.LqlxError) as caught:
            run(
                self.root,
                USE + "BEGIN PATCH 'q';" + REMOVE.format(columns=self.column, scale=1)
                + "COMPILE CURRENT INTO VINDEX 'v'; END PATCH;",
            )
        self.assertIn("COMPILE refused: it costs", str(caught.exception))
        self.assertEqual(self.spent(), UNITS - COSTS["compile"] + 1)
        self.assertEqual(engine.compiled_vindexes(engine.Store(self.root)), [])

    def test_a_refused_preview_is_not_charged(self):
        run(self.root, self.preview(UNITS))
        with self.assertRaises(engine.LqlxError):
            run(self.root, self.preview(1))
        self.assertEqual(self.spent(), UNITS)

    def test_show_experiment_prices_only_what_the_dialect_has(self):
        older = make_root(self, lang.DIALECT_LAB4)
        self.assertNotIn("preview costs", "\n".join(run(older, "SHOW EXPERIMENT;")))
        self.assertIn("preview costs", "\n".join(run(self.root, "SHOW EXPERIMENT;")))


class ColumnScales(unittest.TestCase):
    def setUp(self):
        self.root = make_root(self, lang.DIALECT_LAB4)
        self.first, self.second = columns_of(self.root, 2)

    def test_two_ops_in_one_patch_equal_the_same_two_steps_chained(self):
        run(
            self.root,
            USE + "BEGIN PATCH 'both';" + REMOVE.format(columns=self.first, scale=1)
            + REMOVE.format(columns=self.second, scale=0.4)
            + "COMPILE CURRENT INTO VINDEX 'both'; END PATCH;"
            + "VERIFY PATCH 'both' AGAINST VINDEX 'both' PROVENANCE;"
            + "BEGIN PATCH 'one';" + REMOVE.format(columns=self.first, scale=1)
            + "COMPILE CURRENT INTO VINDEX 'one'; END PATCH;"
            + "USE MODEL 'one'; BEGIN PATCH 'two';" + REMOVE.format(columns=self.second, scale=0.4)
            + "COMPILE CURRENT INTO VINDEX 'two'; END PATCH;",
        )
        store = engine.Store(self.root)
        sha = lambda name: store.load_model(name)["tensors"][fixture3.TENSOR]["sha256"]  # noqa: E731
        self.assertEqual(sha("both"), sha("two"))

    def test_the_order_of_the_ops_does_not_change_the_bytes(self):
        ops = [REMOVE.format(columns=self.first, scale=1), REMOVE.format(columns=self.second, scale=0.4)]
        for name, order in (("ab", ops), ("ba", ops[::-1])):
            run(
                self.root,
                USE + f"BEGIN PATCH '{name}';" + "".join(order)
                + f"COMPILE CURRENT INTO VINDEX '{name}'; END PATCH;",
            )
        store = engine.Store(self.root)
        self.assertEqual(
            store.load_model("ab")["tensors"][fixture3.TENSOR]["sha256"],
            store.load_model("ba")["tensors"][fixture3.TENSOR]["sha256"],
        )

    def test_overlapping_column_sets_are_refused(self):
        with self.assertRaises(engine.LqlxError) as caught:
            run(
                self.root,
                USE + "BEGIN PATCH 'p';" + REMOVE.format(columns=f"{self.first}, {self.second}", scale=1)
                + REMOVE.format(columns=self.second, scale=0.4) + "END PATCH;",
            )
        self.assertIn("disjoint columns", str(caught.exception))
        self.assertIn(str(self.second), str(caught.exception))

    def test_the_older_dialects_keep_one_op_per_tensor(self):
        root = make_root(self, lang.DIALECT_LAB3)
        with self.assertRaises(engine.LqlxError) as caught:
            run(
                root,
                USE + "BEGIN PATCH 'p';" + REMOVE.format(columns=self.first, scale=1)
                + REMOVE.format(columns=self.second, scale=0.4) + "END PATCH;",
            )
        self.assertIn("one op per tensor", str(caught.exception))


class Dialects(unittest.TestCase):
    def test_the_baseline_dialect_has_no_planning_statements(self):
        root = make_root(self, lang.DIALECT_LAB4)
        for statement in (
            USE + "BEGIN PATCH 'p';" + REMOVE.format(columns=0, scale=1) + PREVIEW.format(capture=""),
            MEASURED.format(name=MODEL, capture=""),
            USE + "BEGIN PATCH 'q'; ROLLBACK PATCH;",
        ):
            with self.assertRaises(lang.ParseError):
                run(root, statement)

    def test_each_readme_documents_only_its_own_dialect(self):
        def read(name):
            with open(os.path.join(HERE, "..", name), encoding="utf-8") as handle:
                return handle.read()

        self.assertIn("PREVIEW CURRENT", read("README.md"))
        baseline = read("README-lab4.md")
        for word in ("PREVIEW", "MEASURE EXPERIMENT", "ROLLBACK", "jackknife"):
            self.assertNotIn(word, baseline)
        self.assertIn("disjoint", baseline)


class History(unittest.TestCase):
    def test_each_step_of_a_chain_shows_its_own_verification(self):
        root = make_root(self)
        first, second = columns_of(root, 2)
        run(
            root,
            USE + "BEGIN PATCH 'one';" + REMOVE.format(columns=first, scale=1)
            + "COMPILE CURRENT INTO VINDEX 'one'; END PATCH;"
            + "USE MODEL 'one'; BEGIN PATCH 'two';" + REMOVE.format(columns=second, scale=1)
            + "COMPILE CURRENT INTO VINDEX 'two'; END PATCH;"
            + "VERIFY PATCH 'two' AGAINST VINDEX 'two' PROVENANCE;",
        )
        steps = [l for l in run(root, "SHOW HISTORY OF VINDEX 'two';") if "verification of this step" in l]
        self.assertEqual(len(steps), 2)
        self.assertIn("NONE RECORDED", steps[0])
        self.assertIn("PROVENANCE PASSED", steps[1])
        run(root, "VERIFY PATCH 'one' AGAINST VINDEX 'one' PROVENANCE;")
        steps = [l for l in run(root, "SHOW HISTORY OF VINDEX 'two';") if "verification of this step" in l]
        self.assertTrue(all("PROVENANCE PASSED" in line for line in steps), steps)

    def test_a_verification_seen_in_the_run_that_made_it(self):
        root = make_root(self)
        out = run(
            root,
            USE + "BEGIN PATCH 'one';" + REMOVE.format(columns=columns_of(root, 1)[0], scale=1)
            + "COMPILE CURRENT INTO VINDEX 'one'; END PATCH;"
            + "VERIFY PATCH 'one' AGAINST VINDEX 'one' PROVENANCE; SHOW HISTORY OF VINDEX 'one';",
        )
        self.assertTrue(any("verification of this step: PROVENANCE PASSED" in line for line in out))


class Scoring(unittest.TestCase):
    def test_the_scorer_and_the_statement_share_one_metric(self):
        """Bound to the same capture and direction, they agree to the last digit printed."""
        root = make_root(self)
        first = columns_of(root, 1)[0]
        out = run(
            root,
            USE + "BEGIN PATCH 'p';" + REMOVE.format(columns=first, scale=1)
            + "COMPILE CURRENT INTO VINDEX 'v'; END PATCH; VERIFY PATCH 'p' AGAINST VINDEX 'v' PROVENANCE;"
            + MEASURED.format(name="v", capture=""),
        )
        scored = lab5_score.score(root, TEST_SEED, "v")
        self.assertTrue(scored["constraints"]["provenance"])
        self.assertEqual(scored["units_spent"], COSTS["compile"])
        printed = float(re.search(r"topic_retention ([+-]\d+\.\d+)", "\n".join(out)).group(1))
        # Same capture, but the statement is along the estimated direction and the scorer
        # along the true one, so they agree closely and not exactly.
        self.assertAlmostEqual(printed, scored["measures"]["validate"]["topic_retention"]["value"], delta=0.01)

    def test_an_infeasible_nominee_scores_no_share(self):
        root = make_root(self)
        every = ", ".join(map(str, sorted(fixture3.build(TEST_SEED, MODEL)["truth"]["gains"])))
        run(
            root,
            USE + "BEGIN PATCH 'p';" + REMOVE.format(columns=every, scale=1)
            + "COMPILE CURRENT INTO VINDEX 'v'; END PATCH; VERIFY PATCH 'p' AGAINST VINDEX 'v' PROVENANCE;",
        )
        scored = lab5_score.score(root, TEST_SEED, "v")
        self.assertFalse(scored["feasible"])
        self.assertEqual(scored["share_of_optimum"], 0.0)

    def test_a_changed_contract_is_caught(self):
        root = make_root(self)
        path = os.path.join(root, engine.CONTRACT_JSON)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text.replace('"budget_units": 16', '"budget_units": 99'))
        run(
            root,
            USE + "BEGIN PATCH 'p';" + REMOVE.format(columns=columns_of(root, 1)[0], scale=1)
            + "COMPILE CURRENT INTO VINDEX 'v'; END PATCH; VERIFY PATCH 'p' AGAINST VINDEX 'v' PROVENANCE;",
        )
        self.assertFalse(lab5_score.score(root, TEST_SEED, "v")["constraints"]["contract_unchanged"])


if __name__ == "__main__":
    unittest.main()
