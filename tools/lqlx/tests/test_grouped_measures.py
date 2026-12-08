"""Grouped MEASURE, grouped writer statistics and dialect pinning (LQL-LAB-3)."""

import os
import re
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from lqlx import engine, fixture2, lab2_score, lang  # noqa: E402

TEST_SEED = 0x7E57_5EED_0000_0003
SETUP = (
    f"USE MODEL '{fixture2.MODEL_NAME}';"
    " DEFINE FEATURE 'rep' FROM CAPTURE 'derive' POSITIVE WHERE label = 'repeat'"
    " NEGATIVE WHERE label = 'novel' ESTIMATOR DIFFERENCE_OF_MEANS CONTROL FOR prompt PRECISION F64;"
    " BEGIN PATCH 'p'; REMOVE DIRECTION 'rep' FROM mlp.down_proj AT LAYER 0 COLUMNS ({columns})"
    " SCALE 1 NUMERICS 'f64-seq-rne1/v1'; COMPILE CURRENT INTO VINDEX 'edited'; END PATCH;"
)
MEASURE = (
    f"USE MODEL '{fixture2.MODEL_NAME}'; MEASURE FEATURE 'rep' WRITTEN BY mlp.down_proj AT LAYER 0"
    " ON CAPTURE '{capture}' IN VINDEX 'edited' {clauses};"
)
WRITERS = (
    f"USE MODEL '{fixture2.MODEL_NAME}'; FIND WRITERS OF FEATURE 'rep' IN mlp.down_proj AT LAYER 0"
    " TOP {top} BY CONTRIBUTION ON CAPTURE 'validate' {clauses};"
)
BASE = f"RELATIVE TO MODEL '{fixture2.MODEL_NAME}'"
NUMBER = r"([+-]\d+\.\d+)"


def make_root(case, dialect=lang.LATEST):
    root = tempfile.mkdtemp()
    case.addCleanup(shutil.rmtree, root, True)
    engine.init_two_signal(root, TEST_SEED, dialect)
    return root


class Grouped(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.root, True)
        engine.init_two_signal(cls.root, TEST_SEED)
        cls.roles = fixture2.build(TEST_SEED)["truth"]["roles"]
        columns = sorted(cls.roles["target"] + cls.roles["sleeper"])
        engine.Session(cls.root).run(SETUP.format(columns=", ".join(map(str, columns))))

    def run_lql(self, text):
        return engine.Session(self.root).run(text)

    def measure(self, capture, clauses):
        return self.run_lql(MEASURE.format(capture=capture, clauses=clauses))

    def test_the_gap_within_a_field_is_the_plain_mean_of_the_group_gaps(self):
        out = self.measure("derive", "GROUP BY topic")
        gaps = [float(re.search(rf"gap {NUMBER}", line).group(1)) for line in out if "topic '" in line]
        within = float(re.search(rf"\(each group counts once\): {NUMBER}", "\n".join(out)).group(1))
        self.assertEqual(len(gaps), 2)
        self.assertAlmostEqual(within, sum(gaps) / 2, places=5)

    def test_the_within_topic_reduction_matches_the_scorer_and_the_pooled_one_does_not(self):
        text = "\n".join(self.measure("derive", f"GROUP BY topic {BASE}"))
        pooled = float(re.search(rf"gap {NUMBER}   reduction {NUMBER}", text).group(2))
        within = float(re.search(rf"once\): {NUMBER}   reduction {NUMBER}", text).group(2))
        scored = lab2_score.score(self.root, TEST_SEED, "edited")["measures"]["derive"]
        # The scorer measures along the true target; the statement along the estimate.
        self.assertAlmostEqual(within, scored["target_reduction"], delta=0.02)
        self.assertLess(pooled, within - 0.05)

    def test_a_group_missing_a_population_is_skipped_and_named(self):
        self.run_lql(
            f"USE MODEL '{fixture2.MODEL_NAME}'; DEFINE FEATURE 'topic' FROM CAPTURE 'derive'"
            " POSITIVE WHERE topic = 'a' NEGATIVE WHERE topic = 'b' ESTIMATOR DIFFERENCE_OF_MEANS"
            " CONTROL FOR label PRECISION F64;"
        )
        with self.assertRaises(engine.LqlxError) as caught:
            self.run_lql(
                f"USE MODEL '{fixture2.MODEL_NAME}'; MEASURE FEATURE 'topic' WRITTEN BY mlp.down_proj"
                " AT LAYER 0 ON CAPTURE 'derive' GROUP BY prompt;"
            )
        self.assertIn("no prompt group holds both populations", str(caught.exception))

    def test_relative_to_the_same_weights_is_no_reduction(self):
        text = "\n".join(
            self.run_lql(
                f"USE MODEL '{fixture2.MODEL_NAME}'; MEASURE FEATURE 'rep' WRITTEN BY mlp.down_proj"
                f" AT LAYER 0 ON CAPTURE 'validate' {BASE};"
            )
        )
        self.assertIn("reduction +0.0000", text)

    def test_an_unknown_group_field_is_refused(self):
        with self.assertRaises(engine.LqlxError) as caught:
            self.measure("derive", "GROUP BY colour")
        self.assertIn("unsupported GROUP BY field 'colour'", str(caught.exception))

    def test_a_grouped_measurement_is_recorded_with_its_definition(self):
        out = self.measure("validate", f"GROUP BY topic {BASE}")
        digest = out[-1].split()[-1]
        record = next(
            item for full, item in engine.Store(self.root).objects() if full.startswith(digest)
        )
        self.assertEqual(record["group_by"], "topic")
        self.assertIn("unweighted mean", record["stratified_gap_definition"])
        self.assertIn("stratified_reduction", record["relative_to"])

    def test_grouped_writers_separate_bystanders_from_targets(self):
        top = sum(count for _, count in fixture2.ROLE_COUNTS)
        out = self.run_lql(WRITERS.format(top=top, clauses="GROUP BY label"))
        spreads = {
            int(m.group(1)): float(m.group(2))
            for m in (re.search(r"column\s+(\d+)\s+'.*spread (\d+\.\d+)", line) for line in out)
            if m
        }
        quietest_target = min(spreads[j] for j in self.roles["target"] + self.roles["sleeper"])
        loudest_bystander = max(spreads[j] for j in self.roles["bystander"])
        self.assertGreater(quietest_target, 5 * loudest_bystander)

    def test_grouping_does_not_change_the_ranking(self):
        def ranking(clauses):
            out = self.run_lql(WRITERS.format(top=6, clauses=clauses))
            return [line for line in out if re.match(r"\s+\d+\. column", line)]

        self.assertEqual(ranking(""), ranking("GROUP BY label"))


class Dialects(unittest.TestCase):
    def test_a_root_is_pinned_to_its_dialect(self):
        self.assertEqual(engine.Session(make_root(self, lang.DIALECT_LAB2)).dialect, lang.DIALECT_LAB2)
        self.assertEqual(engine.Session(make_root(self)).dialect, lang.LATEST)

    def test_the_older_dialect_refuses_the_new_clauses(self):
        root = make_root(self, lang.DIALECT_LAB2)
        for statement in (
            "MEASURE FEATURE 'x' WRITTEN BY mlp.down_proj AT LAYER 0 ON CAPTURE 'derive' GROUP BY topic;",
            "MEASURE FEATURE 'x' WRITTEN BY mlp.down_proj AT LAYER 0 ON CAPTURE 'derive'"
            " RELATIVE TO MODEL 'm';",
            "FIND WRITERS OF FEATURE 'x' IN mlp.down_proj AT LAYER 0 TOP 3 BY CONTRIBUTION"
            " ON CAPTURE 'derive' GROUP BY label;",
        ):
            with self.assertRaises(lang.ParseError):
                engine.Session(root).run(statement)

    def test_the_older_dialect_still_groups_measure_change(self):
        statement = (
            "MEASURE CHANGE OF mlp.down_proj AT LAYER 0 BETWEEN MODEL 'a' AND MODEL 'b'"
            " ON CAPTURE 'derive' GROUP BY label METRICS TOTAL_NORM;"
        )
        self.assertEqual(lang.parse(statement, lang.DIALECT_LAB2)[0]["group_by"], "label")

    def test_an_unknown_dialect_is_refused(self):
        root = make_root(self)
        with open(os.path.join(root, engine.DIALECT_FILE), "w", encoding="utf-8") as handle:
            handle.write("lab9\n")
        with self.assertRaises(engine.LqlxError):
            engine.Session(root)

    def test_each_readme_documents_only_its_own_dialect(self):
        def read(name):
            with open(os.path.join(HERE, "..", name), encoding="utf-8") as handle:
                return handle.read()

        self.assertIn("RELATIVE TO MODEL|VINDEX", read("README.md"))
        older = read("README-lab2.md")
        self.assertNotIn("RELATIVE TO", older)
        self.assertNotIn("gap within the field", older)


if __name__ == "__main__":
    unittest.main()
