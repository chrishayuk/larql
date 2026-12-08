"""Constructed controls, comparison, capture description, change and provenance."""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from lqlx import engine, features, fixture  # noqa: E402
from lqlx import numerics as n  # noqa: E402
from test_lab import DEFINE, REMOVE, USE, Lab  # noqa: E402

SITE = "mlp.down_proj AT LAYER 0"
CAPTURE = "'labelled-activations'"
ORTHOGONAL = "DEFINE DIRECTION 'control' RANDOM SEED 42 DIM 16 ORTHOGONAL TO FEATURE 'copying';"
WRITERS = "COLUMNS (1, 4, 6, 9, 13, 17, 20, 22)"
#: Cosine below this is orthogonal to working precision.
ORTHOGONAL_TOLERANCE = 1e-12
#: A write that moves by less than this share of the baseline is unchanged.
UNCHANGED_SHARE = 0.01
#: A removal that leaves less than this share of the baseline worked.
REMOVED_SHARE = 0.05


def write_of(lines):
    """The positive-population mean from a MEASURE statement's output."""
    row = next(line for line in lines if "positive (" in line)
    return float(row.split("rows)")[1].split()[0])


class ControlLab(Lab):
    def setUp(self):
        super().setUp()
        self.run_lql(USE + DEFINE.format(name="copying", extra=""))

    def direction(self, name):
        artifact = self.store.get(self.store.refs()["features"][name])
        return [n.hex_to_f64(x) for x in artifact["u"]]

    def patched(self, name, direction, columns=WRITERS, scale="1"):
        self.run_lql(
            USE
            + f"BEGIN PATCH '{name}';"
            + REMOVE.format(feature=direction, columns=columns, scale=scale)
            + f"COMPILE CURRENT INTO VINDEX '{name}'; END PATCH;"
        )

    def write(self, vindex=None):
        where = f" IN VINDEX '{vindex}'" if vindex else ""
        return write_of(
            self.run_lql(USE + f"MEASURE FEATURE 'copying' WRITTEN BY {SITE} ON CAPTURE {CAPTURE}{where};")
        )


class ConstructedDirections(ControlLab):
    def test_an_orthogonal_direction_is_orthogonal_and_unit(self):
        self.run_lql(USE + ORTHOGONAL)
        control, real = self.direction("control"), self.direction("copying")
        self.assertLess(abs(features.dot(control, real)), ORTHOGONAL_TOLERANCE)
        self.assertAlmostEqual(features.dot(control, control), 1.0, places=12)

    def test_the_same_seed_gives_the_same_bytes_in_another_root(self):
        self.run_lql(USE + ORTHOGONAL)
        expected = features.random_direction(42, 16, self.direction("copying"))
        self.assertEqual(
            [n.f64_to_hex(x) for x in self.direction("control")], [n.f64_to_hex(x) for x in expected]
        )
        self.assertNotEqual(expected, features.random_direction(43, 16, self.direction("copying")))

    def test_removing_the_orthogonal_control_leaves_the_write_and_removing_the_feature_does_not(self):
        self.run_lql(USE + ORTHOGONAL)
        base = self.write()
        self.patched("v-control", "control")
        self.patched("v-real", "copying")
        self.assertLess(abs(self.write("v-control") - base), UNCHANGED_SHARE * abs(base))
        self.assertLess(abs(self.write("v-real")), REMOVED_SHARE * abs(base))

    def test_a_patch_on_a_constructed_direction_verifies_from_its_construction(self):
        self.run_lql(USE + ORTHOGONAL)
        self.patched("v-control", "control")
        out = "\n".join(self.run_lql("VERIFY PATCH 'v-control' AGAINST VINDEX 'v-control' PROVENANCE;"))
        self.assertIn("direction control re-derived from its construction: same bytes", out)

    def test_refusals(self):
        self.run_lql(USE + ORTHOGONAL)
        for text, fragment in [
            (USE + "DEFINE DIRECTION 'd' RANDOM SEED 1 DIM 8 ORTHOGONAL TO FEATURE 'copying';", "DIM 8"),
            (USE + "DEFINE DIRECTION 'd' RANDOM SEED 1 DIM 1;", "at least 2"),
            (USE + "DEFINE DIRECTION 'control' RANDOM SEED 1 DIM 16;", "already exists"),
            (USE + "DEFINE DIRECTION 'd' RANDOM SEED 1 DIM 16 ORTHOGONAL TO FEATURE 'control';", "is a direction, not a feature"),
            (USE + "DESCRIBE DIRECTION 'copying';", "is a feature, not a direction"),
            (USE + f"MEASURE DIRECTION 'control' WRITTEN BY {SITE} ON CAPTURE {CAPTURE};", "has no populations"),
            ("DEFINE DIRECTION 'd' RANDOM SEED 1 DIM 16;", "no model in use"),
        ]:
            with self.subTest(fragment=fragment):
                self.refused(text, fragment)

    def test_a_control_is_measured_on_a_features_populations(self):
        self.run_lql(USE + ORTHOGONAL)
        out = self.run_lql(
            USE
            + f"MEASURE DIRECTION 'control' WRITTEN BY {SITE} ON CAPTURE {CAPTURE}"
            + " FOR POPULATIONS OF FEATURE 'copying';"
        )
        self.assertIn("populations of copying", out[1])
        self.assertIn("positive (41 rows)", out[2])


class Compare(ControlLab):
    def test_cosine_and_the_shuffled_control_it_exposes(self):
        self.run_lql(USE + ORTHOGONAL + DEFINE.format(name="shuffled", extra="SHUFFLE LABELS SEED 2"))
        orthogonal = "\n".join(
            self.run_lql("COMPARE FEATURE 'copying' WITH DIRECTION 'control' METRICS COSINE;")
        )
        shuffled = self.run_lql("COMPARE FEATURE 'copying' WITH FEATURE 'shuffled' METRICS COSINE;")
        self.assertIn("shared energy (cosine squared) 0.000000", orthogonal)
        cosine = float(shuffled[1].split()[1])
        self.assertGreater(abs(cosine), 0.9, "on this fixture a shuffled-label control is not a null")

    def test_projection_needs_a_tensor_and_reports_shared_writers(self):
        self.run_lql(USE + ORTHOGONAL)
        self.refused(
            USE + "COMPARE FEATURE 'copying' WITH DIRECTION 'control' METRICS PROJECTION;",
            "needs IN <tensor> AT LAYER <n>",
        )
        out = "\n".join(
            self.run_lql(
                USE + f"COMPARE FEATURE 'copying' WITH FEATURE 'copying' IN {SITE} METRICS COSINE, PROJECTION;"
            )
        )
        self.assertIn("8 of the top 8 writers are shared", out)

    def test_unknown_or_repeated_metrics_are_refused(self):
        self.refused("COMPARE FEATURE 'copying' WITH FEATURE 'copying' METRICS ANGLE;", "expected one of")
        self.refused(
            "COMPARE FEATURE 'copying' WITH FEATURE 'copying' METRICS COSINE, COSINE;", "listed twice"
        )


class DescribeCapture(ControlLab):
    def test_it_lists_what_a_predicate_can_name_and_the_silent_input(self):
        out = "\n".join(self.run_lql(f"DESCRIBE CAPTURE {CAPTURE};"))
        for fragment in (
            "rows: 72",
            "'novel' (31), 'repeat' (41)",
            "'p00' (12)",
            "plane mlp_out: 16 values per row (default plane)",
            "plane mlp_act: 24 values per row (input of layers.0.mlp.down_proj)",
            "zero on every row: [11]",
        ):
            self.assertIn(fragment, out)

    def test_a_prompt_it_lists_can_be_used_as_a_population(self):
        self.run_lql(
            USE
            + "DEFINE FEATURE 'by-prompt' FROM CAPTURE 'labelled-activations' POSITIVE WHERE prompt = 'p00'"
            + " NEGATIVE WHERE prompt = 'p01' ESTIMATOR DIFFERENCE_OF_MEANS PRECISION F64;"
        )


class MeasureChange(ControlLab):
    BETWEEN = f"MEASURE CHANGE OF {SITE} BETWEEN MODEL 'synthetic-bf16' AND VINDEX '{{vindex}}' ON CAPTURE {CAPTURE}"

    def test_it_reports_the_columns_touched_and_the_change_along_the_feature(self):
        self.patched("v-real", "copying")
        out = "\n".join(
            self.run_lql(
                self.BETWEEN.format(vindex="v-real")
                + " ALONG FEATURE 'copying' METRICS TARGET, ORTHOGONAL_NORM, TOTAL_NORM;"
            )
        )
        self.assertIn("128 elements changed in 8 column(s) [1, 4, 6, 9, 13, 17, 20, 22]", out)
        self.assertIn("share of squared change along the direction 1.0000", out)

    def test_a_control_edit_changes_the_output_off_the_feature(self):
        self.run_lql(USE + ORTHOGONAL)
        self.patched("v-control", "control")
        out = self.run_lql(
            self.BETWEEN.format(vindex="v-control") + " ALONG FEATURE 'copying' METRICS TARGET, TOTAL_NORM;"
        )
        share = float(out[2].split("along the direction")[1].split()[0])
        self.assertLess(share, UNCHANGED_SHARE)

    def test_grouping_and_refusals(self):
        self.patched("v-real", "copying")
        grouped = "\n".join(
            self.run_lql(
                self.BETWEEN.format(vindex="v-real") + " ALONG FEATURE 'copying' GROUP BY label METRICS TARGET;"
            )
        )
        self.assertIn("label 'novel' (31)", grouped)
        self.assertIn("label 'repeat' (41)", grouped)
        self.refused(self.BETWEEN.format(vindex="v-real") + " METRICS TARGET;", "need ALONG")
        self.refused(
            self.BETWEEN.format(vindex="v-real") + " GROUP BY colour METRICS TOTAL_NORM;",
            "unsupported GROUP BY",
        )
        self.run_lql(self.BETWEEN.format(vindex="v-real") + " METRICS TOTAL_NORM;")


class Provenance(ControlLab):
    def test_the_same_bytes_from_another_patch_pass_exact_and_fail_provenance(self):
        self.patched("by-list", "copying")
        self.patched("by-rule", "copying", columns=f"TOP 8 WRITERS BY CONTRIBUTION ON CAPTURE {CAPTURE}")
        store = self.store
        self.assertEqual(
            store.load_model("by-list")["tensors"][fixture.TENSOR]["sha256"],
            store.load_model("by-rule")["tensors"][fixture.TENSOR]["sha256"],
            "the two patches must produce the same bytes for this test to mean anything",
        )
        exact = "\n".join(self.run_lql("VERIFY PATCH 'by-list' AGAINST VINDEX 'by-rule' EXACT;"))
        self.assertIn("VERIFIED EXACT", exact)
        self.assertIn("any vindex with these bytes passes", exact)
        error = self.refused(
            "VERIFY PATCH 'by-list' AGAINST VINDEX 'by-rule' PROVENANCE;",
            "VERIFY PROVENANCE FAILED",
            "has the right bytes",
            "compiled by patch 'by-rule'",
        )
        self.assertIsInstance(error, engine.VerifyFailed)
        own = "\n".join(self.run_lql("VERIFY PATCH 'by-rule' AGAINST VINDEX 'by-rule' PROVENANCE;"))
        self.assertIn("VERIFIED PROVENANCE", own)

    def test_history_never_shows_a_failed_check_as_a_pass(self):
        self.patched("by-list", "copying")
        self.patched("by-rule", "copying", columns=f"TOP 8 WRITERS BY CONTRIBUTION ON CAPTURE {CAPTURE}")
        self.refused("VERIFY PATCH 'by-list' AGAINST VINDEX 'by-rule' PROVENANCE;", "VERIFY PROVENANCE FAILED")
        self.refused("VERIFY PATCH 'by-list' AGAINST VINDEX 'synthetic-bf16' EXACT;", "VERIFY FAILED")
        self.run_lql("VERIFY PATCH 'by-rule' AGAINST VINDEX 'by-rule' PROVENANCE;")
        history = self.run_lql("SHOW HISTORY OF VINDEX 'by-rule';")
        checks = [line.strip() for line in history if "against patch" in line]
        self.assertEqual(len(checks), 2, history)
        of_step = [line.strip() for line in history if "verification of this step" in line]
        self.assertEqual(len(of_step), 1, history)
        self.assertIn("PROVENANCE PASSED", of_step[0])
        failed = next(line for line in checks if "against patch by-list" in line)
        passed = next(line for line in checks if "against patch by-rule" in line)
        self.assertIn("PROVENANCE FAILED: right bytes, wrong provenance", failed)
        self.assertIn("PROVENANCE PASSED", passed)
        self.assertNotIn("FAILED", passed)

    def test_a_vindex_with_no_record_fails_provenance(self):
        self.patched("v-real", "copying")
        os.remove(os.path.join(self.store.model_dir("v-real"), engine.PROVENANCE_JSON))
        self.refused("VERIFY PATCH 'v-real' AGAINST VINDEX 'v-real' PROVENANCE;", "carries no provenance record")

    def test_history_walks_back_to_the_base_model(self):
        self.patched("first", "copying", columns="COLUMNS (1, 4)")
        self.run_lql(
            "USE MODEL 'first'; BEGIN PATCH 'second';"
            + REMOVE.format(feature="copying", columns="COLUMNS (6, 9)", scale="1")
            + "COMPILE CURRENT INTO VINDEX 'second'; END PATCH;"
        )
        out = "\n".join(self.run_lql("SHOW HISTORY OF VINDEX 'second';"))
        self.assertIn("from base model synthetic-bf16", out)
        self.assertIn("step 1: synthetic-bf16 -> first", out)
        self.assertIn("step 2: first -> second", out)

    def test_the_store_listing_names_everything(self):
        self.run_lql(USE + ORTHOGONAL)
        self.patched("v-real", "copying")
        out = "\n".join(self.run_lql("SHOW STORE;"))
        for fragment in ("synthetic-bf16: base model", "v-real: patch v-real", "direction control", "feature copying"):
            self.assertIn(fragment, out)


if __name__ == "__main__":
    unittest.main()
