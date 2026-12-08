"""The language's contract on the synthetic fixture."""

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from lqlx import engine, fixture, lang  # noqa: E402
from lqlx import numerics as n  # noqa: E402

PROGRAM = os.path.join(HERE, "..", "programs", "first.lql")
USE = "USE MODEL 'synthetic-bf16';"
DEFINE = (
    "DEFINE FEATURE '{name}' FROM CAPTURE 'labelled-activations' POSITIVE WHERE label = 'repeat'"
    " NEGATIVE WHERE label = 'novel' ESTIMATOR DIFFERENCE_OF_MEANS {extra} PRECISION F64;"
)
REMOVE = (
    "REMOVE DIRECTION '{feature}' FROM mlp.down_proj AT LAYER 0 {columns} SCALE {scale}"
    " NUMERICS 'f64-seq-rne1/v1';"
)
MEASURE = "MEASURE FEATURE 'copying' WRITTEN BY mlp.down_proj AT LAYER 0 ON CAPTURE 'labelled-activations'{where};"
COMPILED = "synthetic-no-copying"
PLANTED = (12, 11)
PLANTED_INDEX = PLANTED[0] * fixture.INTERMEDIATE + PLANTED[1]


class Lab(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.facts = engine.init_fixture(self.root)
        self.store = engine.Store(self.root)

    def run_lql(self, text):
        return engine.Session(self.root).run(text)

    def run_first_program(self):
        with open(PROGRAM, encoding="utf-8") as handle:
            return self.run_lql(handle.read())

    def refused(self, text, *fragments):
        with self.assertRaises((engine.LqlxError, lang.ParseError)) as caught:
            self.run_lql(text)
        for fragment in fragments:
            self.assertIn(fragment, str(caught.exception))
        return caught.exception

    def tree(self):
        seen = {}
        for directory, _, files in os.walk(self.root):
            for name in files:
                path = os.path.join(directory, name)
                with open(path, "rb") as handle:
                    seen[os.path.relpath(path, self.root)] = handle.read()
        return seen

    def bits(self, name):
        return self.store.load_model(name)["tensors"][fixture.TENSOR]["bits"]


class TheFirstProgram(Lab):
    def test_it_runs_as_proposed_and_verifies_exact(self):
        out = self.run_first_program()
        self.assertTrue(any(line.startswith("VERIFIED EXACT") for line in out), out)

    def test_the_fixture_plants_where_the_program_looks(self):
        self.assertEqual(tuple(self.facts["planted_element"]), PLANTED)
        out = "\n".join(self.run_first_program())
        self.assertIn("columns [1, 4, 6, 9, 11, 17, 20, 22]", out)

    def test_the_planted_element_keeps_its_exact_nonzero_bits(self):
        self.run_first_program()
        old, new = self.bits("synthetic-bf16")[PLANTED_INDEX], self.bits(COMPILED)[PLANTED_INDEX]
        self.assertIsNone(n.f32_delta_for(old, new), "the fixture must plant an inexpressible result")
        self.assertNotEqual(new & ~n.BF16_SIGN_BIT, 0, "zero would be the workaround, not the result")

    def test_only_the_selected_columns_change(self):
        self.run_first_program()
        base, compiled = self.bits("synthetic-bf16"), self.bits(COMPILED)
        columns = {i % fixture.INTERMEDIATE for i, (a, b) in enumerate(zip(base, compiled)) if a != b}
        self.assertEqual(columns, {1, 4, 6, 9, 11, 17, 20, 22})

    def test_two_fresh_roots_produce_the_same_artifacts(self):
        self.run_first_program()
        other = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, other, True)
        engine.init_fixture(other)
        with open(PROGRAM, encoding="utf-8") as handle:
            engine.Session(other).run(handle.read())
        self.assertEqual(self.store.refs(), engine.Store(other).refs())
        self.assertEqual(
            self.bits(COMPILED),
            engine.Store(other).load_model(COMPILED)["tensors"][fixture.TENSOR]["bits"],
        )


class Encodings(Lab):
    def compile_as(self, encoding):
        return (
            USE
            + DEFINE.format(name="copying", extra="")
            + "BEGIN PATCH 'p';"
            + REMOVE.format(feature="copying", columns="TOP 8 WRITERS", scale="2.0")
            + f"COMPILE CURRENT INTO VINDEX 'out' ENCODING {encoding}; END PATCH;"
        )

    def test_a_delta_encoding_refuses_by_element_and_writes_nothing(self):
        error = self.refused(self.compile_as("F32_DELTA"), "cannot be expressed as one f32 delta", "(12, 11)")
        self.assertIn("Nothing was written", str(error))
        self.assertFalse(os.path.exists(self.store.model_dir("out")))

    def test_the_result_bits_encoding_compiles_the_same_edit(self):
        self.run_lql(self.compile_as("RESULT_BITS"))
        self.assertTrue(os.path.exists(self.store.model_dir("out")))

    def test_a_delta_encoding_is_accepted_when_every_element_is_expressible(self):
        self.run_lql(
            USE
            + DEFINE.format(name="copying", extra="")
            + "BEGIN PATCH 'p';"
            + REMOVE.format(feature="copying", columns="COLUMNS (1, 4)", scale="2.0")
            + "COMPILE CURRENT INTO VINDEX 'out' ENCODING F32_DELTA; END PATCH;"
            + "VERIFY PATCH 'p' AGAINST VINDEX 'out' EXACT;"
        )


class Verify(Lab):
    def tampered(self, name, mutate):
        self.run_first_program()
        source = self.store.load_model(COMPILED)
        bits = list(source["tensors"][fixture.TENSOR]["bits"])
        mutate(bits)
        os.makedirs(self.store.model_dir(name))
        engine._write_json(
            os.path.join(self.store.model_dir(name), engine.MODEL_JSON),
            {
                "name": name,
                "hidden_size": fixture.HIDDEN,
                "intermediate_size": fixture.INTERMEDIATE,
                "num_layers": 1,
                "tensors": {
                    fixture.TENSOR: {
                        "shape": [fixture.HIDDEN, fixture.INTERMEDIATE],
                        "bf16": [n.bf16_to_hex(b) for b in bits],
                        "sha256": n.tensor_sha256(bits),
                    }
                },
            },
        )
        return f"VERIFY PATCH 'remove-copying' AGAINST VINDEX '{name}' EXACT;"

    def test_a_zero_in_place_of_the_planted_result_is_rejected_by_element(self):
        def zero(bits):
            bits[PLANTED_INDEX] = 0

        error = self.refused(self.tampered("zeroed", zero), "VERIFY FAILED", "(12, 11)", "found 0000")
        self.assertIsInstance(error, engine.VerifyFailed)

    def test_one_flipped_bit_is_rejected(self):
        def flip(bits):
            bits[1] ^= 1

        self.refused(self.tampered("flipped", flip), "VERIFY FAILED", "1 of 384")

    def test_the_base_model_is_not_the_patched_model(self):
        self.run_first_program()
        self.refused("VERIFY PATCH 'remove-copying' AGAINST VINDEX 'synthetic-bf16' EXACT;", "128 of 384")

    def test_a_capture_changed_after_the_fact_is_rejected(self):
        self.run_first_program()
        path = os.path.join(self.root, engine.CAPTURES, "labelled-activations.json")
        capture = engine._read_json(path)
        capture["rows"][0]["label"] = "novel" if capture["rows"][0]["label"] == "repeat" else "repeat"
        engine._write_json(path, capture)
        self.refused(
            f"VERIFY PATCH 'remove-copying' AGAINST VINDEX '{COMPILED}' EXACT;", "capture has changed"
        )

    def test_a_model_whose_bytes_do_not_match_its_hash_does_not_load(self):
        path = os.path.join(self.store.model_dir("synthetic-bf16"), engine.MODEL_JSON)
        model = engine._read_json(path)
        model["tensors"][fixture.TENSOR]["bf16"][0] = "0000"
        engine._write_json(path, model)
        self.refused(USE, "does not match its recorded hash")


class Evidence(Lab):
    def test_observational_statements_leave_every_model_file_unchanged(self):
        self.run_first_program()
        before = {k: v for k, v in self.tree().items() if k.startswith(engine.MODELS)}
        self.run_lql(
            USE
            + "DESCRIBE FEATURE 'copying';"
            + "FIND WRITERS OF FEATURE 'copying' IN mlp.down_proj AT LAYER 0 TOP 4"
            + " BY CONTRIBUTION ON CAPTURE 'labelled-activations';"
            + MEASURE.format(where="")
            + f"SHOW HISTORY OF VINDEX '{COMPILED}';"
        )
        after = {k: v for k, v in self.tree().items() if k.startswith(engine.MODELS)}
        self.assertEqual(before, after)

    def test_ranking_by_contribution_drops_the_neuron_that_never_fires(self):
        self.run_lql(USE + DEFINE.format(name="copying", extra=""))
        by_weights = "\n".join(
            self.run_lql(USE + "FIND WRITERS OF FEATURE 'copying' IN mlp.down_proj AT LAYER 0 TOP 8;")
        )
        by_use = "\n".join(
            self.run_lql(
                USE
                + "FIND WRITERS OF FEATURE 'copying' IN mlp.down_proj AT LAYER 0 TOP 8"
                + " BY CONTRIBUTION ON CAPTURE 'labelled-activations';"
            )
        )
        self.assertIn("column  11", by_weights)
        self.assertIn("cumulative write energy", by_weights)
        self.assertNotIn("column  11", by_use)
        self.assertIn("cumulative contribution", by_use)
        self.assertNotIn("write energy", by_use, "a share of projection energy is not a contribution")
        for writer in fixture.WRITERS:
            self.assertIn(f"column {writer:>3}", by_use)

    def test_removal_and_amplification_move_the_measured_write_in_opposite_directions(self):
        self.run_lql(USE + DEFINE.format(name="copying", extra=""))

        def gap(lines):
            return float(lines[-3].split("gap")[1])

        def patched(name, scale):
            self.run_lql(
                USE
                + f"BEGIN PATCH '{name}';"
                + REMOVE.format(feature="copying", columns="TOP 8 WRITERS", scale=scale)
                + f"COMPILE CURRENT INTO VINDEX '{name}'; END PATCH;"
            )
            return gap(self.run_lql(MEASURE.format(where=f" IN VINDEX '{name}'")))

        base = gap(self.run_lql(USE + MEASURE.format(where="")))
        self.assertLess(patched("removed", "1.0"), base)
        self.assertGreater(patched("amplified", "-1.0"), base)

    def test_a_shuffled_label_control_is_a_different_direction(self):
        self.run_lql(
            USE
            + DEFINE.format(name="copying", extra="")
            + DEFINE.format(name="control", extra="SHUFFLE LABELS SEED 7")
        )
        refs = self.store.refs()["features"]
        real, control = self.store.get(refs["copying"]), self.store.get(refs["control"])
        self.assertNotEqual(real["u_sha256"], control["u_sha256"])
        self.assertEqual(control["shuffle_seed"], 7)

    def test_a_control_for_prompt_is_recorded_in_the_artifact(self):
        self.run_lql(USE + DEFINE.format(name="by-prompt", extra="CONTROL FOR prompt"))
        artifact = self.store.get(self.store.refs()["features"]["by-prompt"])
        self.assertEqual(artifact["control"], "prompt")
        self.assertEqual(artifact["evidence"]["control_groups_used"], fixture.PROMPTS)


class Refusals(Lab):
    def test_nothing_is_ignored(self):
        define = DEFINE.format(name="copying", extra="")
        cases = [
            ("FROBNICATE 'x';", "unknown statement"),
            (USE + define.replace("PRECISION F64", "PRECISION F64 QUICKLY"), "unexpected"),
            (USE + define.replace("label = 'repeat'", "colour = 'red'"), "unsupported predicate field"),
            (USE + define.replace("DIFFERENCE_OF_MEANS", "MAGIC"), "unsupported ESTIMATOR"),
            (USE + define.replace("F64", "F32"), "unsupported PRECISION"),
            (USE + define.replace("label = 'repeat'", "label = 'nothing'"), "empty population"),
            (define, "no model in use"),
            (USE + define + define, "already exists"),
            (USE + "FIND WRITERS OF FEATURE 'missing' IN mlp.down_proj AT LAYER 0 TOP 8;", "no feature named"),
            (USE + define + "FIND WRITERS OF FEATURE 'copying' IN mlp.up_proj AT LAYER 0 TOP 8;", "has no tensor"),
            (USE + define + "FIND WRITERS OF FEATURE 'copying' IN mlp.down_proj AT LAYER 0 TOP 99;", "outside 1..24"),
            (USE + define + REMOVE.format(feature="copying", columns="TOP 8 WRITERS", scale="2.0"), "only allowed between"),
            (USE + define + "BEGIN PATCH 'p';", "never closed"),
            (USE + "BEGIN PATCH 'p'; COMPILE CURRENT INTO VINDEX 'x'; END PATCH;", "at least one intervention"),
            (
                USE + define + "BEGIN PATCH 'p';"
                + REMOVE.format(feature="copying", columns="COLUMNS (4, 1)", scale="2.0") + "END PATCH;",
                "strictly increasing",
            ),
            (
                USE + define + "BEGIN PATCH 'p';"
                + REMOVE.format(feature="copying", columns="COLUMNS (1)", scale="2.0").replace("rne1", "rne9")
                + "END PATCH;",
                "unknown NUMERICS",
            ),
            (
                USE + define + "BEGIN PATCH 'p';"
                + REMOVE.format(feature="copying", columns="COLUMNS (1)", scale="2.0")
                + REMOVE.format(feature="copying", columns="COLUMNS (1, 4)", scale="2.0") + "END PATCH;",
                "disjoint columns",
            ),
            (USE + "MEASURE FEATURE 'copying' WRITTEN BY mlp.down_proj AT LAYER 0;", "expected ON"),
            (USE + define[:-1], "no terminating"),
        ]
        for text, fragment in cases:
            with self.subTest(fragment=fragment):
                root = tempfile.mkdtemp()
                self.addCleanup(shutil.rmtree, root, True)
                engine.init_fixture(root)
                with self.assertRaises((engine.LqlxError, lang.ParseError)) as caught:
                    engine.Session(root).run(text)
                self.assertIn(fragment, str(caught.exception))

    def test_compile_never_overwrites(self):
        self.run_first_program()
        self.refused(
            USE
            + "BEGIN PATCH 'again';"
            + REMOVE.format(feature="copying", columns="COLUMNS (1)", scale="2.0")
            + f"COMPILE CURRENT INTO VINDEX '{COMPILED}'; END PATCH;",
            "never overwrites",
        )

    def test_a_patch_bound_to_one_base_does_not_apply_to_another(self):
        self.run_first_program()
        self.refused(
            f"USE MODEL '{COMPILED}'; BEGIN PATCH 'twice';"
            + REMOVE.format(feature="copying", columns="COLUMNS (1)", scale="2.0")
            + "COMPILE CURRENT INTO VINDEX 'twice'; END PATCH;"
            + "VERIFY PATCH 'remove-copying' AGAINST VINDEX 'twice' EXACT;",
            "VERIFY FAILED",
        )


if __name__ == "__main__":
    unittest.main()
