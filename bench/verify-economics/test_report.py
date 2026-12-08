import copy
import json
from pathlib import Path
import tempfile
import unittest

from fixture import make_fixture
from report import bracket_reasons, load, render, stages


def arm(wall=10.0, gpu=9.0):
    return {"warmup": {"plateau": True, "batch_ms": [wall] * 3, "batch_gpu_ms": [gpu] * 3},
            "reading": {"samples": 3, "wall_ms": wall, "gpu_ms": gpu,
                        "raw_wall_ms": [wall] * 3, "raw_gpu_ms": [gpu] * 3,
                        "raw_truncate_ms": [0.01] * 3}}


META = {"kind": "metadata", "schema": 1, "model": "fixture", "format": "nvfp4",
        "depth": 256, "samples": 3, "profile_samples": 3, "rounds": 1, "rows": [8], "tolerance": 0.01}
BLOCK = {"kind": "bracket", "round": 1, "rows": 8, "depth": 256,
         "instrument_valid": True, "arms": [arm(), arm(50, 45), arm()]}


class ReportTests(unittest.TestCase):
    def test_raw_gate_rejects_truncated_candidate_even_if_controls_agree(self):
        block = copy.deepcopy(BLOCK)
        block["arms"][1]["reading"]["raw_wall_ms"].pop()
        self.assertTrue(bracket_reasons(block, META))

    def test_drift_cannot_be_hidden_by_claimed_valid_flag(self):
        block = copy.deepcopy(BLOCK)
        block["arms"][2] = arm(wall=11)
        self.assertIn("wall_ms controls drifted", bracket_reasons(block, META))

    def test_gpu_drift_voids_wall_stable_block(self):
        block = copy.deepcopy(BLOCK)
        block["arms"][2] = arm(gpu=10)
        self.assertIn("gpu_ms controls drifted", bracket_reasons(block, META))

    def test_plateau_is_recomputed(self):
        block = copy.deepcopy(BLOCK)
        block["arms"][1]["warmup"]["batch_ms"] = [80, 60, 50]
        self.assertIn("warmup did not plateau", bracket_reasons(block, META))

    def test_gpu_warmup_must_also_plateau(self):
        block = copy.deepcopy(BLOCK)
        block["arms"][1]["warmup"]["batch_gpu_ms"] = [9, 8, 7]
        self.assertIn("warmup did not plateau", bracket_reasons(block, META))

    def test_nonfinite_and_falsified_means_are_refused(self):
        for value in (float("nan"), float("inf"), -1, 0, 8):
            block = copy.deepcopy(BLOCK)
            block["arms"][1]["reading"]["wall_ms"] = value
            self.assertTrue(bracket_reasons(block, META), value)

    def test_profile_normalizes_output_projection_without_double_count(self):
        self.assertEqual(stages(["  attn.out 0.100 1.0% 24.0", "  attn.o_proj 0.500 5.0% 24.0"]),
                         {"attn.out": 0.6})
        with self.assertRaisesRegex(ValueError, "overflow"):
            stages(["WARNING: 1 stage run(s) exceeded the sample buffer"])

    def test_dense_projection_labels_are_aligned(self):
        self.assertEqual(stages(["  ffn.dense 1.000 10.0% 24.0", "  ffn.gate_up 2.000 20.0% 24.0",
                                 "  ffn.down 3.000 30.0% 24.0"]), {"ffn.dense": 6.0})

    def records(self):
        profiles = [{"kind": "profile", "arm": name, "rows": width, "depth": 256,
                     "reading": arm()["reading"], "warmup": arm()["warmup"],
                     "stage_report": ["stage profile over 3 token(s)", "  ffn.routed 4.500 75.0% 24.0"]}
                    for name, width in [("step", 1), ("verify", 8)]]
        return [copy.deepcopy(META), copy.deepcopy(BLOCK), *profiles, {"kind": "complete"}]

    def with_file(self, records, function):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            return function(path)

    def test_unfinished_and_missing_brackets_cannot_report(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.with_file(self.records()[:-1], load)
        with self.assertRaisesRegex(ValueError, "brackets"):
            self.with_file([r for r in self.records() if r["kind"] != "bracket"], load)

    def test_complete_report_keeps_denominators_explicit(self):
        text = self.with_file(self.records(), render)
        self.assertIn("5.0000", text)
        self.assertIn("not an end-to-end", text)
        self.assertIn("ffn.routed", text)

    def test_missing_profile_samples_are_not_attributed(self):
        records = self.records()
        records[2]["stage_report"][0] = "stage profile over 2 token(s)"
        with self.assertRaisesRegex(ValueError, "sample count"):
            self.with_file(records, render)

    def test_void_bracket_not_averaged(self):
        records = self.records()
        records[1]["arms"][2] = arm(wall=20)
        text = self.with_file(records, render)
        self.assertIn("| 8 | 0 / 1 | — | — | — |", text)

    def test_fixture_preserves_real_ids_and_rejects_ambiguous_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt, log = Path(tmp) / "prompt", Path(tmp) / "log"
            prompt.write_text("1,2,3")
            log.write_text("generated ids: [4, 5]\n")
            self.assertEqual(make_fixture(prompt, log), ([1, 2, 3, 4, 5], 3))
            log.write_text(log.read_text() * 2)
            with self.assertRaisesRegex(ValueError, "exactly one"):
                make_fixture(prompt, log)


if __name__ == "__main__":
    unittest.main()
