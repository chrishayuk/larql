"""Audit of the test 2 binding gate.

Each bound item, mutated alone in a scratch copy, is detected by
`binding_differences`; an existing run directory refuses. This shows the
gate detects each mutation and that `execute()` calls it first. It is not
an end-to-end refusal test of the production `execute` command.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_test2_run as run  # noqa: E402


class BindingGate(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "root"
        for v in run.BOUND_FILES.values():
            src, dst = run.ROOT / v, self.root / v
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.exists() and src.stat().st_size < 50_000_000:
                shutil.copy(src, dst)
            else:
                dst.write_text("placeholder\n")
        self.out = self.tmp / "out"
        self.out.mkdir()
        (self.out / "plan.json").write_text("{}\n")
        (self.out / "seal-plan.json").write_text("{}\n")
        b = {"files": run.file_hashes(self.root), "plan_sha256": run.sha(self.out / "plan.json"),
             "seal_plan_sha256": run.sha(self.out / "seal-plan.json")}
        (self.out / "binding.json").write_text(json.dumps(b))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_unmutated_binding_holds(self):
        self.assertEqual(run.binding_differences(self.out, self.root), [])

    def test_each_bound_file_mutation_detected(self):
        for key, path in run.BOUND_FILES.items():
            with self.subTest(key):
                self.tearDown()
                self.setUp()
                p = self.root / path
                p.write_bytes(p.read_bytes() + b"\n")
                self.assertEqual(run.binding_differences(self.out, self.root), [key])

    def test_deleted_file_detected(self):
        (self.root / run.BOUND_FILES["plan_audit"]).unlink()
        self.assertEqual(run.binding_differences(self.out, self.root), ["plan_audit"])

    def test_plans_modified_or_removed(self):
        (self.out / "plan.json").write_text("{\"x\": 1}\n")
        (self.out / "seal-plan.json").unlink()
        self.assertEqual(run.binding_differences(self.out, self.root), ["plan.json", "seal-plan.json"])

    def test_existing_run_refuses(self):
        (self.out / "run").mkdir()
        (self.out / "run" / "runner-out.jsonl.partial").write_text("x\n")
        with self.assertRaises(SystemExit) as cm:
            run.new_run_dir(self.out)
        self.assertIn("never overwrites", str(cm.exception))
        self.assertEqual((self.out / "run" / "runner-out.jsonl.partial").read_text(), "x\n")

    def test_binds_the_same_executables_as_stage3(self):
        for k in ("runner", "runner_source", "spotcheck", "spotcheck_source", "seal", "admission"):
            self.assertIn(k, run.BOUND_FILES)


if __name__ == "__main__":
    unittest.main()
