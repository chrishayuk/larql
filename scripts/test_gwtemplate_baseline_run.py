"""Audit of the binding gate: each bound item, mutated after binding and
before inference, makes `execute` refuse. An existing run directory, whether
complete or partial, also refuses.

The real bound files are never touched. Each case copies them into a scratch
root, binds there, mutates one item, and checks the gate. The qualification
record may not exist yet; a placeholder stands in, because the gate's
mechanism, not the record's content, is under test.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_baseline_run as run  # noqa: E402

MUTATIONS = {
    "analysis": ("analysis", lambda p: p.write_text(p.read_text() + "\nGAP_NATS = 0.5\n")),
    "cohort implementation": ("cohort_rule", lambda p: p.write_text(p.read_text().replace(
        "MIN_COUNTRIES = 60", "MIN_COUNTRIES = 50"))),
    "qualification record": ("qualification_record", lambda p: p.write_text(p.read_text() + " ")),
    "executable replaced": ("executable", lambda p: p.write_bytes(p.read_bytes()[:-1] + bytes([p.read_bytes()[-1] ^ 0xFF]))),
    "design r4": ("design_r4", lambda p: p.write_text(p.read_text() + "\nedited\n")),
    "analysis tests": ("analysis_tests", lambda p: p.write_text(p.read_text() + "\n")),
    "cohort tests": ("cohort_tests", lambda p: p.write_text(p.read_text() + "\n")),
    "plan builder": ("plan_builder", lambda p: p.write_text(p.read_text() + "\n")),
    "orchestrator": ("orchestrator", lambda p: p.write_text(p.read_text() + "\n")),
    "executable source": ("executable_source", lambda p: p.write_text(p.read_text() + "\n")),
    "analysis deleted": ("analysis", lambda p: p.unlink()),
}


class BindingGate(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = self.tmp / "root"
        for v in run.BOUND_FILES.values():
            src, dst = run.ROOT / v, self.root / v
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.exists():
                shutil.copy(src, dst)
            else:
                dst.write_text('{"status": "placeholder"}\n')
        self.out = self.tmp / "out"
        self.out.mkdir()
        (self.out / "plan.json").write_text('{"cells": []}\n')
        b = {"files": run.file_hashes(self.root), "plan_sha256": run.sha(self.out / "plan.json")}
        (self.out / "binding.json").write_text(json.dumps(b))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_unmutated_binding_holds(self):
        self.assertEqual(run.binding_differences(self.out, self.root), [])

    def test_each_mutation_refuses_alone(self):
        for name, (key, mutate) in MUTATIONS.items():
            with self.subTest(name):
                self.tearDown()
                self.setUp()
                mutate(self.root / run.BOUND_FILES[key])
                self.assertEqual(run.binding_differences(self.out, self.root), [key])

    def test_population_plan_modified(self):
        p = self.out / "plan.json"
        p.write_text(p.read_text().replace("[]", "[1]"))
        self.assertEqual(run.binding_differences(self.out, self.root), ["plan"])

    def test_population_plan_removed(self):
        (self.out / "plan.json").unlink()
        self.assertEqual(run.binding_differences(self.out, self.root), ["plan"])

    def test_existing_run_refuses(self):
        for planted in (None, "baseline-out.jsonl.partial", "baseline-out.jsonl"):
            with self.subTest(planted):
                d = self.out / "run"
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir()
                if planted:
                    (d / planted).write_text("x\n")
                with self.assertRaises(SystemExit) as cm:
                    run.new_run_dir(self.out)
                self.assertIn("never overwrites", str(cm.exception))
                if planted:
                    self.assertEqual((d / planted).read_text(), "x\n")

    def test_fresh_run_dir_created(self):
        self.assertTrue(run.new_run_dir(self.out).is_dir())


if __name__ == "__main__":
    unittest.main()
