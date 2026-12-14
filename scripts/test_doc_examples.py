"""Checks for scripts/doc_examples.py: the judging logic, without a model."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import doc_examples as de  # noqa: E402


def rec(ok=True, lines=(), data=None, error=None):
    r = {"ok": ok, "lines": list(lines), "data": data}
    if error:
        r["error"] = error
    return json.dumps(r)


class EvaluateTests(unittest.TestCase):
    def test_an_earlier_failed_statement_is_not_hidden_by_later_successes(self):
        out = "\n".join([rec(), rec(ok=False, error="boom"), rec(lines=["p 0.5"])])
        r = de.evaluate({"id": "x", "lql_json": True, "statements": 3}, 0, out)
        self.assertFalse(r["passed"])
        self.assertTrue(any("statement 1 FAILED: boom" in c["what"] for c in r["checks"]))

    def test_a_missing_record_fails(self):
        r = de.evaluate({"id": "x", "lql_json": True, "statements": 3}, 0, rec() + "\n" + rec())
        self.assertFalse(r["passed"])

    def test_nonzero_exit_fails_even_when_every_expectation_holds(self):
        r = de.evaluate({"id": "x", "expect": [{"contains": "ok"}]}, 1, "ok")  # also lacks identity/backend
        self.assertFalse(r["passed"])

    def test_every_expectation_is_reported_not_just_the_first_failure(self):
        ex = {"id": "x", "backend_regex": "b", "model": {"revision": "b", "identity_regex": "(b)"},
              "expect": [{"contains": "a"}, {"contains": "b"}, {"contains": "c"}]}
        r = de.evaluate(ex, 0, "b")
        self.assertEqual([c["ok"] for c in r["checks"]], [True, True, True, False, True, False])

    def test_numeric_path_within_and_outside_tolerance(self):
        out = rec(data={"runs": [{"top": [{"logprob": -0.42}]}]})
        exp = {"statement": 0, "path": "runs.0.top.0.logprob", "value": -0.4202, "tol": 0.001}
        self.assertTrue(de.check_expectation(exp, de.records_of(out), out)[0])
        self.assertFalse(de.check_expectation(dict(exp, tol=0.0001), de.records_of(out), out)[0])

    def test_absent_path_and_absent_regex_fail(self):
        out = rec(lines=["nothing here"], data={})
        recs = de.records_of(out)
        self.assertFalse(de.check_expectation({"statement": 0, "path": "a.b", "value": 1}, recs, out)[0])
        self.assertFalse(de.check_expectation({"statement": 0, "regex": r"p (\d)", "value": 1}, recs, out)[0])

    def test_model_revision_is_checked_against_the_pin(self):
        ex = {"id": "x", "backend_regex": "rev", "model": {"revision": "abc", "identity_regex": r"rev ([a-z]+)"}}
        self.assertTrue(de.evaluate(ex, 0, "rev abc")["passed"])
        self.assertFalse(de.evaluate(ex, 0, "rev abd")["passed"])
        self.assertFalse(de.evaluate(ex, 0, "no revision printed")["passed"])

    def test_regex_string_value_compares_exactly(self):
        exp = {"regex": r'generated: "(.*)"', "value": " red wine white"}
        self.assertTrue(de.check_expectation(exp, [], 'generated: " red wine white"')[0])
        self.assertFalse(de.check_expectation(exp, [], 'generated: " red wine"')[0])


class ProvenanceTests(unittest.TestCase):
    def test_an_undeclared_commit_is_refused_unless_allowed(self):
        v = "larql 0.6.0 (commit undeclared, aarch64-apple-darwin)"
        self.assertIsNotNone(de.binary_problem(v, None, False))
        self.assertIsNone(de.binary_problem(v, None, True))

    def test_the_declared_commit_must_match(self):
        v = "larql 0.6.0 (commit 0123abcd, x86_64-unknown-linux-gnu)"
        self.assertIsNone(de.binary_problem(v, "0123abcd", False))
        self.assertIsNone(de.binary_problem(v, "0123", False))
        self.assertIsNotNone(de.binary_problem(v, "fedc", False))

    def test_an_empty_selection_fails(self):
        self.assertEqual(de.main(["--larql", "/bin/true", "--workdir", "/nonexistent-ok", "--only", "no-such"]), 1)

    def test_a_missing_backend_or_identity_check_fails(self):
        r = de.evaluate({"id": "x", "model": {}}, 0, "")
        self.assertFalse(r["passed"])
        whats = " ".join(c["what"] for c in r["checks"])
        self.assertIn("no backend check declared", whats)
        self.assertIn("no model identity check declared", whats)

    def test_identity_is_read_from_json_records_lines(self):
        out = json.dumps({"ok": True, "lines": ["Using: x/snapshots/abc", "Execution: y"], "data": None})
        ex = {"id": "x", "lql_json": True, "backend_regex": "^Execution: y",
              "model": {"revision": "abc", "identity_regex": r"snapshots/([a-z]+)"}}
        self.assertTrue(de.evaluate(ex, 0, out)["passed"])


class ContainerDigestTests(unittest.TestCase):
    """The pinned container digest must describe what the example produced, not what was there before it ran."""

    def _example(self, tmp, script):
        larql = Path(tmp) / "fake-larql"
        larql.write_text("#!/bin/sh\n" + script + "\necho backend-ok rev abc\n"); larql.chmod(0o755)
        digest = hashlib.sha256(b'{"x": 1}').hexdigest()
        ex = {"id": "enc", "argv": ["{larql}", "encode", "--output", "c.v3"], "backend_regex": "backend-ok",
              "model": {"revision": "abc", "identity_regex": r"rev ([a-z]+)", "container": "c.v3", "container_sha256": digest}}
        return ex, str(larql)

    def test_a_container_written_by_the_run_is_hashed_after_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            ex, larql = self._example(tmp, "mkdir -p c.v3 && printf '{\"x\": 1}' > c.v3/index.json")
            r = de.run_example(ex, larql, Path(tmp))
            self.assertTrue(r["passed"], r["checks"])

    def test_a_container_that_existed_before_the_writer_ran_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "c.v3").mkdir(); (Path(tmp) / "c.v3" / "index.json").write_bytes(b'{"x": 1}')
            ex, larql = self._example(tmp, "true")              # writes nothing; the stale container matches the pin
            r = de.run_example(ex, larql, Path(tmp))
            self.assertFalse(r["passed"])
            self.assertTrue(any("existed before" in c["what"] for c in r["checks"]))

    def test_a_reader_may_use_an_existing_container(self):
        self.assertFalse(de.writes_container(["{larql}", "verify", "c.v3"], "c.v3"))
        self.assertTrue(de.writes_container(["{larql}", "encode", "x", "--output", "c.v3"], "c.v3"))


class ManifestTests(unittest.TestCase):
    def test_manifest_examples_declare_identity_backend_and_expectations(self):
        m = json.loads(de.MANIFEST.read_text())
        ids = [e["id"] for e in m["examples"]]
        self.assertEqual(len(ids), len(set(ids)))
        for e in m["examples"]:
            self.assertIn("revision", e["model"], e["id"])
            self.assertTrue(e.get("backend"), e["id"])
            self.assertTrue(e.get("expect"), e["id"])
            self.assertIn("{larql}", e["argv"], e["id"])
            self.assertTrue(e.get("backend_regex"), e["id"])
            m_ = e["model"]
            self.assertTrue(m_.get("identity_regex") or m_.get("container_sha256") or "{model_path}" in e["argv"],
                            f"{e['id']}: its own model identity check")


if __name__ == "__main__":
    unittest.main()
