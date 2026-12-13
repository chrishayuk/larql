"""Checks for scripts/doc_examples.py: the judging logic, without a model."""
import json
import sys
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
        r = de.evaluate({"id": "x", "expect": [{"contains": "ok"}]}, 1, "ok")
        self.assertFalse(r["passed"])

    def test_every_expectation_is_reported_not_just_the_first_failure(self):
        ex = {"id": "x", "expect": [{"contains": "a"}, {"contains": "b"}, {"contains": "c"}]}
        r = de.evaluate(ex, 0, "b")
        self.assertEqual([c["ok"] for c in r["checks"]], [True, False, True, False])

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
        ex = {"id": "x", "model": {"revision": "abc", "identity_regex": r"rev ([a-z]+)"}}
        self.assertTrue(de.evaluate(ex, 0, "rev abc")["passed"])
        self.assertFalse(de.evaluate(ex, 0, "rev abd")["passed"])
        self.assertFalse(de.evaluate(ex, 0, "no revision printed")["passed"])

    def test_regex_string_value_compares_exactly(self):
        exp = {"regex": r'generated: "(.*)"', "value": " red wine white"}
        self.assertTrue(de.check_expectation(exp, [], 'generated: " red wine white"')[0])
        self.assertFalse(de.check_expectation(exp, [], 'generated: " red wine"')[0])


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


if __name__ == "__main__":
    unittest.main()
