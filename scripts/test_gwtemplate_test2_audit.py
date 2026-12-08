"""Adversarial tests of the test 2 plan audit (model-free).

The real plan is built, then each attack is applied to a copy. Span IDs are
kept consistent with the runs wherever the attack allows, so the runner's
own token-ID check cannot catch it and the audit must.
"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_test2_audit as au  # noqa: E402
import gwtemplate_test2_plan as tp  # noqa: E402


def target(plan, rel):
    return next(t for t in plan["targets"] if t["relation"] == rel)


def arm(t, name):
    return next(a for a in t["arms"] if a["name"] == name)


def respan(plan, a, t, src=None, tgt=None):
    if src is not None:
        a["source_span"] = src
        a["source_span_ids"] = [plan["runs"][a["donor_run"]]["tokens"][i] for i in src]
    if tgt is not None:
        a["target_span"] = tgt
        a["target_span_ids"] = [plan["runs"][t["run"]]["tokens"][i] for i in tgt]


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, _, _ = tp.build()
        cls.ref = au.Ref()

    def attack(self, f, want):
        p = copy.deepcopy(self.plan)
        f(p)
        fails = au.audit(p, self.ref)
        self.assertTrue(any(want in x for x in fails), f"{want!r} not in {fails[:5]}")

    def test_real_plan_passes(self):
        self.assertEqual(au.audit(self.plan, self.ref), [])

    def test_wrong_donor_relation(self):
        def f(p):
            t = target(p, "capital")
            a = arm(t, "D1-window-L16")
            a["donor_run"] = a["donor_run"].replace("currency_code_iso4217", "capital")
            respan(p, a, t, src=a["target_span"])
        self.attack(f, "wrong donor relation")

    def test_S_donor_from_same_relation(self):
        def f(p):
            t = target(p, "currency_code_iso4217")
            a = arm(t, "S-word-L1")
            a["donor_run"] = t["run"]
        self.attack(f, "wrong donor relation")

    def test_wrong_donor_entity(self):
        def f(p):
            t = target(p, "capital")
            a = arm(t, "E1-window-L1")
            a["donor_run"] = a["donor_run"].rsplit("|", 1)[0] + "|" + t["donors"][1]
        self.attack(f, "wrong donor relation or entity")

    def test_wrong_source_position(self):
        def f(p):
            t = target(p, "capital")
            a = arm(t, "D2-window-L16")
            respan(p, a, t, src=[s - 1 for s in a["source_span"]])
        self.attack(f, "window does not end one position before the readout")

    def test_wrong_target_position(self):
        def f(p):
            t = target(p, "currency_code_iso4217")
            a = arm(t, "S-window-L16")
            respan(p, a, t, tgt=[s - 1 for s in a["target_span"]])
        self.attack(f, "window does not end one position before the readout")

    def test_word_map_off_word(self):
        def f(p):
            t = target(p, "capital")
            a = arm(t, "D1-word-L1")
            respan(p, a, t, tgt=[a["target_span"][0] - 1])
        self.attack(f, "not exactly the relation word")

    def test_missing_relation_bearing_tokens(self):
        def f(p):
            t = target(p, "currency_code_iso4217")
            a = arm(t, "D1-window-L16")
            respan(p, a, t, src=a["source_span"][1:], tgt=a["target_span"][1:])
        self.attack(f, "target window misses relation-bearing positions")

    def test_missing_relation_bearing_in_source(self):
        def f(p):
            t = target(p, "capital")
            a = arm(t, "S-window-L1")
            respan(p, a, t, src=a["source_span"][1:], tgt=a["target_span"][1:])
        self.attack(f, "source window misses relation-bearing positions")

    def test_readout_replacement(self):
        def f(p):
            t = target(p, "capital")
            a = arm(t, "D1-window-L16")
            respan(p, a, t, src=a["source_span"] + [a["source_span"][-1] + 1],
                   tgt=a["target_span"] + [a["target_span"][-1] + 1])
        self.attack(f, "includes the readout")

    def test_wrong_layer(self):
        def f(p):
            arm(target(p, "capital"), "D1-word-L16")["from_layer"] = 12
        self.attack(f, "start layer 12 is not 16")

    def test_wrong_mode(self):
        def f(p):
            arm(target(p, "capital"), "E2-word-L16")["mode"] = "norm_match"
        self.attack(f, "mode is not replace")

    def test_extra_arm(self):
        def f(p):
            t = target(p, "capital")
            t["arms"].append(copy.deepcopy(arm(t, "D1-word-L16")) | {"name": "D3-word-L16"})
        self.attack(f, "arm names differ")

    def test_dropped_arm_accounting(self):
        def f(p):
            t = target(p, "capital")
            t["arms"] = [a for a in t["arms"] if a["name"] != "E2-word-L1"]
        self.attack(f, "accounting")

    def test_dropped_cell(self):
        self.attack(lambda p: p["targets"].pop(), "accounting")

    def test_holdout_run(self):
        def f(p):
            h = sorted(self.ref.holdout)[0]
            cid = f"capital|P2|{h}"
            p["runs"][cid] = {"tokens": self.ref.cells[cid]["token_ids"], "text": self.ref.cells[cid]["text"]}
        self.attack(f, "holdout country")

    def test_p1_run(self):
        def f(p):
            cid = "capital|P1|FR"
            p["runs"][cid] = {"tokens": self.ref.cells[cid]["token_ids"], "text": self.ref.cells[cid]["text"]}
        self.attack(f, "out of scope")

    def test_wrong_declared_donors(self):
        def f(p):
            t = target(p, "capital")
            t["donors"] = list(reversed(t["donors"]))
        self.attack(f, "are not the rule's")

    def test_union_candidates_missing(self):
        def f(p):
            k = next(iter(p["candidate_sets"]))
            iso = set(self.ref.cands["currency_code_iso4217"])
            p["candidate_sets"][k] = [c for c in p["candidate_sets"][k] if c not in iso]
        self.attack(f, "union candidates miss")


if __name__ == "__main__":
    unittest.main()
