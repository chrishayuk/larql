"""Synthetic tests for the C2A/C2B builder and admission extensions (no model, no real capture)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_test3_candidates as v1  # noqa: E402
import gwtemplate_test3_candidates_c2ab as c2ab  # noqa: E402
import gwtemplate_test3_derived_admit_c2ab as adm  # noqa: E402

DEV = [f"C{i:02d}" for i in range(59)]
L, S, H = 3, 3, 8
WIN = [10, 11, 12]
REL, RP = "capital", "currency_code_iso4217"


def synth_windows():
    rng = np.random.default_rng(1)
    return {(rel, "P2", c): rng.standard_normal((L, S, H)).astype("<f4") for c in DEV for rel in v1.RELATIONS}


def write_capture(d: Path, w: dict) -> None:
    runs = {}
    for (rel, ph, c), a in w.items():
        f = f"{rel}-{ph}-{c}.f32"
        (d / f).write_bytes(a.astype("<f4").tobytes())
        runs[f"{rel}|{ph}|{c}"] = {"file": f, "layers": L, "positions": WIN, "hidden": H, "window": WIN,
                                   "vector_sha256": {f"{l}|{WIN[j]}": adm.vsha(a[l, j]) for l in range(L) for j in range(S)}}
    (d / "manifest.json").write_text(json.dumps({"runs": runs}))


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        cls.w = synth_windows()
        write_capture(cls.d, cls.w)
        cls.cap = v1.Capture(cls.w, set())
        cls.fit, cls.val = v1.split(DEV)
        cls.caps = adm.Captures([cls.d])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def builder(self, cls=c2ab.Builder):
        return cls(self.cap, self.fit)

    def store_arm(self, kind, Y, mutate=None):
        """One arm (all layers, all slots) in a plan + index pair for admission."""
        v, rec = self.builder().candidate(kind, Y, REL, "P2")
        if mutate:
            rec = mutate(rec)
        st = v1.Store(H)
        vecs = {f"{l}|{WIN[j]}": st.add(v[l, j], rec, l, j, WIN[j], self.cap, source_slot=j) for l in range(L) for j in range(S)}
        rid = f"{REL}|P2|{Y}"
        plan = {"layers": L, "holdout": [], "runs": {rid: {"window": WIN}},
                "targets": [{"id": f"t|{rid}", "run": rid,
                             "arms": [{"name": f"{kind}-window-L1", "from_layer": 1, "target_span": WIN, "vectors": vecs}]}]}
        return plan, st.index, v


class BuilderTests(Fixture):
    def test_existing_kinds_identical_to_v1(self):
        Y = self.val[0]
        for kind in ("C1", "C1A", "C1B", "C2", "C1E"):
            va, ra = self.builder(v1.Builder).candidate(kind, Y, REL, "P2")
            vb, rb = self.builder().candidate(kind, Y, REL, "P2")
            np.testing.assert_array_equal(va, vb)
            self.assertEqual(v1.recipe_sha(ra), v1.recipe_sha(rb))

    def test_c2a_c2b_formula_matched_halves(self):
        for Y in (self.val[0], self.fit[0], self.fit[-1]):
            ha, hb = v1.halves(self.fit)
            for kind, half in (("C2A", ha), ("C2B", hb)):
                v, rec = self.builder().candidate(kind, Y, REL, "P2")
                m = [c for c in half if c != Y]
                mean = lambda rel: (np.sum([self.w[(rel, "P2", c)].astype(np.float64) for c in sorted(m)], axis=0)  # noqa: E731
                                    / len(m)).astype("<f4").astype(np.float64)
                want = (self.w[(REL, "P2", Y)].astype(np.float64) + (mean(RP) - mean(REL))).astype("<f4")
                np.testing.assert_array_equal(v, want)
                self.assertEqual(rec["members"], m)
                self.assertNotIn(Y, rec["members"])
                plus = {c for role, _, c in rec["inputs"] if role == "plus"}
                minus = {c for role, _, c in rec["inputs"] if role == "minus"}
                self.assertEqual(plus, minus)
                self.assertEqual(rec["formula"], c2ab.FORMULA_VERSION_C2AB)

    def test_c2a_plus_c2b_bracket_c2_when_target_is_validation(self):
        """For a validation Y, C2's mean over F is the size-weighted mix of the half means (sanity, float tolerance)."""
        Y = self.val[0]
        ha, hb = v1.halves(self.fit)
        va, _ = self.builder().candidate("C2A", Y, REL, "P2")
        vb, _ = self.builder().candidate("C2B", Y, REL, "P2")
        vc, _ = self.builder().candidate("C2", Y, REL, "P2")
        mix = (len(ha) * va.astype(np.float64) + len(hb) * vb.astype(np.float64)) / (len(ha) + len(hb))
        np.testing.assert_allclose(mix, vc, atol=1e-5)

    def test_information_rule_still_enforced(self):
        Y = self.val[0]
        b = self.builder()
        b.candidate("C2A", Y, REL, "P2")
        self.assertNotIn((Y, REL, "P2", RP, Y), b.reads)
        self.assertTrue(all(c == Y or c in self.fit for *_, c in b.reads))


class AdmissionTests(Fixture):
    def test_clean_c2a_c2b_admit_and_recompute(self):
        for kind in ("C2A", "C2B"):
            plan, index, _ = self.store_arm(kind, self.val[0])
            self.assertEqual(adm.admit(plan, index, None, self.caps, DEV), [])
            for e in index.values():
                self.assertEqual(adm.vsha(adm.recompute(e["recipe"], self.caps)), e["sha256"])

    def _rejects(self, kind, mutate, needle):
        plan, index, _ = self.store_arm(kind, self.val[0], mutate)
        f = adm.admit(plan, index, None, self.caps, DEV)
        self.assertTrue(any(needle in x for x in f), f[:5])

    def test_rejects_wrong_half(self):
        ha, hb = v1.halves(self.fit)

        def swap(rec):  # C2A recipe built from the B half
            m = sorted(hb)
            return dict(rec, members=m, inputs=[i for i in rec["inputs"] if i[0] == "own"]
                        + [("plus", RP, c) for c in m] + [("minus", REL, c) for c in m])
        self._rejects("C2A", swap, "membership is not its fit half")

    def test_rejects_mixed_halves(self):
        ha, hb = v1.halves(self.fit)

        def mix(rec):  # plus over A, minus over B
            return dict(rec, members=sorted(set(ha) | set(hb)),
                        inputs=[i for i in rec["inputs"] if i[0] == "own"]
                        + [("plus", RP, c) for c in sorted(ha)] + [("minus", REL, c) for c in sorted(hb)])
        self._rejects("C2A", mix, "halves not matched")

    def test_rejects_kind_relabel(self):
        self._rejects("C2B", lambda rec: dict(rec, kind="C2"), "kind C2 != C2B")

    def test_rejects_formula_tag(self):
        self._rejects("C2A", lambda rec: dict(rec, formula="test3-candidates/v1"), "formula tag")

    def test_rejects_target_in_aggregate(self):
        Y = self.val[0]
        ha, _ = v1.halves(self.fit)

        def add_y(rec):
            m = sorted(set(ha) | {Y})
            return dict(rec, members=m, inputs=[i for i in rec["inputs"] if i[0] == "own"]
                        + [("plus", RP, c) for c in m] + [("minus", REL, c) for c in m])
        self._rejects("C2A", add_y, "information rule")

    def test_existing_kinds_route_to_v1(self):
        import gwtemplate_test3_derived_admit as a1
        for kind in ("C1", "C1A", "C2"):
            plan, index, _ = self.store_arm(kind, self.val[0])
            self.assertEqual(adm.admit(plan, index, None, self.caps, DEV), a1.admit(plan, index, None, self.caps, DEV))
            for e in index.values():
                self.assertEqual(adm.vsha(adm.recompute(e["recipe"], self.caps)), adm.vsha(a1.recompute(e["recipe"], self.caps)))

    def test_independent_halves_agree_with_builder(self):
        ha, hb = adm.halves(adm.fit_set(DEV))
        ba, bb = v1.halves(self.fit)
        self.assertEqual((ha, hb), (set(ba), set(bb)))


if __name__ == "__main__":
    unittest.main()
