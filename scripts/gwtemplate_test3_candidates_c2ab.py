"""GW-TEMPLATE-FACTORIAL Test 3 C2A/C2B amendment: candidate builder extension.

The qualified v1 builder (`gwtemplate_test3_candidates.py`) is hash-bound in
the Stage 2 binding, so it is NOT edited. This module subclasses its
`Builder` and adds exactly two kinds. Every existing kind (ID, S, C0, E0, C1,
C1A, C1B, C2, C1E) is delegated unchanged to v1, so its vectors and recipes
are v1's. Requalification checks this bit-exactly against the Stage 2 stores.

**The new kinds** (`docs/gw-template-factorial-test3-c2ab-amendment.md` §2):
- C2A = h(Y, r, p) + mean_{F_A∖Y} h(e, r', p) − mean_{F_A∖Y} h(e, r, p)
- C2B = the same with F_B.

F_A and F_B are v1's salted fit halves. Both the plus and minus terms use the
**same** half. The numerics are those of v1's C2: the own term in float64,
plus (f32 mean_plus − f32 mean_minus) in float64, cast to f32 once. All reads
go through v1's information-rule accessor.
"""
from __future__ import annotations

import numpy as np

import gwtemplate_test3_candidates as v1

FORMULA_VERSION_C2AB = "test3-candidates-c2ab/v1"
NEW_KINDS = ("C2A", "C2B")


class Builder(v1.Builder):
    def candidate(self, kind: str, Y: str, r: str, ph: str):
        if kind not in NEW_KINDS:
            return super().candidate(kind, Y, r, ph)
        rp = v1.other(r)
        a, b = v1.halves(self.fit)
        members = [c for c in (a if kind == "C2A" else b) if c != Y]
        own = self._cand_read(Y, r, ph, r, Y).astype(np.float64)
        d = self._mean(Y, r, ph, rp, members).astype(np.float64) - self._mean(Y, r, ph, r, members).astype(np.float64)
        v = (own + d).astype("<f4")
        spec = [("own", r, Y)] + [("plus", rp, c) for c in members] + [("minus", r, c) for c in members]
        return v, {"kind": kind, "target": Y, "relation": r, "phrasing": ph, "members": members,
                   "formula": FORMULA_VERSION_C2AB, "inputs": spec}
