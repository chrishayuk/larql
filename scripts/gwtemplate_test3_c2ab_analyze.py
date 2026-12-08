"""Test 3 amendment C2AB-1: analysis (the frozen Stage 2 B2 estimand, applied to C2A/C2B).

The executable form of `docs/gw-template-factorial-test3-c2ab-amendment.md` §4–§5. It
runs no model. It reuses the Stage 2 analysis module unchanged for:
- `Classes`;
- `lp`;
- `_clusters`;
- `boot_mean`;
- the constants.

    gwtemplate_test3_c2ab_analyze.py crosscheck REPORT.json
        Applies `b2_cells` to Stage 2's own C1A/C1B arms at L1 and requires every
        M, d_A and d_B to equal Stage 2's report exactly, missing cells included.
    gwtemplate_test3_c2ab_analyze.py analyze C2AB_DIR REPORT.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test3_stage2_analyze as s2  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
STAGE2 = GF / "test3-stage2-02"
LAYER = 1
PHRASINGS = (s2.POOLED, "P2", "P3")


def b2_cells(targets: list[dict], rows: list[dict], cl: "s2.Classes", fit: set[str], kinds: tuple[str, str]) -> list[dict]:
    """Per cell at L1: the Stage 2 §5 estimand with arms kinds[0] (A half) and kinds[1] (B half).

    The arithmetic order is Stage 2's: per-class differences are summed in
    sorted class order and then divided.
    """
    if [r["id"] for r in rows] != [t["id"] for t in targets]:
        raise ValueError("records do not follow the plan")
    ka, kb = (f"{k}-window-L{LAYER}" for k in kinds)
    out = []
    for t, row in zip(targets, rows):
        rel, ph, Y = t["run"].split("|")
        rp = s2.other(rel)
        rY, rpY = cl.t(rel, ph, Y), cl.t(rp, ph, Y)
        ro_a, ro_b = row["arms"][ka]["readout"], row["arms"][kb]["readout"]
        fa, fb = t["halves"]
        ta = {cl.t(rp, ph, z) for z in fa if z != Y}
        tb = {cl.t(rp, ph, z) for z in fb if z != Y}
        A = sorted(ta - tb - {rY, rpY})
        B = sorted(tb - ta - {rY, rpY})
        rec = {"target": Y, "relation": rel, "phrasing": ph, "layer": LAYER,
               "population": "fit" if Y in fit else "validation", "n_A": len(A), "n_B": len(B), "M": None}
        if A and B:
            dA = sum(s2.lp(ro_a, cl.pos, c) - s2.lp(ro_b, cl.pos, c) for c in A) / len(A)
            dB = sum(s2.lp(ro_b, cl.pos, c) - s2.lp(ro_a, cl.pos, c) for c in B) / len(B)
            rec.update(dA=dA, dB=dB, M=(dA + dB) / 2)
        out.append(rec)
    return out


def summarise(b2: list[dict]) -> dict:
    """Fixed draw order (§4): relation, then phrasing (P2+P3, P2, P3), then population (validation, fit); M, d_A, d_B."""
    rng = np.random.default_rng(s2.SEED)
    g = {}
    for rel in s2.RELATIONS:
        for ph in PHRASINGS:
            for pop in ("validation", "fit"):
                B = [b for b in b2 if b["relation"] == rel and b["population"] == pop and (ph == s2.POOLED or b["phrasing"] == ph)]
                g[f"C2|{rel}|{ph}|L{LAYER}|{pop}"] = {
                    "b2_M": s2.boot_mean(s2._clusters(B, lambda b: b["M"]), rng),
                    "b2_dA": s2.boot_mean(s2._clusters(B, lambda b: b.get("dA")), rng),
                    "b2_dB": s2.boot_mean(s2._clusters(B, lambda b: b.get("dB")), rng),
                    "b2_cells": len(B), "b2_cells_missing": sum(b["M"] is None for b in B)}
    return g


def verdicts(groups: dict, stage2_gates: dict) -> dict:
    """§5: the amendment can only complete C2's missing B2; every other Stage 2 verdict is carried unchanged."""
    out = {}
    for rel in s2.RELATIONS:
        s2v = stage2_gates[f"C2|{rel}"]["verdict"]
        ci = groups[f"C2|{rel}|{s2.POOLED}|L{LAYER}|validation"]["b2_M"]["ci95"]
        b2_pass = ci is not None and -s2.GATE_B2 <= ci[0] and ci[1] <= s2.GATE_B2
        if s2v == "incomplete: B2 not measured":
            final = "pass" if b2_pass else "axis B fail: b2_pass"
        else:
            final = s2v
        out[f"C2|{rel}"] = {"stage2_verdict": s2v, "b2_M": groups[f"C2|{rel}|{s2.POOLED}|L{LAYER}|validation"]["b2_M"]["mean"],
                            "b2_ci95": ci, "b2_pass": b2_pass, "final_verdict": final,
                            "changed_by_amendment": final != s2v}
    return out


def _load(d: Path, binding: dict):
    targets, rows = [], []
    for s in binding["shards"]:
        plan = json.loads((d / s["plan"]).read_text())
        targets += plan["targets"]
        rows += [json.loads(x) for x in (d / s["output"]).read_text().splitlines() if x.strip()]
        cands = next(iter(plan["candidate_sets"].values()))
    return targets, rows, cands


def _classes(binding: dict, cands):
    bplan = json.loads((ROOT / "output/gw-template-factorial/baseline-01/plan.json").read_text())
    return s2.Classes(bplan, binding["population"]["development"], cands)


def crosscheck(out: Path) -> int:
    b = json.loads((STAGE2 / "binding.json").read_text())
    targets, rows, cands = _load(STAGE2, b)
    cl = _classes(b, cands)
    mine = b2_cells(targets, rows, cl, set(b["population"]["fit"]), ("C1A", "C1B"))
    rep = json.loads((STAGE2 / "report.json").read_text())
    theirs = [c for c in rep["b2_cells"] if c["layer"] == LAYER]
    key = lambda c: (c["relation"], c["phrasing"], c["target"])  # noqa: E731
    tm, tt = {key(c): c for c in mine}, {key(c): c for c in theirs}
    diffs = [k for k in tt if k not in tm or any(tm[k].get(f) != tt[k].get(f) for f in ("M", "dA", "dB", "n_A", "n_B", "population"))]
    res = {"schema": "larql.gwtemplate.test3-c2ab-crosscheck.v1", "cells_stage2": len(theirs), "cells_mine": len(mine),
           "missing_stage2": sum(c["M"] is None for c in theirs), "exact_mismatches": len(diffs), "examples": diffs[:10],
           "status": "pass" if len(mine) == len(theirs) == 236 and not diffs else "FAILED"}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(res["status"], res["cells_mine"], res["exact_mismatches"])
    return 0 if res["status"] == "pass" else 1


def analyze(d: Path, out: Path) -> int:
    b = json.loads((d / "binding.json").read_text())
    targets, rows, cands = _load(d, b)
    cl = _classes(b, cands)
    cells = b2_cells(targets, rows, cl, set(b["population"]["fit"]), ("C2A", "C2B"))
    groups = summarise(cells)
    s2rep = json.loads((STAGE2 / "report.json").read_text())
    v = verdicts(groups, s2rep["gates"])
    desc = {}  # descriptive point shares (no bootstrap draws)
    for rel in s2.RELATIONS:
        for pop in ("validation", "fit"):
            for kind in ("C2", "C2A", "C2B"):
                T = [(t, r) for t, r in zip(targets, rows) if t["relation"] == rel and t["population"] == pop]
                rp = s2.other(rel)
                sw = [r["arms"][f"{kind}-window-L1"]["readout"]["next"] == cl.t(rp, t["phrasing"], t["country"]) for t, r in T]
                ms = [s2.lp(r["arms"][f"{kind}-window-L1"]["readout"], cl.pos, cl.t(rp, t["phrasing"], t["country"]))
                      - s2.lp(r["arms"][f"{kind}-window-L1"]["readout"], cl.pos, cl.t(rel, t["phrasing"], t["country"])) for t, r in T]
                desc[f"{kind}|{rel}|{pop}"] = {"n": len(T), "switch_share": sum(sw) / len(sw), "m_switch_mean": sum(ms) / len(ms)}
    rep = {"schema": "larql.gwtemplate.test3-c2ab-report.v1",
           "status": "amendment C2AB-1: completes C2's B2 only; Stage 2 switching, B3 and thresholds unchanged",
           "constants": {"bootstrap": s2.BOOT, "seed": s2.SEED, "gate_b2": s2.GATE_B2, "layer": LAYER},
           "verdicts": v, "groups": groups, "descriptive": desc, "b2_cells": cells,
           "limits": "All-layer residual replacement at L1; B2 measures a membership preference and cancels uniform "
                     "shifts between half means; not an executable operator; development population only."}
    out.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps(v, indent=1))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["crosscheck"] and len(a) == 2:
        sys.exit(crosscheck(Path(a[1])))
    if a[:1] == ["analyze"] and len(a) == 3:
        sys.exit(analyze(Path(a[1]), Path(a[2])))
    print(__doc__, file=sys.stderr)
    sys.exit(2)
