"""Test 3 C2A/C2B amendment: independent admission extension.

This module shares no code with either builder (v1 or the C2A/C2B extension).
It wraps the qualified v1 admission checker (`gwtemplate_test3_derived_admit.py`),
which stays unedited because it is hash-bound in the Stage 2 binding.

**For the existing kinds,** every check and recompute is v1's, unchanged.

**For C2A and C2B,** it runs:
1. v1's C2 checks on the recipe (roles own/plus/minus, relations, phrasing,
   layer, slot, input hashes against the capture manifest, holdout, target
   not in its aggregate, non-fit member, members = inputs);
2. then the amendment's own rules:
   - the recipe kind matches the arm;
   - the formula tag;
   - the plus members and minus members are the same set;
   - that set is exactly the declared fit half minus Y. The half is
     re-derived here from the salt, independently of the builder.

Recompute uses v1's documented C2 formula, which is generic over the plus and
minus inputs.
"""
from __future__ import annotations

import hashlib

import gwtemplate_test3_derived_admit as v1

HALF_SALT = "gw-template-factorial/test3-fit-halves/v1|"
FORMULA_C2AB = "test3-candidates-c2ab/v1"
NEW_KINDS = ("C2A", "C2B")

# Re-exported so callers depend on one module.
Captures, fit_set, rsha, vsha = v1.Captures, v1.fit_set, v1.rsha, v1.vsha


def halves(fit: set[str]) -> tuple[set[str], set[str]]:
    o = sorted(fit, key=lambda c: hashlib.sha256((HALF_SALT + c).encode()).hexdigest())
    n = len(o) // 2
    return set(o[:n]), set(o[n:])


def check_recipe(rec: dict, l: int, p: int, run_id: str, window: list[int], kind: str, caps,
                 fit: set[str] | None, holdout: set[str]) -> list[str]:
    if kind not in NEW_KINDS:
        return v1.check_recipe(rec, l, p, run_id, window, kind, caps, fit, holdout)
    f = []
    if rec.get("kind") != kind:
        f.append(f"kind {rec.get('kind')} != {kind}")
    if rec.get("formula") != FORMULA_C2AB:
        f.append("formula tag")
    f += v1.check_recipe(dict(rec, kind="C2"), l, p, run_id, window, "C2", caps, fit, holdout)
    Y = run_id.split("|")[2]
    plus = {i[3] for i in rec.get("inputs", []) if i[0] == "plus"}
    minus = {i[3] for i in rec.get("inputs", []) if i[0] == "minus"}
    own = [i for i in rec.get("inputs", []) if i[0] == "own"]
    if len(own) != 1:
        f.append("own term count")
    if plus != minus:
        f.append("plus and minus members differ (halves not matched)")
    if fit is None:
        f.append("C2A/C2B need the development population to check halves")
    else:
        ha, hb = halves(fit)
        want = (ha if kind == "C2A" else hb) - {Y}
        if plus != want or minus != want:
            f.append(f"{kind} membership is not its fit half minus target")
    return f


def admit(plan: dict, index: dict, rows: list[dict] | None, caps, dev: list[str] | None) -> list[str]:
    """v1.admit's coverage, recipe-hash and output checks, with C2A/C2B routed through check_recipe above."""
    fails = []
    fit = fit_set(dev) if dev else None
    holdout = set(plan["holdout"])
    out = {r["id"]: r for r in rows} if rows is not None else None
    for t in plan["targets"]:
        run = plan["runs"][t["run"]]
        for a in t["arms"]:
            kind = a["name"].split("-")[0]
            want = {f"{l}|{p}" for l in range(a["from_layer"] - 1, plan["layers"]) for p in a["target_span"]}
            if set(a["vectors"]) != want:
                fails.append(f"{t['id']} {a['name']}: coverage")
            for key, vid in a["vectors"].items():
                l, p = map(int, key.split("|"))
                e = index.get(vid)
                if e is None:
                    fails.append(f"{t['id']} {a['name']} {key}: unknown vector")
                    continue
                if rsha(e["recipe"]) != e["recipe_sha256"]:
                    fails.append(f"{t['id']} {a['name']} {key}: recipe hash")
                for x in check_recipe(e["recipe"], l, p, t["run"], run["window"], kind, caps, fit, holdout):
                    fails.append(f"{t['id']} {a['name']} {key}: {x}")
                if out is not None:
                    rec = out[t["id"]]["arms"][a["name"]]
                    if rec["vectors"].get(key) != e["sha256"]:
                        fails.append(f"{t['id']} {a['name']} {key}: output vector hash")
                    if e["recipe_sha256"] not in rec["recipes"]:
                        fails.append(f"{t['id']} {a['name']} {key}: recipe not recorded")
            if out is not None and a.get("identity") and not out[t["id"]]["arms"][a["name"]].get("identity_bit_exact"):
                fails.append(f"{t['id']} {a['name']}: identity not bit-exact")
    return fails


def recompute(rec: dict, caps):
    if rec["kind"] in NEW_KINDS:
        return v1.recompute(dict(rec, kind="C2"), caps)
    return v1.recompute(rec, caps)
