"""GW-TEMPLATE-FACTORIAL test 1 analysis (written before any test 1
execution; exploratory, no pass threshold).

Inputs:

- the test 1 plan;
- the admitted runner records;
- the baseline plan (for accepted first-token sets);
- the baseline records (for the donor's natural readout in the target
  phrasing).

**Per arm, with target Y in Pj, donor X and lp = logit − log_normaliser:**

- **redirect:** the greedy token is in X's accepted first-token set;
- **retain:** the greedy token is in Y's accepted set;
- **donor_gain:** max lp over X's accepted set (arm) − the same (Y's natural
  run);
- **target_loss:** max lp over Y's accepted set (natural) − the same (arm);
- **kl_to_intended:** KL(q ‖ p) over the relation's candidate set, each
  renormalised within the set.
  - p is the arm's distribution.
  - q is the intended entity's natural distribution **in the target
    phrasing Pj**: X's for x and nm arms, Y's for self arms.

**Reports per relation:**

- **matrix:** redirect rate R(i→j) of `x` arms (donor phrasing i → target
  phrasing j), with a 95% cluster bootstrap over target countries (10,000
  resamples, seed 20261116). The diagonal is the same-template control;
- **asymmetry:** R(i→j) − R(j→i), paired on the same (Y, X) pair, for each
  i < j;
- **cross_minus_diagonal:** R(i→j) − R(j→j), paired on (Y, X);
- **primary:** the P2↔P3 contrast (owner, d2). R(P2→P3), R(P3→P2), both
  diagonals, the asymmetry and both cross−diagonal differences;
- **same_entity:** for `self` arms, the retention rate and mean KL per
  (i→j). This is the template mismatch with no entity change;
- **magnitude:** for i ≠ j, `nm` − `x` redirect, paired;
- medians of donor_gain and target_loss, and mean kl_to_intended, per
  matrix cell.

P1-related cells are reported with the caveat (d2) that relation-before-
subject ordering and absolute position confound them.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

PH = ("P1", "P2", "P3")
BOOT = 10_000
SEED = 20261116


def lp_best(readout: dict, cands: list[int], acc: set[int]) -> float:
    vals = [v for t, v in zip(cands, readout["candidate_logits"]) if t in acc]
    if not vals:
        raise ValueError("no accepted token in the candidate set")
    return max(vals) - readout["log_normalizer"]


def cand_dist(readout: dict) -> list[float]:
    xs = readout["candidate_logits"]
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [x / s for x in e]


def kl(q: list[float], p: list[float]) -> float:
    return sum(a * (math.log(a) - math.log(b)) for a, b in zip(q, p) if a > 0)


def arm_measures(readout, natural, intended_natural, cands, acc_x, acc_y) -> dict:
    nxt = readout["next"]
    return {"redirect": nxt in acc_x, "retain": nxt in acc_y,
            "donor_gain": lp_best(readout, cands, acc_x) - lp_best(natural, cands, acc_x),
            "target_loss": lp_best(natural, cands, acc_y) - lp_best(readout, cands, acc_y),
            "kl_to_intended": kl(cand_dist(intended_natural), cand_dist(readout))}


def per_arm(plan: dict, rows: list[dict], bplan: dict, brec: dict) -> list[dict]:
    if [r["id"] for r in rows] != [t["id"] for t in plan["targets"]]:
        raise ValueError("records do not follow the plan")
    acc = {c["id"]: set(c["accepted_first_tokens"]) for c in bplan["cells"]}
    out = []
    for t, r in zip(plan["targets"], rows):
        rel, pj, y = t["relation"], t["phrasing"], t["country"]
        cands = plan["candidate_sets"][t["candidate_set"]]
        nat = r["natural"]["readout"]
        for a in t["arms"]:
            name = a["name"]
            if name == "identity":
                continue
            kind, pi = name.split("-")
            if kind == "self":
                x = y
            else:
                x = t["donors"][int(kind[-1]) - 1]
            m = arm_measures(r["arms"][name]["readout"], nat, brec[f"{rel}|{pj}|{x}"], cands,
                             acc[f"{rel}|{pj}|{x}"], acc[f"{rel}|{pj}|{y}"])
            out.append({"relation": rel, "target": y, "donor": x, "kind": kind.rstrip("12"),
                        "donor_index": kind[-1] if kind != "self" else None,
                        "from": pi, "to": pj, **m})
    return out


def _boot(units: dict, stat, rng) -> tuple[float, float]:
    keys = sorted(units)
    vals = []
    for _ in range(BOOT):
        sample = [units[keys[rng.randrange(len(keys))]] for _ in keys]
        flat = [v for u in sample for v in u]
        if flat:
            vals.append(stat(flat))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return float("nan") if not n else (s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)


def summarise(arms: list[dict]) -> dict:
    rng = random.Random(SEED)
    rep = {}
    for rel in sorted({a["relation"] for a in arms}):
        A = [a for a in arms if a["relation"] == rel]
        x = {}
        for a in A:
            if a["kind"] == "x":
                x[(a["target"], a["donor_index"], a["from"], a["to"])] = a

        def cell(i, j, key="redirect", kind="x"):
            us = {}
            for a in A:
                if a["kind"] == kind and a["from"] == i and a["to"] == j:
                    us.setdefault(a["target"], []).append(float(a[key]))
            return us

        def paired(f):
            us = {}
            for (y, d, i, j), a in x.items():
                v = f(y, d, i, j, a)
                if v is not None:
                    us.setdefault(y, []).append(v)
            return us

        matrix = {}
        for i in PH:
            for j in PH:
                us = cell(i, j)
                flat = [v for u in us.values() for v in u]
                lo, hi = _boot(us, _mean, rng)
                xa = [a for a in A if a["kind"] == "x" and a["from"] == i and a["to"] == j]
                matrix[f"{i}->{j}"] = {"n": len(flat), "redirect": _mean(flat), "ci95": [lo, hi],
                                       "retain": _mean([float(a["retain"]) for a in xa]),
                                       "donor_gain_median": _median([a["donor_gain"] for a in xa]),
                                       "target_loss_median": _median([a["target_loss"] for a in xa]),
                                       "kl_to_intended_mean": _mean([a["kl_to_intended"] for a in xa])}

        def diff_report(us):
            flat = [v for u in us.values() for v in u]
            lo, hi = _boot(us, _mean, rng)
            return {"n": len(flat), "mean": _mean(flat), "ci95": [lo, hi]}

        asym = {}
        for a_, b_ in (("P1", "P2"), ("P1", "P3"), ("P2", "P3")):
            asym[f"{a_}->{b_} minus {b_}->{a_}"] = diff_report(paired(
                lambda y, d, i, j, a: float(a["redirect"]) - float(x[(y, d, j, i)]["redirect"])
                if (i, j) == (a_, b_) and (y, d, j, i) in x else None))
        cmd = {}
        for i in PH:
            for j in PH:
                if i != j:
                    cmd[f"{i}->{j} minus {j}->{j}"] = diff_report(paired(
                        lambda y, d, i2, j2, a, i=i, j=j: float(a["redirect"]) - float(x[(y, d, j, j)]["redirect"])
                        if (i2, j2) == (i, j) and (y, d, j, j) in x else None))
        same = {}
        for i in PH:
            for j in PH:
                if i != j:
                    sa = [a for a in A if a["kind"] == "self" and a["from"] == i and a["to"] == j]
                    same[f"{i}->{j}"] = {"n": len(sa), "retain": _mean([float(a["retain"]) for a in sa]),
                                         "kl_to_own_natural_mean": _mean([a["kl_to_intended"] for a in sa])}
        mag = {}
        nm = {(a["target"], a["donor_index"], a["from"], a["to"]): a for a in A if a["kind"] == "nm"}
        for i in PH:
            for j in PH:
                if i != j:
                    us = {}
                    for k, a in nm.items():
                        if (k[2], k[3]) == (i, j) and k in x:
                            us.setdefault(k[0], []).append(float(a["redirect"]) - float(x[k]["redirect"]))
                    mag[f"{i}->{j} nm minus x"] = diff_report(us)
        rep[rel] = {
            "matrix_redirect": matrix,
            "asymmetry": asym,
            "cross_minus_diagonal": cmd,
            "primary_P2_P3": {"P2->P3": matrix["P2->P3"], "P3->P2": matrix["P3->P2"],
                              "P2->P2": matrix["P2->P2"], "P3->P3": matrix["P3->P3"],
                              "asymmetry": asym["P2->P3 minus P3->P2"],
                              "P2->P3 minus P3->P3": cmd["P2->P3 minus P3->P3"],
                              "P3->P2 minus P2->P2": cmd["P3->P2 minus P2->P2"]},
            "same_entity": same,
            "magnitude": mag,
            "caveat": "P1 cells are confounded by relation-before-subject ordering and absolute position (d2).",
        }
    return rep


def main(argv):
    if len(argv) != 4:
        print("usage: gwtemplate_test1_analyze.py PLAN RUNNER_OUT BASELINE_DIR REPORT", file=sys.stderr)
        return 2
    plan = json.loads(Path(argv[0]).read_text())
    rows = [json.loads(l) for l in Path(argv[1]).read_text().splitlines() if l.strip()]
    base = Path(argv[2])
    bplan = json.loads((base / "plan.json").read_text())
    brec = {}
    for l in (base / "run/baseline-out.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            brec[r["id"]] = r["readout"]
    arms = per_arm(plan, rows, bplan, brec)
    rep = {"status": "TEST 1 exploratory; no pass threshold", "summary": summarise(arms), "per_arm": arms}
    Path(argv[3]).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
