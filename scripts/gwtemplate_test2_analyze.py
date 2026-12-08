"""GW-TEMPLATE-FACTORIAL test 2 analysis (relation switching).

Written before any test 2 execution. Exploratory, with no pass threshold.

**Inputs:**

- the test 2 plan;
- the admitted runner records;
- the baseline plan, for each (relation, phrasing, country)'s accepted
  first-token set.

**Per arm.** Target Y in relation r and phrasing p; r' is the other
relation. The donor entity X is Y for S arms and the donor X'_k for D and E
arms.

- **Outcome class:** the greedy token's class, checked in this order:
  - r(Y): Y's answer under r, the original;
  - r'(Y): Y's answer under r', relation switched with the entity kept;
  - r(X'): the donor's entity under the original relation;
  - r'(X'): the donor's whole answer;
  - other.

  For S arms X = Y, so only r(Y), r'(Y) and other exist.
- **lp_rel[class]:** the best accepted log-probability of the class in the
  arm, minus its value in the target's natural run, in nats.
- **KL to two references,** over the union candidate set, each renormalised
  within the set:
  - kl_separable: KL(natural (Y, r', p) ‖ arm);
  - kl_carried: KL(natural (X, r', p) ‖ arm).

  The references are the natural readouts of those cells in the same test 2
  execution. Every development cell is a target, so each reference exists.

**Reports.** Each group is a target relation r, a phrasing p (P2, P3 or
pooled "P2+P3"), a map m and a start layer a.

- For S, D and E: the share of each outcome class, with a 95% cluster
  bootstrap over target countries (10,000 resamples, seed 20261116). Also
  the mean lp_rel per class and the mean KL to each reference.
- **decisive:** D r'(Y) minus D r'(X'), per D arm, paired within the arm.
- **S_minus_D:** S r'(Y) minus D r'(Y), with each D arm paired with the S
  arm of the same target, map and layer.
- **window_minus_word** (grouped by r, p, a): D r'(Y), S r'(Y) and E r(X'),
  each paired on the same target and donor index.

**Interpretation limits (owner, test 2 d1):**

- a word-only failure is not evidence against relation separability;
- an L16 failure is not evidence that the relation is not represented;
- a failure is a failure to switch under the specified intervention;
- r'(Y) under D establishes a causal factorisation at that coordinate, not
  an abstract operator.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

BOOT = 10_000
SEED = 20261116
CLASSES = ("r(Y)", "r'(Y)", "r(X')", "r'(X')")
POOLED = "P2+P3"


def lp_best(ro: dict, cands: list[int], acc: set[int]) -> float:
    vals = [v for t, v in zip(cands, ro["candidate_logits"]) if t in acc]
    if not vals:
        raise ValueError("no accepted token in the candidate set")
    return max(vals) - ro["log_normalizer"]


def dist(ro: dict) -> list[float]:
    xs = ro["candidate_logits"]
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [x / s for x in e]


def kl(q: list[float], p: list[float]) -> float:
    return sum(a * (math.log(a) - math.log(b)) for a, b in zip(q, p) if a > 0)


def parse(name: str) -> tuple[str, str | None, str, int]:
    kind, m, layer = name.split("-")
    return kind[0], (kind[1:] or None), m, int(layer[1:])


def per_arm(plan: dict, rows: list[dict], bplan: dict) -> list[dict]:
    if [r["id"] for r in rows] != [t["id"] for t in plan["targets"]]:
        raise ValueError("records do not follow the plan")
    acc = {c["id"]: set(c["accepted_first_tokens"]) for c in bplan["cells"]}
    natural = {t["run"]: r["natural"]["readout"] for t, r in zip(plan["targets"], rows)}
    out = []
    for t, row in zip(plan["targets"], rows):
        rel, orel, p, y = t["relation"], t["other_relation"], t["phrasing"], t["country"]
        cands = plan["candidate_sets"][t["candidate_set"]]
        nat = row["natural"]["readout"]
        for a in t["arms"]:
            if a["name"] == "identity":
                continue
            kind, k, m, layer = parse(a["name"])
            x = y if kind == "S" else t["donors"][int(k) - 1]
            sets = {"r(Y)": acc[f"{rel}|{p}|{y}"], "r'(Y)": acc[f"{orel}|{p}|{y}"]}
            if x != y:
                sets["r(X')"] = acc[f"{rel}|{p}|{x}"]
                sets["r'(X')"] = acc[f"{orel}|{p}|{x}"]
            ro = row["arms"][a["name"]]["readout"]
            outcome = next((c for c in CLASSES if c in sets and ro["next"] in sets[c]), "other")
            d = dist(ro)
            out.append({"relation": rel, "other_relation": orel, "phrasing": p, "target": y, "donor": x,
                        "kind": kind, "donor_index": k, "map": m, "layer": layer, "outcome": outcome,
                        "lp_rel": {c: lp_best(ro, cands, s) - lp_best(nat, cands, s) for c, s in sets.items()},
                        "kl_separable": kl(dist(natural[f"{orel}|{p}|{y}"]), d),
                        "kl_carried": kl(dist(natural[f"{orel}|{p}|{x}"]), d)})
    return out


def _boot(units: dict, rng: random.Random) -> list[float]:
    keys = sorted(units)
    sums = [sum(units[k]) for k in keys]
    cnts = [len(units[k]) for k in keys]
    n = len(keys)
    vals = []
    for _ in range(BOOT):
        s = c = 0
        for _ in range(n):
            i = rng.randrange(n)
            s += sums[i]
            c += cnts[i]
        vals.append(s / c)
    vals.sort()
    return [vals[int(0.025 * BOOT)], vals[int(0.975 * BOOT) - 1]]


def _report(units: dict, rng) -> dict:
    flat = [v for u in units.values() for v in u]
    if not flat:
        return {"n": 0, "mean": None, "ci95": None}
    return {"n": len(flat), "mean": sum(flat) / len(flat), "ci95": _boot(units, rng)}


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def summarise(arms: list[dict]) -> dict:
    rng = random.Random(SEED)
    rep = {}
    rels = sorted({a["relation"] for a in arms})
    for rel in rels:
        for p in ("P2", "P3", POOLED):
            A = [a for a in arms if a["relation"] == rel and (p == POOLED or a["phrasing"] == p)]
            for m in ("window", "word"):
                for layer in sorted({a["layer"] for a in A}):
                    G = [a for a in A if a["map"] == m and a["layer"] == layer]
                    g = {}
                    for kind in ("S", "D", "E"):
                        K = [a for a in G if a["kind"] == kind]
                        classes = ("r(Y)", "r'(Y)", "other") if kind == "S" else CLASSES + ("other",)
                        shares = {}
                        for c in classes:
                            us = {}
                            for a in K:
                                us.setdefault(a["target"], []).append(float(a["outcome"] == c))
                            shares[c] = _report(us, rng)
                        g[kind] = {"n": len(K), "shares": shares,
                                   "lp_rel_mean": {c: _mean([a["lp_rel"][c] for a in K if c in a["lp_rel"]])
                                                   for c in CLASSES},
                                   "kl_separable_mean": _mean([a["kl_separable"] for a in K]),
                                   "kl_carried_mean": _mean([a["kl_carried"] for a in K])}
                    us = {}
                    for a in G:
                        if a["kind"] == "D":
                            us.setdefault(a["target"], []).append(
                                float(a["outcome"] == "r'(Y)") - float(a["outcome"] == "r'(X')"))
                    g["decisive_D_rY_minus_D_rX"] = _report(us, rng)
                    s_arm = {(a["target"], a["phrasing"]): a for a in G if a["kind"] == "S"}
                    us = {}
                    for a in G:
                        if a["kind"] == "D":
                            s = s_arm[(a["target"], a["phrasing"])]
                            us.setdefault(a["target"], []).append(
                                float(s["outcome"] == "r'(Y)") - float(a["outcome"] == "r'(Y)"))
                    g["S_minus_D_rY"] = _report(us, rng)
                    rep[f"{rel}|{p}|{m}|L{layer}"] = g
            for layer in sorted({a["layer"] for a in A}):
                idx = {(a["target"], a["phrasing"], a["kind"], a["donor_index"], a["map"]): a
                       for a in A if a["layer"] == layer}
                ww = {}
                for kind, cls in (("D", "r'(Y)"), ("S", "r'(Y)"), ("E", "r(X')")):
                    us = {}
                    for (y, ph, kd, k, m), a in idx.items():
                        if kd == kind and m == "window":
                            b = idx[(y, ph, kd, k, "word")]
                            us.setdefault(y, []).append(float(a["outcome"] == cls) - float(b["outcome"] == cls))
                    ww[f"{kind} {cls}"] = _report(us, rng)
                rep[f"{rel}|{p}|window_minus_word|L{layer}"] = ww
    return {"groups": rep, "bootstrap": BOOT, "seed": SEED,
            "limits": "Exploratory. A word-only failure is not evidence against relation separability; an L16 "
                      "failure is not evidence that the relation is not represented; failures are failures to "
                      "switch under the specified intervention. D r'(Y) establishes a causal factorisation at "
                      "that coordinate, not an abstract operator."}


def main(argv):
    if len(argv) != 4:
        print("usage: gwtemplate_test2_analyze.py PLAN RUNNER_OUT BASELINE_PLAN REPORT", file=sys.stderr)
        return 2
    plan = json.loads(Path(argv[0]).read_text())
    rows = [json.loads(l) for l in Path(argv[1]).read_text().splitlines() if l.strip()]
    bplan = json.loads(Path(argv[2]).read_text())
    arms = per_arm(plan, rows, bplan)
    rep = {"status": "TEST 2 exploratory; no pass threshold", "summary": summarise(arms), "per_arm": arms}
    Path(argv[3]).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
