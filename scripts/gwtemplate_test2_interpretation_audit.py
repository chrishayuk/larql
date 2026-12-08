"""GW-TEMPLATE-FACTORIAL test 2: post hoc interpretation audit (model-free).

Written AFTER test 2 was executed, reported and closed (test2-02; report
sha 36636da9; registry results 6269, 6270). It is exploratory and
descriptive. It runs no model, applies no new selection criteria and does
not change any frozen result. It reads the admitted runner records, the
test 2 plan and the baseline plan.

**Quantities (all first-token, from the runner readout):**

- lp(A) = max over accepted tokens a in A of (logit[a] - logsumexp(all
  logits)). This is the full-vocabulary log-probability of the class's best
  accepted first token, the same as the bound analysis's lp_best.
- gain(A) = lp_arm(A) - lp_natural(A), in nats. The natural reference is the
  target's own unintervened run, and gain equals the bound analysis's
  lp_rel.
- margin(A, B) = lp_arm(A) - lp_arm(B), a pairwise log-odds between the
  best tokens of two classes.
- **Donor specificity, per D arm:**
  - paired_DS: gain_D(r'(X')) - gain_S(r'(X')). The same tokens are scored
    in the D arm (donor X') and in the S arm of the same target, map and
    layer (donor = Y, so no X' information).
  - third-country excess: gain_D(r'(X')) minus the median gain_D(r'(Z)) over
    countries Z (not Y, not X') whose r' accepted tokens are disjoint from
    r'(Y) and r'(X').
- separable-reference excess: lp_arm(r'(X')) - lp_sep(r'(X')), where sep
  is the natural (Y, r', p) run (the target asked the new relation
  directly), computed for the D arm and the S arm of the same target, map
  and layer. D minus S isolates what the donor adds (after a suggestion
  relayed from the larql-26 session).
- frac_toward_carried = (m_sep - m_arm) / (m_sep - m_car), where m =
  lp(r'(Y)) - lp(r'(X')) in the separable reference, the arm and the carried
  reference (natural (X', r', p)). 0 = separable, 1 = carried.
- natural margin of a run = lp of its accepted class minus the best
  non-accepted top-64 log-probability.

Cluster bootstrap over target countries: 10,000 resamples, seed 20261117.

    gwtemplate_test2_interpretation_audit.py OUT_DIR OUT_JSON
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test2_analyze as an  # noqa: E402

BOOT = 10_000
SEED = 20261117


def sha(p: Path) -> str:
    return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()


def lp(ro, cands, acc):
    vals = [v for t, v in zip(cands, ro["candidate_logits"]) if t in acc]
    return max(vals) - ro["log_normalizer"] if vals else None


def nat_margin(ro, cands, acc):
    best_in = lp(ro, cands, acc)
    others = [v for t, v in zip(ro["top_k_ids"], ro["top_k_logits"]) if t not in acc]
    return best_in - (max(others) - ro["log_normalizer"])


def boot(units: dict, rng) -> dict:
    keys = sorted(units)
    flat = [v for k in keys for v in units[k]]
    if not flat:
        return {"n": 0}
    sums = [sum(units[k]) for k in keys]
    cnts = [len(units[k]) for k in keys]
    vals = []
    for _ in range(BOOT):
        s = c = 0
        for _ in keys:
            i = rng.randrange(len(keys))
            s += sums[i]
            c += cnts[i]
        vals.append(s / c)
    vals.sort()
    return {"n": len(flat), "mean": sum(flat) / len(flat), "median": statistics.median(flat),
            "ci95": [vals[int(0.025 * BOOT)], vals[int(0.975 * BOOT) - 1]]}


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out_dir, out_json = Path(argv[0]), Path(argv[1])
    plan = json.loads((out_dir / "plan.json").read_text())
    rows = [json.loads(x) for x in (out_dir / "run/runner-out.jsonl").read_text().splitlines()]
    bplan = json.loads((ROOT / "output/gw-template-factorial/baseline-01/plan.json").read_text())
    if [r["id"] for r in rows] != [t["id"] for t in plan["targets"]]:
        raise SystemExit("records do not follow the plan")
    acc = {c["id"]: set(c["accepted_first_tokens"]) for c in bplan["cells"]}
    countries = collections.defaultdict(list)
    for c in bplan["cells"]:
        countries[(c["relation_name"], c["phrasing"])].append(c["country"])
    natural = {t["run"]: r["natural"]["readout"] for t, r in zip(plan["targets"], rows)}

    recs = []
    for t, row in zip(plan["targets"], rows):
        rel, orel, p, y = t["relation"], t["other_relation"], t["phrasing"], t["country"]
        cands = plan["candidate_sets"][t["candidate_set"]]
        nat = row["natural"]["readout"]
        A = lambda r_, c_: acc[f"{r_}|{p}|{c_}"]  # noqa: E731
        s_arms = {}
        for a in t["arms"]:
            if a["name"].startswith("S-"):
                _, _, m, layer = an.parse(a["name"])
                s_arms[(m, layer)] = row["arms"][a["name"]]["readout"]
        for a in t["arms"]:
            if a["name"] == "identity" or a["name"].startswith("S-"):
                continue
            kind, k, m, layer = an.parse(a["name"])
            x = t["donors"][int(k) - 1]
            ro = row["arms"][a["name"]]["readout"]
            ry, rpy, rx, rpx = A(rel, y), A(orel, y), A(rel, x), A(orel, x)
            overlap = bool(rpx & rpy) or bool(rx & ry)
            g = lambda s, r_=ro: lp(r_, cands, s) - lp(nat, cands, s)  # noqa: E731
            rec = {"relation": rel, "phrasing": p, "map": m, "layer": layer, "kind": kind, "target": y,
                   "donor": x, "overlap": overlap, "next_class": None,
                   "gain_rpY": g(rpy), "gain_rpX": g(rpx), "gain_rY": g(ry), "gain_rX": g(rx),
                   "m_rpY_rpX": lp(ro, cands, rpy) - lp(ro, cands, rpx),
                   "m_rpY_rY": lp(ro, cands, rpy) - lp(ro, cands, ry),
                   "m_rpX_rY": lp(ro, cands, rpx) - lp(ro, cands, ry),
                   "kl_sep": an.kl(an.dist(natural[f"{orel}|{p}|{y}"]), an.dist(ro)),
                   "kl_car": an.kl(an.dist(natural[f"{orel}|{p}|{x}"]), an.dist(ro)),
                   "nat_margin_rY": nat_margin(nat, cands, ry),
                   "nat_margin_target_rp": nat_margin(natural[f"{orel}|{p}|{y}"], cands, rpy),
                   "nat_margin_donor_rp": nat_margin(natural[f"{orel}|{p}|{x}"], cands, rpx)}
            sro = s_arms[(m, layer)]
            rec["gain_S_rpX"] = lp(sro, cands, rpx) - lp(nat, cands, rpx)
            rec["paired_DS_rpX"] = rec["gain_rpX"] - rec["gain_S_rpX"]
            third = []
            for z in countries[(orel, p)]:
                if z in (y, x):
                    continue
                rz = A(orel, z)
                if rz & (rpy | rpx):
                    continue
                v = lp(ro, cands, rz)
                if v is not None:
                    third.append(v - lp(nat, cands, rz))
            sep = natural[f"{orel}|{p}|{y}"]
            car = natural[f"{orel}|{p}|{x}"]
            rec["sep_excess_rpX_D"] = lp(ro, cands, rpx) - lp(sep, cands, rpx)
            rec["sep_excess_rpX_S"] = lp(sro, cands, rpx) - lp(sep, cands, rpx)
            rec["sep_excess_rpX_DminusS"] = rec["sep_excess_rpX_D"] - rec["sep_excess_rpX_S"]
            m_sep = lp(sep, cands, rpy) - lp(sep, cands, rpx)
            m_car = lp(car, cands, rpy) - lp(car, cands, rpx)
            rec["frac_toward_carried"] = (m_sep - rec["m_rpY_rpX"]) / (m_sep - m_car)
            rec["third_median_gain"] = statistics.median(third)
            rec["third_excess"] = rec["gain_rpX"] - rec["third_median_gain"]
            rec["donor_pct_among_third"] = sum(v < rec["gain_rpX"] for v in third) / len(third)
            nxt = ro["next"]
            rec["next_class"] = next((c for c, s in (("r(Y)", ry), ("r'(Y)", rpy), ("r(X')", rx), ("r'(X')", rpx))
                                      if nxt in s), "other")
            recs.append(rec)

    rng = random.Random(SEED)
    out = {"schema": "larql.gwtemplate.test2-interpretation-audit.v1",
           "status": "post hoc, model-free; no new inference, selection criteria or changes to frozen results",
           "inputs": {"output_sha256": sha(out_dir / "run/runner-out.jsonl"), "plan_sha256": sha(out_dir / "plan.json"),
                      "baseline_plan_sha256": sha(ROOT / "output/gw-template-factorial/baseline-01/plan.json")},
           "n_arms": len(recs), "n_overlap_arms": sum(r["overlap"] for r in recs), "groups": {}}
    keys = ("gain_rpY", "gain_rpX", "gain_rY", "gain_S_rpX", "paired_DS_rpX", "third_median_gain", "third_excess",
            "donor_pct_among_third", "sep_excess_rpX_D", "sep_excess_rpX_S", "sep_excess_rpX_DminusS",
            "frac_toward_carried", "m_rpY_rpX", "m_rpY_rY", "m_rpX_rY", "kl_sep", "kl_car")
    for rel in ("capital", "currency_code_iso4217"):
        for p in ("P2", "P3", "P2+P3"):
            for m in ("window", "word"):
                for layer in (1, 16):
                    for kind in ("D", "E"):
                        G = [r for r in recs if r["relation"] == rel and (p == "P2+P3" or r["phrasing"] == p)
                             and r["map"] == m and r["layer"] == layer and r["kind"] == kind and not r["overlap"]]
                        g = {}
                        for key in keys:
                            us = collections.defaultdict(list)
                            for r in G:
                                us[r["target"]].append(r[key])
                            g[key] = boot(us, rng)
                        us = collections.defaultdict(list)
                        for r in G:
                            us[r["target"]].append(float(r["kl_sep"] < r["kl_car"]))
                        g["share_kl_sep_lt_kl_car"] = boot(us, rng)
                        us = collections.defaultdict(list)
                        for r in G:
                            us[r["target"]].append(float(r["paired_DS_rpX"] > 0))
                        g["share_paired_DS_rpX_pos"] = boot(us, rng)
                        g["next_class_counts"] = dict(collections.Counter(r["next_class"] for r in G))
                        if kind == "D" and len(G) > 5:
                            g["spearman_paired_DS_vs"] = {
                                f: spearman([r["paired_DS_rpX"] for r in G], [r[f] for r in G])
                                for f in ("nat_margin_donor_rp", "nat_margin_target_rp", "nat_margin_rY", "gain_rpY")}
                            by_donor = collections.defaultdict(list)
                            for r in G:
                                by_donor[r["donor"]].append(r["paired_DS_rpX"])
                            means = sorted(((sum(v) / len(v), d, len(v)) for d, v in by_donor.items()), reverse=True)
                            g["paired_DS_by_donor_top5"] = [[d, n, mu] for mu, d, n in means[:5]]
                            g["paired_DS_by_donor_bottom5"] = [[d, n, mu] for mu, d, n in means[-5:]]
                            g["paired_DS_donor_mean_sd"] = statistics.pstdev([mu for mu, _, _ in means])
                        out["groups"][f"{rel}|{p}|{m}|L{layer}|{kind}"] = g
    # L16 asymmetry, descriptive: natural margins by relation and phrasing.
    asym = {}
    for rel in ("capital", "currency_code_iso4217"):
        for p in ("P2", "P3"):
            G = [r for r in recs if r["relation"] == rel and r["phrasing"] == p and r["kind"] == "D"
                 and r["map"] == "window" and r["layer"] == 16 and not r["overlap"]]
            sw = [r for r in G if r["next_class"] == "r'(Y)"]
            ns = [r for r in G if r["next_class"] != "r'(Y)"]
            mean = lambda xs, f: (sum(r[f] for r in xs) / len(xs)) if xs else None  # noqa: E731
            asym[f"{rel}|{p}"] = {
                "n": len(G), "switched": len(sw),
                "mean_nat_margin_rY": mean(G, "nat_margin_rY"),
                "mean_nat_margin_target_rp": mean(G, "nat_margin_target_rp"),
                "mean_gain_rpY": mean(G, "gain_rpY"), "mean_gain_rY": mean(G, "gain_rY"),
                "mean_m_rpY_rY": mean(G, "m_rpY_rY"),
                "switched_mean_nat_margin_rY": mean(sw, "nat_margin_rY"),
                "not_switched_mean_nat_margin_rY": mean(ns, "nat_margin_rY"),
                "spearman_m_rpY_rY_vs_nat_margin_rY": spearman([r["m_rpY_rY"] for r in G],
                                                               [r["nat_margin_rY"] for r in G]) if G else None,
                "window_tokens": len(next(a for t in plan["targets"] if t["relation"] == rel and t["phrasing"] == p
                                          for a in t["arms"] if a["name"] == "D1-window-L16")["target_span"])}
    out["l16_window_asymmetry"] = asym
    out_json.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
