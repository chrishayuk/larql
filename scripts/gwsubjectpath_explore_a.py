"""GW-SUBJECT-PATH-EXPLORE, step A: model-free analysis of the admitted
GW-BREADCRUMB-2 development evidence.

EXPLORATORY. Previously exposed development data only; no new inference, no
selection, no significance claim. Reads the admitted runner output after
re-verifying it against the development run's integrity record, run log and
registered seal. Uses the frozen `best` and `classify` from the scoring code
for every margin and outcome. Touches no frozen artifact.

For every common target (239, with subject-arm donors) and every arm X of
W-in, W-subject, W-sclamp, W-comb (donor roles T: B or B_s; T2: B2 or B2_s):

- natural margin M_N = best(A) - best(D) at the answer position, D the arm's
  donor country;
- treated margin M_X; closed share c = (M_N - M_X) / M_N (1 = the donor
  ties A);
- donor gain = best(D) under X - under N; target loss = best(A) under N - under X;
- outcome (the frozen classify).

Usage: gwsubjectpath_explore_a.py OUT_DIR
"""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwbreadcrumb2_pipeline as pipe  # noqa: E402
import gwbreadcrumb2_score as score  # noqa: E402

RUN = ROOT / "output/gw-breadcrumb-2/dev-run-01"
SEAL_SHA = "sha256:e4994b4dce96b4660abcf84a8162447e1ee282fad4154bcd02b84df0c5dc8726"
OUTPUT_SHA = "sha256:31de5862135fd7a5e9a9c5fe6fa9021071ef3f185b23694846f4e09917a3ab3d"
INTEGRITY_SHA = "sha256:2cb793f0990d2af25ff7e615771230fdac7658696e732938d9e7933a0a7f7501"
FAMILIES = {"W-in": ("B", "B2"), "W-subject": ("B_s", "B2_s"), "W-sclamp": ("B_s", "B2_s"), "W-comb": ("B_s", "B2_s")}


def verify() -> dict:
    integ = json.loads((RUN / "integrity.json").read_text())
    log = json.loads((RUN / "run" / "runlog.json").read_text())
    checks = {"output": pipe.sha(RUN / "run" / "runner-out.jsonl") == OUTPUT_SHA == log["output_sha256"],
              "integrity": pipe.sha(RUN / "integrity.json") == INTEGRITY_SHA,
              "admitted": integ["result"] == "ADMITTED AND SPOT-CHECKED" and integ["admitted"] == 272,
              "seal": pipe.sha(RUN / "seal" / "seal.json") == SEAL_SHA}
    if not all(checks.values()):
        raise SystemExit(f"INTEGRITY FAILURE: {checks}")
    return checks


def d(values):
    v = sorted(values)
    if not v:
        return {"n": 0}
    q = statistics.quantiles(v, n=4) if len(v) > 1 else [v[0]] * 3
    return {"n": len(v), "mean": round(statistics.fmean(v), 4), "median": round(statistics.median(v), 4),
            "q1": round(q[0], 4), "q3": round(q[2], 4), "min": round(v[0], 4), "max": round(v[-1], 4)}


def main(argv):
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=False)
    checks = verify()
    plan = json.loads((RUN / "plan.json").read_text())
    cand = plan["candidate_token_ids"]
    rows = {}
    with open(RUN / "run" / "runner-out.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            rows[r["code"]] = r
    per = []
    for t in plan["targets"]:
        if not t["subject_arms"]:
            continue
        r = rows[t["code"]]
        tok = {k: set(v) for k, v in t["tokens"].items()}
        N = r["natural"]["readout"]
        rec = {"code": t["code"], "country": t["countries"]["A"],
               "same_donor_B": t["donors"]["B"]["code"] == t["donors"]["B_s"]["code"],
               "same_donor_B2": t["donors"]["B2"]["code"] == t["donors"]["B2_s"]["code"]}
        for fam, roles in FAMILIES.items():
            for sfx, role in zip(("T", "T2"), roles):
                X = r["arms"][f"{fam}-{sfx}"]["readout"]
                A, D = tok["A"], tok[role]
                aN, dN = score.best(N, cand, A), score.best(N, cand, D)
                aX, dX = score.best(X, cand, A), score.best(X, cand, D)
                mN, mX = aN - dN, aX - dX
                rec[f"{fam}-{sfx}"] = {"donor": t["countries"][role], "M_N": mN, "M_X": mX,
                                       "closed": (mN - mX) / mN, "donor_gain": dX - dN, "target_loss": aN - aX,
                                       "outcome": score.classify(X["next"], A, D, cand)}
            K = r["arms"][f"{fam}-K"]["readout"]
            rec[f"{fam}-K_outcome"] = score.classify(K["next"], tok["A"], tok[roles[0]], cand)
        per.append(rec)

    arms = [f"{f}-{s}" for f in FAMILIES for s in ("T", "T2")]
    summary = {a: {"closed_share": d([p[a]["closed"] for p in per]),
                   "donor_gain_nats": d([p[a]["donor_gain"] for p in per]),
                   "target_loss_nats": d([p[a]["target_loss"] for p in per]),
                   "M_N_nats": d([p[a]["M_N"] for p in per]),
                   "M_X_nats": d([p[a]["M_X"] for p in per]),
                   "outcomes": dict(collections.Counter(p[a]["outcome"] for p in per)),
                   "closed_at_least_1": sum(p[a]["closed"] >= 1 for p in per)} for a in arms}

    # Stratify by the natural margin (W-in-T's donor B): quartiles.
    mn = sorted(p["W-in-T"]["M_N"] for p in per)
    cuts = statistics.quantiles(mn, n=4)
    def stratum(m):
        return sum(m > c for c in cuts)
    strata = collections.defaultdict(list)
    for p in per:
        strata[stratum(p["W-in-T"]["M_N"])].append(p)
    by_margin = {}
    for s in sorted(strata):
        g = strata[s]
        by_margin[f"Q{s + 1}"] = {
            "n": len(g), "M_N_range": [round(min(p["W-in-T"]["M_N"] for p in g), 2), round(max(p["W-in-T"]["M_N"] for p in g), 2)],
            **{a: {"closed_mean": round(statistics.fmean(p[a]["closed"] for p in g), 4),
                   "donor_gain_mean": round(statistics.fmean(p[a]["donor_gain"] for p in g), 3),
                   "redirected": sum(p[a]["outcome"] == "donor" for p in g)} for a in ("W-in-T", "W-subject-T", "W-sclamp-T")}}

    # Where the donor is the same region for W-in and W-subject, the arms are donor-matched.
    matched = [p for p in per if p["same_donor_B"]]
    matched_cmp = {"n_same_B": len(matched), "n_same_B2": sum(p["same_donor_B2"] for p in per),
                   "W-in-T": {"closed": d([p["W-in-T"]["closed"] for p in matched]),
                              "redirected": sum(p["W-in-T"]["outcome"] == "donor" for p in matched)},
                   "W-subject-T": {"closed": d([p["W-subject-T"]["closed"] for p in matched]),
                                   "redirected": sum(p["W-subject-T"]["outcome"] == "donor" for p in matched)}}

    # Per target: W-subject vs W-sclamp, W-subject vs W-comb.
    def pair(a, b):
        diff = [p[a]["closed"] - p[b]["closed"] for p in per]
        agree = sum(p[a]["outcome"] == p[b]["outcome"] for p in per)
        cross = collections.Counter((p[a]["outcome"], p[b]["outcome"]) for p in per if p[a]["outcome"] != p[b]["outcome"])
        return {"closed_difference": d(diff), "outcome_agreement": agree, "of": len(per),
                "disagreements": {f"{x}->{y}": n for (x, y), n in cross.most_common()}}
    pairs = {f"{a} vs {b}": pair(a, b) for a, b in (("W-subject-T", "W-sclamp-T"), ("W-subject-T2", "W-sclamp-T2"),
                                                     ("W-subject-T", "W-comb-T"), ("W-subject-T2", "W-comb-T2"))}

    # Per target country.
    countries = collections.defaultdict(list)
    for p in per:
        countries[p["country"]].append(p)
    by_country = {c: {"n": len(g), "W-in-T_closed_mean": round(statistics.fmean(p["W-in-T"]["closed"] for p in g), 3),
                      "W-subject-T_redirected": sum(p["W-subject-T"]["outcome"] == "donor" for p in g),
                      "W-sclamp-T_redirected": sum(p["W-sclamp-T"]["outcome"] == "donor" for p in g),
                      "M_N_mean": round(statistics.fmean(p["W-in-T"]["M_N"] for p in g), 2)}
                  for c, g in sorted(countries.items(), key=lambda kv: -len(kv[1]))}

    # Representative examples: median W-in closure; largest W-in closure; a
    # W-subject redirection that W-sclamp does not reproduce.
    def brief(p):
        return {"code": p["code"], "country": p["country"],
                **{a: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p[a].items()} for a in arms}}
    by_closed = sorted(per, key=lambda p: p["W-in-T"]["closed"])
    examples = {"median_W_in_closure": brief(by_closed[len(by_closed) // 2]),
                "largest_W_in_closure": brief(by_closed[-1]),
                "subject_redirects_sclamp_does_not": [brief(p) for p in per
                                                      if p["W-subject-T"]["outcome"] == "donor"
                                                      and p["W-sclamp-T"]["outcome"] != "donor"][:3]}
    report = {"schema": "larql.gwsubjectpath.explore-a.v1",
              "status": "EXPLORATORY, model-free, previously exposed development data; no significance claim",
              "verified": checks, "targets": len(per), "per_arm": summary, "by_natural_margin_quartile": by_margin,
              "donor_matched_W_in_vs_W_subject": matched_cmp, "per_target_pairs": pairs,
              "by_target_country": by_country, "examples": examples,
              "script_sha256": pipe.sha(__file__)}
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    (out / "per_target.jsonl").write_text("".join(json.dumps(p) + "\n" for p in per))
    print(json.dumps({k: report[k] for k in ("targets", "by_natural_margin_quartile", "donor_matched_W_in_vs_W_subject")}, indent=1))
    for a in arms:
        s = summary[a]
        print(a, "closed", s["closed_share"]["mean"], s["closed_share"]["median"], "| donor_gain", s["donor_gain_nats"]["mean"],
              "| target_loss", s["target_loss_nats"]["mean"], "| M_X med", s["M_X_nats"]["median"], "|", s["outcomes"], "| closed>=1:", s["closed_at_least_1"])
    for k, v in pairs.items():
        print(k, v["closed_difference"]["mean"], v["closed_difference"]["median"], "agree", v["outcome_agreement"], v["disagreements"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
