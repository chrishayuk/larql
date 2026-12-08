"""GW-BREADCRUMB-2 descriptive development: plan, seal, treatment, admission,
spot check and descriptive report, in that order.

DEVELOPMENT EVIDENCE (descriptive only). No confirmatory decision is applied
and no p-value is computed. Nothing here changes a frozen rule.

  seal OUT_DIR
      Verify every binding and executable; build and validate the 272-target
      plan from the frozen cohort, eligibility records and qualified
      baseline; declare the spot-check targets; build the pre-treatment seal.
      The seal hash is then registered (outside this script) before any
      treatment.
  treat OUT_DIR REGISTERED_SEAL_SHA
      Re-verify; run runner v2 with a live run log; admit against the seal;
      run the declared spot check; only then compute the descriptive report.
"""
from __future__ import annotations

import collections
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwbreadcrumb2_baseline_qualify as bq  # noqa: E402
import gwbreadcrumb2_dev as dev  # noqa: E402
import gwbreadcrumb2_feasibility as feas  # noqa: E402
import gwbreadcrumb2_pipeline as pipe  # noqa: E402
import gwbreadcrumb2_score as score  # noqa: E402
import gwbreadcrumb2_seal_qualify as sq  # noqa: E402
import gwbreadcrumb2_stage0 as stage0  # noqa: E402

sha = pipe.sha
DEV_DIR = ROOT / "output/gw-breadcrumb-2/dev-01"
COHORT_SHA = "sha256:397442c1fe84111cb6edf70919e3aa047101e8b39f1b420a5d72fd52ad9882b8"
ELIG_SHA = "sha256:489157c74b5d4fa582e09674b2a4e858502665f7110a5248cd5b25b198c11ea5"
SEAL_QUAL = ROOT / "output/gw-breadcrumb-2/seal-qual-03/qualification.json"
SEAL_QUAL_SHA = "sha256:4cec29d61f9af2ea46ef31c56e9d578ee430a415f1b27c739b162663dd8be382"
ADMISSION_SHA = "sha256:91cb09739ae6a851fbf976e590c34dd26eb3a219e3db523b9979098847c358ac"
SPOT_SEED = "larql-gwbreadcrumb2-dev-spot-v1"
SPOT_FULL, SPOT_PRIMARY = 2, 1
TARGETS, FULL, PRIMARY_ONLY = 272, 239, 33


def verify() -> dict:
    checks = sq.verify()   # stages 2/3, stage 0 v1, baseline, runner v2 pair, v2 evidence
    s = json.loads(SEAL_QUAL.read_text())
    more = {"seal_qualification_record": sha(SEAL_QUAL) == SEAL_QUAL_SHA,
            "seal_qualified": s["status"] == "qualified",
            "seal_executable": sha(pipe.SEAL_EXE) == s["seal_executable_sha256"],
            "seal_source": sha(pipe.SEAL_SRC) == s["seal_source_sha256"],
            "admission_module": sha(pipe.__file__) == s["admission_module_sha256"] == ADMISSION_SHA,
            "cohort": sha(DEV_DIR / "cohort.json") == COHORT_SHA,
            "eligibility": sha(DEV_DIR / "eligibility.jsonl") == ELIG_SHA}
    if not all(more.values()):
        raise SystemExit(f"INTEGRITY FAILURE: {more}")
    return {**checks, **more}


def build_plan() -> dict:
    cohort = json.loads((DEV_DIR / "cohort.json").read_text())
    elig = {}
    for line in (DEV_DIR / "eligibility.jsonl").read_text().splitlines():
        r = json.loads(line)
        elig[r["code"]] = r
    base = {r["code"]: r for r in bq.admit(dev.QUAL_DIR / "plan.json", dev.QUAL_DIR / "baseline-out.jsonl")}
    by = {r["code"]: r for r in feas.development_regions()}
    sec = {r["target"]: r for r in cohort["secondary"]["cohort"]}
    candidates = json.loads(stage0.CANDIDATES.read_text())["candidate_token_ids"]
    container = json.loads(stage0.SEALED1.read_text())["container"]
    targets = []
    for row in cohort["primary"]["cohort"]:
        a = by[row["target"]]
        subject = cohort["subject_arms"][a["code"]]
        if subject != (a["code"] in sec):
            raise SystemExit(f"INTEGRITY FAILURE: {a['code']}: subject availability disagrees")
        e = elig[a["code"]]
        if e["failed"] is not None or e["k"] is None:
            raise SystemExit(f"INTEGRITY FAILURE: {a['code']}: not eligible")
        roles = {"B": row["b"], "B2": row["b2"], "C": row["c"], "C2": row["c2"]}
        if subject:
            s = sec[a["code"]]
            roles.update({"B_s": s["b_s"], "B2_s": s["b2_s"], "C_s": s["c_s"]})
        n = len(a["token_ids"])
        targets.append({
            "code": a["code"], "token_ids": a["token_ids"],
            "path": base[a["code"]]["continuation"][: 2 + e["k"] + 1],
            "subject_arms": subject,
            "arms": sorted(pipe.shape_arms(n, subject)),
            "donors": {r: {"code": c, "token_ids": by[c]["token_ids"]} for r, c in roles.items()},
            "tokens": {"A": a["accepted"], **{r: by[c]["accepted"] for r, c in roles.items()}},
            "countries": {"A": a["country_code"], **{r: by[c]["country_code"] for r, c in roles.items()}},
        })
    return {"schema": "larql.gwbreadcrumb2.runner-plan.v1", "container": container,
            "candidate_token_ids": candidates, "purpose": "GW-BREADCRUMB-2 descriptive development",
            "targets": targets}


def validate_plan(plan: dict) -> dict:
    """Independent checks of the plan against the frozen inputs."""
    by = {r["code"]: r for r in feas.development_regions()}
    base = {r["code"]: r for r in bq.admit(dev.QUAL_DIR / "plan.json", dev.QUAL_DIR / "baseline-out.jsonl")}
    if plan["candidate_token_ids"] != json.loads(stage0.CANDIDATES.read_text())["candidate_token_ids"]:
        raise SystemExit("PLAN INVALID: candidate set")
    codes = [t["code"] for t in plan["targets"]]
    shapes = collections.Counter(t["subject_arms"] for t in plan["targets"])
    if len(codes) != TARGETS or len(set(codes)) != TARGETS or shapes[True] != FULL or shapes[False] != PRIMARY_ONLY:
        raise SystemExit(f"PLAN INVALID: {len(codes)} targets, shapes {dict(shapes)}")
    for t in plan["targets"]:
        a = by[t["code"]]
        n = len(t["token_ids"])
        if t["token_ids"] != a["token_ids"]:
            raise SystemExit(f"PLAN INVALID: {t['code']}: tokens differ from the inventory")
        if t["path"] != base[t["code"]]["continuation"][: len(t["path"])] or t["path"][:2] != pipe.LOCATED_IN:
            raise SystemExit(f"PLAN INVALID: {t['code']}: path not the baseline's")
        if set(t["arms"]) != set(pipe.shape_arms(n, t["subject_arms"])):
            raise SystemExit(f"PLAN INVALID: {t['code']}: arms")
        if set(t["donors"]) != set(pipe.shape_roles(t["subject_arms"])):
            raise SystemExit(f"PLAN INVALID: {t['code']}: donor roles")
        for role, d in t["donors"].items():
            if d["token_ids"] != by[d["code"]]["token_ids"] or len(d["token_ids"]) != n or d["code"] == t["code"]:
                raise SystemExit(f"PLAN INVALID: {t['code']}: donor {role}")
            if role in ("C", "C2", "C_s") and by[d["code"]]["country_code"] != a["country_code"]:
                raise SystemExit(f"PLAN INVALID: {t['code']}: {role} not same-country")
            if role in ("B", "B2", "B_s", "B2_s") and by[d["code"]]["country_code"] == a["country_code"]:
                raise SystemExit(f"PLAN INVALID: {t['code']}: {role} same-country")
    return {"targets": TARGETS, "full": shapes[True], "primary_only": shapes[False],
            "target_countries": len({by[c]["country_code"] for c in codes})}


def spot_targets(plan: dict) -> list[str]:
    rank = lambda c: hashlib.sha256(json.dumps([SPOT_SEED, c]).encode()).hexdigest()
    full = sorted((t["code"] for t in plan["targets"] if t["subject_arms"]), key=rank)
    prim = sorted((t["code"] for t in plan["targets"] if not t["subject_arms"]), key=rank)
    return full[:SPOT_FULL] + prim[:SPOT_PRIMARY]


def do_seal(out_dir: Path) -> None:
    out_dir.mkdir(parents=False)
    checks = verify()
    plan = build_plan()
    summary = validate_plan(plan)
    plan_path = out_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))
    spots = spot_targets(plan)
    v2 = json.loads((sq.V2_DIR / "qualification.json").read_text())
    seal_dir = out_dir / "seal"
    seal_dir.mkdir()
    seal_path = pipe.build_seal(
        plan_path, seal_dir,
        {"runner": v2["runner_sha256"], "spotcheck": v2["spotcheck_sha256"],
         "baseline": json.loads((dev.QUAL_DIR / "qualification.json").read_text())["baseline_sha256"]},
        {"stage2": stage0.STAGE2_SHA, "stage3": stage0.STAGE3_SHA, "baseline_output": dev.BASELINE_OUT_SHA,
         "baseline_qualification": dev.BASELINE_QUAL_SHA, "runner_qualification": sq.V2_RECORD_SHA,
         "seal_admission_qualification": SEAL_QUAL_SHA, "development_cohort": COHORT_SHA,
         "eligibility_records": ELIG_SHA, "evidence_status": "DEVELOPMENT (descriptive)"},
        spots)
    pre = {"schema": "larql.gwbreadcrumb2.dev-pretreatment.v1", "checks": checks, "plan": summary,
           "plan_sha256": sha(plan_path), "seal_sha256": sha(seal_path), "spot_targets": spots,
           "orchestrator_sha256": sha(__file__)}
    (out_dir / "pretreatment.json").write_text(json.dumps(pre, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: pre[k] for k in ("plan", "plan_sha256", "seal_sha256", "spot_targets")}, indent=1))


# ── descriptive analysis (after admission and the spot check only) ──────

def describe(values: list[float]) -> dict:
    v = sorted(values)
    if not v:
        return {"n": 0}
    q = statistics.quantiles(v, n=4) if len(v) > 1 else [v[0]] * 3
    return {"n": len(v), "mean": statistics.fmean(v), "sd": statistics.stdev(v) if len(v) > 1 else 0.0,
            "median": statistics.median(v), "q1": q[0], "q3": q[2], "min": v[0], "max": v[-1]}


def margin(rec: dict, cand: list[int], a: set, b: set) -> float:
    return score.best(rec, cand, a) - score.best(rec, cand, b)


def analyse(plan: dict, rows: list[dict]) -> dict:
    cand = plan["candidate_token_ids"]
    primary, l26, families = [], [], collections.defaultdict(list)
    for t, r in zip(plan["targets"], rows):
        tok = {k: set(v) for k, v in t["tokens"].items()}
        ctry = t["countries"]
        ro = lambda name: r["arms"][name]["readout"]
        N = r["natural"]["readout"]
        q = score.per_target({"N": N, "T": ro("W-in-T"), "T2": ro("W-in-T2"), "K": ro("W-in-K"), "K2": ro("W-in-K2")},
                             cand, {"A": tok["A"], "B": tok["B"], "B2": tok["B2"]})
        q.update({"code": t["code"], "target_country": ctry["A"], "b_country": ctry["B"],
                  "b2_country": ctry["B2"], "subject_arms": t["subject_arms"]})
        primary.append(q)
        # L26 reference: the frozen `best` margins, same definitions as D_rel.
        mN = margin(N, cand, tok["A"], tok["B"])
        mT, mK = margin(ro("L26-in-T"), cand, tok["A"], tok["B"]), margin(ro("L26-in-K"), cand, tok["A"], tok["B"])
        l26.append({"code": t["code"], "D_rel": (mK - mT) / mN, "retained_K": mK / mN,
                    "outcome_T": score.classify(ro("L26-in-T")["next"], tok["A"], tok["B"], cand),
                    "outcome_K": score.classify(ro("L26-in-K")["next"], tok["A"], tok["B"], cand),
                    "D_in_minus_D_L26": q["D_rel"] - (mK - mT) / mN})
        if t["subject_arms"]:
            for fam in ("W-subject", "W-sclamp", "W-comb"):
                s = score.per_target({"N": N, "T": ro(f"{fam}-T"), "T2": ro(f"{fam}-T2"), "K": ro(f"{fam}-K")},
                                     cand, {"A": tok["A"], "B": tok["B_s"], "B2": tok["B2_s"]})
                s.update({"code": t["code"], "target_country": ctry["A"], "b_country": ctry["B_s"],
                          "b2_country": ctry["B2_s"]})
                families[fam].append(s)

    def summary(rows_, with_k2=False):
        out = {k: describe([x[k] for x in rows_]) for k in ("D_rel", "Dir", "Tgt", "Don", "Dmg_rel", "retained_K", "M_N")}
        if with_k2:
            out["Neg"] = describe([x["Neg"] for x in rows_])
        out["outcomes"] = {arm: dict(collections.Counter(x["outcome"][arm] for x in rows_)) for arm in rows_[0]["outcome"]}
        out["K_target_share"] = sum(x["outcome"]["K"] == "target" for x in rows_) / len(rows_)
        out["redirection"] = score.redirection(rows_)
        out["share_D_rel_above_0.25"] = sum(x["D_rel"] > 0.25 for x in rows_) / len(rows_)
        out["share_Dir_above_0.5"] = sum(x["Dir"] > 0.5 for x in rows_) / len(rows_)
        out["countries"] = {"target": len({x["target_country"] for x in rows_}),
                            "b": len({x["b_country"] for x in rows_}), "b2": len({x["b2_country"] for x in rows_})}
        return out

    common = [x for x in primary if x["subject_arms"]]
    return {
        "schema": "larql.gwbreadcrumb2.dev-report.v1",
        "evidence_status": "DEVELOPMENT, DESCRIPTIVE ONLY: no p-value, no decision, no confirmatory claim; "
                           "development changes no frozen rule",
        "primary_W_in": {"population": "all 272 primary targets", **summary(primary, with_k2=True),
                         "variance_shares_D_rel": score.variance_shares(primary, "D_rel", ("b_country",)),
                         "variance_shares_Dir": score.variance_shares(primary, "Dir", ("b_country", "b2_country"))},
        "W_in_on_common_population": {"population": "the 239 targets with subject-arm donors", **summary(common, with_k2=True)},
        "L26_reference": {"population": "all 272 primary targets",
                          "D_rel": describe([x["D_rel"] for x in l26]),
                          "retained_K": describe([x["retained_K"] for x in l26]),
                          "D_in_minus_D_L26": describe([x["D_in_minus_D_L26"] for x in l26]),
                          "outcomes_T": dict(collections.Counter(x["outcome_T"] for x in l26)),
                          "outcomes_K": dict(collections.Counter(x["outcome_K"] for x in l26))},
        "exploratory_subject_arms": {
            "status": "EXPLORATORY, donor-confounded; population: the 239 targets with subject-arm donors "
                      "(B_s, B2_s, C_s), which differ from the primary donors",
            **{fam: summary(v) for fam, v in families.items()}},
        "per_target": {"W_in": primary, "L26": l26, **{fam: v for fam, v in families.items()}},
    }


def do_treat(out_dir: Path, registered_seal: str) -> int:
    checks = verify()
    plan_path, seal_path = out_dir / "plan.json", out_dir / "seal" / "seal.json"
    if sha(seal_path) != registered_seal:
        raise SystemExit("INTEGRITY FAILURE: seal differs from its registered hash; no treatment")
    pre = json.loads((out_dir / "pretreatment.json").read_text())
    if pre["plan_sha256"] != sha(plan_path) or pre["seal_sha256"] != registered_seal:
        raise SystemExit("INTEGRITY FAILURE: plan or seal changed since sealing; no treatment")
    run_dir = out_dir / "run"
    run_dir.mkdir(parents=False)
    out_path, log_path = run_dir / "runner-out.jsonl", run_dir / "runlog.json"
    proc = pipe.run_runner(sq.RUNNER, plan_path, out_path, log_path)
    (run_dir / "runner-stderr.txt").write_text(proc.stderr)
    status = {"schema": "larql.gwbreadcrumb2.dev-integrity.v1", "checks_before": checks,
              "runner_returncode": proc.returncode}
    if proc.returncode != 0:
        status["result"] = "INTEGRITY FAILURE: runner refused or failed; nothing admitted"
        (out_dir / "integrity.json").write_text(json.dumps(status, indent=1, sort_keys=True) + "\n")
        print(status["result"], proc.stderr[-2000:])
        return 1
    base = sq.baseline_rows()
    try:
        rows = pipe.admit(seal_path, registered_seal, plan_path, out_path, log_path, base)
    except ValueError as e:
        status["result"] = f"INTEGRITY FAILURE at admission: {e}"
        (out_dir / "integrity.json").write_text(json.dumps(status, indent=1, sort_keys=True) + "\n")
        print(status["result"])
        return 1
    status["admitted"] = len(rows)
    print(f"admitted {len(rows)} targets", flush=True)
    seal = json.loads(seal_path.read_text())
    spots = seal["declared_spot_targets"]
    sp_path = out_dir / "spotcheck.json"
    sp = subprocess.run([str(sq.SPOT), plan_path, out_path, sp_path, *spots], capture_output=True, text=True, cwd=ROOT)
    (out_dir / "spotcheck-stderr.txt").write_text(sp.stderr)
    spot = json.loads(sp_path.read_text()) if sp_path.exists() else {"all_agree": False}
    status["spot_check"] = {"targets": spots, "all_agree": bool(spot.get("all_agree")), "spotcheck_sha256": sq.sha(sq.SPOT)}
    if not spot.get("all_agree"):
        status["result"] = "INTEGRITY FAILURE at the declared spot check; not analysed"
        (out_dir / "integrity.json").write_text(json.dumps(status, indent=1, sort_keys=True) + "\n")
        print(status["result"])
        return 1
    print("declared spot check agrees", flush=True)
    status["checks_after"] = verify()
    status["result"] = "ADMITTED AND SPOT-CHECKED"
    (out_dir / "integrity.json").write_text(json.dumps(status, indent=1, sort_keys=True) + "\n")
    report = analyse(json.loads(plan_path.read_text()), rows)
    report["integrity_sha256"] = sha(out_dir / "integrity.json")
    report["seal_sha256"] = registered_seal
    report["orchestrator_sha256"] = sha(__file__)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print("descriptive report written", flush=True)
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "seal":
        do_seal(Path(sys.argv[2]))
    elif cmd == "treat":
        sys.exit(do_treat(Path(sys.argv[2]), sys.argv[3]))
    else:
        raise SystemExit(__doc__)
