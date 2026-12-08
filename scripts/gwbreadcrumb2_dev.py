"""GW-BREADCRUMB-2 development (descriptive only): eligibility and cohort.

Pre-treatment only. Verifies every binding, admits the qualified baseline
output, applies the frozen eligibility rules 1–4 (`gwbreadcrumb2_score.
eligible`, GAP_MIN 1.0) and the frozen `development_cohort`, and records the
funnel and the cohort. No causal run, no outcome.

Usage: gwbreadcrumb2_dev.py OUT_DIR
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwbreadcrumb1 as design  # noqa: E402
import gwbreadcrumb2_baseline_qualify as bq  # noqa: E402
import gwbreadcrumb2_feasibility as feas  # noqa: E402
import gwbreadcrumb2_score as score  # noqa: E402
import gwbreadcrumb2_stage0 as stage0  # noqa: E402

sha = stage0.sha
QUAL_DIR = ROOT / "output/gw-breadcrumb-2/baseline-qual-01"
BASELINE_QUAL_SHA = "sha256:d3fc4abac5dd0cd1feaa93ca156cfa99b696bed6c00995a4893fddd74cb2bac7"
BASELINE_OUT_SHA = "sha256:ed0c3beb176a0e8f143466962af0973caaeaa5a5d0cc95a22592a5b4ca92e6fe"


def verify() -> dict:
    """Stage 2, stage 3, stage 0 and baseline-qualification bindings."""
    q = json.loads((QUAL_DIR / "qualification.json").read_text())
    checks = {
        **{f"frozen_{k}": v for k, v in stage0.check_bindings().items()},
        **{f"stage0_{k}": v for k, v in bq.check_executables().items()},
        "baseline_qualification_record": sha(QUAL_DIR / "qualification.json") == BASELINE_QUAL_SHA,
        "baseline_qualified": q["status"] == "qualified",
        "baseline_binary": sha(bq.BASELINE) == q["baseline_sha256"],
        "baseline_source": sha(bq.BASELINE_SRC) == q["baseline_source_sha256"],
        "baseline_output": sha(QUAL_DIR / "baseline-out.jsonl") == q["output_sha256"] == BASELINE_OUT_SHA,
        "baseline_plan": sha(QUAL_DIR / "plan.json") == q["plan_sha256"],
        "baseline_manifest": sha(QUAL_DIR / "baseline-out.jsonl.manifest.json") == q["manifest_sha256"],
    }
    if not all(checks.values()):
        raise SystemExit(f"INTEGRITY FAILURE: a binding differs: {checks}")
    return checks


def funnel(regions: list[dict], rows: list[dict], candidates: list[int]) -> tuple[set, dict, list]:
    """Rules 1–4 per region by the frozen code, with the first failing rule
    recorded; the rule split re-derives `path_length` and must agree with it."""
    by = {r["code"]: r for r in regions}
    cset = set(candidates)
    counts = collections.Counter()
    eligible, records = set(), []
    for row in rows:
        r = by[row["code"]]
        own = set(r["accepted"])
        cont = row["continuation"]
        k_frozen = design.path_length(cont, own, cset)
        # The first failing rule, for the funnel.
        if tuple(cont[:2]) != design.PREFIX:
            fail = "rule_1_not_located_in"
        else:
            after = cont[2:2 + design.HORIZON]
            first = next(((k, t) for k, t in enumerate(after) if t in cset), None)
            if first is None:
                fail = "rule_2_no_candidate_within_horizon"
            elif first[1] not in own:
                fail = "rule_2_first_candidate_not_own"
            elif first[0] < 1:
                fail = "rule_3_k_zero"
            else:
                fail = None
        if (fail is None) != (k_frozen is not None):
            raise SystemExit(f"INTEGRITY FAILURE: {row['code']}: funnel disagrees with path_length")
        if fail is None:
            a = row["answer"]
            if a is None or a["k"] != k_frozen:
                raise SystemExit(f"INTEGRITY FAILURE: {row['code']}: answer coordinate disagrees")
            e = score.eligible(cont, own, candidates, a["readout"])
            if e["k"] != k_frozen:
                raise SystemExit(f"INTEGRITY FAILURE: {row['code']}: eligible() k disagrees")
            fail = None if e["eligible"] else "rule_4_gap_below_1"
            gap = e["gap"]
        else:
            gap = None
        counts[fail or "eligible"] += 1
        if fail is None:
            eligible.add(row["code"])
        records.append({"code": row["code"], "country": r["country_code"], "k": k_frozen,
                        "gap": gap, "failed": fail})
    return eligible, dict(counts), records


def main(argv):
    out_dir = Path(argv[0])
    out_dir.mkdir(parents=False)
    checks = verify()
    rows = bq.admit(QUAL_DIR / "plan.json", QUAL_DIR / "baseline-out.jsonl")
    regions = feas.development_regions()
    if [r["code"] for r in regions] != [r["code"] for r in rows]:
        raise SystemExit("INTEGRITY FAILURE: baseline regions differ from the development inventory")
    candidates = json.loads(stage0.CANDIDATES.read_text())["candidate_token_ids"]
    eligible, counts, records = funnel(regions, rows, candidates)
    cohort = feas.development_cohort(regions, eligible)
    primary = cohort["primary"]["cohort"]
    secondary = cohort["secondary"]["cohort"]
    by = {r["code"]: r for r in regions}
    with_subject = [t for t, v in cohort["subject_arms"].items() if v]
    summary = {
        "schema": "larql.gwbreadcrumb2.dev-eligibility.v1",
        "evidence_status": "DEVELOPMENT (descriptive), pre-treatment: eligibility and cohort only",
        "checks": checks,
        "baseline": {"output_sha256": BASELINE_OUT_SHA, "qualification_sha256": BASELINE_QUAL_SHA},
        "funnel": {"regions": len(rows), **counts},
        "eligible": len(eligible),
        "eligible_countries": len({by[c]["country_code"] for c in eligible}),
        "primary": {"targets": len(primary),
                    "target_countries": len({by[r["target"]]["country_code"] for r in primary}),
                    "b_b2_countries": len({by[r[k]]["country_code"] for r in primary for k in ("b", "b2")}),
                    "concentration": feas.concentration(primary)},
        "exploratory_subject": {"targets_with_subject_donors": len(with_subject),
                                "targets_without": len(primary) - len(with_subject),
                                "secondary_rows": len(secondary)},
        "primary_unassigned_reasons": {k: v for k, v in cohort["primary"].items() if k != "cohort"},
    }
    (out_dir / "eligibility.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out_dir / "cohort.json").write_text(json.dumps(cohort, indent=1, sort_keys=True))
    summary["eligibility_records_sha256"] = sha(out_dir / "eligibility.jsonl")
    summary["cohort_sha256"] = sha(out_dir / "cohort.json")
    summary["script_sha256"] = sha(__file__)
    (out_dir / "eligibility-summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: summary[k] for k in ("funnel", "eligible", "eligible_countries", "primary",
                                               "exploratory_subject", "primary_unassigned_reasons")},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
