#!/usr/bin/env python3
"""GW-BREADCRUMB-2 stage 3: the decision-procedure freeze manifest.

Every value is derived: code hashes are computed, the decision constants are
imported from `gwbreadcrumb2_bound`, the factor record is read from the
verified calibration output's readiness record and validated by
`parse_primary_factors`, and the test suites are run and their counts
recorded. Self-checks before anything is written: the stage-2 manifest and
every file it binds are unchanged; the calibration hash is the one given;
`decide_primary` refuses without a runner qualification record.

    python3 -I scripts/gwbreadcrumb2_freeze_decision.py STAGE2_SHA256 CALIBRATION_SHA256 OUT
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import gwbreadcrumb2_bound as bound  # noqa: E402

SCHEMA = "larql.gwbreadcrumb2.decision-freeze.v1"
STAGE2 = "bench/gw-breadcrumb-2/population-freeze.json"
CALIBRATION = "bench/gw-breadcrumb-2/calibration.modelfree.json"
PROTOCOL = "docs/gw-breadcrumb-2-protocol.md"
CODE = ("scripts/gwbreadcrumb2_bound.py", "scripts/gwbreadcrumb2_score.py",
        "scripts/gwbreadcrumb2_calibration.py", "scripts/gwbreadcrumb2_feasibility.py",
        "scripts/gwbreadcrumb2_population.py", "scripts/gwbreadcrumb1.py",
        "scripts/gwbreadcrumb1_bound.py", "scripts/gwbreadcrumb2_freeze_decision.py")
SUITES = ("bound", "score", "population", "feasibility", "calibration")


def sha(path) -> str:
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_suite(name: str) -> int:
    proc = subprocess.run([sys.executable, "-I", str(ROOT / f"scripts/test_gwbreadcrumb2_{name}.py")],
                          capture_output=True, text=True, cwd=ROOT)
    tail = proc.stderr.strip().splitlines()
    ran = next((int(m.group(1)) for line in tail if (m := re.match(r"Ran (\d+) test", line))), None)
    if proc.returncode != 0 or tail[-1] != "OK" or ran is None:
        raise AssertionError(f"suite {name} did not pass:\n{proc.stderr[-2000:]}")
    return ran


def build(stage2_sha: str, calibration_sha: str) -> dict:
    # ── stage 2 untouched ──
    assert sha(ROOT / STAGE2) == stage2_sha, "the stage-2 manifest is not the frozen one"
    stage2 = json.loads((ROOT / STAGE2).read_text(encoding="utf-8"))
    for path, digest in stage2["implementation"].items():
        assert sha(ROOT / path) == digest, f"a stage-2-bound file changed: {path}"
    assert sha(ROOT / stage2["protocol"]["path"]) == stage2["protocol"]["sha256"], \
        "the protocol changed since stage 2"
    for key in ("inventory", "candidate_set", "feasibility"):
        assert sha(ROOT / stage2[key]["path"]) == stage2[key]["sha256"], f"stage-2 {key} changed"
    # ── calibration and the factor record ──
    assert sha(ROOT / CALIBRATION) == calibration_sha, "calibration output is not the verified one"
    assert stage2["calibration"]["sha256"] == calibration_sha
    calibration = json.loads((ROOT / CALIBRATION).read_text(encoding="utf-8"))
    readiness = calibration["readiness"]
    assert readiness["primary"] == bound.PRIMARY_READY
    record = readiness["primary_factors"]
    factors = bound.parse_primary_factors(record)
    # ── the contract fails closed ──
    for runner in (None, {"status": "pending", "runner_sha256": "sha256:" + "0" * 64}):
        try:
            bound.decide_primary(0.0, 0.0, True, record, runner)
        except ValueError:
            pass
        else:
            raise AssertionError("decide_primary decided without a qualified runner")
    try:
        bound.decide_primary(0.0, 0.0, True, None, {"status": "qualified",
                                                    "runner_sha256": "sha256:" + "0" * 64})
    except ValueError:
        pass
    else:
        raise AssertionError("decide_primary decided without a factor record")
    tests = {name: run_suite(name) for name in SUITES}

    return {
        "schema": SCHEMA, "stage": 3, "status": "frozen_decision_procedure",
        "model_execution": "none",
        "population_freeze": {"path": STAGE2, "sha256": stage2_sha},
        "protocol": {"path": PROTOCOL, "sha256": sha(ROOT / PROTOCOL)},
        "calibration": {"path": CALIBRATION, "sha256": calibration_sha,
                        "readiness": readiness["primary"],
                        "worst_rates_at_chosen_factor": {
                            k: v["worst_rate"] for k, v in calibration["chosen"].items()}},
        "factor_record": record,
        "levels": {k: factors[k] * bound.ALPHA for k in bound.KINDS},
        "decision_rule": {
            "confirmatory": "W-in only",
            "sequence": ["G-in", "S-in", "S-in-dir"],
            "gate": {"k_floor": bound.K_FLOOR, "retained_floor": bound.RETAINED_FLOOR,
                     "implementation": "gwbreadcrumb2_score.gate"},
            "s_in": {"statistic": "mean D_rel", "threshold": bound.DELTA_REL,
                     "roles": ["A", "B"], "level": factors["weakening"] * bound.ALPHA},
            "s_in_dir": {"statistic": "mean Dir (B2 crossover), nats",
                         "threshold": bound.DELTA_DIR, "roles": ["A", "B", "B2"],
                         "level": factors["direction"] * bound.ALPHA,
                         "read_only_if": "S-in"},
            "estimator": "gwbreadcrumb2_bound.p_value_country (one country namespace, "
                         "multiple membership, role-aware df)",
            "inputs": "gwbreadcrumb2_bound.primary_inputs",
            "decision": "gwbreadcrumb2_bound.decide_primary",
            "alpha": bound.ALPHA},
        "fail_closed": {"requires_factor_record": True,
                        "requires_runner_record": {"status": "qualified",
                                                   "runner_sha256": "sha256:<64 hex>"},
                        "default_factor": None,
                        "checked": "decide_primary raised on a missing runner, a pending "
                                   "runner and a missing factor record"},
        "exploratory": {"arms": ["W-subject", "W-sclamp", "W-comb", "L26-in"],
                        "confirmatory_statements": None,
                        "reporting": "descriptive, nominal bounds, labelled exploratory "
                                     "and donor-confounded"},
        "guarantee": "simulated size <= 0.06 in the admitted calibration cases; "
                     "not a proved family-wise 0.05",
        "runner": {"qualified": False, "note": "stage 0 pending; this freeze does not "
                                                "qualify any runner"},
        "code": {p: sha(ROOT / p) for p in CODE},
        "tests": {f"scripts/test_gwbreadcrumb2_{n}.py": {"sha256": sha(
            ROOT / f"scripts/test_gwbreadcrumb2_{n}.py"), "ran_ok": tests[n]} for n in SUITES},
    }


def main(argv):
    if len(argv) != 3:
        print("usage: STAGE2_SHA256 CALIBRATION_SHA256 OUT", file=sys.stderr)
        return 2
    body = build(argv[0], argv[1])
    with open(argv[2], "x", encoding="utf-8") as handle:
        handle.write(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: body[k] for k in ("factor_record", "levels", "decision_rule", "tests",
                                           "code")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
