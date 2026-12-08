#!/usr/bin/env python3
"""GW-BREADCRUMB-2 stage 0: qualification of the production runner and the
spot checker, on previously exposed development pairs only.

Qualification only. No outcome of any foreign-donor arm is read for a
conclusion: records are checked for structure, interface and integrity, and
kept raw. Nothing here is development or confirmation evidence.

    python3 -I scripts/gwbreadcrumb2_stage0.py OUT_DIR

Writes into OUT_DIR (which must not exist): the plan, the runner output and
manifest, the spot-check report, every negative test's plan and refusal, and
`qualification.json`, the hash-bound runner qualification record.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import gwbreadcrumb1 as design  # noqa: E402
import gwbreadcrumb2_bound as bound  # noqa: E402
import gwbreadcrumb2_feasibility as feas  # noqa: E402
import gwbreadcrumb2_score as score  # noqa: E402

STAGE2_SHA = "sha256:fe327aa4e7401fa1889bcab5b2387e4b3ebe9d5cb77910baa920109cd95d18eb"
STAGE3_SHA = "sha256:da64404230a15d8889e728a5dbce1a803d460b53e41b239ed68040fd908050c5"
RUNNER = ROOT / "target/release/examples/gwbreadcrumb2_runner"
SPOT = ROOT / "target/release/examples/gwbreadcrumb2_spotcheck"
RUNNER_SRC = ROOT / "crates/larql-demos/examples/inference/gwbreadcrumb2_runner.rs"
SPOT_SRC = ROOT / "crates/larql-demos/examples/inference/gwbreadcrumb2_spotcheck.rs"
BASELINE = ROOT / "output/gw-breadcrumb-1/baseline/attempt-01/natural.jsonl"
SEALED1 = ROOT / "bench/gw-breadcrumb-1/sealed-protocol.json"
CANDIDATES = ROOT / "bench/gw-breadcrumb-2/candidate-set.json"
SEED = "larql-gwbreadcrumb2-stage0-v1"
TARGETS = 6
SPOT_TARGETS = 2
ROLES = ("B", "B2", "C", "C2", "B_s", "B2_s", "C_s")


def sha(path) -> str:
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank(code: str) -> str:
    return hashlib.sha256(json.dumps([SEED, code]).encode()).hexdigest()


def arm_names(n: int) -> list[str]:
    names = [f"W-in-{s}" for s in ("T", "T2", "K", "K2")] + ["L26-in-T", "L26-in-K"]
    for s in ("T", "T2", "K"):
        names += [f"W-subject-{s}", f"W-sclamp-{s}", f"W-comb-{s}"]
    return names + ["I-in", "I-subject", "I-sclamp", "I-comb", "I-L26"]


# ── bindings ──────────────────────────────────────────────────────────────

def check_bindings() -> dict:
    s2 = json.loads((ROOT / "bench/gw-breadcrumb-2/population-freeze.json").read_text())
    s3 = json.loads((ROOT / "bench/gw-breadcrumb-2/decision-freeze.json").read_text())
    checks = {
        "stage2_manifest": sha(ROOT / "bench/gw-breadcrumb-2/population-freeze.json") == STAGE2_SHA,
        "stage3_manifest": sha(ROOT / "bench/gw-breadcrumb-2/decision-freeze.json") == STAGE3_SHA,
        "stage2_files": all(sha(ROOT / p) == v for p, v in s2["implementation"].items()),
        "stage3_code": all(sha(ROOT / p) == v for p, v in s3["code"].items()),
        "stage3_tests": all(sha(ROOT / p) == v["sha256"] for p, v in s3["tests"].items()),
        "protocol": sha(ROOT / s3["protocol"]["path"]) == s3["protocol"]["sha256"],
        "candidate_set": sha(CANDIDATES) == s2["candidate_set"]["sha256"],
    }
    if not all(checks.values()):
        raise SystemExit(f"a frozen binding changed: {checks}")
    return checks


# ── qualification pairs ───────────────────────────────────────────────────

def build_plan() -> dict:
    regions = feas.development_regions()
    by_code = {r["code"]: r for r in regions}
    candidates = json.loads(CANDIDATES.read_text())["candidate_token_ids"]
    cset = set(candidates)
    baseline = {}
    with open(BASELINE, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            baseline[row["code"]] = row["continuation"]
    eligible, paths = set(), {}
    for code, cont in baseline.items():
        r = by_code.get(code)
        if r is None:
            continue
        k = design.path_length(cont, set(r["accepted"]), cset)
        if k is not None:
            eligible.add(code)
            paths[code] = cont[: len(design.PREFIX) + k + 1]
    primary = feas.assign(regions, eligible, target_cap=None, require_b2=True)
    secondary = feas.assign_secondary(regions, eligible, primary)
    sec = {row["target"]: row for row in secondary["cohort"]}
    chosen = sorted((row for row in primary["cohort"] if row["target"] in sec),
                    key=lambda row: rank(row["target"]))[:TARGETS]
    container = json.loads(SEALED1.read_text())["container"]
    targets = []
    for row in chosen:
        a = by_code[row["target"]]
        s = sec[row["target"]]
        roles = {"B": row["b"], "B2": row["b2"], "C": row["c"], "C2": row["c2"],
                 "B_s": s["b_s"], "B2_s": s["b2_s"], "C_s": s["c_s"]}
        targets.append({
            "code": a["code"], "token_ids": a["token_ids"], "path": paths[a["code"]],
            "arms": arm_names(len(a["token_ids"])),
            "donors": {role: {"code": c, "token_ids": by_code[c]["token_ids"]}
                       for role, c in roles.items()},
            # Country tokens for the frozen scoring interface; the runner
            # does not use them.
            "tokens": {"A": a["accepted"], **{role: by_code[c]["accepted"]
                                             for role, c in roles.items()}},
        })
    return {"schema": "larql.gwbreadcrumb2.runner-plan.v1", "container": container,
            "candidate_token_ids": candidates, "purpose": "stage-0 qualification only",
            "targets": targets}


# ── running ───────────────────────────────────────────────────────────────

def run(binary, args, cwd) -> subprocess.CompletedProcess:
    return subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True, cwd=cwd)


def admit(plan_path: Path, out_path: Path) -> list[dict]:
    """Admission-side completeness of a runner output (refuses with
    ValueError): manifest present and complete, hashes match, every target
    and every arm present with a well-formed readout."""
    manifest_path = Path(f"{out_path}.manifest.json")
    if not manifest_path.exists() or not out_path.exists():
        raise ValueError("REFUSED: incomplete run (no manifest or no output)")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("REFUSED: run not complete")
    if manifest.get("output_sha256") != sha(out_path) or manifest.get("plan_sha256") != sha(plan_path):
        raise ValueError("REFUSED: output or plan hash differs from the manifest")
    plan = json.loads(plan_path.read_text())
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    if [r["code"] for r in rows] != [t["code"] for t in plan["targets"]]:
        raise ValueError("REFUSED: targets missing or out of order")
    width = len(plan["candidate_token_ids"])
    for t, r in zip(plan["targets"], rows):
        if set(r["arms"]) != set(t["arms"]):
            raise ValueError(f"REFUSED: {t['code']}: arms missing")
        for name, rec in r["arms"].items():
            ro = rec["readout"]
            if (len(ro["candidate_logits"]) != width or not isinstance(ro["next"], int)
                    or not isinstance(ro["log_normalizer"], float)
                    or rec["firings"] != rec["replacements"]):
                raise ValueError(f"REFUSED: {t['code']} {name}: malformed record")
    return rows


def scoring_interface(plan: dict, rows: list[dict]) -> dict:
    """Every W-in arm family through the frozen scoring code; structure only.
    No outcome is returned or printed."""
    cand = plan["candidate_token_ids"]
    checked = 0
    for t, r in zip(plan["targets"], rows):
        tok = {k: set(v) for k, v in t["tokens"].items()}
        arms = {"N": r["natural"]["readout"], "T": r["arms"]["W-in-T"]["readout"],
                "T2": r["arms"]["W-in-T2"]["readout"], "K": r["arms"]["W-in-K"]["readout"],
                "K2": r["arms"]["W-in-K2"]["readout"]}
        q = score.per_target(arms, cand, {"A": tok["A"], "B": tok["B"], "B2": tok["B2"]})
        assert set(q["outcome"]) == set(arms) and all(o in score.OUTCOMES for o in q["outcome"].values())
        # T2 is classified against B2: the runner's T2 token, classified by
        # the frozen function with B2 as the donor, equals the record's.
        assert q["outcome"]["T2"] == score.classify(
            r["arms"]["W-in-T2"]["readout"]["next"], tok["A"], tok["B2"], cand)
        for key in ("D_rel", "Dir", "Tgt", "Don", "Dmg", "retained_K", "Neg"):
            assert isinstance(q[key], float)
        checked += 1
    return {"targets_scored": checked, "outcomes_read": False}


# ── negative tests ────────────────────────────────────────────────────────

def negative_tests(plan: dict, out_dir: Path) -> list[dict]:
    one = copy.deepcopy(plan)
    one["targets"] = one["targets"][:1]
    cases = []

    def case(name, mutate, expect, base=one):
        p = copy.deepcopy(base)
        mutate(p)
        cases.append((name, p, expect))

    t0 = lambda p: p["targets"][0]
    case("template head", lambda p: t0(p)["token_ids"].__setitem__(1, 999), "template head")
    case("P0 token", lambda p: t0(p)["token_ids"].__setitem__(-1, 999), "P0 is not")
    case("prefix tokens", lambda p: t0(p)["path"].__setitem__(1, 999), "located in")
    case("donor prompt length", lambda p: t0(p)["donors"]["C"]["token_ids"].insert(5, 7),
         "prompt length differs")
    case("donor coordinates", lambda p: t0(p)["donors"]["B"]["token_ids"].__setitem__(-1, 999),
         "coordinates")
    case("missing intervention (arm)", lambda p: t0(p)["arms"].remove("W-in-K2"),
         "full set")
    case("missing donor", lambda p: t0(p)["donors"].pop("C2"), "donor C2 missing")
    case("malformed record: candidates", lambda p: p.__setitem__("candidate_token_ids", []),
         "candidate_token_ids")
    case("malformed record: schema", lambda p: p.__setitem__("schema", "x"), "schema")
    case("donor is the target", lambda p: t0(p)["donors"]["B"].__setitem__("code", t0(p)["code"]),
         "is the target")
    case("mismatched carrier hash",
         lambda p: t0(p)["donors"]["B"].__setitem__(
             "expected_carrier_sha256", {"20|4": "sha256:" + "0" * 64}),
         "differs from its declared hash")
    results = []
    for name, p, expect in cases:
        d = out_dir / "negative" / name.replace(" ", "_").replace(":", "")
        d.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps(p))
        proc = run(RUNNER, [d / "plan.json", d / "out.jsonl"], ROOT)
        refused = proc.returncode != 0 and "REFUSED" in proc.stderr and expect in proc.stderr
        no_evidence = not (d / "out.jsonl").exists() and not Path(f"{d / 'out.jsonl'}.manifest.json").exists()
        (d / "stderr.txt").write_text(proc.stderr[-4000:])
        results.append({"case": name, "refused": refused, "no_evidence_written": no_evidence,
                        "expected": expect, "pass": refused and no_evidence})
    # The runner never overwrites.
    d = out_dir / "negative" / "output_exists"
    d.mkdir(parents=True)
    (d / "plan.json").write_text(json.dumps(one))
    (d / "out.jsonl").write_text("x\n")
    proc = run(RUNNER, [d / "plan.json", d / "out.jsonl"], ROOT)
    results.append({"case": "output exists", "refused": proc.returncode != 0 and "output exists" in proc.stderr,
                    "pass": proc.returncode != 0 and "output exists" in proc.stderr
                    and (d / "out.jsonl").read_text() == "x\n"})
    return results


def admission_negative_tests(plan_path: Path, out_path: Path, out_dir: Path) -> list[dict]:
    """Incomplete or altered runner outputs are refused by admission."""
    import shutil

    results = []

    def attempt(name, prepare):
        d = out_dir / "admission-negative" / name.replace(" ", "_")
        d.mkdir(parents=True)
        o = d / "out.jsonl"
        shutil.copy(out_path, o)
        shutil.copy(f"{out_path}.manifest.json", f"{o}.manifest.json")
        prepare(o)
        try:
            admit(plan_path, o)
            results.append({"case": name, "refused": False, "pass": False})
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            results.append({"case": name, "refused": True, "reason": str(e)[:200], "pass": True})

    attempt("no manifest", lambda o: Path(f"{o}.manifest.json").unlink())
    attempt("truncated output", lambda o: o.write_text(o.read_text().splitlines()[0] + "\n"))
    def drop_arm(o):
        rows = [json.loads(l) for l in o.read_text().splitlines()]
        rows[0]["arms"].pop("W-comb-K")
        o.write_text("".join(json.dumps(r) + "\n" for r in rows))
    attempt("missing arm, manifest hash stale", drop_arm)
    def drop_arm_rehash(o):
        drop_arm(o)
        m = json.loads(Path(f"{o}.manifest.json").read_text())
        m["output_sha256"] = sha(o)
        Path(f"{o}.manifest.json").write_text(json.dumps(m))
    attempt("missing arm, manifest re-hashed", drop_arm_rehash)
    def malformed(o):
        rows = [json.loads(l) for l in o.read_text().splitlines()]
        rows[0]["arms"]["W-in-T"]["readout"]["candidate_logits"] = []
        o.write_text("".join(json.dumps(r) + "\n" for r in rows))
        m = json.loads(Path(f"{o}.manifest.json").read_text())
        m["output_sha256"] = sha(o)
        Path(f"{o}.manifest.json").write_text(json.dumps(m))
    attempt("malformed readout", malformed)
    return results


# ── main ──────────────────────────────────────────────────────────────────

def main(argv):
    if len(argv) != 1:
        print("usage: OUT_DIR", file=sys.stderr)
        return 2
    out_dir = Path(argv[0])
    out_dir.mkdir(parents=False)
    bindings = check_bindings()
    plan = build_plan()
    plan_path = out_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))
    print(f"plan: {len(plan['targets'])} development targets", flush=True)

    out_path = out_dir / "runner-out.jsonl"
    proc = run(RUNNER, [plan_path, out_path], ROOT)
    (out_dir / "runner-stderr.txt").write_text(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"QUALIFICATION FAILURE: the runner refused or failed:\n{proc.stderr[-3000:]}")
    rows = admit(plan_path, out_path)
    interface = scoring_interface(plan, rows)
    print("runner complete; admission and scoring interface pass", flush=True)

    spot_codes = sorted((t["code"] for t in plan["targets"]),
                        key=lambda c: hashlib.sha256(json.dumps([SEED, "spot", c]).encode()).hexdigest())
    spot_codes = spot_codes[:SPOT_TARGETS]
    spot_path = out_dir / "spotcheck.json"
    sp = run(SPOT, [plan_path, out_path, spot_path, *spot_codes], ROOT)
    (out_dir / "spotcheck-stderr.txt").write_text(sp.stderr)
    spot = json.loads(spot_path.read_text()) if spot_path.exists() else {"all_agree": False}
    print(f"spot check: {spot.get('all_agree')}", flush=True)

    negatives = negative_tests(plan, out_dir)
    admission_negatives = admission_negative_tests(plan_path, out_path, out_dir)
    print(f"negative tests: {sum(r['pass'] for r in negatives)}/{len(negatives)} runner, "
          f"{sum(r['pass'] for r in admission_negatives)}/{len(admission_negatives)} admission",
          flush=True)

    passed = (proc.returncode == 0 and bool(spot.get("all_agree"))
              and all(r["pass"] for r in negatives) and all(r["pass"] for r in admission_negatives))
    record = {
        "schema": "larql.gwbreadcrumb2.runner-qualification.v1",
        "status": "qualified" if passed else "not_qualified",
        "runner_sha256": sha(RUNNER), "runner_source_sha256": sha(RUNNER_SRC),
        "spotcheck_sha256": sha(SPOT), "spotcheck_source_sha256": sha(SPOT_SRC),
        "stage0_script_sha256": sha(__file__),
        "bindings": {"stage2": STAGE2_SHA, "stage3": STAGE3_SHA, "checks": bindings},
        "plan_sha256": sha(plan_path), "output_sha256": sha(out_path),
        "runner_manifest_sha256": sha(f"{out_path}.manifest.json"),
        "targets": [t["code"] for t in plan["targets"]], "spot_targets": spot_codes,
        "checked": {
            "runner_gates_on_every_target": [
                "natural replay bit-identical (logit hashes, every K/V row)",
                "no firing in the natural run",
                "landing: one firing per declared address, carrier bit-equal to the injected vector",
                "locality: every position before the first replaced one untouched at every layer",
                "provenance at every replaced position and layer (W-arms: layer 0 target, 1-33 "
                "source; natural-sourced positions: target at every layer; L26: 0-26 target, "
                "27 donor)",
                "identity arms (I-in, I-subject, I-sclamp, I-comb, I-L26) bit-identical to natural",
                "no layer scale in the plan or on any write"],
            "arms_per_target": len(arm_names(len(plan["targets"][0]["token_ids"]))),
            "donor_kinds": list(ROLES),
            "admission": "manifest complete; output and plan hashes; every target and arm; "
                         "readout width and types",
            "scoring_interface": interface,
            "spot_check": spot, "negative_tests_runner": negatives,
            "negative_tests_admission": admission_negatives,
            "identical_prefix_rule": "exercised synthetically by the identity arms, where "
                                     "every replaced position's prefix is identical",
        },
        "unqualified": [
            "throughput and stability at confirmation scale (about 200 targets)",
            "the seal's donor key/value row hashes (the runner records them per arm; the seal "
            "step and admission re-verification against a seal are not yet built)",
            "the stage-9 admission script beyond the completeness checks here",
            "independence of the spot checker beyond the application level (same author, "
            "same VINDEX3 library)",
            "byte-level registry read-back (Google Drive refuses this session's credentials)"],
        "evidence_status": "qualification only; no foreign-donor outcome was read for a "
                           "conclusion; these records are not development or confirmation "
                           "evidence",
    }
    # The frozen decision accepts the record: dummy p-values, no claim.
    factors = json.loads((ROOT / "bench/gw-breadcrumb-2/calibration.modelfree.json")
                         .read_text())["readiness"]["primary_factors"]
    try:
        bound.decide_primary(1.0, 1.0, True, factors, record)
        record["decide_primary_accepts_record"] = passed
    except ValueError as e:
        record["decide_primary_accepts_record"] = False
        record["decide_primary_refusal"] = str(e)
    (out_dir / "qualification.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": record["status"], "runner_sha256": record["runner_sha256"],
                      "decide_primary_accepts_record": record["decide_primary_accepts_record"]}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
