"""GW-BREADCRUMB-2 stage 0, v2: requalify the runner and spot checker for
two plan shapes (full, primary-only).

Qualification evidence only. It supersedes the stage-0 qualification for
future execution without modifying it: the v1 binaries, record and evidence
are untouched and re-verified.

- The six stage-0 targets (full shape) must reproduce the archived v1
  runner records byte for byte.
- At least two development targets without subject-arm donors run as
  primary-only (11 arms) from the frozen development cohort.
- Admission derives each target's arm and donor set from its shape, not
  from the plan's list or the runner's flags.
- The spot checker runs on both shapes.
- Negative tests: every v1 refusal plus shape faults; admission faults.
No foreign-donor outcome is read.

Usage: gwbreadcrumb2_stage0_v2.py OUT_DIR
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwbreadcrumb2_baseline_qualify as bq  # noqa: E402
import gwbreadcrumb2_bound as bound  # noqa: E402
import gwbreadcrumb2_dev as dev  # noqa: E402
import gwbreadcrumb2_feasibility as feas  # noqa: E402
import gwbreadcrumb2_stage0 as stage0  # noqa: E402

sha = stage0.sha
RUNNER = ROOT / "target/release/examples/gwbreadcrumb2_runner_v2"
SPOT = ROOT / "target/release/examples/gwbreadcrumb2_spotcheck_v2"
RUNNER_SRC = ROOT / "crates/larql-demos/examples/inference/gwbreadcrumb2_runner_v2.rs"
SPOT_SRC = ROOT / "crates/larql-demos/examples/inference/gwbreadcrumb2_spotcheck_v2.rs"
STAGE0_DIR = stage0.ROOT / "output/gw-breadcrumb-2/stage0-01"
DEV_DIR = ROOT / "output/gw-breadcrumb-2/dev-01"
COHORT_SHA = "sha256:397442c1fe84111cb6edf70919e3aa047101e8b39f1b420a5d72fd52ad9882b8"
ELIG_SHA = "sha256:489157c74b5d4fa582e09674b2a4e858502665f7110a5248cd5b25b198c11ea5"
SEED = "larql-gwbreadcrumb2-stage0-v2"
PRIMARY_ONLY_TARGETS = 2
SUBJECT_ROLES = ("B_s", "B2_s", "C_s")
PRIMARY_ROLES = ("B", "B2", "C", "C2")
IDENTITY = ("I-in", "I-subject", "I-sclamp", "I-comb", "I-L26")


def expected_arms(n: int, subject: bool) -> set[str]:
    """Independent of the runner: the 20 protocol arms, or the six W-in and
    L26-in arms with the five identity arms."""
    full = set(stage0.arm_names(n))
    if subject:
        return full
    return {"W-in-T", "W-in-T2", "W-in-K", "W-in-K2", "L26-in-T", "L26-in-K", *IDENTITY}


def expected_roles(subject: bool) -> set[str]:
    return set(PRIMARY_ROLES) | (set(SUBJECT_ROLES) if subject else set())


def rank(code: str) -> str:
    return hashlib.sha256(json.dumps([SEED, code]).encode()).hexdigest()


def build_plan() -> dict:
    """The six stage-0 targets as archived (now declaring subject_arms), then
    primary-only development targets from the frozen cohort."""
    old = json.loads((STAGE0_DIR / "plan.json").read_text())
    plan = copy.deepcopy(old)
    plan["purpose"] = "stage-0 v2 requalification only"
    for t in plan["targets"]:
        t["subject_arms"] = True
    if sha(DEV_DIR / "cohort.json") != COHORT_SHA or sha(DEV_DIR / "eligibility.jsonl") != ELIG_SHA:
        raise SystemExit("INTEGRITY FAILURE: development cohort or eligibility records changed")
    cohort = json.loads((DEV_DIR / "cohort.json").read_text())
    elig = {json.loads(l)["code"]: json.loads(l) for l in (DEV_DIR / "eligibility.jsonl").read_text().splitlines()}
    baseline = {json.loads(l)["code"]: json.loads(l)
                for l in (dev.QUAL_DIR / "baseline-out.jsonl").read_text().splitlines()}
    by = {r["code"]: r for r in feas.development_regions()}
    without = [row for row in cohort["primary"]["cohort"] if not cohort["subject_arms"][row["target"]]]
    chosen = sorted(without, key=lambda row: rank(row["target"]))[:PRIMARY_ONLY_TARGETS]
    for row in chosen:
        a = by[row["target"]]
        k = elig[a["code"]]["k"]
        roles = {"B": row["b"], "B2": row["b2"], "C": row["c"], "C2": row["c2"]}
        plan["targets"].append({
            "code": a["code"], "token_ids": a["token_ids"],
            "path": baseline[a["code"]]["continuation"][: 2 + k + 1],
            "subject_arms": False,
            "arms": sorted(expected_arms(len(a["token_ids"]), False)),
            "donors": {role: {"code": c, "token_ids": by[c]["token_ids"]} for role, c in roles.items()},
            "tokens": {"A": a["accepted"], **{role: by[c]["accepted"] for role, c in roles.items()}},
        })
    return plan


def run(binary, args) -> subprocess.CompletedProcess:
    return subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True, cwd=ROOT)


def admit(plan_path: Path, out_path: Path) -> list[dict]:
    """Admission against each target's declared shape."""
    mpath = Path(f"{out_path}.manifest.json")
    if not mpath.exists() or not out_path.exists():
        raise ValueError("REFUSED: incomplete run (no manifest or no output)")
    m = json.loads(mpath.read_text())
    if m.get("status") != "complete":
        raise ValueError("REFUSED: run not complete")
    if m.get("output_sha256") != sha(out_path) or m.get("plan_sha256") != sha(plan_path):
        raise ValueError("REFUSED: output or plan hash differs from the manifest")
    plan = json.loads(plan_path.read_text())
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    if [r["code"] for r in rows] != [t["code"] for t in plan["targets"]] or m.get("targets") != len(rows):
        raise ValueError("REFUSED: targets missing or out of order")
    width = len(plan["candidate_token_ids"])
    for t, r in zip(plan["targets"], rows):
        subject = t["subject_arms"]
        if not isinstance(subject, bool):
            raise ValueError(f"REFUSED: {t['code']}: no shape")
        want = expected_arms(len(t["token_ids"]), subject)
        if set(t["arms"]) != want or len(t["arms"]) != len(want):
            raise ValueError(f"REFUSED: {t['code']}: plan arm list differs from its shape")
        if set(r["arms"]) != want:
            raise ValueError(f"REFUSED: {t['code']}: recorded arms differ from its shape")
        if set(r["donors"]) != expected_roles(subject) or set(t["donors"]) != expected_roles(subject):
            raise ValueError(f"REFUSED: {t['code']}: donors differ from its shape")
        if r["natural"].get("replay_bit_exact") is not True:
            raise ValueError(f"REFUSED: {t['code']}: natural replay not recorded bit-exact")
        for name, rec in r["arms"].items():
            ro = rec["readout"]
            if (len(ro["candidate_logits"]) != width or not isinstance(ro["next"], int)
                    or not isinstance(ro["log_normalizer"], float)
                    or rec["firings"] != rec["replacements"] or len(rec["carriers"]) != rec["replacements"]):
                raise ValueError(f"REFUSED: {t['code']} {name}: malformed record")
            if name in IDENTITY and rec.get("identity_bit_exact") is not True:
                raise ValueError(f"REFUSED: {t['code']} {name}: identity not bit-exact")
    return rows


def negative_tests(plan: dict, out_dir: Path) -> list[dict]:
    full = copy.deepcopy(plan)
    full["targets"] = [t for t in full["targets"] if t["subject_arms"]][:1]
    prim = copy.deepcopy(plan)
    prim["targets"] = [t for t in prim["targets"] if not t["subject_arms"]][:1]
    t0 = lambda p: p["targets"][0]
    cases = [
        # v1 refusals, on a full target
        ("template head", full, lambda p: t0(p)["token_ids"].__setitem__(1, 999), "template head"),
        ("P0 token", full, lambda p: t0(p)["token_ids"].__setitem__(-1, 999), "P0 is not"),
        ("prefix tokens", full, lambda p: t0(p)["path"].__setitem__(1, 999), "located in"),
        ("donor prompt length", full, lambda p: t0(p)["donors"]["C"]["token_ids"].insert(5, 7), "prompt length differs"),
        ("donor coordinates", full, lambda p: t0(p)["donors"]["B"]["token_ids"].__setitem__(-1, 999), "coordinates"),
        ("missing arm (full)", full, lambda p: t0(p)["arms"].remove("W-in-K2"), "set for its shape"),
        ("missing donor (full)", full, lambda p: t0(p)["donors"].pop("C2"), "donor C2 missing"),
        ("empty candidates", full, lambda p: p.__setitem__("candidate_token_ids", []), "candidate_token_ids"),
        ("schema", full, lambda p: p.__setitem__("schema", "x"), "schema"),
        ("donor is the target", full, lambda p: t0(p)["donors"]["B"].__setitem__("code", t0(p)["code"]), "is the target"),
        # shape faults
        ("availability flag missing", prim, lambda p: t0(p).pop("subject_arms"), "availability flag"),
        ("availability flag not boolean", prim, lambda p: t0(p).__setitem__("subject_arms", "no"), "availability flag"),
        ("partial subject donors (full without C_s)", full, lambda p: t0(p)["donors"].pop("C_s"), "donor C_s missing"),
        ("subject donor on primary-only", prim,
         lambda p: t0(p)["donors"].__setitem__("B_s", copy.deepcopy(t0(p)["donors"]["B"])), "unexpected donor B_s"),
        ("unknown donor role", prim,
         lambda p: t0(p)["donors"].__setitem__("X", copy.deepcopy(t0(p)["donors"]["B"])), "unexpected donor X"),
        ("missing primary donor (primary-only)", prim, lambda p: t0(p)["donors"].pop("C2"), "donor C2 missing"),
        ("primary-only declaring all 20 arms", prim,
         lambda p: t0(p).__setitem__("arms", sorted(stage0.arm_names(len(t0(p)["token_ids"])))), "set for its shape"),
        ("full declaring the 11 arms", full,
         lambda p: t0(p).__setitem__("arms", sorted(expected_arms(len(t0(p)["token_ids"]), False))), "set for its shape"),
        ("flag true with four donors and 11 arms", prim, lambda p: t0(p).__setitem__("subject_arms", True), "set for its shape"),
        ("flag false on a full target", full, lambda p: t0(p).__setitem__("subject_arms", False), "set for its shape"),
        ("extra arm", prim, lambda p: t0(p)["arms"].append("W-in-Z"), "set for its shape"),
        ("repeated arm", prim, lambda p: t0(p)["arms"].append("W-in-T"), "set for its shape"),
        ("missing identity arm (primary-only)", prim, lambda p: t0(p)["arms"].remove("I-comb"), "set for its shape"),
        ("donor map not an object", prim, lambda p: t0(p).__setitem__("donors", []), "no donor map"),
        ("mismatched carrier hash (primary-only)", prim,
         lambda p: t0(p)["donors"]["B"].__setitem__("expected_carrier_sha256", {"20|4": "sha256:" + "0" * 64}),
         "differs from its declared hash"),
    ]
    results = []
    for name, base, mutate, expect in cases:
        p = copy.deepcopy(base)
        mutate(p)
        d = out_dir / "negative" / name.replace(" ", "_").replace("(", "").replace(")", "")
        d.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps(p))
        proc = run(RUNNER, [d / "plan.json", d / "out.jsonl"])
        (d / "stderr.txt").write_text(proc.stderr[-4000:])
        refused = proc.returncode != 0 and "REFUSED" in proc.stderr and expect in proc.stderr
        nothing = not (d / "out.jsonl").exists() and not Path(f"{d / 'out.jsonl'}.manifest.json").exists()
        results.append({"case": name, "expected": expect, "refused": refused,
                        "no_evidence_written": nothing, "pass": refused and nothing})
    # The runner never overwrites.
    d = out_dir / "negative" / "output_exists"
    d.mkdir(parents=True)
    (d / "plan.json").write_text(json.dumps(prim))
    (d / "out.jsonl").write_text("x\n")
    proc = run(RUNNER, [d / "plan.json", d / "out.jsonl"])
    ok = proc.returncode != 0 and "output exists" in proc.stderr and (d / "out.jsonl").read_text() == "x\n"
    results.append({"case": "output exists", "refused": ok, "pass": ok})
    return results


def admission_negative_tests(plan_path: Path, out_path: Path, out_dir: Path) -> list[dict]:
    results = []
    plan = json.loads(plan_path.read_text())
    prim_index = next(i for i, t in enumerate(plan["targets"]) if not t["subject_arms"])

    def rehash(o):
        m = json.loads(Path(f"{o}.manifest.json").read_text())
        m["output_sha256"] = sha(o)
        Path(f"{o}.manifest.json").write_text(json.dumps(m))

    def edit(f, re_hash=True):
        def prepare(o):
            rows = [json.loads(l) for l in o.read_text().splitlines()]
            f(rows)
            o.write_text("".join(json.dumps(r) + "\n" for r in rows))
            if re_hash:
                rehash(o)
        return prepare

    def attempt(name, prepare):
        d = out_dir / "admission-negative" / name.replace(" ", "_").replace(",", "")
        d.mkdir(parents=True)
        o = d / "out.jsonl"
        shutil.copy(out_path, o)
        shutil.copy(f"{out_path}.manifest.json", f"{o}.manifest.json")
        prepare(o)
        try:
            admit(plan_path, o)
            results.append({"case": name, "refused": False, "pass": False})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            results.append({"case": name, "refused": True, "reason": str(e)[:200], "pass": True})

    attempt("no manifest", lambda o: Path(f"{o}.manifest.json").unlink())
    attempt("truncated output", lambda o: o.write_text(o.read_text().splitlines()[0] + "\n"))
    attempt("truncated, manifest re-hashed",
            lambda o: (o.write_text(o.read_text().splitlines()[0] + "\n"), rehash(o)))
    attempt("full target missing a subject arm, stale hash", edit(lambda rows: rows[0]["arms"].pop("W-comb-K"), False))
    attempt("full target missing a subject arm, re-hashed", edit(lambda rows: rows[0]["arms"].pop("W-comb-K")))
    attempt("primary-only target with a subject arm added, re-hashed",
            edit(lambda rows: rows[prim_index]["arms"].__setitem__(
                "W-subject-T", copy.deepcopy(rows[prim_index]["arms"]["W-in-T"]))))
    attempt("primary-only target missing an identity arm, re-hashed",
            edit(lambda rows: rows[prim_index]["arms"].pop("I-sclamp")))
    attempt("primary-only target with a subject donor record, re-hashed",
            edit(lambda rows: rows[prim_index]["donors"].__setitem__(
                "C_s", copy.deepcopy(rows[prim_index]["donors"]["C"]))))
    attempt("identity not bit-exact, re-hashed",
            edit(lambda rows: rows[prim_index]["arms"]["I-in"].__setitem__("identity_bit_exact", False)))
    attempt("malformed readout, re-hashed",
            edit(lambda rows: rows[prim_index]["arms"]["W-in-T"]["readout"].__setitem__("candidate_logits", [])))
    return results


def main(argv):
    if len(argv) != 1:
        print("usage: OUT_DIR", file=sys.stderr)
        return 2
    out_dir = Path(argv[0])
    out_dir.mkdir(parents=False)
    before = dev.verify()
    plan = build_plan()
    plan_path = out_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))
    shapes = {t["code"]: ("full" if t["subject_arms"] else "primary-only") for t in plan["targets"]}
    print(f"plan: {shapes}", flush=True)

    out_path = out_dir / "runner-out.jsonl"
    proc = run(RUNNER, [plan_path, out_path])
    (out_dir / "runner-stderr.txt").write_text(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"QUALIFICATION FAILURE: the runner refused or failed:\n{proc.stderr[-3000:]}")
    rows = admit(plan_path, out_path)
    # The six full targets: byte-identical to the archived v1 records.
    v1_lines = (STAGE0_DIR / "runner-out.jsonl").read_text().splitlines()
    v2_lines = out_path.read_text().splitlines()
    v1_identity = [{"code": json.loads(a)["code"], "byte_identical": a == b} for a, b in zip(v1_lines, v2_lines)]
    interface = stage0.scoring_interface(plan, rows)
    print(f"runner complete; v1 byte identity {sum(x['byte_identical'] for x in v1_identity)}/{len(v1_lines)}; "
          f"scoring interface {interface}", flush=True)

    full_codes = sorted((t["code"] for t in plan["targets"] if t["subject_arms"]),
                        key=lambda c: hashlib.sha256(json.dumps([SEED, "spot", c]).encode()).hexdigest())
    spot_codes = full_codes[:1] + [t["code"] for t in plan["targets"] if not t["subject_arms"]]
    spot_path = out_dir / "spotcheck.json"
    sp = run(SPOT, [plan_path, out_path, spot_path, *spot_codes])
    (out_dir / "spotcheck-stderr.txt").write_text(sp.stderr)
    spot = json.loads(spot_path.read_text()) if spot_path.exists() else {"all_agree": False}
    print(f"spot check {spot_codes}: {spot.get('all_agree')}", flush=True)

    negatives = negative_tests(plan, out_dir)
    admission_negatives = admission_negative_tests(plan_path, out_path, out_dir)
    print(f"negative tests: {sum(r['pass'] for r in negatives)}/{len(negatives)} runner, "
          f"{sum(r['pass'] for r in admission_negatives)}/{len(admission_negatives)} admission", flush=True)
    after = dev.verify()

    passed = (all(x["byte_identical"] for x in v1_identity) and len(v1_identity) == 6
              and sum(not t["subject_arms"] for t in plan["targets"]) >= 2
              and bool(spot.get("all_agree")) and all(r["pass"] for r in negatives)
              and all(r["pass"] for r in admission_negatives))
    record = {
        "schema": "larql.gwbreadcrumb2.runner-qualification.v2",
        "status": "qualified" if passed else "not_qualified",
        "runner_sha256": sha(RUNNER), "runner_source_sha256": sha(RUNNER_SRC),
        "spotcheck_sha256": sha(SPOT), "spotcheck_source_sha256": sha(SPOT_SRC),
        "harness_sha256": sha(__file__),
        "supersedes": {
            "record_sha256": stage0_record_sha(),
            "registry": {"run": "RUN-20261115-154911-01188", "artifact": 2471},
            "scope": "supersedes the stage-0 pair for future development and confirmation execution; "
                     "the stage-0 record stays valid for what it tested (full-shape targets) and is "
                     "not modified; it did not qualify primary-only targets",
        },
        "shapes": {"full": "donors B, B2, C, C2, B_s, B2_s, C_s; 20 arms",
                   "primary-only": "donors B, B2, C, C2 exactly; W-in-T/T2/K/K2, L26-in-T/K and the five "
                                   "identity arms (11); subject arms unavailable"},
        "bindings_before": before, "bindings_after": after,
        "plan_sha256": sha(plan_path), "output_sha256": sha(out_path),
        "runner_manifest_sha256": sha(f"{out_path}.manifest.json"),
        "targets": shapes, "spot_targets": spot_codes,
        "checked": {
            "v1_byte_identity_full_targets": v1_identity,
            "runner_gates_on_every_target_both_shapes": stage0_gates(),
            "admission": "per declared shape, derived independently: plan arm list, recorded arms, "
                         "donor set, replay and identity flags, readout width and types, firings = "
                         "replacements = carriers",
            "scoring_interface": interface,
            "spot_check": spot, "negative_tests_runner": negatives,
            "negative_tests_admission": admission_negatives,
        },
        "unqualified": [
            "throughput and stability at development and confirmation scale",
            "the seal step and admission re-verification against a seal (to be built next)",
            "spot-checker independence beyond the application level (same author, same VINDEX3 library)",
            "byte-level registry read-back"],
        "evidence_status": "QUALIFICATION EVIDENCE ONLY; no foreign-donor outcome read; "
                           "not development or confirmation evidence",
    }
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


def stage0_record_sha() -> str:
    return sha(STAGE0_DIR / "qualification.json")


def stage0_gates() -> list[str]:
    return json.loads((STAGE0_DIR / "qualification.json").read_text())["checked"]["runner_gates_on_every_target"]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
