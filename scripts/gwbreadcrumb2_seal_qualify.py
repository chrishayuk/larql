"""GW-BREADCRUMB-2: qualify the seal and independent admission.

Qualification evidence only, on already exposed qualification examples: the
stage-0 v2 run (6 full-shape and 2 primary-only targets). No foreign-donor
outcome is read.

1. Every binding and the v2 executable pair are verified (before and after).
2. The seal executable seals the v2 plan's targets: natural runs and donors,
   carrier and key/value hashes, independent of the runner. The run log is
   reconstructed from the v2 qualification record: the runner ran before
   this seal existed, which is acceptable for qualification only. In
   development the seal precedes the run, and the orchestrator writes the
   log around the invocation.
3. Admission of the v2 output against the seal must pass for all 8 targets.
4. The declared spot check (one full, one primary-only, by seeded rank) runs
   after admission, in pipeline order.
5. Attacks: each copies the run, alters one fact, and (where the output is
   altered) re-hashes the runner manifest AND the run log, as a malicious
   writer would. Only the seal holds the truth, and admission must refuse.

Usage: gwbreadcrumb2_seal_qualify.py OUT_DIR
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
import gwbreadcrumb2_dev as dev  # noqa: E402
import gwbreadcrumb2_pipeline as pipe  # noqa: E402
import gwbreadcrumb2_stage0 as stage0  # noqa: E402

sha = pipe.sha
V2_DIR = ROOT / "output/gw-breadcrumb-2/stage0-v2-01"
V2_RECORD_SHA = "sha256:e24f3fd49a11928f7f85b92206774128b5e589c581d14a867aa6ee8808fc69ff"
RUNNER = ROOT / "target/release/examples/gwbreadcrumb2_runner_v2"
SPOT = ROOT / "target/release/examples/gwbreadcrumb2_spotcheck_v2"
SEED = "larql-gwbreadcrumb2-seal-qualify-v1"


# The intended refusal of each attack: the attack passes only when admission
# refuses it explicitly with this reason.
EXPECTED_REFUSAL = {
    "missing record (target dropped), re-hashed": "targets missing, extra or out of order",
    "truncated output, re-hashed": "targets missing, extra or out of order",
    "truncated record (arm kv field removed), re-hashed": "W-in-T: arm record incomplete",
    "no runner manifest": "incomplete run (no manifest or no output)",
    "manifest status not complete, log re-hashed": "runner manifest incomplete or does not bind",
    "undeclared arm on a primary-only target, re-hashed": "recorded arms differ from the sealed shape",
    "arm removed from a full target, re-hashed": "recorded arms differ from the sealed shape",
    "identity arm removed from a primary-only target, re-hashed": "recorded arms differ from the sealed shape",
    "altered donor assignment in the record, re-hashed": "recorded donors differ from the sealed assignment",
    "altered donor assignment in the plan, manifest and log re-hashed": "runner plan differs from the sealed plan",
    "roles B and B2 swapped in the record (carriers too), re-hashed": "recorded donors differ from the sealed assignment",
    "shape flag flipped in the plan, re-hashed": "runner plan differs from the sealed plan",
    "wrong carrier at one address, re-hashed": "W-in-T: carriers differ from the sealed sources",
    "arm carries another donor's real carriers, re-hashed": "W-in-T: carriers differ from the sealed sources",
    "donor capture carrier altered (C_s), re-hashed": "donor C_s carriers differ from the seal",
    "carrier moved to another address, re-hashed": "W-in-K: carriers differ from the sealed sources",
    "firing count altered (firings and replacements), re-hashed": "W-in-T: firings differ from the declared addresses",
    "K/V hash altered at layer 0, re-hashed": "W-in-T: key/value provenance at 0|",
    "K/V hash altered at layer 17, re-hashed": "W-in-T: key/value provenance at 17|",
    "W-in K/V replaced by the natural rows (no transplant), re-hashed": "W-in-T: key/value provenance at 1|",
    "L26 layer-27 K/V set to the target's, re-hashed": "L26-in-T: key/value provenance at 27|",
    "natural step logit hash altered, re-hashed": "natural step logits differ from the seal or the baseline",
    "natural readout altered, re-hashed": "natural readout differs from the qualified baseline",
    "identity readout altered, re-hashed": "I-in: identity does not reproduce the natural run",
    "identity flag false, re-hashed": "I-sclamp: identity does not reproduce the natural run",
    "natural replay flag removed, re-hashed": "natural replay not bit-exact",
    "malformed readout, re-hashed": "W-in-K2: malformed readout",
    "wrong executable identity (v1 runner in the run log)": "runner executable identity differs from the sealed runner",
    "runner binary changed during the run": "runner executable identity differs from the sealed runner",
    "seal evidence altered": "seal evidence differs from the seal",
    "seal evidence altered and the seal re-hashed (registered hash kept)": "seal differs from its registered hash",
    "seal assignment altered": "seal differs from its registered hash",
    "seal runner identity altered together with the log": "seal differs from its registered hash",
}


def verify() -> dict:
    checks = dev.verify()
    q = json.loads((V2_DIR / "qualification.json").read_text())
    v2 = {"v2_record": sha(V2_DIR / "qualification.json") == V2_RECORD_SHA,
          "v2_status": q["status"] == "qualified",
          "v2_runner": sha(RUNNER) == q["runner_sha256"],
          "v2_spotcheck": sha(SPOT) == q["spotcheck_sha256"],
          "v2_output": sha(V2_DIR / "runner-out.jsonl") == q["output_sha256"],
          "v2_plan": sha(V2_DIR / "plan.json") == q["plan_sha256"],
          "v2_manifest": sha(V2_DIR / "runner-out.jsonl.manifest.json") == q["runner_manifest_sha256"]}
    if not all(v2.values()):
        raise SystemExit(f"INTEGRITY FAILURE: {v2}")
    return {**checks, **v2}


def baseline_rows() -> dict:
    rows = bq.admit(dev.QUAL_DIR / "plan.json", dev.QUAL_DIR / "baseline-out.jsonl")
    return {r["code"]: r for r in rows}


def rank(code: str) -> str:
    return hashlib.sha256(json.dumps([SEED, code]).encode()).hexdigest()


def main(argv):
    out_dir = Path(argv[0])
    out_dir.mkdir(parents=False)
    before = verify()
    base = baseline_rows()
    q = json.loads((V2_DIR / "qualification.json").read_text())

    # The qualification run's inputs, copied in; the seal is built over them.
    run_dir = out_dir / "run"
    run_dir.mkdir()
    for f in ("plan.json", "runner-out.jsonl", "runner-out.jsonl.manifest.json"):
        shutil.copy(V2_DIR / f, run_dir / f)
    plan = json.loads((run_dir / "plan.json").read_text())
    full = sorted((t["code"] for t in plan["targets"] if t["subject_arms"]), key=rank)
    prim = sorted((t["code"] for t in plan["targets"] if not t["subject_arms"]), key=rank)
    spot_targets = full[:1] + prim[:1]
    seal_dir = out_dir / "seal"
    seal_dir.mkdir()
    seal_path = pipe.build_seal(
        run_dir / "plan.json", seal_dir,
        {"runner": q["runner_sha256"], "spotcheck": q["spotcheck_sha256"],
         "baseline": json.loads((dev.QUAL_DIR / "qualification.json").read_text())["baseline_sha256"]},
        {"stage2": stage0.STAGE2_SHA, "stage3": stage0.STAGE3_SHA, "baseline_output": dev.BASELINE_OUT_SHA,
         "baseline_qualification": dev.BASELINE_QUAL_SHA, "runner_qualification": V2_RECORD_SHA,
         "development_cohort": "sha256:397442c1fe84111cb6edf70919e3aa047101e8b39f1b420a5d72fd52ad9882b8"},
        spot_targets)
    seal_sha = sha(seal_path)
    # Run log reconstructed from the v2 record (qualification only).
    log = {"runner_path": str(RUNNER), "runner_sha256_before": q["runner_sha256"],
           "runner_sha256_after": q["runner_sha256"], "plan_sha256": q["plan_sha256"], "returncode": 0,
           "output_sha256": q["output_sha256"], "manifest_sha256": q["runner_manifest_sha256"],
           "reconstructed_from": V2_RECORD_SHA}
    (run_dir / "runlog.json").write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")
    print(f"seal {seal_sha}; spot targets {spot_targets}", flush=True)

    rows = pipe.admit(seal_path, seal_sha, run_dir / "plan.json", run_dir / "runner-out.jsonl",
                      run_dir / "runlog.json", base)
    print(f"admission: {len(rows)} targets admitted", flush=True)

    sp_path = out_dir / "spotcheck.json"
    sp = subprocess.run([str(SPOT), run_dir / "plan.json", run_dir / "runner-out.jsonl", sp_path, *spot_targets],
                        capture_output=True, text=True, cwd=ROOT)
    (out_dir / "spotcheck-stderr.txt").write_text(sp.stderr)
    spot = json.loads(sp_path.read_text()) if sp_path.exists() else {"all_agree": False}
    print(f"declared spot check: {spot.get('all_agree')}", flush=True)

    attacks = run_attacks(out_dir, seal_dir, run_dir, seal_sha, base, plan)
    print(f"attacks refused: {sum(a['pass'] for a in attacks)}/{len(attacks)}", flush=True)
    after = verify()

    passed = (len(rows) == 8 and bool(spot.get("all_agree")) and all(a["pass"] for a in attacks)
              and sum(not t["subject_arms"] for t in plan["targets"]) >= 2)
    record = {
        "schema": "larql.gwbreadcrumb2.seal-admission-qualification.v1",
        "status": "qualified" if passed else "not_qualified",
        "evidence_status": "QUALIFICATION EVIDENCE ONLY; exposed stage-0 v2 examples; no foreign-donor "
                           "outcome read; not development or confirmation evidence",
        "seal_executable_sha256": sha(pipe.SEAL_EXE), "seal_source_sha256": sha(pipe.SEAL_SRC),
        "admission_module_sha256": sha(pipe.__file__), "harness_sha256": sha(__file__),
        "seal_sha256": seal_sha, "targets": {t["code"]: t["subject_arms"] for t in plan["targets"]},
        "admitted": [r["code"] for r in rows], "declared_spot_targets": spot_targets, "spot_check": spot,
        "attacks": attacks, "bindings_before": before, "bindings_after": after,
        "admission_verifies": [
            "the seal against its registered hash; seal evidence and its manifest against the seal; "
            "seal evidence produced by the sealed seal executable",
            "runner plan against the sealed plan; runner identity from the orchestrator's run log "
            "(hashed before and after) against the sealed runner hash; output and manifest against the log",
            "targets complete and in order; shape, path, donor assignment against the seal",
            "donor carriers at every layer and position 4..n+1 against the seal evidence",
            "natural step logit hashes against the seal and the qualified baseline; natural readout "
            "against the qualified baseline; replay flag",
            "exact arm set per sealed shape, from admission's own arm table",
            "per arm: every address and carrier against the sealed source; firings = replacements = addresses",
            "per arm: key/value hash at every layer of every replaced position against the sealed run the "
            "provenance rule names (W: layer 0 target, 1-33 source; natural-sourced: target; L26: 0-26 "
            "target, 27 donor, 28-33 unconstrained)",
            "identity arms: readout equal to the natural readout, bit-exact flag",
            "readout well-formed"],
        "locality_assurance": "RUNNER-ONLY, NOT INDEPENDENTLY VERIFIED: the runner v2 gate (every position "
                              "before the first replaced one bit-equal to the natural run at every layer) "
                              "refuses otherwise; it is bound to the executed binary through the sealed runner "
                              "hash and the run log, and was qualified in stage 0 v2. Admission cannot verify it "
                              "from the record.",
        "not_admissible_from_the_record": [
            "locality (no key/value row before the first replaced position is recorded); it remains a "
            "qualified runner gate",
            "key/value rows at layers 28-33 under single-layer arms (unconstrained by the protocol)"],
        "unqualified": [
            "the run log here is reconstructed from the v2 record; the orchestrator's live run log "
            "(pipe.run_runner) is exercised first in development",
            "throughput at development scale (272 targets)",
            "independence: seal executable, runner and spot checker share one author and the VINDEX3 library"],
    }
    (out_dir / "qualification.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"seal/admission qualification: {record['status']}", flush=True)
    return 0 if passed else 1


def run_attacks(out_dir, seal_dir, run_dir, seal_sha, base, plan) -> list[dict]:
    results = []
    prim_i = next(i for i, t in enumerate(plan["targets"]) if not t["subject_arms"])
    full_i = 0

    def attempt(name, mutate):
        d = out_dir / "attacks" / name.replace(" ", "_").replace(",", "").replace("/", "-")
        sd, rd = d / "seal", d / "run"
        shutil.copytree(seal_dir, sd)
        shutil.copytree(run_dir, rd)
        # A mutation may return a replacement registered seal hash (a str);
        # any other return value is ignored.
        got = mutate(sd, rd)
        registered = got if isinstance(got, str) else seal_sha
        try:
            pipe.admit(sd / "seal.json", registered, rd / "plan.json", rd / "runner-out.jsonl",
                       rd / "runlog.json", base)
            results.append({"attack": name, "refused": False, "pass": False})
        except ValueError as e:
            want = EXPECTED_REFUSAL[name]
            results.append({"attack": name, "refused": True, "explicit": True, "reason": str(e)[:240],
                            "intended_reason": want, "pass": want in str(e)})
        except (KeyError, TypeError, json.JSONDecodeError) as e:
            # Refused, but not by an explicit admission check: counted as a failure.
            results.append({"attack": name, "refused": True, "explicit": False,
                            "reason": f"{type(e).__name__}: {e}"[:240], "pass": False})
        shutil.rmtree(d)  # copies only; the reason is recorded

    def rehash_all(rd):
        """A malicious writer: re-hash the runner manifest and the run log."""
        o = rd / "runner-out.jsonl"
        mp = Path(f"{o}.manifest.json")
        m = json.loads(mp.read_text())
        m["output_sha256"] = sha(o)
        mp.write_text(json.dumps(m))
        log = json.loads((rd / "runlog.json").read_text())
        log["output_sha256"], log["manifest_sha256"] = sha(o), sha(mp)
        (rd / "runlog.json").write_text(json.dumps(log))

    def rows_edit(f):
        def mutate(sd, rd):
            o = rd / "runner-out.jsonl"
            rows = [json.loads(l) for l in o.read_text().splitlines()]
            f(rows)
            o.write_text("".join(json.dumps(r) + "\n" for r in rows))
            rehash_all(rd)
        return mutate

    def other_hash(h):
        return "sha256:" + hashlib.sha256(h.encode()).hexdigest()

    def plan_edit(f):
        def mutate(sd, rd):
            p = json.loads((rd / "plan.json").read_text())
            f(p)
            (rd / "plan.json").write_text(json.dumps(p))
            m = json.loads((rd / "runner-out.jsonl.manifest.json").read_text())
            m["plan_sha256"] = sha(rd / "plan.json")
            (rd / "runner-out.jsonl.manifest.json").write_text(json.dumps(m))
            log = json.loads((rd / "runlog.json").read_text())
            log["plan_sha256"], log["manifest_sha256"] = sha(rd / "plan.json"), sha(rd / "runner-out.jsonl.manifest.json")
            (rd / "runlog.json").write_text(json.dumps(log))
        return mutate

    P, F = prim_i, full_i
    # Completeness
    attempt("missing record (target dropped), re-hashed", rows_edit(lambda rows: rows.pop(P)))
    attempt("truncated output, re-hashed", rows_edit(lambda rows: rows.__delitem__(slice(1, None))))
    attempt("truncated record (arm kv field removed), re-hashed",
            rows_edit(lambda rows: rows[P]["arms"]["W-in-T"].pop("kv_sha256")))
    attempt("no runner manifest", lambda sd, rd: Path(f"{rd / 'runner-out.jsonl'}.manifest.json").unlink())
    attempt("manifest status not complete, log re-hashed", lambda sd, rd: (
        (rd / "runner-out.jsonl.manifest.json").write_text(json.dumps(
            {**json.loads((rd / "runner-out.jsonl.manifest.json").read_text()), "status": "in_progress"})),
        rehash_all(rd)))
    # Arm sets
    attempt("undeclared arm on a primary-only target, re-hashed",
            rows_edit(lambda rows: rows[P]["arms"].__setitem__("W-subject-T", copy.deepcopy(rows[P]["arms"]["W-in-T"]))))
    attempt("arm removed from a full target, re-hashed", rows_edit(lambda rows: rows[F]["arms"].pop("W-sclamp-T2")))
    attempt("identity arm removed from a primary-only target, re-hashed",
            rows_edit(lambda rows: rows[P]["arms"].pop("I-comb")))
    # Assignments
    attempt("altered donor assignment in the record, re-hashed",
            rows_edit(lambda rows: rows[P]["donors"]["B"].__setitem__("code", rows[P]["donors"]["B2"]["code"])))
    attempt("altered donor assignment in the plan, manifest and log re-hashed",
            plan_edit(lambda p: p["targets"][P]["donors"]["B"].__setitem__("code", "XX.99")))
    attempt("roles B and B2 swapped in the record (carriers too), re-hashed",
            rows_edit(lambda rows: rows[P]["donors"].update(
                {"B": rows[P]["donors"]["B2"], "B2": rows[P]["donors"]["B"]})))
    attempt("shape flag flipped in the plan, re-hashed",
            plan_edit(lambda p: p["targets"][P].__setitem__("subject_arms", True)))
    # Carriers
    def wrong_carrier(rows):
        c = rows[P]["arms"]["W-in-T"]["carriers"]
        k = next(iter(c))
        c[k] = other_hash(c[k])
    attempt("wrong carrier at one address, re-hashed", rows_edit(wrong_carrier))
    def donor_carrier_swap(rows):
        """The arm carries B2's carrier where B's belongs, a real hash."""
        a = rows[P]["arms"]["W-in-T"]["carriers"]
        b2 = rows[P]["arms"]["W-in-T2"]["carriers"]
        for k in a:
            a[k] = b2[k]
    attempt("arm carries another donor's real carriers, re-hashed", rows_edit(donor_carrier_swap))
    def donor_record_carrier(rows):
        c = rows[F]["donors"]["C_s"]["carriers"]
        k = sorted(c)[-1]
        c[k] = other_hash(c[k])
    attempt("donor capture carrier altered (C_s), re-hashed", rows_edit(donor_record_carrier))
    def moved_address(rows):
        c = rows[P]["arms"]["W-in-K"]["carriers"]
        k = sorted(c)[3]
        l, p = k.split("|")
        c[f"{l}|{int(p) - 1}"] = c.pop(k)
    attempt("carrier moved to another address, re-hashed", rows_edit(moved_address))
    attempt("firing count altered (firings and replacements), re-hashed", rows_edit(lambda rows: (
        rows[P]["arms"]["W-in-T"].__setitem__("firings", rows[P]["arms"]["W-in-T"]["firings"] - 1),
        rows[P]["arms"]["W-in-T"].__setitem__("replacements", rows[P]["arms"]["W-in-T"]["replacements"] - 1))))
    # K/V provenance
    def kv_alter(layer):
        def f(rows):
            kv = rows[P]["arms"]["W-in-T"]["kv_sha256"]
            n = rows[P]["n"]
            kv[f"{layer}|{n + 1}"] = other_hash(kv[f"{layer}|{n + 1}"])
        return f
    attempt("K/V hash altered at layer 0, re-hashed", rows_edit(kv_alter(0)))
    attempt("K/V hash altered at layer 17, re-hashed", rows_edit(kv_alter(17)))
    def kv_target_for_donor(rows):
        """A W-in arm whose K/V equal the target's natural rows (an
        intervention that did not take), using real hashes from the identity arm."""
        rows[P]["arms"]["W-in-T"]["kv_sha256"] = copy.deepcopy(rows[P]["arms"]["I-in"]["kv_sha256"])
    attempt("W-in K/V replaced by the natural rows (no transplant), re-hashed", rows_edit(kv_target_for_donor))
    def l26_kv27(rows):
        n = rows[P]["n"]
        kv = rows[P]["arms"]["L26-in-T"]["kv_sha256"]
        kv[f"27|{n + 1}"] = rows[P]["arms"]["I-L26"]["kv_sha256"][f"27|{n + 1}"]
    attempt("L26 layer-27 K/V set to the target's, re-hashed", rows_edit(l26_kv27))
    # Natural and identity
    def nat_step(rows):
        s = rows[F]["natural"]["step_logit_sha256"]
        s[-1] = other_hash(s[-1])
    attempt("natural step logit hash altered, re-hashed", rows_edit(nat_step))
    attempt("natural readout altered, re-hashed", rows_edit(lambda rows: rows[F]["natural"]["readout"].__setitem__(
        "log_normalizer", rows[F]["natural"]["readout"]["log_normalizer"] + 1e-6)))
    attempt("identity readout altered, re-hashed", rows_edit(lambda rows: rows[P]["arms"]["I-in"]["readout"].__setitem__(
        "next", rows[P]["arms"]["I-in"]["readout"]["next"] + 1)))
    attempt("identity flag false, re-hashed",
            rows_edit(lambda rows: rows[P]["arms"]["I-sclamp"].__setitem__("identity_bit_exact", False)))
    attempt("natural replay flag removed, re-hashed",
            rows_edit(lambda rows: rows[P]["natural"].pop("replay_bit_exact")))
    attempt("malformed readout, re-hashed",
            rows_edit(lambda rows: rows[P]["arms"]["W-in-K2"]["readout"].__setitem__("candidate_logits", [])))
    # Executables and the seal
    def wrong_runner(sd, rd):
        log = json.loads((rd / "runlog.json").read_text())
        log["runner_sha256_before"] = log["runner_sha256_after"] = sha(ROOT / "target/release/examples/gwbreadcrumb2_runner")
        (rd / "runlog.json").write_text(json.dumps(log))
    attempt("wrong executable identity (v1 runner in the run log)", wrong_runner)
    def runner_changed(sd, rd):
        log = json.loads((rd / "runlog.json").read_text())
        log["runner_sha256_after"] = "sha256:" + "0" * 64
        (rd / "runlog.json").write_text(json.dumps(log))
    attempt("runner binary changed during the run", runner_changed)
    def seal_evidence(sd, rd):
        ev = sd / "seal-evidence.jsonl"
        lines = ev.read_text().splitlines()
        r = json.loads(lines[0])
        k = next(iter(r["carriers"]))
        r["carriers"][k] = other_hash(r["carriers"][k])
        lines[0] = json.dumps(r)
        ev.write_text("\n".join(lines) + "\n")
    attempt("seal evidence altered", seal_evidence)
    def seal_evidence_rehashed(sd, rd):
        seal_evidence(sd, rd)
        ev = sd / "seal-evidence.jsonl"
        m = json.loads(Path(f"{ev}.manifest.json").read_text())
        m["output_sha256"] = sha(ev)
        Path(f"{ev}.manifest.json").write_text(json.dumps(m))
        s = json.loads((sd / "seal.json").read_text())
        s["seal_evidence_sha256"], s["seal_evidence_manifest_sha256"] = sha(ev), sha(f"{ev}.manifest.json")
        (sd / "seal.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    attempt("seal evidence altered and the seal re-hashed (registered hash kept)", seal_evidence_rehashed)
    def seal_assignment(sd, rd):
        s = json.loads((sd / "seal.json").read_text())
        s["targets"][P]["donors"]["B"] = "XX.99"
        (sd / "seal.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    attempt("seal assignment altered", seal_assignment)
    def seal_runner(sd, rd):
        s = json.loads((sd / "seal.json").read_text())
        s["executables"]["runner"] = sha(ROOT / "target/release/examples/gwbreadcrumb2_runner")
        (sd / "seal.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
        wrong_runner(sd, rd)
    attempt("seal runner identity altered together with the log", seal_runner)
    if {r["attack"] for r in results} != set(EXPECTED_REFUSAL):
        raise SystemExit("an attack has no intended refusal, or an expectation has no attack")
    return results


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
