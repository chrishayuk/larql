"""GW-TEMPLATE-FACTORIAL test 2 (relation switching): the bound execution.

    gwtemplate_test2_run.py bind OUT_DIR
        Fails closed unless every gate passes:
        - the test 2 qualification record is `qualified`;
        - it binds the current runner, spot check, seal executable,
          admission module, plan builder, audit and their sources, and
          those equal the stage 3 qualification's;
        - the test 2 plan rebuilds byte-identically to the reviewed plan
          (test2-plan-01), passes the runner's --check and passes the
          independent semantic audit;
        - the analysis, audit and binding-audit tests pass.
        It writes OUT_DIR/binding.json, plan.json and seal-plan.json, and
        declares the spot-check targets (salted hash) before inference.

    gwtemplate_test2_run.py execute OUT_DIR
        NOT AUTHORISED until the owner approves execution. Re-verifies every
        bound hash, then:
        1. seals every run;
        2. writes plan-sealed.json (with declared donor carriers) and runs
           --check;
        3. runs the qualified runner;
        4. admits every record;
        5. runs the spot check;
        6. applies the bound analysis.
        It writes integrity.json and report.json. It never overwrites or
        resumes.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test2_analyze as analysis  # noqa: E402
import gwtemplate_test2_audit as plan_audit  # noqa: E402
import gwtemplate_test2_plan as t2plan  # noqa: E402
import gwtemplate_xpos_admit as admission  # noqa: E402

QUAL = ROOT / "output/gw-template-factorial/test2-qual-02/qualification.json"
STAGE3 = ROOT / "output/gw-template-factorial/xpos-qual-02/qualification.json"
REVIEWED = ROOT / "output/gw-template-factorial/test2-plan-01"
BASE = ROOT / "output/gw-template-factorial/baseline-01"
SPOT_SALT = "gw-template-factorial/test2-spotcheck/v1|"
SPOT_N = 4
BOUND_FILES = {
    "runner": "target/release/examples/gwtemplate_xpos_runner",
    "runner_source": "crates/larql-demos/examples/inference/gwtemplate_xpos_runner.rs",
    "spotcheck": "target/release/examples/gwtemplate_xpos_spotcheck",
    "spotcheck_source": "crates/larql-demos/examples/inference/gwtemplate_xpos_spotcheck.rs",
    "seal": "target/release/examples/gwbreadcrumb2_seal",
    "admission": "scripts/gwtemplate_xpos_admit.py",
    "stage3_harness": "scripts/gwtemplate_xpos_qualify.py",
    "stage3_record": str(STAGE3.relative_to(ROOT)),
    "qualification_harness": "scripts/gwtemplate_test2_qualify.py",
    "qualification_record": str(QUAL.relative_to(ROOT)),
    "feasibility": "scripts/gwtemplate_test2_feasibility.py",
    "plan_builder": "scripts/gwtemplate_test2_plan.py",
    "plan_audit": "scripts/gwtemplate_test2_audit.py",
    "plan_audit_tests": "scripts/test_gwtemplate_test2_audit.py",
    "population": "output/gw-template-factorial/test1-population-01.json",
    "reviewed_plan": "output/gw-template-factorial/test2-plan-01/plan.json",
    "reviewed_seal_plan": "output/gw-template-factorial/test2-plan-01/seal-plan.json",
    "reviewed_ledger": "output/gw-template-factorial/test2-plan-01/ledger.json",
    "analysis": "scripts/gwtemplate_test2_analyze.py",
    "analysis_tests": "scripts/test_gwtemplate_test2_analyze.py",
    "design_test2": "docs/gw-template-factorial-test2-design.md",
    "design_r4": "docs/gw-template-factorial-design.md",
    "baseline_plan": "output/gw-template-factorial/baseline-01/plan.json",
    "baseline_out": "output/gw-template-factorial/baseline-01/run/baseline-out.jsonl",
    "orchestrator": "scripts/gwtemplate_test2_run.py",
    "binding_audit_tests": "scripts/test_gwtemplate_test2_run.py",
}
TESTS = ("scripts/test_gwtemplate_test2_analyze.py", "scripts/test_gwtemplate_test2_audit.py",
         "scripts/test_gwtemplate_test2_run.py")
QUAL_KEYS = {"executable_sha256": "runner", "executable_source_sha256": "runner_source",
             "spotcheck_sha256": "spotcheck", "spotcheck_source_sha256": "spotcheck_source",
             "seal_executable_sha256": "seal", "admission_sha256": "admission",
             "harness_sha256": "qualification_harness", "plan_builder_sha256": "plan_builder",
             "audit_sha256": "plan_audit", "stage3_record_sha256": "stage3_record"}


def sha(p) -> str:
    return "sha256:" + hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fail(msg: str):
    raise SystemExit(f"FAIL CLOSED: {msg}")


def file_hashes(root: Path = ROOT) -> dict:
    return {k: {"path": v, "sha256": sha(root / v)} for k, v in BOUND_FILES.items()}


def run(args, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=ROOT, **kw)


def spot_targets(plan: dict) -> list[str]:
    ids = [t["id"] for t in plan["targets"]]
    return sorted(sorted(ids, key=lambda i: hashlib.sha256((SPOT_SALT + i).encode()).hexdigest())[:SPOT_N])


def bind(out: Path) -> int:
    out.mkdir(parents=False)
    rec = json.loads(QUAL.read_text())
    gates = {"qualification_status": rec.get("status") == "qualified"}
    for k, f in QUAL_KEYS.items():
        gates[f"qualification {k}"] = rec.get(k) == sha(ROOT / BOUND_FILES[f])
    plan, seal, _ = t2plan.build()
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (out / "seal-plan.json").write_text(json.dumps(seal, indent=1) + "\n")
    gates["plan_equals_reviewed"] = sha(out / "plan.json") == sha(REVIEWED / "plan.json")
    gates["seal_plan_equals_reviewed"] = sha(out / "seal-plan.json") == sha(REVIEWED / "seal-plan.json")
    gates["plan_check"] = run([ROOT / BOUND_FILES["runner"], "--check", out / "plan.json"]).returncode == 0
    gates["plan_audit"] = plan_audit.audit(plan) == []
    for t in TESTS:
        gates[f"tests {t}"] = run([sys.executable, ROOT / t]).returncode == 0
    if not all(gates.values()):
        (out / "binding-refused.json").write_text(json.dumps(gates, indent=1) + "\n")
        fail(f"gates {[k for k, v in gates.items() if not v]}")
    binding = {
        "schema": "larql.gwtemplate.test2-binding.v1",
        "status": "bound before inference; test 2 relation switching, option B (L1, L16), window and word maps; "
                  "no test 3, shifted prefix or holdout",
        "plan_sha256": sha(out / "plan.json"), "seal_plan_sha256": sha(out / "seal-plan.json"),
        "targets": len(plan["targets"]), "arms": sum(len(t["arms"]) for t in plan["targets"]),
        "spot_check_targets": spot_targets(plan),
        "analysis_constants": {"bootstrap": analysis.BOOT, "seed": analysis.SEED},
        "files": file_hashes(), "gates": gates,
    }
    (out / "binding.json").write_text(json.dumps(binding, indent=1, sort_keys=True) + "\n")
    print(f"bound: plan {binding['plan_sha256']}, binding {sha(out / 'binding.json')}")
    return 0


def binding_differences(out: Path, root: Path = ROOT) -> list[str]:
    b = json.loads((out / "binding.json").read_text())
    diffs = [k for k, v in b["files"].items()
             if not (root / v["path"]).exists() or sha(root / v["path"]) != v["sha256"]]
    for name, key in (("plan.json", "plan_sha256"), ("seal-plan.json", "seal_plan_sha256")):
        if not (out / name).exists() or sha(out / name) != b[key]:
            diffs.append(name)
    return diffs


def new_run_dir(out: Path) -> Path:
    r = out / "run"
    if r.exists():
        fail("an execution already exists in this directory; an execution never overwrites or resumes")
    r.mkdir()
    return r


def execute(out: Path) -> int:
    b = json.loads((out / "binding.json").read_text())
    diffs = binding_differences(out)
    if diffs:
        fail(f"bound files changed: {diffs}")
    rd = new_run_dir(out)
    exe = lambda k: ROOT / b["files"][k]["path"]  # noqa: E731
    print("sealing", flush=True)
    s = run([exe("seal"), out / "seal-plan.json", rd / "seal.jsonl"])
    if s.returncode != 0:
        (rd / "seal-stderr.txt").write_text(s.stderr)
        fail("the seal failed")
    seal = admission.seal_index(admission.load_jsonl(rd / "seal.jsonl"))
    plan = json.loads((out / "plan.json").read_text())
    for rid in {a["donor_run"] for t in plan["targets"] for a in t["arms"]}:
        plan["runs"][rid]["expected_carrier_sha256"] = dict(seal[rid]["carriers"])
    (rd / "plan-sealed.json").write_text(json.dumps(plan, indent=1) + "\n")
    if run([exe("runner"), "--check", rd / "plan-sealed.json"]).returncode != 0:
        fail("the sealed plan does not pass --check")
    print(f"running {b['targets']} targets, {b['arms']} arms", flush=True)
    with open(rd / "runner-stderr.txt", "w") as err:
        p = subprocess.run([str(exe("runner")), str(rd / "plan-sealed.json"), str(rd / "runner-out.jsonl")],
                           stdout=subprocess.DEVNULL, stderr=err, cwd=ROOT)
    if p.returncode != 0:
        fail("the runner refused or failed; see run/runner-stderr.txt")
    m = json.loads((rd / "runner-out.jsonl.manifest.json").read_text())
    if m.get("executable_sha256") != b["files"]["runner"]["sha256"]:
        fail("the manifest names a different runner")
    rows = admission.load_jsonl(rd / "runner-out.jsonl")
    fails = admission.admit(plan, seal, rows)
    sp = run([exe("spotcheck"), rd / "plan-sealed.json", rd / "runner-out.jsonl", rd / "spotcheck.json",
              *b["spot_check_targets"]])
    spot = json.loads((rd / "spotcheck.json").read_text()) if sp.returncode == 0 else {"result": "ERROR"}
    after = [k for k, v in b["files"].items() if sha(ROOT / v["path"]) != v["sha256"]]
    integrity = {"admitted": len(rows) if not fails else 0, "admission_failures": fails[:200],
                 "n_admission_failures": len(fails), "spot_check": spot.get("result"),
                 "bound_files_changed_after": after, "seal_sha256": sha(rd / "seal.jsonl"),
                 "output_sha256": sha(rd / "runner-out.jsonl"),
                 "manifest_sha256": sha(rd / "runner-out.jsonl.manifest.json"),
                 "binding_sha256": sha(out / "binding.json")}
    integrity["result"] = "PASSED" if not fails and not after and spot.get("result") == "REPRODUCED" else "FAILED"
    (out / "integrity.json").write_text(json.dumps(integrity, indent=1, sort_keys=True) + "\n")
    print(f"integrity: {integrity['result']}", flush=True)
    if integrity["result"] != "PASSED":
        return 1
    bplan = json.loads((BASE / "plan.json").read_text())
    arms = analysis.per_arm(plan, rows, bplan)
    rep = {"status": "TEST 2 exploratory; no pass threshold", "integrity_sha256": sha(out / "integrity.json"),
           "summary": analysis.summarise(arms), "per_arm": arms}
    (out / "report.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print("report written", flush=True)
    return 0


def main(argv):
    if len(argv) != 2 or argv[0] not in ("bind", "execute"):
        print(__doc__, file=sys.stderr)
        return 2
    return (bind if argv[0] == "bind" else execute)(Path(argv[1]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
