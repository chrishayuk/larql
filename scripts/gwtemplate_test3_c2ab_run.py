"""Test 3 amendment C2AB-1: bind and execute (944 arms, L1, development only).

    gwtemplate_test3_c2ab_run.py bind OUT_DIR
    gwtemplate_test3_c2ab_run.py execute OUT_DIR

**bind** (OUT_DIR must not exist):
1. Checks the qualified identities:
   - the runner, v1 builder and v1 admission against the derived-runner
     qualification;
   - the c2ab builder, admission and tests against the C2AB qualification;
   - the capture manifest;
   - the Stage 2 binding and outputs.
2. Runs the v1 builder tests, the c2ab tests and the c2ab analysis tests.
3. Builds the four shards.
4. Runs the runner's `--check` on each shard.
5. Runs the independent audit.
6. Recomputes every store vector independently.
7. Runs the estimand cross-check against Stage 2.
8. Writes binding.json.

**execute:**
1. Re-verifies every bound hash and refuses on battery power.
2. Runs each shard under `caffeinate -i`.
3. Runs the post-execution audit.
4. Runs the integrity checks: identity 236, natural 236 against Test 2, and
   C2 replication 236 against Stage 2.
5. Runs the bound analysis.

Any failure stops the run, is recorded, and is never retried in place.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

GF = ROOT / "output/gw-template-factorial"
STAGE2 = GF / "test3-stage2-02"
RUNNER = "target/release/examples/gwtemplate_test3_derived_runner"
FILES = {
    "runner_exe": RUNNER,
    "runner_source": "crates/larql-demos/examples/inference/gwtemplate_test3_derived_runner.rs",
    "builder_v1": "scripts/gwtemplate_test3_candidates.py",
    "builder_v1_tests": "scripts/test_gwtemplate_test3_candidates.py",
    "admission_v1": "scripts/gwtemplate_test3_derived_admit.py",
    "builder_c2ab": "scripts/gwtemplate_test3_candidates_c2ab.py",
    "admission_c2ab": "scripts/gwtemplate_test3_derived_admit_c2ab.py",
    "tests_c2ab": "scripts/test_gwtemplate_test3_c2ab.py",
    "c2ab_qualify": "scripts/gwtemplate_test3_c2ab_qualify.py",
    "c2ab_qualification": "output/gw-template-factorial/test3-c2ab-qual-01/qualification.json",
    "plan_builder": "scripts/gwtemplate_test3_c2ab_plan.py",
    "audit": "scripts/gwtemplate_test3_c2ab_audit.py",
    "analysis": "scripts/gwtemplate_test3_c2ab_analyze.py",
    "analysis_tests": "scripts/test_gwtemplate_test3_c2ab_analyze.py",
    "stage2_analysis": "scripts/gwtemplate_test3_stage2_analyze.py",
    "amendment": "docs/gw-template-factorial-test3-c2ab-amendment.md",
    "amendment_draft": "docs/gw-template-factorial-test3-c2ab-amendment-draft.md",
    "orchestrator": "scripts/gwtemplate_test3_c2ab_run.py",
    "capture_manifest": "output/gw-template-factorial/test3-capture-01/capture/manifest.json",
    "capture_plan": "output/gw-template-factorial/test3-capture-01/capture-plan.json",
    "derived_qualification": "output/gw-template-factorial/test3-derived-qual-01/qualification.json",
    "stage2_binding": "output/gw-template-factorial/test3-stage2-02/binding.json",
    "stage2_integrity": "output/gw-template-factorial/test3-stage2-02/integrity.json",
    "stage2_report": "output/gw-template-factorial/test3-stage2-02/report.json",
    "stage2_out_capital_P2": "output/gw-template-factorial/test3-stage2-02/out-capital-P2.jsonl",
    "stage2_out_capital_P3": "output/gw-template-factorial/test3-stage2-02/out-capital-P3.jsonl",
    "stage2_out_currency_P2": "output/gw-template-factorial/test3-stage2-02/out-currency-P2.jsonl",
    "stage2_out_currency_P3": "output/gw-template-factorial/test3-stage2-02/out-currency-P3.jsonl",
    "test2_plan": "output/gw-template-factorial/test2-02/plan.json",
    "baseline_plan": "output/gw-template-factorial/baseline-01/plan.json",
    "tokenizer_helper": "scripts/gwtemplate_baseline_plan.py",
}
QUALIFIED = {
    "stage2_binding": "sha256:8d53292a5da0f4fa3d7758fe3a305c4a55f7e43658282075d078cff351bafc62",
    "stage2_report": "sha256:463517e18c240248dd2db14b8e47dfafab931edfe910e0cba555dc0a0c1c0dfd",
    "capture_manifest": "sha256:ce46d6923ee3686c970d91cdc9d1fbe88e9fe0a8260f12661a5b1da6b403599b",
    "derived_qualification": "sha256:fcdd5cbd",
}
STAGE2_OUT = {"capital-P2": "stage2_out_capital_P2", "capital-P3": "stage2_out_capital_P3",
              "currency-P2": "stage2_out_currency_P2", "currency-P3": "stage2_out_currency_P3"}


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return "sha256:" + h.hexdigest()


def fail(m):
    raise SystemExit(f"FAIL CLOSED: {m}")


def run(args, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=ROOT, **kw)


def check_identities() -> dict:
    hs = {k: sha(ROOT / p) for k, p in FILES.items()}
    for k, want in QUALIFIED.items():
        if not hs[k].startswith(want):
            fail(f"{k} differs from its qualified record ({hs[k]})")
    s2i = json.loads((ROOT / FILES["stage2_integrity"]).read_text())
    if s2i.get("status") != "admitted":
        fail("Stage 2 is not admitted")
    for name, k in STAGE2_OUT.items():
        if hs[k] != s2i["shards"][name]["output_sha256"]:
            fail(f"Stage 2 output {name} differs from its integrity record")
    dq = json.loads((ROOT / FILES["derived_qualification"]).read_text())
    if dq.get("status") != "qualified":
        fail("derived-runner qualification is not qualified")
    for k, qk in (("runner_exe", "runner_sha256"), ("runner_source", "runner_source_sha256"),
                  ("builder_v1", "builder_sha256"), ("admission_v1", "admission_sha256")):
        if hs[k] != dq["inputs"][qk]:
            fail(f"{k} is not the qualified version")
    cq = json.loads((ROOT / FILES["c2ab_qualification"]).read_text())
    if cq.get("status") != "qualified" or not all(cq["gates"].values()):
        fail("C2AB qualification is not qualified")
    for k, qk in (("builder_c2ab", "builder_c2ab"), ("admission_c2ab", "admission_c2ab"), ("tests_c2ab", "tests_c2ab"),
                  ("builder_v1", "builder_v1"), ("admission_v1", "admission_v1"), ("c2ab_qualify", "qualify"),
                  ("stage2_binding", "stage2_binding"), ("capture_manifest", "capture_manifest")):
        if hs[k] != cq["inputs"][qk]:
            fail(f"{k} is not the C2AB-qualified version")
    return hs


def verify_vectors(d: Path, shards, hidden: int) -> dict:
    import numpy as np
    import gwtemplate_test3_derived_admit_c2ab as adm
    caps = adm.Captures([GF / "test3-capture-01/capture"])
    out = {"vectors": 0, "by_kind": {}, "failures": []}
    for s in shards:
        index = json.loads((d / s["index"]).read_text())
        data = np.fromfile(d / s["store"], dtype="<f4")
        for vid, e in index.items():
            out["vectors"] += 1
            k = e["recipe"]["kind"]
            out["by_kind"][k] = out["by_kind"].get(k, 0) + 1
            if adm.rsha(e["recipe"]) != e["recipe_sha256"]:
                out["failures"].append(f"{s['name']} {vid}: recipe hash")
            if adm.vsha(adm.recompute(e["recipe"], caps)) != e["sha256"] or \
                    adm.vsha(data[e["offset"]:e["offset"] + hidden]) != e["sha256"]:
                out["failures"].append(f"{s['name']} {vid}: recomputed vector differs")
    out["failures"] = out["failures"][:100]
    return out


def bind(d: Path):
    if d.exists():
        fail(f"{d} exists")
    hs = check_identities()
    tests = {}
    for t in ("builder_v1_tests", "tests_c2ab", "analysis_tests"):
        p = run([sys.executable, FILES[t]])
        tests[t] = p.returncode == 0
        if p.returncode:
            fail(f"{t}: {p.stderr[-1000:]}")
    import gwtemplate_test3_c2ab_plan as cp
    built = cp.build(d)
    checks = {}
    for s in built["shards"]:
        p = run([RUNNER, "--check", d / s["plan"]])
        checks[s["name"]] = p.stdout.strip() if p.returncode == 0 else f"FAILED {p.stderr[-500:]}"
        if p.returncode:
            (d / "BIND-FAILED.txt").write_text(f"--check {s['name']}: {p.stderr}")
            fail(f"--check {s['name']}")
    p = run([sys.executable, FILES["audit"], d, d / "audit-pre.json"])
    if p.returncode:
        (d / "BIND-FAILED.txt").write_text(f"audit: {p.stdout}{p.stderr}")
        fail("pre-execution audit")
    t0 = time.time()
    rv = verify_vectors(d, built["shards"], built["hidden"])
    rv["seconds"] = time.time() - t0
    (d / "recompute.json").write_text(json.dumps(rv, indent=1) + "\n")
    if rv["failures"]:
        (d / "BIND-FAILED.txt").write_text("recompute failures")
        fail("independent recompute")
    p = run([sys.executable, FILES["analysis"], "crosscheck", d / "crosscheck.json"])
    if p.returncode:
        (d / "BIND-FAILED.txt").write_text(f"estimand cross-check: {p.stdout}{p.stderr}")
        fail("estimand cross-check")
    for s in built["shards"]:
        s["plan_sha256"] = sha(d / s["plan"])
        s["index_sha256"] = sha(d / s["index"])
    b = {"schema": "larql.gwtemplate.test3-c2ab-binding.v1",
         "status": "bound before execution; amendment C2AB-1; development only; L1 only; no holdout, C3, layer sweep or neuron work",
         "authorisation": "owner GO 2026-11-19 (Stage 2 review): C2A/C2B amendment, L1 only (944 arms)",
         "preserves": {"stage2_binding": QUALIFIED["stage2_binding"], "stage2_run": "RUN-20261119-002125-01222",
                       "stage2_results": [6282, 6283, 6284, 6285, 6286]},
         "files": {k: {"path": FILES[k], "sha256": v} for k, v in hs.items()},
         "shards": built["shards"], "population": built["population"],
         "inventory": {"targets": sum(s["targets"] for s in built["shards"]),
                       "arms": sum(s["arms"] for s in built["shards"]),
                       "vectors": sum(s["vectors"] for s in built["shards"])},
         "build_seconds": built["build_seconds"], "runner_checks": checks, "tests": tests,
         "audit_pre_sha256": sha(d / "audit-pre.json"), "recompute_sha256": sha(d / "recompute.json"),
         "crosscheck_sha256": sha(d / "crosscheck.json"), "recompute_vectors": rv["vectors"]}
    if b["inventory"]["arms"] != 944 or b["inventory"]["targets"] != 236:
        (d / "BIND-FAILED.txt").write_text(f"inventory {b['inventory']}")
        fail(f"inventory {b['inventory']}")
    (d / "binding.json").write_text(json.dumps(b, indent=1, sort_keys=True) + "\n")
    print(f"bound {d}: {b['inventory']} binding {sha(d / 'binding.json')}")


def on_mains() -> bool:
    return "AC Power" in run(["pmset", "-g", "batt"]).stdout


def execute(d: Path):
    b = json.loads((d / "binding.json").read_text())
    for k, f in b["files"].items():
        if sha(ROOT / f["path"]) != f["sha256"]:
            fail(f"bound file changed: {k}")
    for s in b["shards"]:
        if sha(d / s["plan"]) != s["plan_sha256"] or sha(d / s["index"]) != s["index_sha256"] or \
                sha(d / s["store"]) != s["store_sha256"]:
            fail(f"shard {s['name']} changed")
        if (d / s["output"]).exists() or Path(str(d / s["output"]) + ".partial").exists():
            fail(f"output {s['output']} exists; a run is never retried in place")
    if not on_mains():
        fail("on battery power; the owner requires mains power")
    integ = {"schema": "larql.gwtemplate.test3-c2ab-integrity.v1", "binding_sha256": sha(d / "binding.json"), "shards": {}}
    for s in b["shards"]:
        t0 = time.time()
        with open(d / f"runner-{s['name']}-stderr.txt", "w") as err:
            p = subprocess.run(["caffeinate", "-i", str(ROOT / RUNNER), str(d / s["plan"]), str(d / s["output"])],
                               stdout=subprocess.DEVNULL, stderr=err, cwd=ROOT)
        integ["shards"][s["name"]] = {"returncode": p.returncode, "seconds": time.time() - t0, "arms": s["arms"]}
        if p.returncode:
            integ["status"] = "FAILED"
            (d / "integrity.json").write_text(json.dumps(integ, indent=1) + "\n")
            fail(f"runner {s['name']} exited {p.returncode}")
        integ["shards"][s["name"]]["output_sha256"] = sha(d / s["output"])
        print(f"shard {s['name']} done in {time.time() - t0:.0f}s", flush=True)
    p = run([sys.executable, FILES["audit"], d, d / "audit-post.json", "--with-output"])
    integ["audit_post"] = {"returncode": p.returncode, "sha256": sha(d / "audit-post.json")}
    t2plan = json.loads((ROOT / FILES["test2_plan"]).read_text())
    t2nat = {t["run"]: t["expect_natural_logit_sha256"] for t in t2plan["targets"]}
    ident = nat = rep = 0
    mism = []
    for s in b["shards"]:
        s2rows = {r["run"]: r for r in (json.loads(x) for x in (ROOT / FILES[STAGE2_OUT[s["name"]]]).read_text().splitlines() if x.strip())}
        for row in (json.loads(x) for x in (d / s["output"]).read_text().splitlines() if x.strip()):
            rid = row["run"]
            ident += bool(row["arms"]["ID-window-L1"]["identity_bit_exact"])
            if row["natural"]["readout"]["next_logit_sha256"] == t2nat[rid]:
                nat += 1
            else:
                mism.append(f"{rid} natural")
            if row["arms"]["C2-window-L1"]["readout"]["next_logit_sha256"] == \
                    s2rows[rid]["arms"]["C2-window-L1"]["readout"]["next_logit_sha256"]:
                rep += 1
            else:
                mism.append(f"{rid} C2 replication")
    integ["checks"] = {"identity_bit_exact": ident, "natural_equals_test2": nat, "c2_equals_stage2": rep, "mismatches": mism[:100]}
    gates = {"audit_post": p.returncode == 0, "identity_236": ident == 236, "natural_236": nat == 236, "c2_replication_236": rep == 236}
    integ["gates"] = gates
    integ["status"] = "admitted" if all(gates.values()) else "FAILED"
    (d / "integrity.json").write_text(json.dumps(integ, indent=1) + "\n")
    if integ["status"] != "admitted":
        fail(f"integrity: {gates}")
    t0 = time.time()
    p = run([sys.executable, FILES["analysis"], "analyze", d, d / "report.json"])
    (d / "analysis-stdout.txt").write_text(p.stdout + p.stderr)
    integ["analysis"] = {"returncode": p.returncode, "seconds": time.time() - t0,
                         "report_sha256": sha(d / "report.json") if p.returncode == 0 else None}
    (d / "integrity.json").write_text(json.dumps(integ, indent=1) + "\n")
    print(p.stdout[-4000:])
    if p.returncode:
        fail("analysis failed")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("bind", "execute"):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    (bind if sys.argv[1] == "bind" else execute)(Path(sys.argv[2]).resolve())
