"""GW-TEMPLATE-FACTORIAL Test 3 Stage 2: bind and execute (development-only C1/C2 evaluation).

    gwtemplate_test3_stage2_run.py bind OUT_DIR
    gwtemplate_test3_stage2_run.py execute OUT_DIR

**bind** (OUT_DIR must not exist):
1. Checks the qualified identities: the Stage 1b and derived-runner
   qualification records, the runner binary and source, the builder, the
   admission checker and the capture manifest.
2. Runs the builder and analysis tests.
3. Builds the four shards.
4. Runs the runner's `--check` on each shard.
5. Runs the independent inventory audit.
6. Recomputes every store vector independently.
7. Writes binding.json, hashing every file the result depends on.

**execute:**
1. Re-verifies every bound hash and refuses on battery power.
2. Runs each shard under `caffeinate -i`.
3. Runs the post-execution audit (admission with outputs).
4. Runs the declared integrity checks (identity, natural, Test 2
   replication of every C0 and S arm).
5. Runs the bound analysis and writes integrity.json.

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
RUNNER = "target/release/examples/gwtemplate_test3_derived_runner"
FILES = {
    "runner_exe": RUNNER,
    "runner_source": "crates/larql-demos/examples/inference/gwtemplate_test3_derived_runner.rs",
    "builder": "scripts/gwtemplate_test3_candidates.py",
    "builder_tests": "scripts/test_gwtemplate_test3_candidates.py",
    "admission": "scripts/gwtemplate_test3_derived_admit.py",
    "plan_builder": "scripts/gwtemplate_test3_stage2_plan.py",
    "audit": "scripts/gwtemplate_test3_stage2_audit.py",
    "analysis": "scripts/gwtemplate_test3_stage2_analyze.py",
    "analysis_tests": "scripts/test_gwtemplate_test3_stage2_analyze.py",
    "analysis_definitions": "docs/gw-template-factorial-test3-stage2-analysis.md",
    "orchestrator": "scripts/gwtemplate_test3_stage2_run.py",
    "design_d3": "docs/gw-template-factorial-test3-design-d3.md",
    "design_d2": "docs/gw-template-factorial-test3-design.md",
    "capture_manifest": "output/gw-template-factorial/test3-capture-01/capture/manifest.json",
    "capture_plan": "output/gw-template-factorial/test3-capture-01/capture-plan.json",
    "stage1b_qualification": "output/gw-template-factorial/test3-capture-01/qualification.json",
    "stage1b_binding": "output/gw-template-factorial/test3-capture-01/binding.json",
    "derived_qualification": "output/gw-template-factorial/test3-derived-qual-01/qualification.json",
    "test2_plan": "output/gw-template-factorial/test2-02/plan.json",
    "test2_output": "output/gw-template-factorial/test2-02/run/runner-out.jsonl",
    "test2_binding": "output/gw-template-factorial/test2-02/binding.json",
    "baseline_plan": "output/gw-template-factorial/baseline-01/plan.json",
    "tokenizer_helper": "scripts/gwtemplate_baseline_plan.py",
}
QUALIFIED = {  # recorded qualified identities (results 6272, 6273)
    "stage1b_qualification": "sha256:3ef387972fe224162260d581b9f88447a023f7204326d706b83ad3227fd71d0d",
    "derived_qualification": "sha256:fcdd5cbd",  # prefix; checked by startswith
    "capture_manifest": "sha256:ce46d6923ee3686c970d91cdc9d1fbe88e9fe0a8260f12661a5b1da6b403599b",
    "design_d2": "sha256:43935ecd629aed36c049b8740f0378046404f0aa7a690fd28029e6d76a83db7b",
    "test2_output": "sha256:fd85cf15ca1e3e5b06ea7562b3d0543c2a2486b470cf00448f4bbb4ab60678e0",
    "test2_plan": "sha256:bdb643033324984ac19a12881f1f9ca14249b5896fd68cf54a8fc2184f98c712",
    "test2_binding": "sha256:1be41c1f223a62814ad90441fb1728c5c4844a6d419714f4af7f2786eb8223fe",
}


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
    dq = json.loads((ROOT / FILES["derived_qualification"]).read_text())
    sq = json.loads((ROOT / FILES["stage1b_qualification"]).read_text())
    if dq.get("status") != "qualified" or sq.get("status") != "qualified":
        fail("a qualification record is not qualified")
    for k, qk in (("runner_exe", "runner_sha256"), ("runner_source", "runner_source_sha256"),
                  ("builder", "builder_sha256"), ("admission", "admission_sha256")):
        if hs[k] != dq["inputs"][qk]:
            fail(f"{k} is not the qualified version")
    if hs["capture_manifest"] != dq["inputs"]["stage1b_manifest_sha256"]:
        fail("capture manifest is not the qualified one")
    return hs


def verify_vectors(d: Path, shards, hidden: int) -> dict:
    """Independent recompute of every store vector (admission module, no builder code)."""
    import numpy as np
    import gwtemplate_test3_derived_admit as adm
    caps = adm.Captures([GF / "test3-capture-01/capture"])
    out = {"vectors": 0, "failures": []}
    for s in shards:
        index = json.loads((d / s["index"]).read_text())
        data = np.fromfile(d / s["store"], dtype="<f4")
        for vid, e in index.items():
            out["vectors"] += 1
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
    for t in ("builder_tests", "analysis_tests"):
        p = run([sys.executable, FILES[t]])
        tests[t] = p.returncode == 0
        if p.returncode:
            fail(f"{t}: {p.stderr[-1000:]}")
    import gwtemplate_test3_stage2_plan as sp
    built = sp.build(d)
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
    for s in built["shards"]:
        s["plan_sha256"] = sha(d / s["plan"])
        s["index_sha256"] = sha(d / s["index"])
    b = {"schema": "larql.gwtemplate.test3-stage2-binding.v1",
         "status": "bound before execution; development only; no holdout, C3, layer sweep or neuron work",
         "authorisation": "owner GO 2026-11-18: Test 3 Stage 2 C1/C2 development evaluation",
         "files": {k: {"path": FILES[k], "sha256": v} for k, v in hs.items()},
         "shards": built["shards"], "population": built["population"],
         "inventory": {"targets": sum(s["targets"] for s in built["shards"]),
                       "arms": sum(s["arms"] for s in built["shards"]),
                       "vectors": sum(s["vectors"] for s in built["shards"])},
         "build_seconds": built["build_seconds"], "runner_checks": checks, "tests": tests,
         "audit_pre_sha256": sha(d / "audit-pre.json"), "recompute_sha256": sha(d / "recompute.json"),
         "recompute_vectors": rv["vectors"]}
    (d / "binding.json").write_text(json.dumps(b, indent=1, sort_keys=True) + "\n")
    print(f"bound {d}: {b['inventory']} binding {sha(d / 'binding.json')}")


def on_mains() -> bool:
    p = run(["pmset", "-g", "batt"])
    return "AC Power" in p.stdout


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
    integ = {"schema": "larql.gwtemplate.test3-stage2-integrity.v1", "binding_sha256": sha(d / "binding.json"),
             "shards": {}}
    for s in b["shards"]:
        t0 = time.time()
        with open(d / f"runner-{s['name']}-stderr.txt", "w") as err:
            p = subprocess.run(["caffeinate", "-i", str(ROOT / RUNNER), str(d / s["plan"]), str(d / s["output"])],
                               stdout=subprocess.DEVNULL, stderr=err, cwd=ROOT)
        integ["shards"][s["name"]] = {"returncode": p.returncode, "seconds": time.time() - t0, "arms": s["arms"],
                                      "seconds_per_arm": (time.time() - t0) / s["arms"]}
        if p.returncode:
            integ["status"] = "FAILED"
            (d / "integrity.json").write_text(json.dumps(integ, indent=1) + "\n")
            fail(f"runner {s['name']} exited {p.returncode}")
        integ["shards"][s["name"]]["output_sha256"] = sha(d / s["output"])
        print(f"shard {s['name']} done in {time.time() - t0:.0f}s", flush=True)
    p = run([sys.executable, FILES["audit"], d, d / "audit-post.json", "--with-output"])
    integ["audit_post"] = {"returncode": p.returncode, "sha256": sha(d / "audit-post.json")}
    # declared integrity checks
    t2rows = {r["id"]: r for r in (json.loads(x) for x in (ROOT / FILES["test2_output"]).read_text().splitlines() if x.strip())}
    t2plan = json.loads((ROOT / FILES["test2_plan"]).read_text())
    t2nat = {t["run"]: t["expect_natural_logit_sha256"] for t in t2plan["targets"]}
    t2id = {t["run"]: t["id"] for t in t2plan["targets"]}
    ident = nat = rep = 0
    mism = []
    for s in b["shards"]:
        for row in (json.loads(x) for x in (d / s["output"]).read_text().splitlines() if x.strip()):
            run_id = row["run"]
            ident += bool(row["arms"]["ID-window-L1"]["identity_bit_exact"])
            if row["natural"]["readout"]["next_logit_sha256"] == t2nat[run_id]:
                nat += 1
            else:
                mism.append(f"{run_id} natural")
            t2r = t2rows[t2id[run_id]]
            for fl in (1, 16):
                for ours, theirs in ((f"S-window-L{fl}", f"S-window-L{fl}"), (f"C0-D1-L{fl}", f"D1-window-L{fl}"),
                                     (f"C0-D2-L{fl}", f"D2-window-L{fl}")):
                    if row["arms"][ours]["readout"]["next_logit_sha256"] == t2r["arms"][theirs]["readout"]["next_logit_sha256"]:
                        rep += 1
                    else:
                        mism.append(f"{run_id} {ours}")
    integ["checks"] = {"identity_bit_exact": ident, "natural_equals_test2": nat, "c0_s_equal_test2": rep,
                       "mismatches": mism[:100]}
    gates = {"audit_post": p.returncode == 0, "identity_236": ident == 236, "natural_236": nat == 236,
             "replication_1416": rep == 1416}
    integ["gates"] = gates
    integ["status"] = "admitted" if all(gates.values()) else "FAILED"
    (d / "integrity.json").write_text(json.dumps(integ, indent=1) + "\n")
    if integ["status"] != "admitted":
        fail(f"integrity: {gates}")
    t0 = time.time()
    p = run([sys.executable, FILES["analysis"], d, d / "report.json"])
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
