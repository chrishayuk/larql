"""GW-COMPRESS-1 CP3a: single-layer screen, development-validation countries only.

    gwcompress_cp3a.py prepare OUT_DIR   # model-free: plans, compact store, inventory
    gwcompress_cp3a.py bind OUT_DIR      # identities, tests, --check, admission, recompute, refusals
    gwcompress_cp3a.py execute OUT_DIR   # verify binding, run (power guard), integrity, analysis

Owner GO 2026-11-20. The protocol is docs/gw-compress-1-cp3a-protocol.md.
- Exploratory screening, not confirmation; selects nothing for a claim.
- Runner: `gwcompress_band_runner`, qualified in compress1-band-qual-02 (result 6302).
- Vectors: the Stage 2 (test3-stage2-02) C2, C1, S and ID vectors, copied bit for bit;
  no recipe is changed and nothing is fitted.
- Separable reference: the Stage 2 natural readout of the same country's currency
  question, reused and not re-run. The capital natural readout must equal Stage 2's.
- Never touches the spent Test 3 holdout (runner built-in refusal; plan holdout list).
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwcompress_band_admit as badm  # noqa: E402
import gwcompress_cp3a_analyze as an  # noqa: E402
import gwtemplate_test3_derived_admit as adm  # noqa: E402
import gwtemplate_test3_holdout_run as hr  # noqa: E402
import gwtemplate_test3_stage2_analyze as s2  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
STAGE2 = GF / "test3-stage2-02"
QUAL = GF / "compress1-band-qual-02"
CAPTURE = GF / "test3-capture-01/capture"
SHARDS = ("capital-P2", "capital-P3")
ID_LAYER = 4
EXE = "target/release/examples/gwcompress_band_runner"
FILES = {
    "protocol": "docs/gw-compress-1-cp3a-protocol.md",
    "orchestrator": "scripts/gwcompress_cp3a.py",
    "analysis": "scripts/gwcompress_cp3a_analyze.py",
    "analysis_tests": "scripts/test_gwcompress_cp3a.py",
    "stage2_analysis": "scripts/gwtemplate_test3_stage2_analyze.py",
    "band_admission": "scripts/gwcompress_band_admit.py",
    "band_tests": "scripts/test_gwcompress_band.py",
    "v1_admission": "scripts/gwtemplate_test3_derived_admit.py",
    "runner_source": "crates/larql-demos/examples/inference/gwcompress_band_runner.rs",
    "runner": EXE,
    "qualification": "output/gw-template-factorial/compress1-band-qual-02/qualification.json",
    "stage2_binding": "output/gw-template-factorial/test3-stage2-02/binding.json",
    "stage2_report": "output/gw-template-factorial/test3-stage2-02/report.json",
    "capture_manifest": "output/gw-template-factorial/test3-capture-01/capture/manifest.json",
    "baseline_plan": "output/gw-template-factorial/baseline-01/plan.json",
}
for _s in SHARDS:
    FILES[f"stage2_plan_{_s}"] = f"output/gw-template-factorial/test3-stage2-02/plan-{_s}.json"
    FILES[f"stage2_index_{_s}"] = f"output/gw-template-factorial/test3-stage2-02/index-{_s}.json"
    FILES[f"stage2_out_{_s}"] = f"output/gw-template-factorial/test3-stage2-02/out-{_s}.jsonl"
    FILES[f"stage2_out_currency-{_s[-2:]}"] = f"output/gw-template-factorial/test3-stage2-02/out-currency-{_s[-2:]}.jsonl"
EXPECT = {"runner": "sha256:3ac83622bb339f471eebea86590de65b8613c01eea2cfcaec34f3213062a0d2c",
          "runner_source": "sha256:e8f7de1c9adf10e3429eeb5d0afd398ac48f564912341fc381bef8ec4050af09",
          "capture_manifest": "sha256:ce46d6923ee3686c970d91cdc9d1fbe88e9fe0a8260f12661a5b1da6b403599b"}
PROTECTED = [STAGE2 / "binding.json", STAGE2 / "report.json", GF / "test3-stage4-02/binding.json",
             GF / "test3-stage4-02/HOLDOUT-SPENT.txt", GF / "test3-c2ab-01/binding.json", QUAL / "qualification.json"]


def sha(p) -> str:
    return "sha256:" + hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def fail(m):
    raise SystemExit(f"FAIL CLOSED: {m}")


def run(args):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=ROOT)


def single(a: dict, l: int, name: str, identity: bool = False) -> dict:
    vec = {k: v for k, v in a["vectors"].items() if int(k.split("|")[0]) == l}
    b = {"name": name, "from_layer": l + 1, "to_layer": l, "target_span": a["target_span"], "vectors": vec}
    if identity:
        b["identity"] = True
    return b


def population():
    b = json.loads((STAGE2 / "binding.json").read_text())
    dev, val = b["population"]["development"], sorted(b["population"]["validation"])
    if set(val) != set(dev) - adm.fit_set(dev):
        fail("validation set differs from the frozen fit/validation split")
    return dev, val


def prepare(out: Path):
    if out.exists():
        fail(f"{out} exists")
    out.mkdir()
    dev, val = population()
    if set(val) & badm.SPENT_HOLDOUT:
        fail("a validation country is in the spent holdout")
    inv = {"validation": val, "layers": list(an.LAYERS), "kinds": list(an.KINDS), "id_layer": ID_LAYER, "shards": {}}
    for s in SHARDS:
        p1 = json.loads((STAGE2 / f"plan-{s}.json").read_text())
        plan = {k: v for k, v in p1.items() if k not in ("targets", "runs", "schema")}
        plan.update(schema="larql.gwcompress.band-plan.v1", propagation_check=True, targets=[], runs={})
        for t in p1["targets"]:
            if t["run"].split("|")[2] not in val:
                continue
            by = {a["name"]: a for a in t["arms"]}
            arms = [single(by["ID-window-L1"], ID_LAYER, f"ID-carrier-L{ID_LAYER}", identity=True)]
            arms += [single(by[f"{k}-window-L1"], l, f"{k}-carrier-L{l}") for l in an.LAYERS for k in an.KINDS]
            plan["targets"].append({k: t[k] for k in ("id", "run", "candidate_set")} | {"arms": arms})
            plan["runs"][t["run"]] = p1["runs"][t["run"]]
        used = sorted({v for t in plan["targets"] for a in t["arms"] for v in a["vectors"].values()})
        hidden = p1["vector_store"]["hidden"]
        src = np.memmap(p1["vector_store"]["file"], dtype="<f4", mode="r")
        data = np.empty(len(used) * hidden, dtype="<f4")
        idx = {}
        for i, vid in enumerate(used):
            o = p1["vector_store"]["index"][vid]["offset"]
            data[i * hidden:(i + 1) * hidden] = src[o:o + hidden]
            idx[vid] = dict(p1["vector_store"]["index"][vid], offset=i * hidden)
        sf = out / f"store-{s}.f32"
        data.tofile(sf)
        plan["vector_store"] = {"file": str(sf), "sha256": sha(sf), "hidden": hidden, "index": idx}
        (out / f"plan-{s}.json").write_text(json.dumps(plan, indent=1))
        n_arms = sum(len(t["arms"]) for t in plan["targets"])
        inv["shards"][s] = {"targets": len(plan["targets"]), "arms": n_arms, "vectors": len(used),
                            "by_kind_layer": {f"{k}|L{l}": sum(1 for t in plan["targets"] for a in t["arms"]
                                                               if a["name"] == f"{k}-carrier-L{l}")
                                              for k in an.KINDS for l in an.LAYERS}}
    tot = sum(v["arms"] for v in inv["shards"].values())
    inv["candidate_arms"] = tot - sum(v["targets"] for v in inv["shards"].values())
    inv["identity_arms"] = sum(v["targets"] for v in inv["shards"].values())
    if inv["candidate_arms"] != 840 or inv["identity_arms"] != 40:
        fail(f"inventory {inv['candidate_arms']} + {inv['identity_arms']} differs from the approved 840 + 40")
    (out / "inventory.json").write_text(json.dumps(inv, indent=1))
    print(json.dumps({k: inv[k] for k in ("candidate_arms", "identity_arms")} | {"shards": {s: {k: v for k, v in x.items() if k != "by_kind_layer"} for s, x in inv["shards"].items()}}, indent=1))


def bind(out: Path):
    if (out / "binding.json").exists():
        fail("already bound")
    dev, val = population()
    files = {k: {"path": p, "sha256": sha(ROOT / p)} for k, p in FILES.items()}
    for k, v in EXPECT.items():
        if files[k]["sha256"] != v:
            fail(f"{k} identity {files[k]['sha256']} != qualified {v}")
    if json.loads((QUAL / "qualification.json").read_text())["status"] != "qualified":
        fail("band runner qualification is not 'qualified'")
    for s in SHARDS:
        files[f"plan_{s}"] = {"path": str((out / f"plan-{s}.json").relative_to(ROOT)), "sha256": sha(out / f"plan-{s}.json")}
        files[f"store_{s}"] = {"path": str((out / f"store-{s}.f32").relative_to(ROOT)), "sha256": sha(out / f"store-{s}.f32")}
    files["inventory"] = {"path": str((out / "inventory.json").relative_to(ROOT)), "sha256": sha(out / "inventory.json")}
    tests = {}
    for t in ("scripts/test_gwcompress_band.py", "scripts/test_gwcompress_cp3a.py"):
        r = run([sys.executable, "-m", "unittest", t])
        tests[t] = r.stderr.strip().splitlines()[-1]
        if r.returncode != 0:
            fail(f"tests {t}: {r.stderr[-400:]}")
    caps = adm.Captures([CAPTURE])
    checks, admission, recomp, refusals = {}, {}, {"vectors": 0, "failures": 0}, {}
    for s in SHARDS:
        plan = json.loads((out / f"plan-{s}.json").read_text())
        index = json.loads((STAGE2 / f"index-{s}.json").read_text())
        r = run([ROOT / EXE, "--check", out / f"plan-{s}.json"])
        if r.returncode != 0:
            fail(f"--check {s}: {r.stderr[-300:]}")
        checks[s] = r.stdout.strip()
        f = badm.admit_plan(plan, index, caps, dev)
        admission[s] = len(f)
        if f:
            fail(f"pre-run admission {s}: {f[:5]}")
        data = np.fromfile(out / f"store-{s}.f32", dtype="<f4")
        for vid, e in plan["vector_store"]["index"].items():
            recomp["vectors"] += 1
            v = data[e["offset"]:e["offset"] + plan["vector_store"]["hidden"]]
            if adm.vsha(adm.recompute(index[vid]["recipe"], caps)) != e["sha256"] or adm.vsha(v) != e["sha256"]:
                recomp["failures"] += 1
        bad = copy.deepcopy(plan)
        rid = bad["targets"][0]["run"]
        bad["runs"][rid]["country"] = "TO"
        bad["holdout"] = [c for c in bad["holdout"] if c != "TO"]
        bf = out / f"refusal-spent-{s}.json"
        bf.write_text(json.dumps(bad))
        rr = run([ROOT / EXE, "--check", bf])
        refusals[s] = rr.returncode != 0 and "spent Test 3 holdout" in rr.stderr
        bf.unlink()
        if not refusals[s] or not badm.SPENT_HOLDOUT <= set(plan["holdout"]):
            fail(f"spent-holdout refusal {s}")
    if recomp["failures"]:
        fail(f"recompute failures {recomp}")
    b = {"schema": "larql.gwcompress.cp3a-binding.v1", "status": "bound",
         "authorisation": "owner GO 2026-11-20: CP3a single-layer screen, development-validation only; exploratory",
         "files": files, "population": {"validation": val, "spent_holdout_refused": sorted(badm.SPENT_HOLDOUT)},
         "inventory": json.loads((out / "inventory.json").read_text()), "runner_checks": checks,
         "pre_admission_failures": admission, "recompute": recomp, "spent_holdout_refusal": refusals, "tests": tests,
         "power_policy": "pause_on_battery", "protected_test3": {str(p.relative_to(GF)): sha(p) for p in PROTECTED},
         "bootstrap": {"seed": s2.SEED, "resamples": s2.BOOT, "cluster": "target country"}}
    (out / "binding.json").write_text(json.dumps(b, indent=1))
    print("bound", sha(out / "binding.json"))


def execute(out: Path):
    b = json.loads((out / "binding.json").read_text())
    for k, f in b["files"].items():
        if sha(ROOT / f["path"]) != f["sha256"]:
            fail(f"bound file changed: {k}")
    if (out / "integrity.json").exists():
        fail("already executed")
    guard = hr.PowerGuard(enforce=True)
    t0 = time.time()
    for s in SHARDS:
        o = out / f"out-{s}.jsonl"
        with open(out / f"runner-{s}-stderr.txt", "w") as err:
            rc = guard.run([str(ROOT / EXE), str(out / f"plan-{s}.json"), str(o)], stderr=err, label=s)
        if rc != 0:
            (out / "integrity.json").write_text(json.dumps({"status": "runner failure", "shard": s, "rc": rc,
                                                            "power_events": guard.events}, indent=1))
            fail(f"runner {s} rc={rc}")
    dev, val = population()
    caps = adm.Captures([CAPTURE])
    integ = {"power_events": guard.events, "wall_seconds": round(time.time() - t0, 1)}
    targets, rows, sep_targets, sep_rows = [], [], [], []
    post, ident, nat_eq, cov = [], [0, 0], [0, 0], [0, 0]
    for s in SHARDS:
        plan = json.loads((out / f"plan-{s}.json").read_text())
        index = json.loads((STAGE2 / f"index-{s}.json").read_text())
        rs = load_jsonl(out / f"out-{s}.jsonl")
        man = json.loads((out / f"out-{s}.jsonl.manifest.json").read_text())
        if man["executable_sha256"] != b["files"]["runner"]["sha256"] or man["status"] != "complete":
            post.append(f"{s}: manifest")
        post += [f"{s} {x}" for x in badm.admit_records(plan, index, rs, caps)]
        s2rows = {r["run"]: r for r in load_jsonl(STAGE2 / f"out-{s}.jsonl")}
        for r in rs:
            nat_eq[1] += 1
            nat_eq[0] += r["natural"]["readout"] == s2rows[r["run"]]["natural"]["readout"]
            for name, a in r["arms"].items():
                cov[1] += 1
                cov[0] += a["replacements"] == a["firings"] == len(a["target_span"])
                if name.startswith("ID-"):
                    ident[1] += 1
                    ident[0] += bool(a["identity_bit_exact"])
        targets += plan["targets"]
        rows += rs
        cur = load_jsonl(STAGE2 / f"out-currency-{s[-2:]}.jsonl")
        for r in cur:
            if r["run"].split("|")[2] in val:
                sep_targets.append({"id": r["id"], "run": r["run"], "arms": []})
                sep_rows.append({"id": r["id"], "run": r["run"], "natural": r["natural"], "arms": {}})
    protected_now = {str(p.relative_to(GF)): sha(p) for p in PROTECTED}
    integ.update(post_admission_failures=post[:50], identity=ident, natural_equals_stage2=nat_eq, coverage=cov,
                 protected_test3_unchanged=protected_now == b["protected_test3"])
    admitted = (not post and ident[0] == ident[1] == 40 and nat_eq[0] == nat_eq[1] == 40 and cov[0] == cov[1] == 880
                and integ["protected_test3_unchanged"])
    integ["status"] = "admitted" if admitted else "NOT admitted"
    (out / "integrity.json").write_text(json.dumps(integ, indent=1))
    print(json.dumps({k: integ[k] for k in ("status", "identity", "natural_equals_stage2", "coverage", "protected_test3_unchanged")}
                     | {"post_admission_failures": len(post)}))
    if not admitted:
        fail("integrity not admitted; no analysis")
    import gwtemplate_baseline_plan as bp
    bplan = json.loads((ROOT / FILES["baseline_plan"]).read_text())
    cands = next(iter(json.loads((out / f"plan-{SHARDS[0]}.json").read_text())["candidate_sets"].values()))
    cl = s2.Classes(bplan, dev, cands)
    tok = bp.tokenizer()
    s2b = json.loads((STAGE2 / "binding.json").read_text())
    arms, _ = s2.per_arm(targets + sep_targets, rows + sep_rows, cl, set(s2b["population"]["fit"]), {}, lambda i: tok.decode([i]))
    an.attach_propagation(arms, rows, 34)
    groups = an.summarise(arms)
    rep = {"schema": "larql.gwcompress.cp3a-report.v1",
           "status": "exploratory single-layer screen on development-validation countries; not confirmation; "
                     "B3 descriptive only (no maximum-class guard frozen)",
           "screen": an.screen(groups), "full_clamp_reference_stage2": an.full_clamp_reference(
               json.loads((STAGE2 / "report.json").read_text())),
           "groups": groups, "per_arm": arms,
           "constants": {"bootstrap": s2.BOOT, "seed": s2.SEED, "screen_lower": s2.GATE_A_LOWER,
                         "screen_phrasing": s2.GATE_A_PHRASING, "layers": list(an.LAYERS)}}
    (out / "report.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps(rep["screen"], indent=1))


if __name__ == "__main__":
    cmd, d = sys.argv[1], Path(sys.argv[2]).resolve()
    {"prepare": prepare, "bind": bind, "execute": execute}[cmd](d)
