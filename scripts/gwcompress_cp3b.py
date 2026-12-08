"""GW-COMPRESS-1 CP3b: position-subset single-layer screen, development-validation countries only.

    gwcompress_cp3b.py prepare OUT_DIR   # model-free: plans, compact store, inventory
    gwcompress_cp3b.py bind OUT_DIR      # identities, tests, --check, admission, recompute, refusals
    gwcompress_cp3b.py execute OUT_DIR   # verify binding, run (power guard), integrity, analysis

Owner GO 2026-11-20. The protocol is docs/gw-compress-1-cp3b-protocol.md.
- Exploratory screening, not confirmation; selects nothing for a claim.
- Runner: `gwcompress_band_runner`, unchanged, qualified in compress1-band-qual-02
  and for sub-windows in compress1-subspan-qual-01.
- Vectors: the Stage 2 (test3-stage2-02) C2, S and ID vectors, copied bit for bit;
  no recipe is changed, nothing is fitted, no C1.
- Position sets REL, LAST, LAST2, FULL, CTRL (gwcompress_cp3b_positions); P2 LAST
  is P2 REL, executed once.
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
import gwcompress_cp3b_positions as pos  # noqa: E402
import gwcompress_subspan_admit as sadm  # noqa: E402
import gwtemplate_test3_derived_admit as adm  # noqa: E402
import gwtemplate_test3_holdout_run as hr  # noqa: E402
import gwtemplate_test3_stage2_analyze as s2  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
STAGE2 = GF / "test3-stage2-02"
CP3A = GF / "compress1-cp3a-01"
QUAL = GF / "compress1-band-qual-02"
SUBQUAL = GF / "compress1-subspan-qual-01"
CAPTURE = GF / "test3-capture-01/capture"
SHARDS = ("capital-P2", "capital-P3")
KINDS = ("C2", "S")
LAYERS = (3, 4, 5, 6, 7)
ID_SET, ID_LAYER = "REL", 4
REPLICATE_LAYERS = (4, 6)
EXPECTED_CANDIDATES, EXPECTED_IDENTITY = 1800, 40
EXE = "target/release/examples/gwcompress_band_runner"
FILES = {
    "protocol": "docs/gw-compress-1-cp3b-protocol.md",
    "orchestrator": "scripts/gwcompress_cp3b.py",
    "positions": "scripts/gwcompress_cp3b_positions.py",
    "analysis": "scripts/gwcompress_cp3b_analyze.py",
    "tests": "scripts/test_gwcompress_cp3b.py",
    "subspan_admission": "scripts/gwcompress_subspan_admit.py",
    "subspan_qualification_script": "scripts/gwcompress_subspan_qualify.py",
    "stage2_analysis": "scripts/gwtemplate_test3_stage2_analyze.py",
    "band_admission": "scripts/gwcompress_band_admit.py",
    "band_tests": "scripts/test_gwcompress_band.py",
    "v1_admission": "scripts/gwtemplate_test3_derived_admit.py",
    "runner_source": "crates/larql-demos/examples/inference/gwcompress_band_runner.rs",
    "runner": EXE,
    "qualification": "output/gw-template-factorial/compress1-band-qual-02/qualification.json",
    "subspan_qualification": "output/gw-template-factorial/compress1-subspan-qual-01/qualification.json",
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
    FILES[f"cp3a_out_{_s}"] = f"output/gw-template-factorial/compress1-cp3a-01/out-{_s}.jsonl"
EXPECT = {"runner": "sha256:3ac83622bb339f471eebea86590de65b8613c01eea2cfcaec34f3213062a0d2c",
          "runner_source": "sha256:e8f7de1c9adf10e3429eeb5d0afd398ac48f564912341fc381bef8ec4050af09",
          "capture_manifest": "sha256:ce46d6923ee3686c970d91cdc9d1fbe88e9fe0a8260f12661a5b1da6b403599b"}
PROTECTED = [STAGE2 / "binding.json", STAGE2 / "report.json", GF / "test3-stage4-02/binding.json",
             GF / "test3-stage4-02/HOLDOUT-SPENT.txt", GF / "test3-c2ab-01/binding.json", QUAL / "qualification.json",
             CP3A / "binding.json", CP3A / "integrity.json", CP3A / "report.json",
             CP3A / "out-capital-P2.jsonl", CP3A / "out-capital-P3.jsonl"]
REPLICATE_FIELDS = ("step_logit_sha256", "readout", "vectors", "recipes", "replacements", "firings", "band",
                    "target_span", "span_carrier_sha256", "above_band_changed", "propagation_fixpoint")


def sha(p) -> str:
    return "sha256:" + hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def fail(m):
    raise SystemExit(f"FAIL CLOSED: {m}")


def run(args):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=ROOT)


def subarm(a: dict, l: int, span: list[int], name: str, identity: bool = False) -> dict:
    """One carrier layer l, restricted to the positions in span (vectors copied by key)."""
    vec = {f"{l}|{p}": a["vectors"][f"{l}|{p}"] for p in span}
    b = {"name": name, "from_layer": l + 1, "to_layer": l, "target_span": list(span), "vectors": vec}
    if identity:
        b["identity"] = True
    return b


def arm_names(phrasing: str, layers=LAYERS, kinds=KINDS) -> list[str]:
    return [f"ID-{ID_SET}-L{ID_LAYER}"] + [f"{k}-{s}-L{l}" for l in layers for s in pos.executed_sets(phrasing) for k in kinds]


def target_arms(t: dict, run_: dict, phrasing: str, layers=LAYERS, kinds=KINDS, id_layers=(ID_LAYER,), id_sets=(ID_SET,)) -> list[dict]:
    by = {a["name"]: a for a in t["arms"]}
    sp = pos.spans(run_, phrasing)
    arms = [subarm(by["ID-window-L1"], l, sp[s], f"ID-{s}-L{l}", identity=True) for l in id_layers for s in id_sets]
    arms += [subarm(by[f"{k}-window-L1"], l, sp[s], f"{k}-{s}-L{l}")
             for l in layers for s in pos.executed_sets(phrasing) for k in kinds]
    return arms


def compact_store(plan: dict, p1: dict, out: Path, stem: str) -> int:
    used = sorted({v for t in plan["targets"] for a in t["arms"] for v in a["vectors"].values()})
    hidden = p1["vector_store"]["hidden"]
    src = np.memmap(p1["vector_store"]["file"], dtype="<f4", mode="r")
    data = np.empty(len(used) * hidden, dtype="<f4")
    idx = {}
    for i, vid in enumerate(used):
        o = p1["vector_store"]["index"][vid]["offset"]
        data[i * hidden:(i + 1) * hidden] = src[o:o + hidden]
        idx[vid] = dict(p1["vector_store"]["index"][vid], offset=i * hidden)
    sf = out / f"store-{stem}.f32"
    data.tofile(sf)
    plan["vector_store"] = {"file": str(sf), "sha256": sha(sf), "hidden": hidden, "index": idx}
    return len(used)


def population():
    b = json.loads((STAGE2 / "binding.json").read_text())
    dev, val = b["population"]["development"], sorted(b["population"]["validation"])
    if set(val) != set(dev) - adm.fit_set(dev):
        fail("validation set differs from the frozen fit/validation split")
    return dev, val


def base_plan(p1: dict) -> dict:
    plan = {k: v for k, v in p1.items() if k not in ("targets", "runs", "schema")}
    plan.update(schema="larql.gwcompress.band-plan.v1", propagation_check=True, targets=[], runs={})
    return plan


def prepare(out: Path):
    if out.exists():
        fail(f"{out} exists")
    out.mkdir()
    dev, val = population()
    if set(val) & badm.SPENT_HOLDOUT:
        fail("a validation country is in the spent holdout")
    inv = {"validation": val, "layers": list(LAYERS), "kinds": list(KINDS), "sets": list(pos.SETS),
           "aliases": pos.ALIASES, "identity": f"ID-{ID_SET}-L{ID_LAYER}", "shards": {}, "positions": {}}
    for s in SHARDS:
        ph = s.split("-")[1]
        p1 = json.loads((STAGE2 / f"plan-{s}.json").read_text())
        plan = base_plan(p1)
        for t in p1["targets"]:
            if t["run"].split("|")[2] not in val:
                continue
            r = p1["runs"][t["run"]]
            plan["targets"].append({k: t[k] for k in ("id", "run", "candidate_set")} | {"arms": target_arms(t, r, ph)})
            plan["runs"][t["run"]] = r
            inv["positions"][t["run"]] = {"window": r["window"], "spans": pos.spans(r, ph)}
        n_vec = compact_store(plan, p1, out, s)
        (out / f"plan-{s}.json").write_text(json.dumps(plan, indent=1))
        n_arms = sum(len(t["arms"]) for t in plan["targets"])
        inv["shards"][s] = {"targets": len(plan["targets"]), "arms": n_arms, "vectors": n_vec,
                            "arm_names": arm_names(ph)}
    inv["candidate_arms"] = sum(v["arms"] - v["targets"] for v in inv["shards"].values())
    inv["identity_arms"] = sum(v["targets"] for v in inv["shards"].values())
    if inv["candidate_arms"] != EXPECTED_CANDIDATES or inv["identity_arms"] != EXPECTED_IDENTITY:
        fail(f"inventory {inv['candidate_arms']} + {inv['identity_arms']} differs from the approved "
             f"{EXPECTED_CANDIDATES} + {EXPECTED_IDENTITY}")
    (out / "inventory.json").write_text(json.dumps(inv, indent=1))
    print(json.dumps({k: inv[k] for k in ("candidate_arms", "identity_arms")}
                     | {"shards": {s: {k: v for k, v in x.items() if k != "arm_names"} for s, x in inv["shards"].items()}}, indent=1))


def bind(out: Path):
    if (out / "binding.json").exists():
        fail("already bound")
    dev, val = population()
    files = {k: {"path": p, "sha256": sha(ROOT / p)} for k, p in FILES.items()}
    for k, v in EXPECT.items():
        if files[k]["sha256"] != v:
            fail(f"{k} identity {files[k]['sha256']} != qualified {v}")
    for q in (QUAL, SUBQUAL):
        if json.loads((q / "qualification.json").read_text())["status"] != "qualified":
            fail(f"{q.name} is not 'qualified'")
    for s in SHARDS:
        files[f"plan_{s}"] = {"path": str((out / f"plan-{s}.json").relative_to(ROOT)), "sha256": sha(out / f"plan-{s}.json")}
        files[f"store_{s}"] = {"path": str((out / f"store-{s}.f32").relative_to(ROOT)), "sha256": sha(out / f"store-{s}.f32")}
    files["inventory"] = {"path": str((out / "inventory.json").relative_to(ROOT)), "sha256": sha(out / "inventory.json")}
    tests = {}
    for t in ("scripts/test_gwcompress_band.py", "scripts/test_gwcompress_cp3b.py"):
        r = run([sys.executable, "-m", "unittest", t])
        tests[t] = r.stderr.strip().splitlines()[-1]
        if r.returncode != 0:
            fail(f"tests {t}: {r.stderr[-400:]}")
    import gwtemplate_baseline_plan as bp
    tok = bp.tokenizer()
    inv = json.loads((out / "inventory.json").read_text())
    caps = adm.Captures([CAPTURE])
    checks, admission, recomp, refusals = {}, {}, {"vectors": 0, "failures": 0}, {}
    for s in SHARDS:
        ph = s.split("-")[1]
        plan = json.loads((out / f"plan-{s}.json").read_text())
        index = json.loads((STAGE2 / f"index-{s}.json").read_text())
        r = run([ROOT / EXE, "--check", out / f"plan-{s}.json"])
        if r.returncode != 0:
            fail(f"--check {s}: {r.stderr[-300:]}")
        checks[s] = r.stdout.strip()
        f = badm.admit_plan(plan, index, caps, dev)
        f += sadm.admit_subspan_plan(plan, lambda i: tok.decode(i), {ph: inv["shards"][s]["arm_names"]})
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
    import gwcompress_cp3b_analyze as an
    b = {"schema": "larql.gwcompress.cp3b-binding.v1", "status": "bound",
         "authorisation": "owner GO 2026-11-20: CP3b position-subset single-layer screen, development-validation only; exploratory",
         "files": files, "population": {"validation": val, "spent_holdout_refused": sorted(badm.SPENT_HOLDOUT)},
         "inventory": inv, "runner_checks": checks, "pre_admission_failures": admission, "recompute": recomp,
         "spent_holdout_refusal": refusals, "tests": tests, "power_policy": "pause_on_battery",
         "protected": {str(p.relative_to(GF)): sha(p) for p in PROTECTED},
         "bootstrap": {"seed": s2.SEED, "resamples": s2.BOOT, "cluster": "target country", "order": an.ORDER_NOTE}}
    (out / "binding.json").write_text(json.dumps(b, indent=1))
    print("bound", sha(out / "binding.json"))


def replicate_cp3a(rows_by_shard: dict) -> dict:
    """FULL at L4/L6 must equal the CP3a carrier-L4/L6 records bit-exactly."""
    res = {"arms": 0, "equal": 0, "diff": []}
    for s, rows in rows_by_shard.items():
        a3 = {r["id"]: r for r in load_jsonl(CP3A / f"out-{s}.jsonl")}
        for r in rows:
            old = a3[r["id"]]
            if r["natural"] != old["natural"]:
                res["diff"].append(f"{r['id']} natural")
            for k in KINDS:
                for l in REPLICATE_LAYERS:
                    res["arms"] += 1
                    a, b = r["arms"][f"{k}-FULL-L{l}"], old["arms"][f"{k}-carrier-L{l}"]
                    bad = [f for f in REPLICATE_FIELDS if a.get(f) != b.get(f)]
                    res["equal"] += not bad
                    if bad:
                        res["diff"].append(f"{r['id']} {k}-FULL-L{l}: {bad}")
    return res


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
    targets, rows, sep_targets, sep_rows, by_shard = [], [], [], [], {}
    post, ident, nat_eq, cov = [], [0, 0], [0, 0], [0, 0]
    for s in SHARDS:
        plan = json.loads((out / f"plan-{s}.json").read_text())
        index = json.loads((STAGE2 / f"index-{s}.json").read_text())
        rs = load_jsonl(out / f"out-{s}.jsonl")
        man = json.loads((out / f"out-{s}.jsonl.manifest.json").read_text())
        if man["executable_sha256"] != b["files"]["runner"]["sha256"] or man["status"] != "complete":
            post.append(f"{s}: manifest")
        post += [f"{s} {x}" for x in badm.admit_records(plan, index, rs, caps)]
        post += [f"{s} {x}" for x in sadm.admit_subspan_records(plan, rs, caps)]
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
        by_shard[s] = rs
        cur = load_jsonl(STAGE2 / f"out-currency-{s[-2:]}.jsonl")
        for r in cur:
            if r["run"].split("|")[2] in val:
                sep_targets.append({"id": r["id"], "run": r["run"], "arms": []})
                sep_rows.append({"id": r["id"], "run": r["run"], "natural": r["natural"], "arms": {}})
    rep3a = replicate_cp3a(by_shard)
    protected_now = {str(p.relative_to(GF)): sha(p) for p in PROTECTED}
    n_all = EXPECTED_CANDIDATES + EXPECTED_IDENTITY
    integ.update(post_admission_failures=post[:50], n_post_admission_failures=len(post), identity=ident,
                 natural_equals_stage2=nat_eq, coverage=cov, cp3a_replication=rep3a | {"diff": rep3a["diff"][:20]},
                 protected_unchanged=protected_now == b["protected"])
    admitted = (not post and ident[0] == ident[1] == EXPECTED_IDENTITY and nat_eq[0] == nat_eq[1] == 40
                and cov[0] == cov[1] == n_all and rep3a["arms"] == 160 and rep3a["equal"] == 160
                and integ["protected_unchanged"])
    integ["status"] = "admitted" if admitted else "NOT admitted"
    (out / "integrity.json").write_text(json.dumps(integ, indent=1))
    print(json.dumps({k: integ[k] for k in ("status", "identity", "natural_equals_stage2", "coverage", "protected_unchanged",
                                            "n_post_admission_failures")} | {"cp3a_replication": [rep3a["equal"], rep3a["arms"]]}))
    if not admitted:
        fail("integrity not admitted; no analysis")
    import gwcompress_cp3b_analyze as an
    import gwtemplate_baseline_plan as bp
    bplan = json.loads((ROOT / FILES["baseline_plan"]).read_text())
    cands = next(iter(json.loads((out / f"plan-{SHARDS[0]}.json").read_text())["candidate_sets"].values()))
    cl = s2.Classes(bplan, dev, cands)
    tok = bp.tokenizer()
    s2b = json.loads((STAGE2 / "binding.json").read_text())
    arms, _ = s2.per_arm(targets + sep_targets, rows + sep_rows, cl, set(s2b["population"]["fit"]), {}, lambda i: tok.decode([i]))
    rep = an.report(arms)
    (out / "report.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps(rep["screen"], indent=1))


if __name__ == "__main__":
    cmd, d = sys.argv[1], Path(sys.argv[2]).resolve()
    {"prepare": prepare, "bind": bind, "execute": execute}[cmd](d)
