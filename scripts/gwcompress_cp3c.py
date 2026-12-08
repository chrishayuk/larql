"""GW-COMPRESS-1 CP3c: every contiguous window span at L4, development-validation countries only.

    gwcompress_cp3c.py prepare OUT_DIR   # model-free: plans, compact store, inventory
    gwcompress_cp3c.py bind OUT_DIR      # identities, tests, --check, admission, recompute, planted defects
    gwcompress_cp3c.py execute OUT_DIR   # verify binding, run (power logged), integrity, analysis

Owner GO 2026-11-21. Protocol: docs/gw-compress-1-cp3c-protocol.md.
- Exploratory, development only; selects nothing for a claim; the full-window
  L4 intervention is unchanged and is the exact reference.
- Runner `gwcompress_band_runner`, unchanged (qualified in compress1-band-qual-02
  and for sub-windows in compress1-subspan-qual-01).
- Vectors: the Stage 2 C2, S and ID vectors at L4, copied bit for bit. No C1,
  no fitting, no recipe change. The spent Test 3 holdout is never touched.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwcompress_band_admit as badm  # noqa: E402
import gwcompress_cp3b as cp  # noqa: E402
import gwcompress_cp3c_spans as sp  # noqa: E402
import gwcompress_span_admit as spadm  # noqa: E402
import gwcompress_subspan_admit as sadm  # noqa: E402
import gwtemplate_test3_derived_admit as adm  # noqa: E402
import gwtemplate_test3_holdout_run as hr  # noqa: E402
import gwtemplate_test3_stage2_analyze as s2  # noqa: E402

GF, STAGE2, CP3A, CAPTURE, SHARDS, EXE, sha, fail, run, load_jsonl = (
    cp.GF, cp.STAGE2, cp.CP3A, cp.CAPTURE, cp.SHARDS, cp.EXE, cp.sha, cp.fail, cp.run, cp.load_jsonl)
CP3B = GF / "compress1-cp3b-01"
KINDS = ("C2", "S")
LAYER = 4
EXPECTED_CANDIDATES = 20 * 6 * 2 + 20 * 10 * 2   # 640
EXPECTED_IDENTITY = 20 * 6 + 20 * 10              # 320
EXPECTED_CP3B_REPLICATION = 20 * 4 * 2 + 20 * 5 * 2  # 360
EXPECTED_CP3A_REPLICATION = 40 * 2                  # 80
FILES = dict(cp.FILES)
FILES.update({
    "protocol": "docs/gw-compress-1-cp3c-protocol.md",
    "orchestrator": "scripts/gwcompress_cp3c.py",
    "spans": "scripts/gwcompress_cp3c_spans.py",
    "analysis": "scripts/gwcompress_cp3c_analyze.py",
    "tests": "scripts/test_gwcompress_cp3c.py",
    "span_admission": "scripts/gwcompress_span_admit.py",
    "cp3b_orchestrator": "scripts/gwcompress_cp3b.py",
    "cp3b_positions": "scripts/gwcompress_cp3b_positions.py",
    "cp3b_binding": "output/gw-template-factorial/compress1-cp3b-01/binding.json",
    "cp3b_integrity": "output/gw-template-factorial/compress1-cp3b-01/integrity.json",
})
for _s in SHARDS:
    FILES[f"cp3b_out_{_s}"] = f"output/gw-template-factorial/compress1-cp3b-01/out-{_s}.jsonl"
PROTECTED = cp.PROTECTED + [CP3B / f for f in ("binding.json", "integrity.json", "report.json", "inventory.json",
                                                "out-capital-P2.jsonl", "out-capital-P3.jsonl")]


def labels() -> dict:
    return {ph: {t: sp.label(ph, t) for t in sp.span_tags(ph)} for ph in ("P2", "P3")}


def arm_names(ph: str) -> list[str]:
    return ([f"ID-{t}-L{LAYER}" for t in sp.span_tags(ph)]
            + [f"{k}-{t}-L{LAYER}" for t in sp.span_tags(ph) for k in KINDS])


def target_arms(t: dict, r: dict, ph: str) -> list[dict]:
    by = {a["name"]: a for a in t["arms"]}
    spans = sp.spans(r, ph)
    arms = [cp.subarm(by["ID-window-L1"], LAYER, spans[g], f"ID-{g}-L{LAYER}", identity=True) for g in sp.span_tags(ph)]
    arms += [cp.subarm(by[f"{k}-window-L1"], LAYER, spans[g], f"{k}-{g}-L{LAYER}") for g in sp.span_tags(ph) for k in KINDS]
    return arms


def prepare(out: Path):
    if out.exists():
        fail(f"{out} exists")
    out.mkdir()
    dev, val = cp.population()
    if set(val) & badm.SPENT_HOLDOUT:
        fail("a validation country is in the spent holdout")
    inv = {"validation": val, "layer": LAYER, "kinds": list(KINDS), "labels": labels(),
           "cp3b_sets": sp.CP3B_SET, "shards": {}, "positions": {}}
    for s in SHARDS:
        ph = s.split("-")[1]
        p1 = json.loads((STAGE2 / f"plan-{s}.json").read_text())
        plan = cp.base_plan(p1)
        for t in p1["targets"]:
            if t["run"].split("|")[2] not in val:
                continue
            r = p1["runs"][t["run"]]
            plan["targets"].append({k: t[k] for k in ("id", "run", "candidate_set")} | {"arms": target_arms(t, r, ph)})
            plan["runs"][t["run"]] = r
            inv["positions"][t["run"]] = {"window": r["window"], "spans": sp.spans(r, ph)}
        n_vec = cp.compact_store(plan, p1, out, s)
        (out / f"plan-{s}.json").write_text(json.dumps(plan, indent=1))
        n_arms = sum(len(t["arms"]) for t in plan["targets"])
        n_id = sum(1 for t in plan["targets"] for a in t["arms"] if a.get("identity"))
        inv["shards"][s] = {"targets": len(plan["targets"]), "arms": n_arms, "identity_arms": n_id, "vectors": n_vec,
                            "unique_spans": len(sp.span_tags(ph)), "arm_names": arm_names(ph)}
    inv["identity_arms"] = sum(v["identity_arms"] for v in inv["shards"].values())
    inv["candidate_arms"] = sum(v["arms"] for v in inv["shards"].values()) - inv["identity_arms"]
    if inv["candidate_arms"] != EXPECTED_CANDIDATES or inv["identity_arms"] != EXPECTED_IDENTITY:
        fail(f"inventory {inv['candidate_arms']} + {inv['identity_arms']} differs from "
             f"{EXPECTED_CANDIDATES} + {EXPECTED_IDENTITY}")
    (out / "inventory.json").write_text(json.dumps(inv, indent=1))
    print(json.dumps({k: inv[k] for k in ("candidate_arms", "identity_arms")}
                     | {"shards": {s: {k: v for k, v in x.items() if k != "arm_names"} for s, x in inv["shards"].items()}}, indent=1))


def planted_plan_defects(plans: dict, decode, inv: dict, caps, dev, out: Path) -> dict:
    """Plan-level planted defects; each must be refused."""
    att = {}
    lab = inv["labels"]

    def admit(p, ph):
        return spadm.admit_span_plan(p, decode, {ph: inv["shards"][f"capital-{ph}"]["arm_names"]}, lab, ("ID",) + KINDS)

    def arm(p, name):
        return next(a for a in p["targets"][0]["arms"] if a["name"] == name)

    def check(p, label_):
        f = out / "attacks" / f"{label_}.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps(p))
        r = run([ROOT / EXE, "--check", f])
        return r.returncode, (r.stderr + r.stdout).strip()[-300:]

    p3, idx3 = plans["capital-P3"]
    p2, _ = plans["capital-P2"]
    # wrong relative position: W12 (" the capital") shifted one slot right, with the valid vectors of those slots
    p = copy.deepcopy(p3)
    w = p["runs"][p["targets"][0]["run"]]["window"]
    a, b = arm(p, "C2-W12-L4"), arm(p, "C2-W23-L4")
    a["target_span"], a["vectors"] = list(b["target_span"]), dict(b["vectors"])
    f = admit(p, "P3")
    att["wrong_relative_position"] = {"refused": any("is not window[1..2]" in x for x in f), "messages": f[:3]}
    # duplicate equivalent arm under another name
    p = copy.deepcopy(p2)
    p["targets"][0]["arms"].append(dict(copy.deepcopy(arm(p, "C2-W22-L4")), name="C2-W22-L5"))
    f = admit(p, "P2")
    att["duplicate_equivalent_arm"] = {"refused": any("duplicate of C2-W22-L4" in x for x in f)
                                       and any("arm inventory differs" in x for x in f), "messages": f[:3]}
    # missing span (one W13 arm dropped)
    p = copy.deepcopy(p3)
    p["targets"][0]["arms"] = [x for x in p["targets"][0]["arms"] if x["name"] != "S-W13-L4"]
    f = admit(p, "P3")
    att["missing_span"] = {"refused": any("spans missing" in x for x in f) and any("inventory differs" in x for x in f),
                           "messages": f[:3]}
    # mislabelled span: W11 given a W22 span
    p = copy.deepcopy(p2)
    a, b = arm(p, "C2-W11-L4"), arm(p, "C2-W22-L4")
    a["target_span"], a["vectors"] = list(b["target_span"]), dict(b["vectors"])
    f = admit(p, "P2")
    att["mislabelled_span"] = {"refused": any("does not match its label" in x for x in f), "messages": f[:3]}
    # missing vector: runner and admission
    p = copy.deepcopy(p3)
    arm(p, "C2-W13-L4")["vectors"].popitem()
    rc, msg = check(p, "missing_vector")
    f = admit(p, "P3") + badm.admit_plan(p, idx3, caps, dev)
    att["missing_vector"] = {"refused": rc != 0 and "do not cover exactly" in msg and any("cover exactly" in x for x in f),
                             "runner": msg, "admission": f[:3]}
    # wrong layer vector (L5 vector in an L4 arm)
    p = copy.deepcopy(p3)
    a = arm(p, "S-W11-L4")
    k = next(iter(a["vectors"]))
    a["vectors"] = {k.replace("4|", "5|", 1): a["vectors"][k]}
    rc, msg = check(p, "wrong_layer_vector")
    f = admit(p, "P3")
    att["wrong_layer_vector"] = {"refused": rc != 0 and any("cover exactly" in x for x in f), "runner": msg, "admission": f[:3]}
    # spent holdout
    p = copy.deepcopy(p2)
    rid = p["targets"][0]["run"]
    p["runs"][rid]["country"] = "TO"
    p["holdout"] = [x for x in p["holdout"] if x != "TO"]
    rc, msg = check(p, "spent_holdout")
    att["spent_holdout"] = {"refused": rc != 0 and "spent Test 3 holdout" in msg, "runner": msg}
    return att


def bind(out: Path):
    if (out / "binding.json").exists():
        fail("already bound")
    dev, val = cp.population()
    files = {k: {"path": p, "sha256": sha(ROOT / p)} for k, p in FILES.items()}
    for k, v in cp.EXPECT.items():
        if files[k]["sha256"] != v:
            fail(f"{k} identity {files[k]['sha256']} != qualified {v}")
    for q in (cp.QUAL, cp.SUBQUAL):
        if json.loads((q / "qualification.json").read_text())["status"] != "qualified":
            fail(f"{q.name} is not 'qualified'")
    if json.loads((CP3B / "integrity.json").read_text())["status"] != "admitted":
        fail("CP3b integrity is not admitted")
    for s in SHARDS:
        for nm in (f"plan-{s}.json", f"store-{s}.f32"):
            files[nm] = {"path": str((out / nm).relative_to(ROOT)), "sha256": sha(out / nm)}
    files["inventory"] = {"path": str((out / "inventory.json").relative_to(ROOT)), "sha256": sha(out / "inventory.json")}
    tests = {}
    for t in ("scripts/test_gwcompress_band.py", "scripts/test_gwcompress_cp3b.py", "scripts/test_gwcompress_cp3c.py"):
        r = run([sys.executable, "-m", "unittest", t])
        tests[t] = r.stderr.strip().splitlines()[-1]
        if r.returncode != 0:
            fail(f"tests {t}: {r.stderr[-400:]}")
    import gwtemplate_baseline_plan as bp
    tok = bp.tokenizer()
    decode = lambda i: tok.decode(i)  # noqa: E731
    inv = json.loads((out / "inventory.json").read_text())
    caps = adm.Captures([CAPTURE])
    checks, admission, recomp, plans = {}, {}, {"vectors": 0, "failures": 0}, {}
    for s in SHARDS:
        ph = s.split("-")[1]
        plan = json.loads((out / f"plan-{s}.json").read_text())
        index = json.loads((STAGE2 / f"index-{s}.json").read_text())
        r = run([ROOT / EXE, "--check", out / f"plan-{s}.json"])
        if r.returncode != 0:
            fail(f"--check {s}: {r.stderr[-300:]}")
        checks[s] = r.stdout.strip()
        f = badm.admit_plan(plan, index, caps, dev)
        f += spadm.admit_span_plan(plan, decode, {ph: inv["shards"][s]["arm_names"]}, inv["labels"], ("ID",) + KINDS)
        admission[s] = len(f)
        if f:
            fail(f"pre-run admission {s}: {f[:5]}")
        data = np.fromfile(out / f"store-{s}.f32", dtype="<f4")
        for vid, e in plan["vector_store"]["index"].items():
            recomp["vectors"] += 1
            v = data[e["offset"]:e["offset"] + plan["vector_store"]["hidden"]]
            if adm.vsha(adm.recompute(index[vid]["recipe"], caps)) != e["sha256"] or adm.vsha(v) != e["sha256"]:
                recomp["failures"] += 1
        if not badm.SPENT_HOLDOUT <= set(plan["holdout"]):
            fail(f"{s}: plan holdout list incomplete")
        plans[s] = (plan, index)
    if recomp["failures"]:
        fail(f"recompute failures {recomp}")
    att = planted_plan_defects(plans, decode, inv, caps, dev, out)
    if not all(v["refused"] for v in att.values()):
        fail(f"planted plan defect accepted: {[k for k, v in att.items() if not v['refused']]}")
    import gwcompress_cp3c_analyze as an
    b = {"schema": "larql.gwcompress.cp3c-binding.v1", "status": "bound",
         "authorisation": "owner GO 2026-11-21: CP3c exhaustive contiguous spans at L4, development-validation only; exploratory",
         "files": files, "population": {"validation": val, "spent_holdout_refused": sorted(badm.SPENT_HOLDOUT)},
         "inventory": {k: v for k, v in inv.items() if k != "positions"}, "runner_checks": checks,
         "pre_admission_failures": admission, "recompute": recomp, "planted_plan_defects": att, "tests": tests,
         "power_policy": "log_only", "protected": {str(p.relative_to(GF)): sha(p) for p in PROTECTED},
         "bootstrap": {"seed": s2.SEED, "resamples": s2.BOOT, "cluster": "target country", "order": an.ORDER_NOTE}}
    (out / "binding.json").write_text(json.dumps(b, indent=1))
    print("bound", sha(out / "binding.json"))


def replicate(rows_by_shard: dict) -> dict:
    """Spans executed in CP3b (L4) and CP3a (FULL, carrier-L4) must reproduce bit-exactly."""
    res = {"cp3b": {"arms": 0, "equal": 0, "diff": []}, "cp3a": {"arms": 0, "equal": 0, "diff": []}}
    for s, rows in rows_by_shard.items():
        ph = s.split("-")[1]
        b3 = {r["id"]: r for r in load_jsonl(CP3B / f"out-{s}.jsonl")}
        a3 = {r["id"]: r for r in load_jsonl(CP3A / f"out-{s}.jsonl")}
        for r in rows:
            for k in KINDS:
                for tag, set_ in sp.CP3B_SET[ph].items():
                    pairs = [("cp3b", b3[r["id"]]["arms"][f"{k}-{set_}-L{LAYER}"])]
                    if tag == sp.full_tag(ph):
                        pairs.append(("cp3a", a3[r["id"]]["arms"][f"{k}-carrier-L{LAYER}"]))
                    for src, old in pairs:
                        res[src]["arms"] += 1
                        bad = [f for f in cp.REPLICATE_FIELDS if r["arms"][f"{k}-{tag}-L{LAYER}"].get(f) != old.get(f)]
                        res[src]["equal"] += not bad
                        if bad:
                            res[src]["diff"].append(f"{r['id']} {k}-{tag}: {bad}")
    return res


def planted_record_defects(plan: dict, rows: list[dict], caps) -> dict:
    """Record-level planted defects on a copy of the real P3 records (span W12 = ' the capital')."""
    t = plan["targets"][0]
    w = plan["runs"][t["run"]]["window"]

    def tamper(l, p):
        rr = copy.deepcopy(rows)
        rec = next(x for x in rr if x["id"] == t["id"])
        rec["arms"]["C2-W12-L4"]["span_carrier_sha256"][f"{l}|{p}"] = "sha256:" + "f" * 64
        return sadm.admit_subspan_records(plan, rr, caps)

    f1, f2, f3, f4 = tamper(4, w[3]), tamper(2, w[0]), tamper(20, w[0]), tamper(20, w[3])
    return {"after_span_at_layer": {"refused": bool(f1)}, "before_span_below_layer": {"refused": bool(f2)},
            "before_span_above_layer": {"refused": bool(f3)},
            "accepted_after_span_above_layer_causal": {"refused": not f4,
                                                       "note": "positive control: must be ACCEPTED (refused=True means accepted correctly)"}}


def execute(out: Path):
    b = json.loads((out / "binding.json").read_text())
    for k, f in b["files"].items():
        if sha(ROOT / f["path"]) != f["sha256"]:
            fail(f"bound file changed: {k}")
    if (out / "integrity.json").exists():
        fail("already executed")
    guard = hr.PowerGuard(enforce=False)
    t0 = time.time()
    for s in SHARDS:
        with open(out / f"runner-{s}-stderr.txt", "w") as err:
            rc = guard.run([str(ROOT / EXE), str(out / f"plan-{s}.json"), str(out / f"out-{s}.jsonl")], stderr=err, label=s)
        if rc != 0:
            (out / "integrity.json").write_text(json.dumps({"status": "runner failure", "shard": s, "rc": rc,
                                                            "power_events": guard.events}, indent=1))
            fail(f"runner {s} rc={rc}")
    dev, val = cp.population()
    caps = adm.Captures([CAPTURE])
    integ = {"power_policy": "log_only", "power_events": guard.events, "wall_seconds": round(time.time() - t0, 1)}
    targets, rows, sep_targets, sep_rows, by_shard, plans = [], [], [], [], {}, {}
    post, ident, nat_eq, cov = [], [0, 0], [0, 0], [0, 0]
    for s in SHARDS:
        plan = json.loads((out / f"plan-{s}.json").read_text())
        plans[s] = plan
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
        for r in load_jsonl(STAGE2 / f"out-currency-{s[-2:]}.jsonl"):
            if r["run"].split("|")[2] in val:
                sep_targets.append({"id": r["id"], "run": r["run"], "arms": []})
                sep_rows.append({"id": r["id"], "run": r["run"], "natural": r["natural"], "arms": {}})
    rep = replicate(by_shard)
    rec_att = planted_record_defects(plans["capital-P3"], by_shard["capital-P3"], caps)
    protected_now = {str(p.relative_to(GF)): sha(p) for p in PROTECTED}
    n_all = EXPECTED_CANDIDATES + EXPECTED_IDENTITY
    integ.update(post_admission_failures=post[:50], n_post_admission_failures=len(post), identity=ident,
                 natural_equals_stage2=nat_eq, coverage=cov,
                 replication={k: v | {"diff": v["diff"][:20]} for k, v in rep.items()},
                 planted_record_defects=rec_att, protected_unchanged=protected_now == b["protected"])
    admitted = (not post and ident[0] == ident[1] == EXPECTED_IDENTITY and nat_eq[0] == nat_eq[1] == 40
                and cov[0] == cov[1] == n_all
                and rep["cp3b"]["arms"] == rep["cp3b"]["equal"] == EXPECTED_CP3B_REPLICATION
                and rep["cp3a"]["arms"] == rep["cp3a"]["equal"] == EXPECTED_CP3A_REPLICATION
                and all(v["refused"] for v in rec_att.values()) and integ["protected_unchanged"])
    integ["status"] = "admitted" if admitted else "NOT admitted"
    (out / "integrity.json").write_text(json.dumps(integ, indent=1))
    print(json.dumps({k: integ[k] for k in ("status", "identity", "natural_equals_stage2", "coverage",
                                            "protected_unchanged", "n_post_admission_failures")}
                     | {"replication": {k: [v["equal"], v["arms"]] for k, v in rep.items()}}))
    if not admitted:
        fail("integrity not admitted; no analysis")
    import gwcompress_cp3c_analyze as an
    import gwtemplate_baseline_plan as bp
    bplan = json.loads((ROOT / FILES["baseline_plan"]).read_text())
    cands = next(iter(plans[SHARDS[0]]["candidate_sets"].values()))
    cl = s2.Classes(bplan, dev, cands)
    tok = bp.tokenizer()
    s2b = json.loads((STAGE2 / "binding.json").read_text())
    arms, _ = s2.per_arm(targets + sep_targets, rows + sep_rows, cl, set(s2b["population"]["fit"]), {}, lambda i: tok.decode([i]))
    top1 = {}
    for t, r in zip(targets, rows):
        for name, a in r["arms"].items():
            if not name.startswith("ID-"):
                top1[f"{t['run']}|{name}"] = tok.decode([a["readout"]["next"]])
    report = an.report(arms, top1)
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report["screen"], indent=1))


if __name__ == "__main__":
    cmd, d = sys.argv[1], Path(sys.argv[2]).resolve()
    {"prepare": prepare, "bind": bind, "execute": execute}[cmd](d)
