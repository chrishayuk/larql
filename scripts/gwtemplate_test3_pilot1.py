"""TEST3-PILOT-1: exploratory C1/C2 feasibility pilot (docs/gw-template-factorial-test3-pilot-1.md).

    gwtemplate_test3_pilot1.py bind OUT_DIR
    gwtemplate_test3_pilot1.py execute OUT_DIR

**bind** (OUT_DIR must not exist) runs these steps:
1. checks the qualified identities;
2. selects the 6 fit countries;
3. builds the store and plan (24 cells × 6 arms);
4. runs the runner's `--check`, the independent pilot audit and an
   independent recompute;
5. writes binding.json.

**execute** runs these steps:
1. re-verifies every bound hash;
2. refuses on battery;
3. runs the runner;
4. runs post-execution admission and the integrity checks (identity,
   natural, C0/S against Test 2);
5. runs the descriptive analysis.

It never reads a validation or holdout country.
"""
from __future__ import annotations

import collections
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test3_candidates as cand  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
STAGE1B = GF / "test3-capture-01"
T2 = GF / "test2-02"
RUNNER = "target/release/examples/gwtemplate_test3_derived_runner"
PILOT_SALT = "gw-template-factorial/test3-pilot-1/v1|"
N_PILOT = 6
TOP_K = 64
KINDS = ("ID", "C0", "S", "C1", "C2", "C1E")
FILES = {
    "runner_exe": RUNNER,
    "runner_source": "crates/larql-demos/examples/inference/gwtemplate_test3_derived_runner.rs",
    "builder": "scripts/gwtemplate_test3_candidates.py",
    "admission": "scripts/gwtemplate_test3_derived_admit.py",
    "pilot": "scripts/gwtemplate_test3_pilot1.py",
    "pilot_audit": "scripts/gwtemplate_test3_pilot1_audit.py",
    "pilot_doc": "docs/gw-template-factorial-test3-pilot-1.md",
    "analysis_helpers": "scripts/gwtemplate_test3_stage2_analyze.py",
    "capture_manifest": "output/gw-template-factorial/test3-capture-01/capture/manifest.json",
    "capture_plan": "output/gw-template-factorial/test3-capture-01/capture-plan.json",
    "derived_qualification": "output/gw-template-factorial/test3-derived-qual-01/qualification.json",
    "test2_plan": "output/gw-template-factorial/test2-02/plan.json",
    "test2_output": "output/gw-template-factorial/test2-02/run/runner-out.jsonl",
    "baseline_plan": "output/gw-template-factorial/baseline-01/plan.json",
    "tokenizer_helper": "scripts/gwtemplate_baseline_plan.py",
    "stage2_binding": "output/gw-template-factorial/test3-stage2-02/binding.json",
}
STAGE2_BINDING = "sha256:8d53292a5da0f4fa3d7758fe3a305c4a55f7e43658282075d078cff351bafc62"


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return "sha256:" + h.hexdigest()


def fail(m):
    raise SystemExit(f"FAIL CLOSED: {m}")


def run(args):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=ROOT)


def check_identities() -> dict:
    hs = {k: sha(ROOT / p) for k, p in FILES.items()}
    dq = json.loads((ROOT / FILES["derived_qualification"]).read_text())
    if dq.get("status") != "qualified":
        fail("derived runner not qualified")
    for k, qk in (("runner_exe", "runner_sha256"), ("runner_source", "runner_source_sha256"),
                  ("builder", "builder_sha256"), ("admission", "admission_sha256"),
                  ("capture_manifest", "stage1b_manifest_sha256")):
        if hs[k] != dq["inputs"][qk]:
            fail(f"{k} is not the qualified version")
    if hs["stage2_binding"] != STAGE2_BINDING:
        fail("the bound Stage 2 binding changed")
    return hs


def pilot_countries(fit):
    return sorted(sorted(fit, key=lambda c: hashlib.sha256((PILOT_SALT + c).encode()).hexdigest())[:N_PILOT])


def c0_donor(donors, fit):
    for k, d in enumerate(donors, 1):
        if d in fit:
            return k, d
    raise SystemExit("FAIL CLOSED: no fit-set donor")


def build(d: Path) -> dict:
    cap_plan = json.loads((STAGE1B / "capture-plan.json").read_text())
    t2 = json.loads((T2 / "plan.json").read_text())
    t2t = {t["run"]: t for t in t2["targets"]}
    dev = sorted({r["country"] for r in cap_plan["runs"].values()})
    fit, val = cand.split(dev)
    six = pilot_countries(fit)
    full = cand.Capture.load(STAGE1B / "capture", cap_plan)
    # A restricted capture view: only fit-set windows are readable, so no validation capture can be touched.
    cap = cand.Capture({k: v for k, v in full._w.items() if k[2] in set(fit)}, set(cap_plan["holdout"]) | set(val))
    b = cand.Builder(cap, fit)
    layers, hidden = cap_plan["layers"], next(iter(cap._w.values())).shape[2]
    st = cand.Store(hidden)
    targets, runs = [], {}
    for rel in cand.RELATIONS:
        for ph in ("P2", "P3"):
            for Y in six:
                rid = f"{rel}|{ph}|{Y}"
                win = cap_plan["runs"][rid]["window"]
                k, X = c0_donor(t2t[rid]["donors"], set(fit))
                built = {"ID": b.reference("ID", Y, rel, ph), "C0": b.reference("C0", Y, rel, ph, X),
                         "S": b.reference("S", Y, rel, ph)}
                for kind in ("C1", "C2", "C1E"):
                    built[kind] = b.candidate(kind, Y, rel, ph)
                arms = []
                for kind in KINDS:
                    v, rec = built[kind]
                    vec = {f"{l}|{win[j]}": st.add(v[l, j], rec, l, j, win[j], cap, source_slot=j)
                           for l in range(layers) for j in range(len(win))}
                    name = "C0-D1-L1" if kind == "C0" else f"{kind}-window-L1"
                    arm = {"name": name, "from_layer": 1, "target_span": win, "vectors": vec}
                    if kind == "ID":
                        arm["identity"] = True
                    if kind == "C0":
                        arm["donor"], arm["test2_donor_index"] = X, k
                    arms.append(arm)
                targets.append({"id": f"p1|{rid}", "run": rid, "candidate_set": next(iter(t2["candidate_sets"])),
                                "relation": rel, "phrasing": ph, "country": Y, "population": "fit",
                                "halves": [[], []], "arms": arms})
                runs[rid] = {kk: cap_plan["runs"][rid][kk] for kk in ("country", "tokens", "window", "window_ids",
                                                                       "expected_step_logit_sha256")}
    store_file = d / "store.f32"
    store_sha = st.write(store_file)
    (d / "index.json").write_text(json.dumps(st.index, sort_keys=True) + "\n")
    plan = {"schema": "larql.gwtemplate.test3-derived-plan.v1", "container": cap_plan["container"],
            "tokenizer_sha256": cap_plan["tokenizer_sha256"], "layers": layers, "top_k": TOP_K, "kv_dump": False,
            "holdout": cap_plan["holdout"], "candidate_sets": t2["candidate_sets"],
            "vector_store": {"file": str(store_file), "sha256": store_sha, "hidden": hidden,
                             "index": {k: {kk: e[kk] for kk in ("offset", "sha256", "recipe_sha256")}
                                       for k, e in st.index.items()}},
            "runs": runs, "targets": targets}
    (d / "plan.json").write_text(json.dumps(plan) + "\n")
    return {"countries": six, "fit": fit, "vectors": len(st.index), "arms": sum(len(t["arms"]) for t in targets),
            "targets": len(targets), "store_sha256": store_sha, "hidden": hidden}


def recompute_all(d: Path, hidden: int) -> dict:
    import numpy as np
    import gwtemplate_test3_derived_admit as adm
    caps = adm.Captures([STAGE1B / "capture"])
    index = json.loads((d / "index.json").read_text())
    data = np.fromfile(d / "store.f32", dtype="<f4")
    fails = []
    for vid, e in index.items():
        if adm.rsha(e["recipe"]) != e["recipe_sha256"] or adm.vsha(adm.recompute(e["recipe"], caps)) != e["sha256"] \
                or adm.vsha(data[e["offset"]:e["offset"] + hidden]) != e["sha256"]:
            fails.append(vid)
    return {"vectors": len(index), "failures": fails[:50]}


def bind(d: Path):
    if d.exists():
        fail(f"{d} exists")
    hs = check_identities()
    d.mkdir(parents=False)
    built = build(d)
    if built["arms"] != 144 or built["targets"] != 24:
        fail(f"inventory {built['targets']} cells, {built['arms']} arms")
    p = run([RUNNER, "--check", d / "plan.json"])
    if p.returncode:
        (d / "BIND-FAILED.txt").write_text(p.stderr)
        fail("--check")
    a = run([sys.executable, FILES["pilot_audit"], d, d / "audit-pre.json"])
    if a.returncode:
        (d / "BIND-FAILED.txt").write_text(a.stdout + a.stderr)
        fail("pilot audit")
    rc = recompute_all(d, built["hidden"])
    (d / "recompute.json").write_text(json.dumps(rc, indent=1) + "\n")
    if rc["failures"]:
        (d / "BIND-FAILED.txt").write_text("recompute")
        fail("recompute")
    b = {"schema": "larql.gwtemplate.test3-pilot1-binding.v1",
         "status": "EXPLORATORY feasibility pilot; bound before execution; no gates, selection or generalisation claim",
         "files": {k: {"path": FILES[k], "sha256": v} for k, v in hs.items()},
         "plan_sha256": sha(d / "plan.json"), "index_sha256": sha(d / "index.json"),
         "store_sha256": built["store_sha256"], "countries": built["countries"], "fit": built["fit"],
         "inventory": {k: built[k] for k in ("targets", "arms", "vectors")}, "runner_check": p.stdout.strip(),
         "audit_pre_sha256": sha(d / "audit-pre.json"), "recompute_vectors": rc["vectors"]}
    (d / "binding.json").write_text(json.dumps(b, indent=1, sort_keys=True) + "\n")
    print(f"bound {d}: {b['inventory']} {sha(d / 'binding.json')}")


# ── descriptive analysis ──

def analyse(d: Path, b: dict) -> dict:
    import gwtemplate_baseline_plan as bp
    import gwtemplate_test3_stage2_analyze as an
    plan = json.loads((d / "plan.json").read_text())
    rows = [json.loads(x) for x in (d / "out.jsonl").read_text().splitlines() if x.strip()]
    bplan = json.loads((ROOT / FILES["baseline_plan"]).read_text())
    cands = next(iter(plan["candidate_sets"].values()))
    cl = an.Classes(bplan, b["fit"], cands)  # fit-set classes only
    tok = bp.tokenizer()
    nat = {t["run"]: r["natural"]["readout"] for t, r in zip(plan["targets"], rows)}
    recs = []
    for t, row in zip(plan["targets"], rows):
        rel, ph, Y = t["run"].split("|")
        rp = an.other(rel)
        rY, rpY = cl.t(rel, ph, Y), cl.t(rp, ph, Y)
        for a in t["arms"]:
            kind = a["name"].split("-")[0]
            if kind == "ID":
                continue
            ro = row["arms"][a["name"]]["readout"]
            e_ = kind == "C1E"
            ref = nat[t["run"]] if e_ else nat[f"{rp}|{ph}|{Y}"]
            o_main = cl.other_classes(rel if e_ else rp, ph, Y, rY, rpY)
            o_alt = cl.other_classes(rp if e_ else rel, ph, Y, rY, rpY)
            names = ("other_country_r", "other_country_r'") if e_ else ("other_country_r'", "other_country_r")
            order = (("r(Y)", {rY}), ("r'(Y)", {rpY}), (names[0], set(o_main)), (names[1], set(o_alt)))
            nxt = ro["next"]
            outcome = next((n for n, s in order if nxt in s), None) or an.decoded_category(tok.decode([nxt]))
            ex = {c: an.lp(ro, cl.pos, c) - an.lp(ref, cl.pos, c) for c in o_main}
            top = max(ex, key=ex.get)
            rec = {"cell": t["run"], "kind": kind, "relation": rel, "phrasing": ph, "target": Y, "outcome": outcome,
                   "next_token": tok.decode([nxt]),
                   "m_switch": an.lp(ro, cl.pos, rpY) - an.lp(ro, cl.pos, rY),
                   "lp_rpY": an.lp(ro, cl.pos, rpY), "lp_rY": an.lp(ro, cl.pos, rY),
                   "kl_ref": an.kl(an.dist(ref), an.dist(ro)), "bias_mean_excess": sum(ex.values()) / len(ex),
                   "bias_top_class": tok.decode([top]), "bias_top_excess": ex[top],
                   "rpY_rank_in_top64": ro["top_k_ids"].index(rpY) + 1 if rpY in ro["top_k_ids"] else None}
            if kind == "C0":
                X = a["donor"]
                rec["donor"] = X
                rec["donor_answer_top1"] = nxt == cl.t(rp, ph, X) if X in b["fit"] else None
            recs.append(rec)
    summ = {}
    for kind in KINDS[1:]:
        for rel in cand.RELATIONS:
            for ph in ("P2", "P3", "P2+P3"):
                G = [r for r in recs if r["kind"] == kind and r["relation"] == rel and (ph == "P2+P3" or r["phrasing"] == ph)]
                mean = lambda f: sum(r[f] for r in G) / len(G)  # noqa: E731
                cls = collections.Counter()
                for r in G:
                    cls[r["bias_top_class"]] += 1
                summ[f"{kind}|{rel}|{ph}"] = {
                    "n": len(G), "outcomes": dict(collections.Counter(r["outcome"] for r in G)),
                    "switched_rpY": sum(r["outcome"] == "r'(Y)" for r in G),
                    "m_switch_mean": mean("m_switch"), "m_switch_min": min(r["m_switch"] for r in G),
                    "m_switch_max": max(r["m_switch"] for r in G), "kl_ref_mean": mean("kl_ref"),
                    "bias_mean_excess_mean": mean("bias_mean_excess"),
                    "bias_top_excess_mean": mean("bias_top_excess"), "bias_top_classes": cls.most_common(5),
                    "next_tokens": collections.Counter(r["next_token"] for r in G).most_common(6)}
    return {"schema": "larql.gwtemplate.test3-pilot1-report.v1",
            "status": "EXPLORATORY feasibility pilot; descriptive only; no gates, selection or generalisation claim; "
                      "the six countries contributed to other targets' fit-set means; C2 B2 not measured",
            "summary": summ, "per_arm": recs}


def on_mains() -> bool:
    return "AC Power" in run(["pmset", "-g", "batt"]).stdout


def execute(d: Path):
    b = json.loads((d / "binding.json").read_text())
    for k, f in b["files"].items():
        if sha(ROOT / f["path"]) != f["sha256"]:
            fail(f"bound file changed: {k}")
    if sha(d / "plan.json") != b["plan_sha256"] or sha(d / "index.json") != b["index_sha256"] \
            or sha(d / "store.f32") != b["store_sha256"]:
        fail("plan, index or store changed")
    if (d / "out.jsonl").exists() or (d / "out.jsonl.partial").exists():
        fail("output exists; never retried in place")
    if not on_mains():
        fail("on battery power; mains power required")
    integ = {"schema": "larql.gwtemplate.test3-pilot1-integrity.v1", "binding_sha256": sha(d / "binding.json")}
    t0 = time.time()
    with open(d / "runner-stderr.txt", "w") as err:
        p = subprocess.run(["caffeinate", "-i", str(ROOT / RUNNER), str(d / "plan.json"), str(d / "out.jsonl")],
                           stdout=subprocess.DEVNULL, stderr=err, cwd=ROOT)
    integ["runner"] = {"returncode": p.returncode, "seconds": time.time() - t0, "seconds_per_arm": (time.time() - t0) / 144}
    if p.returncode:
        integ["status"] = "FAILED"
        (d / "integrity.json").write_text(json.dumps(integ, indent=1) + "\n")
        fail(f"runner exited {p.returncode}")
    integ["output_sha256"] = sha(d / "out.jsonl")
    a = run([sys.executable, FILES["pilot_audit"], d, d / "audit-post.json", "--with-output"])
    plan = json.loads((d / "plan.json").read_text())
    rows = {r["run"]: r for r in (json.loads(x) for x in (d / "out.jsonl").read_text().splitlines() if x.strip())}
    t2p = {t["run"]: t for t in json.loads((ROOT / FILES["test2_plan"]).read_text())["targets"]}
    t2o = {r["id"]: r for r in (json.loads(x) for x in (ROOT / FILES["test2_output"]).read_text().splitlines() if x.strip())}
    ident = nat = rep = 0
    mism = []
    for t in plan["targets"]:
        row, tp = rows[t["run"]], t2p[t["run"]]
        ident += bool(row["arms"]["ID-window-L1"]["identity_bit_exact"])
        nat += row["natural"]["readout"]["next_logit_sha256"] == tp["expect_natural_logit_sha256"]
        k = next(a["test2_donor_index"] for a in t["arms"] if a["name"] == "C0-D1-L1")
        for ours, theirs in (("C0-D1-L1", f"D{k}-window-L1"), ("S-window-L1", "S-window-L1")):
            if row["arms"][ours]["readout"]["next_logit_sha256"] == t2o[tp["id"]]["arms"][theirs]["readout"]["next_logit_sha256"]:
                rep += 1
            else:
                mism.append(f"{t['run']} {ours}")
    integ["checks"] = {"identity": ident, "natural_equals_test2": nat, "c0_s_equal_test2": rep, "mismatches": mism}
    integ["gates"] = {"audit_post": a.returncode == 0, "identity_24": ident == 24, "natural_24": nat == 24,
                      "replication_48": rep == 48}
    integ["status"] = "admitted" if all(integ["gates"].values()) else "FAILED"
    (d / "integrity.json").write_text(json.dumps(integ, indent=1) + "\n")
    if integ["status"] != "admitted":
        fail(f"integrity {integ['gates']}")
    rep_ = analyse(d, b)
    (d / "report.json").write_text(json.dumps(rep_, indent=1, ensure_ascii=False) + "\n")
    integ["report_sha256"] = sha(d / "report.json")
    (d / "integrity.json").write_text(json.dumps(integ, indent=1) + "\n")
    print(json.dumps(integ["gates"]), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("bind", "execute"):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    (bind if sys.argv[1] == "bind" else execute)(Path(sys.argv[2]).resolve())
