"""GW-COMPRESS-1: sub-window qualification addendum (QS0–QS7) for CP3b. Development data only.

    gwcompress_subspan_qualify.py OUT_DIR

Owner GO 2026-11-20 (CP3b, step 2 and 3). The band runner is **unchanged**
(binary 3ac83622…, qualified in compress1-band-qual-02). This addendum
qualifies its use with sub-window spans (REL, LAST, LAST2, CTRL) and the
extended independent admission. Every readout produced here is integrity
evidence; no switching, margin, KL or bias statistic is computed.

| Gate | What it checks |
|---|---|
| QS0 | runner binary and source equal the qualified identities; the band qualification is `qualified`; Test 3 and CP3a records unchanged |
| QS1 | identity on every executed sub-window set at single layers {0, 3, 7, 33}: bit-identical to natural |
| QS2 | exact coverage: replacements = firings = |span| on every arm |
| QS3 | locality and propagation on sub-windows: S and C2 at layers 3 and 7 on every executed set; band admission and sub-window admission (non-target window carriers natural at and below the layer; before the span at every layer) clean; bit-exact fixpoint |
| QS4 | FULL at L4 (C2, S) equals the CP3a carrier-L4 record bit-exactly |
| QS5 | numpy recomputation of every vector; pre-run band + sub-window plan admission clean |
| QS6 | planted defects refused: wrong relative position, duplicate equivalent arm (P2 LAST), missing vector (runner and admission), non-contiguous span (runner), changed non-target carrier at/below the layer, changed carrier before the span above the layer; **accepted**: a changed carrier after the span above the layer (causal downstream) |
| QS7 | synthetic tests pass |
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwcompress_band_admit as badm  # noqa: E402
import gwcompress_cp3b as cp  # noqa: E402
import gwcompress_cp3b_positions as pos  # noqa: E402
import gwcompress_subspan_admit as sadm  # noqa: E402
import gwtemplate_test3_derived_admit as adm  # noqa: E402
import gwtemplate_test3_holdout_run as hr  # noqa: E402

SAMPLE_SALT = "gw-compress-1/subspan-qual-sample/v1|"
N_SAMPLE = 6
ID_LAYERS = (0, 3, 7, 33)
INT_LAYERS = (3, 7)
SOURCE = "crates/larql-demos/examples/inference/gwcompress_band_runner.rs"


def names(ph: str) -> list[str]:
    sets = pos.executed_sets(ph)
    return ([f"ID-{s}-L{l}" for l in ID_LAYERS for s in sets]
            + [f"{k}-{s}-L{l}" for l in INT_LAYERS for s in sets for k in cp.KINDS]
            + [f"{k}-FULL-L4" for k in cp.KINDS])


def main(out: Path) -> int:
    if out.exists():
        raise SystemExit(f"FAIL CLOSED: {out} exists")
    out.mkdir()
    t0 = time.time()
    q, g = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "power_policy": "pause_on_battery"}, {}
    guard = hr.PowerGuard(enforce=True)
    protected_before = {str(p.relative_to(cp.GF)): cp.sha(p) for p in cp.PROTECTED}
    q["runner_sha256"], q["runner_source_sha256"] = cp.sha(ROOT / cp.EXE), cp.sha(ROOT / SOURCE)
    g["QS0_runner_identity"] = q["runner_sha256"] == cp.EXPECT["runner"] and q["runner_source_sha256"] == cp.EXPECT["runner_source"]
    g["QS0_band_qualified"] = json.loads((cp.QUAL / "qualification.json").read_text())["status"] == "qualified"
    dev, val = cp.population()
    sample = sorted(val, key=lambda c: hashlib.sha256((SAMPLE_SALT + c).encode()).hexdigest())[:N_SAMPLE]
    q["sample"] = sample
    caps = adm.Captures([cp.CAPTURE])
    import gwtemplate_baseline_plan as bp
    tok = bp.tokenizer()
    decode = lambda i: tok.decode(i)  # noqa: E731
    plans, pre, recomp = {}, [], {"vectors": 0, "failures": []}
    for s in cp.SHARDS:
        ph = s.split("-")[1]
        p1 = json.loads((cp.STAGE2 / f"plan-{s}.json").read_text())
        index = json.loads((cp.STAGE2 / f"index-{s}.json").read_text())
        plan = cp.base_plan(p1)
        for t in p1["targets"]:
            if t["run"].split("|")[2] not in sample:
                continue
            r = p1["runs"][t["run"]]
            arms = cp.target_arms(t, r, ph, layers=INT_LAYERS, id_layers=ID_LAYERS, id_sets=pos.executed_sets(ph))
            sp = pos.spans(r, ph)
            by = {a["name"]: a for a in t["arms"]}
            arms += [cp.subarm(by[f"{k}-window-L1"], 4, sp["FULL"], f"{k}-FULL-L4") for k in cp.KINDS]
            plan["targets"].append({k: t[k] for k in ("id", "run", "candidate_set")} | {"arms": arms})
            plan["runs"][t["run"]] = r
        cp.compact_store(plan, p1, out, s)
        (out / f"plan-{s}.json").write_text(json.dumps(plan, indent=1))
        pre += [f"{s} {x}" for x in badm.admit_plan(plan, index, caps, dev)]
        pre += [f"{s} {x}" for x in sadm.admit_subspan_plan(plan, decode, {ph: names(ph)})]
        data = np.fromfile(plan["vector_store"]["file"], dtype="<f4")
        for vid, e in plan["vector_store"]["index"].items():
            recomp["vectors"] += 1
            v = data[e["offset"]:e["offset"] + plan["vector_store"]["hidden"]]
            if adm.vsha(adm.recompute(index[vid]["recipe"], caps)) != e["sha256"] or adm.vsha(v) != e["sha256"]:
                recomp["failures"].append(vid)
        plans[s] = (plan, index)
    q["QS5"] = {"pre_admission_failures": pre[:50], "recompute": {"vectors": recomp["vectors"], "failures": recomp["failures"][:20]}}
    g["QS5_pre_admission_clean"] = not pre
    g["QS5_recompute_all"] = recomp["vectors"] > 0 and not recomp["failures"]

    # QS6a: plan-level planted defects (runner --check and admission), on the P2 and P3 plans
    att = {}
    p2, idx2 = plans["capital-P2"]
    p3, idx3 = plans["capital-P3"]
    p2s1 = copy.deepcopy(json.loads((cp.STAGE2 / "plan-capital-P2.json").read_text()))
    s2by = {t["id"]: {a["name"]: a for a in t["arms"]} for t in p2s1["targets"]}

    def arm(p, name, ti=0):
        return next(a for a in p["targets"][ti]["arms"] if a["name"] == name)

    def runner_check(p, label):
        f = out / "attacks" / f"{label}.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps(p))
        r = cp.run([ROOT / cp.EXE, "--check", f])
        return r.returncode, (r.stderr + r.stdout).strip()[-300:]

    # wrong relative position: the REL arm moved to the " the" slot, with the valid C2 vector of that slot
    p = copy.deepcopy(p2)
    a = arm(p, "C2-REL-L3")
    w = p["runs"][p["targets"][0]["run"]]["window"]
    vid = s2by[p["targets"][0]["id"]]["C2-window-L1"]["vectors"][f"3|{w[1]}"]
    p["vector_store"]["index"][vid] = json.loads((cp.STAGE2 / "plan-capital-P2.json").read_text())["vector_store"]["index"][vid]
    a["target_span"], a["vectors"] = [w[1]], {f"3|{w[1]}": vid}
    f_adm = sadm.admit_subspan_plan(p, decode, {"P2": names("P2")})
    att["wrong_relative_position"] = {"refused": any("is not REL" in x for x in f_adm), "messages": f_adm[:3]}
    # duplicate equivalent arm: P2 LAST added as a copy of REL
    p = copy.deepcopy(p2)
    dup = dict(copy.deepcopy(arm(p, "C2-REL-L3")), name="C2-LAST-L3")
    p["targets"][0]["arms"].append(dup)
    f_adm = sadm.admit_subspan_plan(p, decode, {"P2": names("P2")})
    att["duplicate_equivalent_arm"] = {"refused": any("duplicate of C2-REL-L3" in x for x in f_adm)
                                       and any("arm inventory differs" in x for x in f_adm), "messages": f_adm[:3]}
    # missing vector: runner and admission
    p = copy.deepcopy(p3)
    arm(p, "C2-LAST2-L7")["vectors"].popitem()
    rc, msg = runner_check(p, "missing_vector")
    f_adm = badm.admit_plan(p, idx3, caps, dev)
    att["missing_vector"] = {"refused": rc != 0 and "do not cover exactly" in msg and any("coverage" in x for x in f_adm),
                             "runner": msg, "admission": f_adm[:2]}
    # non-contiguous span: P3 REL + CTRL
    p = copy.deepcopy(p3)
    a = arm(p, "C2-REL-L3")
    c = arm(p, "C2-CTRL-L3")
    a["target_span"] = sorted(c["target_span"] + a["target_span"])
    a["vectors"].update(c["vectors"])
    rc, msg = runner_check(p, "non_contiguous_span")
    att["non_contiguous_span"] = {"refused": rc != 0 and "target span outside the window" in msg, "runner": msg}
    # spent holdout still refused for a sub-window plan
    p = copy.deepcopy(p2)
    rid = p["targets"][0]["run"]
    p["runs"][rid]["country"] = "TO"
    p["holdout"] = [x for x in p["holdout"] if x != "TO"]
    rc, msg = runner_check(p, "spent_holdout")
    att["spent_holdout_builtin"] = {"refused": rc != 0 and "spent Test 3 holdout" in msg, "runner": msg}
    for s in cp.SHARDS:
        rc, msg = runner_check(plans[s][0], f"clean-{s}")
        q[f"clean_check_{s}"] = msg
        g[f"QS6_clean_check_{s}"] = rc == 0

    # model runs
    rows = {}
    for s in cp.SHARDS:
        o = out / f"out-{s}.jsonl"
        with open(out / f"runner-{s}-stderr.txt", "w") as err:
            rc = guard.run([str(ROOT / cp.EXE), str(out / f"plan-{s}.json"), str(o)], stderr=err, label=s)
        if rc != 0:
            q["runner_failure"] = f"{s} rc={rc}: {(out / f'runner-{s}-stderr.txt').read_text()[-500:]}"
            break
        rows[s] = cp.load_jsonl(o)
    q["power_events"] = guard.events
    g["QS_runs_complete"] = "runner_failure" not in q

    if g["QS_runs_complete"]:
        idn = [(r["id"], n, a["identity_bit_exact"]) for s in cp.SHARDS for r in rows[s] for n, a in r["arms"].items() if n.startswith("ID-")]
        want_id = N_SAMPLE * len(ID_LAYERS) * (len(pos.executed_sets("P2")) + len(pos.executed_sets("P3")))
        q["QS1"] = {"identity_arms": len(idn), "bit_exact": sum(x[2] for x in idn), "expected": want_id}
        g["QS1_identity_subwindows"] = len(idn) == want_id and all(x[2] for x in idn)
        cov = [(a["replacements"], a["firings"], len(a["target_span"])) for s in cp.SHARDS for r in rows[s] for a in r["arms"].values()]
        q["QS2"] = {"arms": len(cov), "exact": sum(1 for x, y, z in cov if x == y == z)}
        g["QS2_exact_coverage"] = bool(cov) and all(x == y == z for x, y, z in cov)
        post = []
        for s in cp.SHARDS:
            plan, index = plans[s]
            post += [f"{s} {x}" for x in badm.admit_records(plan, index, rows[s], caps)]
            post += [f"{s} {x}" for x in sadm.admit_subspan_records(plan, rows[s], caps)]
        fx = [a["propagation_fixpoint"] for s in cp.SHARDS for r in rows[s] for n, a in r["arms"].items()
              if not n.startswith("ID-") and a["band"][1] < 33]
        q["QS3"] = {"post_admission_failures": post[:50], "intervention_arms": len(fx),
                    "fixpoint_bit_exact": sum(1 for f in fx if f and f.get("bit_exact"))}
        g["QS3_locality_propagation_subwindows"] = not post and bool(fx) and all(f and f.get("bit_exact") for f in fx)
        # QS4: FULL L4 equals CP3a
        res = {"arms": 0, "equal": 0, "diff": []}
        for s in cp.SHARDS:
            a3 = {r["id"]: r for r in cp.load_jsonl(cp.CP3A / f"out-{s}.jsonl")}
            for r in rows[s]:
                for k in cp.KINDS:
                    res["arms"] += 1
                    x, y = r["arms"][f"{k}-FULL-L4"], a3[r["id"]]["arms"][f"{k}-carrier-L4"]
                    bad = [f for f in cp.REPLICATE_FIELDS if x.get(f) != y.get(f)]
                    res["equal"] += not bad
                    if bad:
                        res["diff"].append(f"{r['id']} {k}: {bad}")
        q["QS4"] = res
        g["QS4_full_L4_equals_cp3a"] = res["arms"] == N_SAMPLE * 2 * len(cp.SHARDS) and res["equal"] == res["arms"]
        # QS6b: record-level planted defects
        s = "capital-P3"
        plan = plans[s][0]
        t0_ = plan["targets"][0]
        w = plan["runs"][t0_["run"]]["window"]
        base_rows = rows[s]

        def tamper(arm_name, l, p, label):
            rr = copy.deepcopy(base_rows)
            rec = next(x for x in rr if x["id"] == t0_["id"])
            rec["arms"][arm_name]["span_carrier_sha256"][f"{l}|{p}"] = "sha256:" + "f" * 64
            return sadm.admit_subspan_records(plan, rr, caps)

        rel = pos.spans(plan["runs"][t0_["run"]], "P3")["REL"][0]
        f1 = tamper("C2-REL-L7", 7, w[-1], "after_span_at_layer")          # " city", at the layer: refuse
        f2 = tamper("C2-REL-L7", 3, w[0], "before_span_below")             # ",", below: refuse
        f3 = tamper("C2-REL-L7", 20, w[0], "before_span_above")            # ",", above: refuse (cannot see the injection)
        f4 = tamper("C2-REL-L7", 20, w[-1], "after_span_above")            # " city", above: accept (causal)
        att["changed_non_target_after_span_at_layer"] = {"refused": bool(f1), "messages": f1[:2]}
        att["changed_non_target_before_span_below_layer"] = {"refused": bool(f2), "messages": f2[:2]}
        att["changed_before_span_above_layer"] = {"refused": bool(f3), "messages": f3[:2]}
        att["accepted_after_span_above_layer_causal"] = {"refused": not f4, "messages": f4[:2],
                                                         "note": "positive control: must be ACCEPTED (refused=True means accepted correctly)"}
        q["QS6_rel_position"] = rel
    q["QS6"] = att
    g["QS6_planted_defects"] = bool(att) and all(v["refused"] for v in att.values())
    tr = cp.run([sys.executable, "-m", "unittest", "scripts/test_gwcompress_cp3b.py"])
    q["QS7_tests"] = tr.stderr.strip().splitlines()[-3:]
    g["QS7_tests_pass"] = tr.returncode == 0
    q["protected_after"] = {str(p.relative_to(cp.GF)): cp.sha(p) for p in cp.PROTECTED}
    g["QS0_records_unchanged"] = q["protected_after"] == protected_before
    q["wall_seconds"] = round(time.time() - t0, 1)
    status = "qualified" if all(g.values()) else "NOT qualified"
    (out / "qualification.json").write_text(json.dumps({"schema": "larql.gwcompress.subspan-qualification.v1",
                                                        "status": status, "gates": g, "details": q}, indent=1))
    print(json.dumps({"status": status, "gates": g}, indent=1))
    return 0 if status == "qualified" else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
