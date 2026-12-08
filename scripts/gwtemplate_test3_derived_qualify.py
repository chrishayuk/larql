"""GW-TEMPLATE-FACTORIAL test 3: derived-vector runner qualification (Q1–Q6).

    gwtemplate_test3_derived_qualify.py OUT_DIR

OUT_DIR must not exist. Preconditions:
- the stage 1b capture qualification (`test3-capture-01`) is `qualified`;
- the test 2 runner is unchanged.

Owner GO 2026-11-18; Q2 covers all 236 runs. Every readout here is
**integrity evidence only**. None is a candidate-performance result, and
the harness reports no readout statistics.

- **Q1:** C0 (D arms) and E0 (E arms) store vectors reproduce the declared
  12 D + 4 E test 2 arms bit-exactly (`next_logit_sha256`).
- **Q2:** every development run's own captured window, injected through the
  store, is bit-identical to the natural run (236/236).
- **Q3:** independent numpy recomputation, with no builder code, of every
  store vector:
  - the dev store (C0/E0/ID);
  - the HU/AT store (QUALMEAN);
  - a declared, never-injected store of C1, C1A, C1B, C2 and C1E vectors
    for a salted sample of 6 development target cells.

  For each vector it checks the recipe hash, membership, input hashes,
  derived hash and exact layer/slot/position.
- **Q4:** information-rule attacks on the builder (target r', non-fit,
  holdout) and on admission (target in its own aggregate, non-fit member,
  wrong address, wrong recipe, wrong input hash, output hash mismatch).
- **Q5:** derived-runner refusals.
- **Q6:** a HU/AT qualification-only capture in its own manifest (never
  merged into any fit population), checked against the test 2
  qualification seal. A derived mean of the HU and AT capital P2 windows is
  injected into HU's capital P2 window and into HU's currency P2 window,
  at L1 and L16. The checks:
  - K rows, independently un-rotated, must agree across the two
    positions, and V rows must be exactly equal;
  - landing, locality and below-start natural K/V are checked by the
    runner, and admission covers recipes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test3_candidates as cand  # noqa: E402
import gwtemplate_test3_capture_run as crun  # noqa: E402
import gwtemplate_test3_derived_admit as adm  # noqa: E402
import gwtemplate_xpos_qualify as xq  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
STAGE1B = GF / "test3-capture-01"
T2 = GF / "test2-02"
QUAL2 = GF / "test2-qual-02"
CAP_EXE = ROOT / "target/release/examples/gwtemplate_test3_capture"
RUNNER = ROOT / "target/release/examples/gwtemplate_test3_derived_runner"
Q3_SALT = "gw-template-factorial/test3-recipe-check/v1|"
Q6_COUNTRIES = ("AT", "HU")
TOP_K = 64


def sha(p) -> str:
    return "sha256:" + hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fail(m):
    raise SystemExit(f"FAIL CLOSED: {m}")


def load_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def huat_capture_plan(holdout):
    seal = {r["id"]: r for r in load_jsonl(QUAL2 / "seal.jsonl")}
    qp = json.loads((QUAL2 / "plan-qual.json").read_text())
    runs = {}
    for rid, s in sorted(seal.items()):
        c = rid.split("|")[-1]
        if c not in Q6_COUNTRIES:
            continue
        toks = qp["runs"][rid]["tokens"]
        lo, hi = s["positions"]
        win = list(range(lo, hi + 1))
        runs[rid] = {"country": c, "tokens": toks, "window": win, "window_ids": [toks[p] for p in win],
                     "expected_carrier_sha256": s["carriers"], "expected_kv_sha256": s["kv_sha256"],
                     "expected_step_logit_sha256": s["step_logit_sha256"]}
    return {"schema": "larql.gwtemplate.test3-capture-plan.v1", "container": qp["container"],
            "tokenizer_sha256": qp["tokenizer_sha256"], "layers": qp["layers"], "holdout": holdout, "runs": runs,
            "sources": {"test2_qual_seal_sha256": sha(QUAL2 / "seal.jsonl"), "purpose": "Q6 qualification only"}}


def derived_plan(cap_plan, store_file, store_sha, hidden, index, targets, cands, kv_dump):
    return {"schema": "larql.gwtemplate.test3-derived-plan.v1", "container": cap_plan["container"],
            "tokenizer_sha256": cap_plan["tokenizer_sha256"], "layers": cap_plan["layers"], "top_k": TOP_K,
            "kv_dump": kv_dump, "holdout": cap_plan["holdout"], "candidate_sets": cands,
            "vector_store": {"file": str(store_file), "sha256": store_sha, "hidden": hidden,
                             "index": {k: {kk: v[kk] for kk in ("offset", "sha256", "recipe_sha256")} for k, v in index.items()}},
            "runs": {rid: {k: r[k] for k in ("country", "tokens", "window", "window_ids", "expected_step_logit_sha256")}
                     for rid, r in cap_plan["runs"].items()},
            "targets": targets}


def arm_vectors(store, cap, vec_fn, recipe, from_layer, span, window, src_slots, layers):
    out = {}
    for l in range(from_layer - 1, layers):
        for tp, js in zip(span, src_slots):
            out[f"{l}|{tp}"] = store.add(vec_fn(l, js), recipe, l, window.index(tp), tp, cap, source_slot=js)
    return out


def run(args):
    import subprocess
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=ROOT)


def main(argv):
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    q1b = json.loads((STAGE1B / "qualification.json").read_text())
    if q1b.get("status") != "qualified":
        fail("stage 1b capture is not qualified")
    t2b = json.loads((T2 / "binding.json").read_text())
    if sha(ROOT / t2b["files"]["runner"]["path"]) != t2b["files"]["runner"]["sha256"]:
        fail("the test 2 runner changed")
    out.mkdir(parents=False)
    q = {"schema": "larql.gwtemplate.test3-derived-qualification.v1",
         "status_note": "integrity evidence only; no readout is a candidate result",
         "inputs": {"stage1b_qualification_sha256": sha(STAGE1B / "qualification.json"),
                    "stage1b_manifest_sha256": q1b["manifest_sha256"], "runner_sha256": sha(RUNNER),
                    "runner_source_sha256": sha(ROOT / "crates/larql-demos/examples/inference/gwtemplate_test3_derived_runner.rs"),
                    "builder_sha256": sha(ROOT / "scripts/gwtemplate_test3_candidates.py"),
                    "admission_sha256": sha(ROOT / "scripts/gwtemplate_test3_derived_admit.py"),
                    "harness_sha256": sha(Path(__file__))}}
    dev_plan = json.loads((STAGE1B / "capture-plan.json").read_text())
    holdout = dev_plan["holdout"]
    t2plan = json.loads((T2 / "plan.json").read_text())
    cands = t2plan["candidate_sets"]
    cset = next(iter(cands))
    layers = dev_plan["layers"]

    # ── Q6 capture (HU/AT), own manifest ──
    hp = huat_capture_plan(holdout)
    (out / "huat-capture-plan.json").write_text(json.dumps(hp, indent=1) + "\n")
    p = run([CAP_EXE, "capture", out / "huat-capture-plan.json", out / "capture-huat"])
    (out / "huat-capture-stderr.txt").write_text(p.stderr)
    if p.returncode != 0:
        q["status"] = "FAILED"
        q["huat_capture"] = p.stderr[-2000:]
        (out / "qualification.json").write_text(json.dumps(q, indent=1) + "\n")
        fail("HU/AT capture failed")
    q["huat_capture"] = {"manifest_sha256": sha(out / "capture-huat/manifest.json"),
                         "seal_agreement": crun.seal_agreement(out / "capture-huat", hp)}

    dev_cap = cand.Capture.load(STAGE1B / "capture", dev_plan)
    huat_cap = cand.Capture.load(out / "capture-huat", hp)
    dev = sorted({r["country"] for r in dev_plan["runs"].values()})
    fit, val = cand.split(dev)
    hidden = next(iter(dev_cap._w.values())).shape[2]

    # ── dev store and plan: Q2 identity for all 236 + Q1 reproduction arms ──
    vplan = json.loads((STAGE1B / "verify-plan.json").read_text())
    st = cand.Store(hidden)
    b = cand.Builder(dev_cap, fit)
    targets = {}
    for rid, r in sorted(dev_plan["runs"].items()):
        rel, ph, Y = rid.split("|")
        v, rec = b.reference("ID", Y, rel, ph)
        vec = arm_vectors(st, dev_cap, lambda l, j, v=v: v[l, j], rec, 1, r["window"], r["window"],
                          list(range(len(r["window"]))), layers)
        targets[rid] = {"id": f"q|{rid}", "run": rid, "candidate_set": cset,
                        "arms": [{"name": "ID-window-L1", "from_layer": 1, "target_span": r["window"],
                                  "identity": True, "vectors": vec}]}
    q1_expect = {}
    for a in vplan["arms"]:
        rel, ph, Y = a["target_run"].split("|")
        donor = a["donor_run"].split("|")[-1]
        arm_name = a["id"].split("|")[-1]
        kind = "C0" if arm_name.startswith("D") else "E0"
        v, rec = b.reference(kind, Y, rel, ph, donor)
        dwin = dev_plan["runs"][a["donor_run"]]["window"]
        vec = arm_vectors(st, dev_cap, lambda l, j, v=v: v[l, j], rec, a["from_layer"], a["target_span"],
                          dev_plan["runs"][a["target_run"]]["window"], [dwin.index(sp) for sp in a["source_span"]], layers)
        name = f"{kind}-{arm_name}"
        targets[a["target_run"]]["arms"].append({"name": name, "from_layer": a["from_layer"],
                                                 "target_span": a["target_span"], "vectors": vec})
        q1_expect[(f"q|{a['target_run']}", name)] = a["expect_last_logit_sha256"]
    store_dev = out / "store-dev.f32"
    dp = derived_plan(dev_plan, store_dev, st.write(store_dev), hidden, st.index, list(targets.values()), cands, False)
    (out / "index-dev.json").write_text(json.dumps(st.index) + "\n")
    (out / "plan-dev.json").write_text(json.dumps(dp) + "\n")
    index_dev = st.index

    # ── Q6 store and plan ──
    sh = cand.Store(hidden)
    hb = cand.Builder(huat_cap, [])
    htargets = {}
    a_, b_ = (huat_cap.raw("capital", "P2", c).astype(np.float64) for c in Q6_COUNTRIES)
    qmean = ((a_ + b_) / 2).astype("<f4")
    for rid, r in sorted(hp["runs"].items()):
        rel, ph, Y = rid.split("|")
        v, rec = hb.reference("ID", Y, rel, ph)
        vec = arm_vectors(sh, huat_cap, lambda l, j, v=v: v[l, j], rec, 1, r["window"], r["window"],
                          list(range(len(r["window"]))), layers)
        htargets[rid] = {"id": f"q6|{rid}", "run": rid, "candidate_set": cset,
                         "arms": [{"name": "ID-window-L1", "from_layer": 1, "target_span": r["window"], "identity": True,
                                   "vectors": vec}]}
    for rid in ("capital|P2|HU", "currency_code_iso4217|P2|HU"):
        rel, ph, Y = rid.split("|")
        rec = {"kind": "QUALMEAN", "target": Y, "relation": rel, "phrasing": ph, "members": list(Q6_COUNTRIES),
               "formula": cand.FORMULA_VERSION, "inputs": [("member", "capital", c) for c in Q6_COUNTRIES]}
        win = hp["runs"][rid]["window"]
        for fl in (1, 16):
            vec = arm_vectors(sh, huat_cap, lambda l, j: qmean[l, j], rec, fl, win, win, [0, 1, 2], layers)
            htargets[rid]["arms"].append({"name": f"QUALMEAN-window-L{fl}", "from_layer": fl, "target_span": win,
                                          "vectors": vec})
    store_h = out / "store-huat.f32"
    hplan = derived_plan(hp, store_h, sh.write(store_h), hidden, sh.index, list(htargets.values()), cands, True)
    (out / "index-huat.json").write_text(json.dumps(sh.index) + "\n")
    (out / "plan-huat.json").write_text(json.dumps(hplan) + "\n")

    # ── Q3 never-injected candidate store (salted sample of 6 dev cells) ──
    s3 = cand.Store(hidden)
    cells = sorted(dev_plan["runs"], key=lambda r: hashlib.sha256((Q3_SALT + r).encode()).hexdigest())[:6]
    for rid in cells:
        rel, ph, Y = rid.split("|")
        win = dev_plan["runs"][rid]["window"]
        for kind in ("C1", "C1A", "C1B", "C2", "C1E"):
            v, rec = b.candidate(kind, Y, rel, ph)
            for l in range(layers):
                for j, tp in enumerate(win):
                    s3.add(v[l, j], rec, l, j, tp, dev_cap)
    s3.write(out / "store-q3.f32")
    (out / "index-q3.json").write_text(json.dumps(s3.index) + "\n")
    q["q3_cells"] = cells

    # ── run the derived runner ──
    for name in ("dev", "huat"):
        c = run([RUNNER, "--check", out / f"plan-{name}.json"])
        if c.returncode != 0:
            fail(f"--check {name}: {c.stderr[-500:]}")
        print(f"running {name}", flush=True)
        r = run([RUNNER, out / f"plan-{name}.json", out / f"out-{name}.jsonl"])
        (out / f"runner-{name}-stderr.txt").write_text(r.stderr)
        q[f"runner_{name}"] = r.returncode
    ok_run = q["runner_dev"] == 0 and q["runner_huat"] == 0
    rows_dev = load_jsonl(out / "out-dev.jsonl") if q["runner_dev"] == 0 else []
    rows_h = load_jsonl(out / "out-huat.jsonl") if q["runner_huat"] == 0 else []

    # ── Q1, Q2 ──
    byid = {r["id"]: r for r in rows_dev}
    q["Q1"] = {f"{t}|{n}": byid.get(t, {}).get("arms", {}).get(n, {}).get("readout", {}).get("next_logit_sha256") == want
               for (t, n), want in q1_expect.items()}
    q["Q2"] = sum(bool(r["arms"]["ID-window-L1"].get("identity_bit_exact")) for r in rows_dev)

    # ── admission (independent) ──
    caps_dev = adm.Captures([STAGE1B / "capture"])
    caps_h = adm.Captures([out / "capture-huat"])
    q["admission_dev"] = adm.admit(dp, index_dev, rows_dev, caps_dev, dev)[:50]
    q["admission_huat"] = adm.admit(hplan, sh.index, rows_h, caps_h, None)[:50]

    # ── Q3 independent recompute of every vector in every store ──
    q3 = {"vectors": 0, "failures": []}
    for idx_name, index, caps, store in (("dev", index_dev, caps_dev, store_dev), ("huat", sh.index, caps_h, store_h),
                                         ("q3", s3.index, caps_dev, out / "store-q3.f32")):
        data = np.fromfile(store, dtype="<f4")
        for vid, e in index.items():
            rec = e["recipe"]
            q3["vectors"] += 1
            if adm.rsha(rec) != e["recipe_sha256"]:
                q3["failures"].append(f"{idx_name} {vid}: recipe hash")
            if adm.vsha(adm.recompute(rec, caps)) != e["sha256"] or adm.vsha(data[e["offset"]:e["offset"] + hidden]) != e["sha256"]:
                q3["failures"].append(f"{idx_name} {vid}: recomputed vector differs")
            if idx_name == "q3":
                rid = f"{rec['relation']}|{rec['phrasing']}|{rec['target']}"
                for x in adm.check_recipe(rec, rec["layer"], rec["target_position"], rid,
                                          dev_plan["runs"][rid]["window"], rec["kind"], caps_dev, adm.fit_set(dev), set(holdout)):
                    q3["failures"].append(f"q3 {vid}: {x}")
    q3["failures"] = q3["failures"][:50]
    q["Q3"] = q3

    # ── Q4 information-rule attacks ──
    q4 = {}
    Yv = val[0]
    for name, f in (("builder_target_rprime", lambda: b._cand_read(Yv, "capital", "P2", "currency_code_iso4217", Yv)),
                    ("builder_nonfit", lambda: b._cand_read(Yv, "capital", "P2", "capital", val[1])),
                    ("builder_holdout", lambda: dev_cap.raw("capital", "P2", holdout[0]))):
        try:
            f()
            q4[name] = False
        except cand.InformationRuleError:
            q4[name] = True
    e0 = copy.deepcopy(next(e for e in s3.index.values() if e["recipe"]["kind"] == "C1"))
    rec0 = e0["recipe"]
    rid0 = f"{rec0['relation']}|{rec0['phrasing']}|{rec0['target']}"
    win0 = dev_plan["runs"][rid0]["window"]
    fs = adm.fit_set(dev)

    def admits(rec, l=None, p=None):
        return not adm.check_recipe(rec, rec["layer"] if l is None else l, rec["target_position"] if p is None else p,
                                    rid0, win0, rec["kind"], caps_dev, fs, set(holdout))
    q4["admit_clean_C1"] = admits(rec0)
    r = copy.deepcopy(rec0)
    inp = copy.deepcopy(r["inputs"][0])
    inp[3] = rec0["target"]
    inp[6] = caps_dev.window_sha(f"{inp[1]}|{inp[2]}|{inp[3]}", inp[4], inp[5])
    r["inputs"].append(inp)
    r["members"] = sorted(set(r["members"]) | {rec0["target"]})
    q4["admit_rejects_target_in_aggregate"] = not admits(r)
    r = copy.deepcopy(rec0)
    inp = copy.deepcopy(r["inputs"][0])
    inp[3] = val[1] if val[1] != rec0["target"] else val[2]
    inp[6] = caps_dev.window_sha(f"{inp[1]}|{inp[2]}|{inp[3]}", inp[4], inp[5])
    r["inputs"][0] = inp
    q4["admit_rejects_nonfit_member"] = not admits(r)
    q4["admit_rejects_wrong_layer"] = not admits(rec0, l=(rec0["layer"] + 1) % layers)
    q4["admit_rejects_wrong_position"] = not admits(rec0, p=win0[(win0.index(rec0["target_position"]) + 1) % len(win0)])
    r = copy.deepcopy(rec0)
    r["inputs"][0][6] = "0" * 64
    q4["admit_rejects_wrong_input_hash"] = not admits(r)
    # plan-level: a correctly hashed vector moved to the wrong address, and a recipe hash mismatch
    t0 = dict(dp["targets"][0], arms=[dp["targets"][0]["arms"][0]])  # the ID arm only
    one = lambda t: dict(dp, targets=[t])  # noqa: E731
    q4["admit_clean_single_arm"] = not adm.admit(one(t0), index_dev, None, caps_dev, dev)
    tp = {"targets": [copy.deepcopy(t0)]}
    arm = tp["targets"][0]["arms"][0]
    k = sorted(arm["vectors"])
    arm["vectors"][k[0]], arm["vectors"][k[1]] = arm["vectors"][k[1]], arm["vectors"][k[0]]
    q4["admit_rejects_swapped_address"] = bool(adm.admit(one(tp["targets"][0]), index_dev, None, caps_dev, dev))
    ti = copy.deepcopy(index_dev)
    first = t0["arms"][0]["vectors"][sorted(t0["arms"][0]["vectors"])[0]]
    ti[first]["recipe"]["target"] = "ZZ"
    q4["admit_rejects_edited_recipe"] = bool(adm.admit(one(t0), ti, None, caps_dev, dev))
    ti[first]["recipe_sha256"] = adm.rsha(ti[first]["recipe"])  # consistent hash, wrong target cell
    q4["admit_rejects_rehashed_wrong_recipe"] = bool(adm.admit(one(t0), ti, None, caps_dev, dev))
    if rows_dev:
        bad = copy.deepcopy([r for r in rows_dev if r["id"] == t0["id"]])
        a0 = bad[0]["arms"]["ID-window-L1"]
        a0["vectors"][sorted(a0["vectors"])[0]] = "f" * 64
        q4["admit_clean_single_arm_with_output"] = not adm.admit(one(t0), index_dev, [r for r in rows_dev if r["id"] == t0["id"]], caps_dev, dev)
        q4["admit_rejects_output_hash"] = bool(adm.admit(one(t0), index_dev, bad, caps_dev, dev))
    q["Q4"] = q4

    # ── Q5 runner refusals (on the small HU/AT plan) ──
    atk = out / "attacks"
    atk.mkdir()
    q5 = {}

    def refuses(name, plan, extra=None, store_bytes=None, execute=False):
        pp = copy.deepcopy(plan)
        if store_bytes is not None:
            sf = atk / f"{name}.f32"
            sf.write_bytes(store_bytes)
            pp["vector_store"]["file"] = str(sf)
            if extra == "resha":
                pp["vector_store"]["sha256"] = "sha256:" + hashlib.sha256(store_bytes).hexdigest()
        f = atk / f"{name}.json"
        f.write_text(json.dumps(pp))
        args = [RUNNER, f, atk / f"{name}.out.jsonl"] if execute else [RUNNER, "--check", f]
        r = run(args)
        q5[name] = r.returncode != 0 and "REFUSED" in (r.stderr + r.stdout)

    small = copy.deepcopy(hplan)
    small["targets"] = [t for t in small["targets"] if t["run"] == "capital|P2|HU"]
    sb = bytearray(Path(hplan["vector_store"]["file"]).read_bytes())
    corrupt = bytearray(sb)
    corrupt[400] ^= 1
    refuses("corrupted_store", small, store_bytes=bytes(corrupt))
    refuses("vector_hash_mismatch", small, extra="resha", store_bytes=bytes(corrupt))
    m = copy.deepcopy(small)
    vid = next(iter(m["vector_store"]["index"]))
    m["vector_store"]["index"][vid]["recipe_sha256"] = "nothex"
    refuses("malformed_recipe_sha", m)
    m = copy.deepcopy(small)
    m["targets"][0]["arms"][1]["target_span"] = [x + 1 for x in m["targets"][0]["arms"][1]["target_span"]]
    refuses("span_outside_window", m)
    m = copy.deepcopy(small)
    vv = m["targets"][0]["arms"][1]["vectors"]
    vv.pop(sorted(vv)[0])
    refuses("incomplete_layer_coverage", m)
    m = copy.deepcopy(small)
    hr = copy.deepcopy(m["runs"]["capital|P2|HU"])
    hr["country"] = holdout[0]
    m["runs"]["capital|P2|" + holdout[0]] = hr
    refuses("holdout_run", m)
    m = copy.deepcopy(small)
    m["runs"]["capital|P2|HU"]["window"] = m["runs"]["capital|P2|HU"]["window"] + [len(m["runs"]["capital|P2|HU"]["tokens"]) - 1]
    m["runs"]["capital|P2|HU"]["window_ids"] = [m["runs"]["capital|P2|HU"]["tokens"][p] for p in m["runs"]["capital|P2|HU"]["window"]]
    refuses("window_reaches_readout", m)
    m = copy.deepcopy(small)
    m["runs"]["capital|P2|HU"]["expected_step_logit_sha256"][0] = "sha256:" + "0" * 64
    refuses("wrong_step_hashes", m, execute=True)
    m = copy.deepcopy(small)
    idv = m["targets"][0]["arms"][0]["vectors"]
    ks = sorted(idv)
    idv[ks[0]] = idv[ks[-1]]
    m["targets"][0]["arms"] = m["targets"][0]["arms"][:1]
    refuses("identity_not_bit_exact", m, execute=True)
    r = run([RUNNER, out / "plan-huat.json", out / "out-huat.jsonl"])
    q5["existing_output"] = r.returncode != 0 and "REFUSED" in r.stderr
    q["Q5"] = q5

    # ── Q6 RoPE / V equality across the two injection positions ──
    q6 = {"rows": 0, "max_rel_err": 0.0, "v_equal": True, "power_min_rel_err": None, "failures": []}
    if rows_h:
        hb_ = {r["run"]: r for r in rows_h}
        geo = xq.layer_rope()
        for fl in (1, 16):
            A = hb_["capital|P2|HU"]["arms"][f"QUALMEAN-window-L{fl}"]
            B = hb_["currency_code_iso4217|P2|HU"]["arms"][f"QUALMEAN-window-L{fl}"]
            wa, wb = A["target_span"], B["target_span"]
            for l in range(fl, layers):
                theta, factor, hd, nkv, _ = geo[l]
                for j in range(3):
                    ka = xq.f32hex(A["kv_dump"][f"{l}|{wa[j]}"]["k"]).reshape(nkv, hd)
                    kb = xq.f32hex(B["kv_dump"][f"{l}|{wb[j]}"]["k"]).reshape(nkv, hd)
                    if A["kv_dump"][f"{l}|{wa[j]}"]["v"] != B["kv_dump"][f"{l}|{wb[j]}"]["v"]:
                        q6["v_equal"] = False
                    scale = np.abs(ka).max()
                    ua, ub = xq.rotate(ka, -wa[j], theta, factor, hd), xq.rotate(kb, -wb[j], theta, factor, hd)
                    err = float(np.abs(ua - ub).max() / scale)
                    wrong = float(np.abs(xq.rotate(ka, -wb[j], theta, factor, hd) - ub).max() / scale)
                    q6["rows"] += 1
                    q6["max_rel_err"] = max(q6["max_rel_err"], err)
                    q6["power_min_rel_err"] = wrong if q6["power_min_rel_err"] is None else min(q6["power_min_rel_err"], wrong)
                    if err > xq.ROPE_RTOL or (wa[j] != wb[j] and wrong <= xq.ROPE_RTOL):
                        q6["failures"].append(f"L{fl} {l}|{j}: err {err:.3g} power {wrong:.3g}")
        q6["identity_bit_exact"] = sum(bool(r["arms"]["ID-window-L1"].get("identity_bit_exact")) for r in rows_h)
    q["Q6"] = q6

    gates = {
        "huat_capture_seal": not q["huat_capture"]["seal_agreement"]["failures"],
        "runs_completed": ok_run,
        "Q1_16_of_16": len(q["Q1"]) == 16 and all(q["Q1"].values()),
        "Q2_236_of_236": q["Q2"] == 236,
        "admission": not q["admission_dev"] and not q["admission_huat"],
        "Q3": not q3["failures"] and q3["vectors"] > 0,
        "Q4": all(q4.values()),
        "Q5": all(q5.values()),
        "Q6": bool(rows_h) and not q6["failures"] and q6["v_equal"] and q6["rows"] > 0 and q6.get("identity_bit_exact") == 8,
    }
    q["gates"] = gates
    q["status"] = "qualified" if all(gates.values()) else "FAILED"
    (out / "qualification.json").write_text(json.dumps(q, indent=1, sort_keys=True) + "\n")
    print(f"derived qualification: {q['status']} {gates}", flush=True)
    return 0 if q["status"] == "qualified" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
