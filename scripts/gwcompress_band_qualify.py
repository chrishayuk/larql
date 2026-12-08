"""GW-COMPRESS-1: band-limited runner qualification (QB0–QB8). Development data only.

    gwcompress_band_qualify.py OUT_DIR [--power-log-only]

Power: model runs go under the continuous `PowerGuard`. By default it pauses
on battery; `--power-log-only` records battery intervals without pausing
(the outputs here are bit-exact integrity checks). The policy is recorded.

OUT_DIR must not exist. Owner GO 2026-11-20: engineering and qualification
only. Every readout produced here is **integrity evidence**; the harness
computes no switching, margin, KL or bias statistic for any band arm.

| Gate | What it checks |
|---|---|
| QB0 | the qualified Test 3 runner binary is unchanged (e240c6a5…); the Test 3 records hashed before and after are unchanged |
| QB1 | suffix equivalence: Stage 2 L1 and L16 arms (ID, S, C1, C2), validation targets, capital P2/P3, re-run through the band runner with to_layer = 33, equal the Stage 2 qualified-runner records bit-exactly (steps, readout, vectors, recipes) |
| QB2 | identity in band modes: single layers, prefixes and intermediate bands of each target's own natural carriers are bit-identical to the natural run, with the propagation fixpoint |
| QB3 | coverage: every record has exactly band × span replacements and firings (the runner also refuses any firing outside the band) |
| QB4 | locality and propagation: S and C2 band arms; span carriers below the band equal the captured natural carriers, in-band carriers equal the injected vectors, above-band states are a bit-exact fixed point of the model's own computation |
| QB5 | independent admission (pre and post) and numpy recomputation of every vector used by a band arm |
| QB6 | runner refusals: invalid bands, missing and extra vectors, span at the readout, corrupted store, index hash, missing recipe, undeclared propagation_check, spent holdout (built-in list) |
| QB7 | admission refusals: wrong layer, wrong slot, another target's vector, recipe hash altered, plan index/builder mismatch, holdout omitted |
| QB8 | Rust example builds; synthetic admission tests pass |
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
import gwtemplate_test3_derived_admit as adm  # noqa: E402
import gwtemplate_test3_holdout_run as hr  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
STAGE2 = GF / "test3-stage2-02"
CAPTURE = GF / "test3-capture-01/capture"
BAND_EXE = ROOT / "target/release/examples/gwcompress_band_runner"
T3_EXE = ROOT / "target/release/examples/gwtemplate_test3_derived_runner"
T3_EXE_SHA = "sha256:e240c6a58bf4dd6b0c388de1868378153f2fabc193579b0b78f7cb7c7b172864"
SHARDS = ("capital-P2", "capital-P3")
QB1_KINDS = ("ID", "S", "C1", "C2")
SAMPLE_SALT = "gw-compress-1/band-qual-sample/v1|"
N_SAMPLE = 6  # validation targets per shard for QB2/QB4
ID_BANDS = [(0, 0), (4, 4), (8, 8), (12, 12), (16, 16), (24, 24), (33, 33), (0, 3), (0, 7), (4, 8), (10, 15)]
INT_BANDS = [(0, 0), (4, 4), (8, 8), (0, 3), (4, 8)]
INT_KINDS = ("S", "C2")
PROTECTED = [STAGE2 / "binding.json", GF / "test3-stage4-02/binding.json", GF / "test3-stage4-02/HOLDOUT-SPENT.txt",
             GF / "test3-c2ab-01/binding.json"] + [STAGE2 / f"out-{s}.jsonl" for s in SHARDS]


def sha(p) -> str:
    return "sha256:" + hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def run(args):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=ROOT)


def band_arm(a: dict, lo: int, hi: int, name: str, identity: bool | None = None) -> dict:
    vec = {k: v for k, v in a["vectors"].items() if lo <= int(k.split("|")[0]) <= hi}
    b = {"name": name, "from_layer": lo + 1, "to_layer": hi, "target_span": a["target_span"], "vectors": vec}
    if identity if identity is not None else a.get("identity"):
        b["identity"] = True
    return b


def compact_store(plan: dict, src_store: Path, out: Path, stem: str) -> dict:
    """Copy only the referenced vectors, bit for bit, into a new store."""
    used = sorted({vid for t in plan["targets"] for a in t["arms"] for vid in a["vectors"].values()})
    hidden = plan["vector_store"]["hidden"]
    src = np.memmap(src_store, dtype="<f4", mode="r")
    old = plan["vector_store"]["index"]
    data = np.empty(len(used) * hidden, dtype="<f4")
    idx = {}
    for i, vid in enumerate(used):
        o = old[vid]["offset"]
        data[i * hidden:(i + 1) * hidden] = src[o:o + hidden]
        idx[vid] = dict(old[vid], offset=i * hidden)
    f = out / f"store-{stem}.f32"
    data.tofile(f)
    plan["vector_store"] = {"file": str(f), "sha256": sha(f), "hidden": hidden, "index": idx}
    return plan


def main(out: Path, log_only: bool = False):
    if out.exists():
        raise SystemExit(f"FAIL CLOSED: {out} exists")
    out.mkdir()
    t0 = time.time()
    q, g = {"started": time.strftime("%Y-%m-%dT%H:%M:%S")}, {}
    guard = hr.PowerGuard(enforce=not log_only)
    q["power_policy"] = "log_only" if log_only else "pause_on_battery"
    protected_before = {str(p.relative_to(GF)): sha(p) for p in PROTECTED}
    g["QB0_t3_runner_unchanged_before"] = sha(T3_EXE) == T3_EXE_SHA
    q["band_runner_sha256"] = sha(BAND_EXE)
    q["band_runner_source_sha256"] = sha(ROOT / "crates/larql-demos/examples/inference/gwcompress_band_runner.rs")
    t2 = json.loads((GF / "test2-02/plan.json").read_text())
    dev = sorted({t["country"] for t in t2["targets"]})
    fit = adm.fit_set(dev)
    val = sorted(set(dev) - fit)
    sample = sorted(val, key=lambda c: hashlib.sha256((SAMPLE_SALT + c).encode()).hexdigest())[:N_SAMPLE]
    q["validation"], q["sample"] = val, sample
    caps = adm.Captures([CAPTURE])
    plans = {}
    for s in SHARDS:
        p1 = json.loads((STAGE2 / f"plan-{s}.json").read_text())
        index = json.loads((STAGE2 / f"index-{s}.json").read_text())
        s2rows = {r["id"]: r for r in load_jsonl(STAGE2 / f"out-{s}.jsonl")}
        base = {k: v for k, v in p1.items() if k not in ("targets", "runs", "schema")}
        base["schema"] = "larql.gwcompress.band-plan.v1"
        # QB1: suffix equivalence, Stage 2 store, to_layer = 33
        qb1 = dict(copy.deepcopy(base), propagation_check=True, targets=[], runs={})
        for t in p1["targets"]:
            if t["run"].split("|")[2] not in val:
                continue
            arms = [band_arm(a, a["from_layer"] - 1, p1["layers"] - 1, a["name"]) for a in t["arms"]
                    if a["name"].split("-")[0] in QB1_KINDS]
            qb1["targets"].append({k: t[k] for k in ("id", "run", "candidate_set")} | {"arms": arms})
            qb1["runs"][t["run"]] = p1["runs"][t["run"]]
        # QB2 + QB4: compact store, sampled targets
        qb2 = dict(copy.deepcopy(base), propagation_check=True, targets=[], runs={})
        for t in p1["targets"]:
            if t["run"].split("|")[2] not in sample:
                continue
            by = {a["name"]: a for a in t["arms"]}
            arms = [band_arm(by["ID-window-L1"], lo, hi, f"ID-band-{lo}-{hi}", identity=True) for lo, hi in ID_BANDS]
            arms += [band_arm(by[f"{k}-window-L1"], lo, hi, f"{k}-band-{lo}-{hi}", identity=False)
                     for k in INT_KINDS for lo, hi in INT_BANDS]
            qb2["targets"].append({k: t[k] for k in ("id", "run", "candidate_set")} | {"arms": arms})
            qb2["runs"][t["run"]] = p1["runs"][t["run"]]
        qb2 = compact_store(qb2, Path(p1["vector_store"]["file"]), out, f"qb2-{s}")
        for name, pl in (("qb1", qb1), ("qb2", qb2)):
            (out / f"plan-{name}-{s}.json").write_text(json.dumps(pl, indent=1))
        plans[s] = (qb1, qb2, index, s2rows)

    # QB5 pre-run admission + recompute
    pre, recomp = [], {"vectors": 0, "failures": []}
    for s, (qb1, qb2, index, _) in plans.items():
        pre += [f"{s} qb1 {x}" for x in badm.admit_plan(qb1, index, caps, dev)]
        pre += [f"{s} qb2 {x}" for x in badm.admit_plan(qb2, index, caps, dev)]
        data = np.fromfile(qb2["vector_store"]["file"], dtype="<f4")
        for vid, e in qb2["vector_store"]["index"].items():
            recomp["vectors"] += 1
            v = data[e["offset"]:e["offset"] + qb2["vector_store"]["hidden"]]
            if adm.vsha(adm.recompute(index[vid]["recipe"], caps)) != e["sha256"] or adm.vsha(v) != e["sha256"]:
                recomp["failures"].append(vid)
    q["QB5_pre_admission_failures"] = pre[:50]
    q["QB5_recompute"] = {"vectors": recomp["vectors"], "failures": recomp["failures"][:20]}
    g["QB5_pre_admission_clean"] = not pre
    g["QB5_recompute_all"] = recomp["vectors"] > 0 and not recomp["failures"]

    # QB6 runner refusals (on --check)
    s0 = SHARDS[0]
    base_plan = json.loads((out / f"plan-qb2-{s0}.json").read_text())

    def attack(name, fn, expect):
        p = copy.deepcopy(base_plan)
        fn(p)
        f = out / "attacks" / f"{name}.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps(p))
        r = run([BAND_EXE, "--check", f])
        msg = (r.stderr + r.stdout).strip()[-300:]
        return {"refused": r.returncode != 0 and "REFUSED" in msg and expect in msg, "message": msg}

    def arm0(p, name="S-band-4-4"):
        return next(a for a in p["targets"][0]["arms"] if a["name"] == name)

    def bad_store(p):
        f = out / "attacks" / "store-corrupt.f32"
        b = bytearray(Path(p["vector_store"]["file"]).read_bytes())
        b[100] ^= 0x01
        f.write_bytes(bytes(b))
        p["vector_store"]["file"] = str(f)

    def spent(p):
        rid = p["targets"][0]["run"]
        p["runs"][rid]["country"] = "TO"
        p["holdout"] = [c for c in p["holdout"] if c != "TO"]

    def readout_span(p):
        a = arm0(p)
        r = p["runs"][p["targets"][0]["run"]]
        a["target_span"] = [len(r["tokens"]) - 1]

    def extra(p):
        a, b = arm0(p), arm0(p, "S-band-4-8")
        a["vectors"]["5|" + str(a["target_span"][0])] = b["vectors"]["5|" + str(a["target_span"][0])]

    attacks = {
        "band_to_below_from": (lambda p: arm0(p).__setitem__("to_layer", 2), "is not inside 0.."),
        "band_to_beyond_last": (lambda p: arm0(p).__setitem__("to_layer", 34), "is not inside 0.."),
        "band_to_missing": (lambda p: arm0(p).pop("to_layer"), "S-band-4-4: to_layer"),
        "missing_vector": (lambda p: arm0(p)["vectors"].pop(next(iter(arm0(p)["vectors"]))), "do not cover exactly"),
        "extra_vector_outside_band": (extra, "do not cover exactly"),
        "span_at_readout": (readout_span, "target span outside the window"),
        "corrupt_store": (bad_store, "vector store differs from its declared sha"),
        "index_hash_altered": (lambda p: next(iter(p["vector_store"]["index"].values())).__setitem__("sha256", "0" * 64), "differs from its index hash"),
        "recipe_missing": (lambda p: next(iter(p["vector_store"]["index"].values())).pop("recipe_sha256"), " recipe\""),
        "propagation_check_undeclared": (lambda p: p.pop("propagation_check"), "propagation_check must be declared"),
        "spent_holdout_builtin": (spent, "spent Test 3 holdout"),
        "plan_holdout_country": (lambda p: p.__setitem__("holdout", p["holdout"] + [p["runs"][p["targets"][0]["run"]]["country"]]), ": a holdout country"),
    }
    q["QB6"] = {k: attack(k, fn, ex) for k, (fn, ex) in attacks.items()}
    ok = run([BAND_EXE, "--check", out / f"plan-qb2-{s0}.json"])
    q["QB6_clean_check"] = ok.stdout.strip() if ok.returncode == 0 else ok.stderr[-300:]
    g["QB6_runner_refusals"] = ok.returncode == 0 and all(v["refused"] for v in q["QB6"].values())

    # QB7 admission refusals
    index0 = plans[s0][2]

    def adm_attack(fn):
        p = copy.deepcopy(base_plan)
        fn(p)
        return badm.admit_plan(p, index0, caps, dev)

    def swap_layer(p):
        a = arm0(p, "C2-band-4-8")
        k4, k5 = [f"{l}|{a['target_span'][0]}" for l in (4, 5)]
        a["vectors"][k4], a["vectors"][k5] = a["vectors"][k5], a["vectors"][k4]

    def swap_slot(p):
        a = arm0(p, "C2-band-4-4")
        k0, k1 = [f"4|{x}" for x in a["target_span"][:2]]
        a["vectors"][k0], a["vectors"][k1] = a["vectors"][k1], a["vectors"][k0]

    def other_target(p):
        a = arm0(p, "C2-band-4-4")
        b = next(x for x in p["targets"][1]["arms"] if x["name"] == "C2-band-4-4")
        k = f"4|{a['target_span'][0]}"
        kb = f"4|{b['target_span'][0]}"
        a["vectors"][k] = b["vectors"][kb]

    def recipe_altered(p):
        vid = arm0(p, "C2-band-4-4")["vectors"][f"4|{arm0(p)['target_span'][0]}"]
        p["vector_store"]["index"][vid]["recipe_sha256"] = "sha256:" + "1" * 64

    qb7 = {
        "wrong_layer": adm_attack(swap_layer),
        "wrong_slot": adm_attack(swap_slot),
        "other_target_vector": adm_attack(other_target),
        "plan_recipe_hash_altered": adm_attack(recipe_altered),
        "holdout_list_omitted": adm_attack(lambda p: p.__setitem__("holdout", p["holdout"][1:])),
        "invalid_band": adm_attack(lambda p: arm0(p).__setitem__("to_layer", 2)),
    }
    q["QB7"] = {k: v[:4] for k, v in qb7.items()}
    g["QB7_admission_refusals"] = all(qb7.values())

    # QB8 synthetic tests
    tr = run([sys.executable, "-m", "unittest", "scripts/test_gwcompress_band.py"])
    q["QB8_tests"] = tr.stderr.strip().splitlines()[-3:]
    g["QB8_tests_pass"] = tr.returncode == 0

    # model runs (continuous power guard)
    rows = {}
    for s in SHARDS:
        for name in ("qb1", "qb2"):
            o = out / f"out-{name}-{s}.jsonl"
            with open(out / f"runner-{name}-{s}-stderr.txt", "w") as err:
                rc = guard.run([str(BAND_EXE), str(out / f"plan-{name}-{s}.json"), str(o)], stderr=err, label=f"{name}-{s}")
            if rc != 0:
                q["runner_failure"] = f"{name}-{s} rc={rc}: {(out / f'runner-{name}-{s}-stderr.txt').read_text()[-500:]}"
                break
            rows[(name, s)] = load_jsonl(o)
        if "runner_failure" in q:
            break
    q["power_events"] = guard.events
    g["QB_runs_complete"] = "runner_failure" not in q

    if g["QB_runs_complete"]:
        eq = {"arms": 0, "equal": 0, "diff": []}
        for s, (qb1, qb2, index, s2rows) in plans.items():
            for r in rows[("qb1", s)]:
                s2 = s2rows[r["id"]]
                if r["natural"]["readout"] != s2["natural"]["readout"]:
                    eq["diff"].append(f"{r['id']} natural")
                for an, a in r["arms"].items():
                    eq["arms"] += 1
                    b = s2["arms"][an]
                    same = all(a[k] == b[k] for k in ("step_logit_sha256", "readout", "vectors", "recipes", "replacements",
                                                    "firings", "from_layer", "target_span", "identity_bit_exact"))
                    eq["equal"] += same
                    if not same:
                        eq["diff"].append(f"{r['id']} {an}")
        q["QB1"] = {"arms": eq["arms"], "equal": eq["equal"], "diff": eq["diff"][:20],
                    "by_kind": {k: sum(1 for s in SHARDS for r in rows[("qb1", s)] for an in r["arms"] if an.startswith(k + "-"))
                                for k in QB1_KINDS}}
        g["QB1_suffix_equivalence_bit_exact"] = eq["arms"] > 0 and eq["equal"] == eq["arms"] and not eq["diff"]
        idn = [(r["id"], an, a["identity_bit_exact"]) for s in SHARDS for r in rows[("qb2", s)] for an, a in r["arms"].items()
               if an.startswith("ID-")]
        q["QB2"] = {"identity_arms": len(idn), "bit_exact": sum(x[2] for x in idn), "bands": ID_BANDS}
        g["QB2_identity_band_modes_bit_exact"] = len(idn) == len(ID_BANDS) * N_SAMPLE * len(SHARDS) and all(x[2] for x in idn)
        cov = [(an, a["replacements"], a["firings"], (a["band"][1] - a["band"][0] + 1) * len(a["target_span"]))
               for s in SHARDS for name in ("qb1", "qb2") for r in rows[(name, s)] for an, a in r["arms"].items()]
        q["QB3"] = {"arms": len(cov), "exact": sum(1 for _, x, y, z in cov if x == y == z)}
        g["QB3_exact_band_coverage"] = all(x == y == z for _, x, y, z in cov)
        post = []
        for s, (qb1, qb2, index, _) in plans.items():
            post += [f"{s} qb2 {x}" for x in badm.admit_records(qb2, index, rows[("qb2", s)], caps)]
            post += [f"{s} qb1 {x}" for x in badm.admit_records(qb1, index, rows[("qb1", s)], caps)]
        q["QB4_QB5_post_admission_failures"] = post[:50]
        fx = [a["propagation_fixpoint"] for s in SHARDS for r in rows[("qb2", s)] for an, a in r["arms"].items()
              if an.split("-")[0] in INT_KINDS and a["band"][1] < 33]
        q["QB4"] = {"intervention_arms": len(fx), "fixpoint_bit_exact": sum(1 for f in fx if f and f.get("bit_exact")),
                    "note": "readouts of these arms are integrity evidence only; no switching statistic is computed"}
        g["QB4_locality_and_propagation"] = not post and len(fx) > 0 and all(f and f.get("bit_exact") for f in fx)
        g["QB5_post_admission_clean"] = not post

    q["protected_after"] = {str(p.relative_to(GF)): sha(p) for p in PROTECTED}
    g["QB0_test3_records_unchanged"] = q["protected_after"] == protected_before
    g["QB0_t3_runner_unchanged_after"] = sha(T3_EXE) == T3_EXE_SHA
    q["wall_seconds"] = round(time.time() - t0, 1)
    status = "qualified" if all(g.values()) else "NOT qualified"
    (out / "qualification.json").write_text(json.dumps({"schema": "larql.gwcompress.band-qualification.v1",
                                                        "status": status, "gates": g, "details": q}, indent=1))
    print(json.dumps({"status": status, "gates": g}, indent=1))
    return 0 if status == "qualified" else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), "--power-log-only" in sys.argv[2:]))
