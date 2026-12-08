"""GW-TEMPLATE-FACTORIAL test 2: qualification of the relation-switching
plan on the qualified (unchanged) stage 3 machinery.

    gwtemplate_test2_qualify.py OUT_DIR

**No test 2 inference.** The model runs only on qualification cells for
countries outside the test 2 development population and outside the test 3
holdout: HU (donors PL, RO) and AT (donors MX, CO), all from the ISO 4217
cohort that is not capital-eligible. Their readouts are integrity evidence
only and are never analysed. The arms are built by the test 2 plan
builder's own `cell_arms`, so qualification exercises the same arm
construction: 8 cells and 168 arms, all 20 arm types plus identity, at L1
and L16, with `kv_dump` on.

The executables are the stage 3 qualified runner, seal and spot check,
unchanged; their hashes must equal the stage 3 qualification record's.

**Phases:**

1. **hashes:** the executables, sources and admission module equal those of
   stage 3 xpos-qual-02.
2. **seal** (before the runner), then declared donor carriers.
3. **runner** with `--check`, then execution.
4. **admission:** the independent module. It checks:
   - carrier provenance (each injected carrier is the sealed donor carrier);
   - K/V below the start layer are the sealed natural rows (layer 0 for
     L1);
   - donor K/V against the seal;
   - same-position K/V equal the donor's;
   - the replacement and firing counts (34 x span for L1, 19 x span for
     L16);
   - steps before the span are natural;
   - identity is bit-exact.
5. **intervention semantics:**
   - the readout position is never an injected address;
   - L1 arms inject at layers 0..33 and L16 arms at 15..33;
   - E arms (same position) have K equal to the donor's;
   - S and D arms (shifted by 2) have K equal to the donor's on no rows,
     while V equals the donor's (checked by the runner).
6. **RoPE:** the stage 3 independent numpy check on every dumped K row,
   with its power control.
7. **plan audit:** the full test 2 plan passes the independent semantic
   audit. The adversarial audit tests (wrong donor relation, wrong source
   and target positions, missing relation-bearing tokens, readout
   replacement and more) each detect their attack.
8. **runner refusals** on test 2-shaped plan mutations, and at run time a
   corrupted declared carrier and a wrong baseline hash.
9. **admission attacks** on the qualification records.
10. **spot check** reproduction on named qualification targets.
11. **accounting:** the full plan has 236 cells and 4,956 arms, with the
    family and layer counts, and passes `--check`.

It writes `OUT_DIR/qualification.json`, with status `qualified` only if
every phase passes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test2_audit as audit  # noqa: E402
import gwtemplate_test2_plan as tp  # noqa: E402
import gwtemplate_xpos_admit as admission  # noqa: E402
import gwtemplate_xpos_qualify as xq  # noqa: E402  (stage 3 harness: read-only reuse of its RoPE check)

EXE = ROOT / "target/release/examples/gwtemplate_xpos_runner"
EXE_SRC = ROOT / "crates/larql-demos/examples/inference/gwtemplate_xpos_runner.rs"
SPOT = ROOT / "target/release/examples/gwtemplate_xpos_spotcheck"
SPOT_SRC = ROOT / "crates/larql-demos/examples/inference/gwtemplate_xpos_spotcheck.rs"
SEAL = ROOT / "target/release/examples/gwbreadcrumb2_seal"
ADMIT = ROOT / "scripts/gwtemplate_xpos_admit.py"
STAGE3 = ROOT / "output/gw-template-factorial/xpos-qual-02/qualification.json"
BASE = ROOT / "output/gw-template-factorial/baseline-01"
QUAL_CELLS = {"HU": ["PL", "RO"], "AT": ["MX", "CO"]}
L = tp.LAYERS


def sha(p) -> str:
    return "sha256:" + hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(args, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, cwd=ROOT, **kw)


def qual_plan():
    bplan = json.loads((BASE / "plan.json").read_text())
    cells = {c["id"]: c for c in bplan["cells"]}
    brec = {r["id"]: r["readout"]["next_logit_sha256"] for r in admission.load_jsonl(BASE / "run/baseline-out.jsonl")}
    runs, targets = {}, []
    for y, donors in QUAL_CELLS.items():
        for rel in tp.RELATIONS:
            for p in tp.PHRASINGS:
                tid = f"{rel}|{p}|{y}"
                targets.append({"id": f"q2|{tid}", "run": tid, "candidate_set": tp.UNION,
                                "expect_natural_logit_sha256": brec[tid],
                                "arms": tp.cell_arms(cells, runs, y, donors, rel, p)})
    return {"schema": "larql.gwtemplate.xpos-plan.v1", "container": bplan["container"],
            "tokenizer_sha256": bplan["tokenizer_sha256"], "layers": L, "top_k": bplan["top_k"],
            "kv_dump": True, "candidate_sets": {tp.UNION: tp.union_candidates(bplan)}, "runs": runs,
            "targets": targets}


def semantics(plan, rows):
    f, k_same, k_cross, l1, l16 = [], [0, 0], [0, 0], 0, 0
    for t, r in zip(plan["targets"], rows):
        readout = len(plan["runs"][t["run"]]["tokens"]) - 1
        for a in t["arms"]:
            x = r["arms"][a["name"]]
            addrs = set(x["carriers"])
            if any(int(k.split("|")[1]) == readout for k in addrs):
                f.append(f"{t['id']} {a['name']}: readout position injected")
            layers = sorted({int(k.split("|")[0]) for k in addrs})
            want = list(range(a["from_layer"] - 1, L))
            if layers != want:
                f.append(f"{t['id']} {a['name']}: injected layers {layers[:2]}..{layers[-1:]} not {want[0]}..{want[-1]}")
            l1 += a["from_layer"] == 1
            l16 += a["from_layer"] == 16
            same = a["source_span"] == a["target_span"]
            for v in x["k_equal_donor"].values():
                (k_same if same else k_cross)[0] += 1
                (k_same if same else k_cross)[1] += bool(v)
    ok = not f and k_same[0] > 0 and k_same[0] == k_same[1] and k_cross[0] > 0 and k_cross[1] == 0
    return {"ok": ok, "failures": f[:50], "l1_arms": l1, "l16_arms": l16,
            "same_position_k_rows": {"rows": k_same[0], "equal_to_donor": k_same[1]},
            "cross_position_k_rows": {"rows": k_cross[0], "equal_to_donor": k_cross[1]}}


def plan_mutations(full):
    t = next(t for t in full["targets"] if t["relation"] == "capital")
    i_d = next(i for i, a in enumerate(t["arms"]) if a["name"] == "D1-window-L16")
    n = len(full["runs"][t["run"]]["tokens"])

    def m(f):
        p = copy.deepcopy(full)
        tt = next(x for x in p["targets"] if x["id"] == t["id"])
        f(p, tt, tt["arms"][i_d])
        return p

    def wrong_relation(p, tt, a):
        a["donor_run"] = a["donor_run"].replace("currency_code_iso4217", "capital")

    return {
        "wrong source position": (m(lambda p, tt, a: a.update(source_span=[s - 1 for s in a["source_span"]])),
                                  ["source span token ids differ"]),
        "wrong target position": (m(lambda p, tt, a: a.update(target_span=[s - 1 for s in a["target_span"]])),
                                  ["target span token ids differ"]),
        "readout replacement": (m(lambda p, tt, a: a.update(target_span=a["target_span"][1:] + [n - 1],
                                                            target_span_ids=a["target_span_ids"][1:] + [563])),
                                ["reaches the readout"]),
        "missing relation-bearing token (span length)": (m(lambda p, tt, a: a.update(target_span=a["target_span"][1:])),
                                                         ["differ in length"]),
        "wrong donor relation (stale span ids)": (m(wrong_relation),
                                                  ["source span token ids differ", "outside the donor run"]),
        "identity misdeclared": (m(lambda p, tt, a: a.update(identity=True)), ["identity must be declared"]),
        "from layer out of range": (m(lambda p, tt, a: a.update(from_layer=0)), ["from_layer"]),
    }


def record_attacks(rows):
    t = rows[0]
    out = {}

    def m(name, f):
        rr = copy.deepcopy(rows)
        f(rr[0])
        out[name] = rr

    d = "D1-window-L1"
    m("injected carrier altered", lambda r: r["arms"][d]["carriers"].update(
        {next(iter(r["arms"][d]["carriers"])): "sha256:" + "0" * 64}))
    k0 = next(k for k in t["arms"][d]["kv_sha256"] if k.startswith("0|"))
    m("layer-0 K/V of an L1 arm altered", lambda r: r["arms"][d]["kv_sha256"].update({k0: "sha256:" + "1" * 64}))
    m("donor K/V altered", lambda r: r["arms"][d]["donor_kv_sha256"].update(
        {next(iter(r["arms"][d]["donor_kv_sha256"])): "sha256:" + "2" * 64}))
    m("natural step altered", lambda r: r["natural"]["step_logit_sha256"].__setitem__(0, "sha256:" + "3" * 64))
    m("arm dropped", lambda r: r["arms"].pop("E2-word-L16"))
    m("readout greedy swapped", lambda r: r["arms"]["S-window-L16"]["readout"].update(next=-1))
    m("replacement count", lambda r: r["arms"][d].update(replacements=1))
    m("identity step altered", lambda r: r["arms"]["identity"]["step_logit_sha256"].__setitem__(-1, "sha256:" + "4" * 64))
    m("wrong donor recorded", lambda r: r["arms"][d].update(donor_run=r["arms"]["E1-window-L1"]["donor_run"]))
    out["records reordered"] = list(reversed(rows))
    return out


def audit_tests():
    r = run([sys.executable, ROOT / "scripts/test_gwtemplate_test2_audit.py", "-v"])
    cases = {}
    for line in r.stderr.splitlines():
        if " ... " in line and line.startswith("test_"):
            name, res = line.split(" ... ", 1)
            cases[name.split(" ")[0]] = res.strip()
    return {"ok": r.returncode == 0 and len(cases) >= 19 and all(v == "ok" for v in cases.values()),
            "cases": cases}


def main(argv):
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=False)
    s3 = json.loads(STAGE3.read_text())
    rec = {"schema": "larql.gwtemplate.test2-qualification.v1",
           "executable_sha256": sha(EXE), "executable_source_sha256": sha(EXE_SRC),
           "spotcheck_sha256": sha(SPOT), "spotcheck_source_sha256": sha(SPOT_SRC),
           "seal_executable_sha256": sha(SEAL), "admission_sha256": sha(ADMIT), "harness_sha256": sha(__file__),
           "plan_builder_sha256": sha(tp.__file__), "audit_sha256": sha(audit.__file__),
           "stage3_record_sha256": sha(STAGE3), "qualification_cells": QUAL_CELLS, "phases": {}}
    ph = rec["phases"]
    ph["hashes"] = {"ok": all(rec[k] == s3[k] for k in (
        "executable_sha256", "executable_source_sha256", "spotcheck_sha256", "spotcheck_source_sha256",
        "seal_executable_sha256", "admission_sha256")) and s3.get("status") == "qualified"}
    if not ph["hashes"]["ok"]:
        (out / "qualification.json").write_text(json.dumps(rec, indent=1) + "\n")
        raise SystemExit("executables differ from the stage 3 qualification")

    qplan = qual_plan()
    full, full_seal, _ = tp.build()
    if set(qplan["runs"]) & set(full["runs"]):
        raise SystemExit("qualification cells overlap the test 2 plan")
    sp = tp.seal_plan(qplan)
    (out / "seal-plan.json").write_text(json.dumps(sp, indent=1) + "\n")
    s = run([SEAL, out / "seal-plan.json", out / "seal.jsonl"])
    if s.returncode != 0:
        raise SystemExit(f"seal failed: {s.stderr[-2000:]}")
    seal = admission.seal_index(admission.load_jsonl(out / "seal.jsonl"))
    ph["seal"] = {"ok": len(seal) == len(sp["runs"]), "runs": len(seal), "output_sha256": sha(out / "seal.jsonl")}
    xq.declare_from_seal(qplan, seal)
    (out / "plan-qual.json").write_text(json.dumps(qplan, indent=1) + "\n")
    c = run([EXE, "--check", out / "plan-qual.json"])
    ph["check"] = {"ok": c.returncode == 0, "stdout": c.stdout.strip()}
    r = run([EXE, out / "plan-qual.json", out / "out-qual.jsonl"])
    ph["run"] = {"ok": r.returncode == 0, "stderr_tail": r.stderr[-600:]}
    if r.returncode != 0:
        (out / "qualification.json").write_text(json.dumps(rec, indent=1) + "\n")
        raise SystemExit(f"runner failed: {r.stderr[-2000:]}")
    rows = admission.load_jsonl(out / "out-qual.jsonl")
    fails = admission.admit(qplan, seal, rows)
    ph["admission"] = {"ok": not fails, "failures": fails[:50], "targets": len(rows),
                       "arms": sum(len(x["arms"]) for x in rows)}
    ph["semantics"] = semantics(qplan, rows)
    rc = xq.rope_check(rows)
    rc["ok"] = not rc["fail"] and rc["rows"] > 0 and rc["power_rows"] > 0
    ph["rope"] = rc

    fa = audit.audit(full)
    ph["plan_audit"] = {"ok": not fa, "failures": fa[:20]}
    ph["audit_attacks"] = audit_tests()

    refusals = {}
    for name, (p, wants) in plan_mutations(full).items():
        f = out / "refusal-plan.json"
        f.write_text(json.dumps(p))
        c = run([EXE, "--check", f])
        refusals[name] = {"refused": c.returncode != 0 and any(w in c.stderr for w in wants),
                          "stderr": c.stderr.strip()[-200:]}
        f.unlink()
    small = copy.deepcopy(qplan)
    small["targets"] = small["targets"][:1]
    small["targets"][0]["arms"] = [a for a in small["targets"][0]["arms"] if a["name"] == "D1-window-L16"]
    small["kv_dump"] = False
    drun = small["targets"][0]["arms"][0]["donor_run"]
    bad = copy.deepcopy(small)
    bad["runs"][drun]["expected_carrier_sha256"][next(iter(bad["runs"][drun]["expected_carrier_sha256"]))] = "0" * 64
    wrongbase = copy.deepcopy(small)
    wrongbase["targets"][0]["expect_natural_logit_sha256"] = "sha256:" + "0" * 64
    for name, p, want in (("corrupted declared carrier", bad, "differs from its declared hash"),
                          ("wrong baseline hash", wrongbase, "differs from the declared baseline hash")):
        f = out / "refusal-plan.json"
        f.write_text(json.dumps(p))
        rr = run([EXE, f, out / "refusal-out.jsonl"])
        refusals[name] = {"refused": rr.returncode != 0 and want in rr.stderr and not (out / "refusal-out.jsonl").exists(),
                          "stderr": rr.stderr.strip()[-200:]}
        f.unlink()
        for leftover in out.glob("refusal-out.jsonl*"):
            leftover.unlink()
    rr = run([EXE, out / "plan-qual.json", out / "out-qual.jsonl"])
    refusals["existing output"] = {"refused": rr.returncode != 0 and "never overwrites" in rr.stderr}
    ph["refusals"] = {"ok": all(v["refused"] for v in refusals.values()), "n": len(refusals),
                      "refused": sum(v["refused"] for v in refusals.values()), "cases": refusals}

    attacks = {name: bool(admission.admit(qplan, seal, rr)) for name, rr in record_attacks(rows).items()}
    ph["admission_attacks"] = {"ok": all(attacks.values()), "n": len(attacks), "cases": attacks}

    ids = [rows[0]["id"], rows[3]["id"], rows[-1]["id"]]
    sp_ = run([SPOT, out / "plan-qual.json", out / "out-qual.jsonl", out / "spotcheck.json", *ids])
    rep = json.loads((out / "spotcheck.json").read_text()) if sp_.returncode == 0 else {"error": sp_.stderr[-500:]}
    ph["spotcheck"] = {"ok": rep.get("result") == "REPRODUCED", "targets": ids, "result": rep.get("result"),
                       "differences": rep.get("total_differences")}

    fam = Counter(a["name"].split("-")[0].rstrip("12") for t in full["targets"] for a in t["arms"])
    lay = Counter(a["from_layer"] for t in full["targets"] for a in t["arms"])
    mp = Counter(a["name"].split("-")[1] if a["name"] != "identity" else "identity"
                 for t in full["targets"] for a in t["arms"])
    (out / "plan-full-check.json").write_text(json.dumps(full))
    fc = run([EXE, "--check", out / "plan-full-check.json"])
    (out / "plan-full-check.json").unlink()
    acct = {"cells": len(full["targets"]), "arms": sum(len(t["arms"]) for t in full["targets"]),
            "families": dict(fam), "layers": {str(k): v for k, v in sorted(lay.items())}, "maps": dict(mp),
            "check_stdout": fc.stdout.strip()}
    acct["ok"] = (fc.returncode == 0 and acct["cells"] == 236 and acct["arms"] == 4956
                  and acct["families"] == {"identity": 236, "S": 944, "D": 1888, "E": 1888}
                  and acct["layers"] == {"1": 2360, "16": 2596} and acct["maps"] == {"identity": 236, "window": 2360, "word": 2360})
    ph["accounting"] = acct

    ok = all(v.get("ok", False) for v in ph.values())
    rec["status"] = "qualified" if ok else "NOT qualified"
    rec["failed_phases"] = [k for k, v in ph.items() if not v.get("ok", False)]
    rec["outputs"] = {p.name: sha(p) for p in sorted(out.glob("*.json*")) if p.name != "qualification.json"}
    (out / "qualification.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": rec["status"], "failed": rec["failed_phases"],
                      "admission": {k: ph["admission"][k] for k in ("ok", "targets", "arms")},
                      "semantics": {k: v for k, v in ph["semantics"].items() if k != "failures"},
                      "rope": {k: rc[k] for k in ("rows", "max_rel_err", "power_rows", "power_min_rel_err",
                                                  "same_position_rows")},
                      "refusals": f"{ph['refusals']['refused']}/{ph['refusals']['n']}",
                      "attacks": f"{sum(attacks.values())}/{len(attacks)}",
                      "audit_attacks": len(ph["audit_attacks"]["cases"]), "spot": ph["spotcheck"]["result"],
                      "accounting": {k: acct[k] for k in ("cells", "arms", "families", "layers", "maps")}}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
