"""Test 3 C2A/C2B amendment: requalification of the extended builder and admission checker.

    gwtemplate_test3_c2ab_qualify.py OUT_DIR      (OUT_DIR must not exist)

It runs no model. Its gates:

- **QA (tests):**
  - the v1 builder tests;
  - the Stage 2 analysis tests;
  - the new C2A/C2B synthetic tests.
- **QB (bit-exact preservation):** every vector of the executed Stage 2
  binding (all 4 shards, 236 cells, every arm kind, every layer and slot) is
  rebuilt with the extended builder. Its vector id, vector sha256 and recipe
  sha256 must equal the Stage 2 plan's, entry for entry. C2, C1A and C1B are
  reported separately, as the owner asked.
- **QC (admission preservation):** on the Stage 2 plans and outputs, the
  extended admission checker reports exactly what v1 reports, which is zero
  failures.
- **QD (real-data C2A/C2B):** for 8 cells (both relations, both phrasings,
  fit and validation targets):
  - the extended builder's C2A/C2B arms admit cleanly;
  - every vector recomputes bit-exactly through the independent admission
    module;
  - the members are the salted half minus Y.
- **QE (planted defects on real data):** admission rejects each of these:
  - a C2A built from the B half;
  - plus and minus terms from different halves;
  - a C2B relabelled as C2;
  - the target inside its own aggregate;
  - a wrong formula tag;
  - an edited vector (via recompute).

The qualified file hashes are recorded. The Stage 2 binding and its v1
qualification are not touched.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test3_candidates as v1  # noqa: E402
import gwtemplate_test3_candidates_c2ab as c2ab  # noqa: E402
import gwtemplate_test3_derived_admit as a1  # noqa: E402
import gwtemplate_test3_derived_admit_c2ab as adm  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
STAGE2 = GF / "test3-stage2-02"
STAGE1B = GF / "test3-capture-01"
FILES = {
    "builder_v1": "scripts/gwtemplate_test3_candidates.py",
    "admission_v1": "scripts/gwtemplate_test3_derived_admit.py",
    "builder_c2ab": "scripts/gwtemplate_test3_candidates_c2ab.py",
    "admission_c2ab": "scripts/gwtemplate_test3_derived_admit_c2ab.py",
    "tests_c2ab": "scripts/test_gwtemplate_test3_c2ab.py",
    "tests_v1": "scripts/test_gwtemplate_test3_candidates.py",
    "qualify": "scripts/gwtemplate_test3_c2ab_qualify.py",
    "stage2_binding": "output/gw-template-factorial/test3-stage2-02/binding.json",
    "capture_manifest": "output/gw-template-factorial/test3-capture-01/capture/manifest.json",
}
V1_QUALIFIED = {"builder_v1": "sha256:705a2198", "admission_v1": "sha256:5ea19521",
                "stage2_binding": "sha256:8d53292a5da0f4fa3d7758fe3a305c4a55f7e43658282075d078cff351bafc62"}
SAMPLE = ["capital|P2|{v}", "capital|P3|{f}", "currency_code_iso4217|P2|{f}", "currency_code_iso4217|P3|{v}",
          "capital|P2|{f2}", "capital|P3|{v2}", "currency_code_iso4217|P2|{v2}", "currency_code_iso4217|P3|{f2}"]


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return "sha256:" + h.hexdigest()


def arm_key(name: str) -> tuple[str, str | None]:
    """Stage 2 arm name -> (builder kind, C0 donor tag)."""
    head = name.split("-")[0]
    return (head, name.split("-")[1]) if head == "C0" else (head, None)


def qb_preservation(cap, b, cap_plan, t2t) -> dict:
    out = {"vectors": 0, "by_kind": {}, "failures": []}
    sb = json.loads((STAGE2 / "binding.json").read_text())
    for s in sb["shards"]:
        plan = json.loads((STAGE2 / s["plan"]).read_text())
        idx = plan["vector_store"]["index"]
        st = v1.Store(plan["vector_store"]["hidden"])
        for t in plan["targets"]:
            rel, ph, Y = t["run"].split("|")
            win = cap_plan["runs"][t["run"]]["window"]
            built = {}
            for a in t["arms"]:
                kind, tag = arm_key(a["name"])
                k = (kind, tag)
                if k not in built:
                    if kind in ("ID", "S"):
                        built[k] = b.reference(kind, Y, rel, ph)
                    elif kind == "C0":
                        built[k] = b.reference("C0", Y, rel, ph, t2t[t["run"]]["donors"][int(tag[1:]) - 1])
                    else:
                        built[k] = b.candidate(kind, Y, rel, ph)
                v, rec = built[k]
                c = out["by_kind"].setdefault(kind, {"vectors": 0, "mismatches": 0})
                for key, vid in a["vectors"].items():
                    l, p = map(int, key.split("|"))
                    j = win.index(p)
                    mine = st.add(v[l, j], rec, l, j, p, cap, source_slot=j)
                    e = st.index[mine]
                    ok = mine == vid and e["sha256"] == idx[vid]["sha256"] and e["recipe_sha256"] == idx[vid]["recipe_sha256"]
                    out["vectors"] += 1
                    c["vectors"] += 1
                    if not ok:
                        c["mismatches"] += 1
                        if len(out["failures"]) < 50:
                            out["failures"].append(f"{t['run']} {a['name']} {key}")
        print(f"QB {s['name']}: {out['vectors']} vectors so far", flush=True)
    return out


def qc_admission(caps, dev) -> dict:
    sb = json.loads((STAGE2 / "binding.json").read_text())
    res = {}
    for s in sb["shards"]:
        plan = json.loads((STAGE2 / s["plan"]).read_text())
        index = json.loads((STAGE2 / s["index"]).read_text())
        rows = [json.loads(x) for x in (STAGE2 / s["output"]).read_text().splitlines() if x.strip()]
        f1 = a1.admit(plan, index, rows, caps, dev)
        f2 = adm.admit(plan, index, rows, caps, dev)
        res[s["name"]] = {"v1_failures": len(f1), "c2ab_failures": len(f2), "identical": f1 == f2}
        print(f"QC {s['name']}: {res[s['name']]}", flush=True)
    return res


def _arm_plan(cap, cap_plan, rid, kind, rec, v, layers):
    win = cap_plan["runs"][rid]["window"]
    st = v1.Store(v.shape[2])
    vecs = {f"{l}|{win[j]}": st.add(v[l, j], rec, l, j, win[j], cap, source_slot=j)
            for l in range(layers) for j in range(len(win))}
    plan = {"layers": layers, "holdout": cap_plan["holdout"], "runs": {rid: {"window": win}},
            "targets": [{"id": f"q|{rid}", "run": rid,
                         "arms": [{"name": f"{kind}-window-L1", "from_layer": 1, "target_span": win, "vectors": vecs}]}]}
    return plan, st.index


def qd_qe(cap, b, cap_plan, caps, dev, fit, val) -> tuple[dict, dict]:
    layers = cap_plan["layers"]
    fs, vs = sorted(fit), sorted(val)
    cells = [s.format(f=fs[0], f2=fs[-1], v=vs[0], v2=vs[-1]) for s in SAMPLE]
    ha, hb = adm.halves(set(fit))
    qd = {"cells": cells, "arms": 0, "vectors": 0, "admission_failures": [], "recompute_failures": 0, "membership_ok": True}
    for rid in cells:
        rel, ph, Y = rid.split("|")
        for kind, half in (("C2A", ha), ("C2B", hb)):
            v, rec = b.candidate(kind, Y, rel, ph)
            if set(rec["members"]) != half - {Y}:
                qd["membership_ok"] = False
            plan, index = _arm_plan(cap, cap_plan, rid, kind, rec, v, layers)
            qd["arms"] += 1
            qd["admission_failures"] += adm.admit(plan, index, None, caps, dev)[:5]
            for e in index.values():
                qd["vectors"] += 1
                if adm.vsha(adm.recompute(e["recipe"], caps)) != e["sha256"]:
                    qd["recompute_failures"] += 1
    rid = cells[0]
    rel, ph, Y = rid.split("|")
    rp = v1.other(rel)
    own = lambda rec: [i for i in rec["inputs"] if i[0] == "own"]  # noqa: E731

    def planted(kind, mutate):
        v, rec = b.candidate(kind, Y, rel, ph)
        plan, index = _arm_plan(cap, cap_plan, rid, kind, mutate(rec), v, layers)
        return len(adm.admit(plan, index, None, caps, dev)) > 0

    B, A = sorted(hb - {Y}), sorted(ha - {Y})
    qe = {
        "c2a_built_from_B_half": planted("C2A", lambda r: dict(r, members=B, inputs=own(r) + [("plus", rp, c) for c in B]
                                                            + [("minus", rel, c) for c in B])),
        "mixed_halves": planted("C2A", lambda r: dict(r, members=sorted(set(A) | set(B)), inputs=own(r)
                                                      + [("plus", rp, c) for c in A] + [("minus", rel, c) for c in B])),
        "c2b_relabelled_c2": planted("C2B", lambda r: dict(r, kind="C2")),
        "target_in_aggregate": planted("C2A", lambda r: dict(r, members=sorted(set(A) | {Y}), inputs=own(r)
                                                             + [("plus", rp, c) for c in sorted(set(A) | {Y}) if c != Y]
                                                             + [("minus", rel, c) for c in sorted(set(A) | {Y})])),
        "wrong_formula_tag": planted("C2A", lambda r: dict(r, formula="test3-candidates/v1")),
    }
    v, rec = b.candidate("C2A", Y, rel, ph)
    plan, index = _arm_plan(cap, cap_plan, rid, "C2A", rec, v, layers)
    e = next(iter(index.values()))
    bad = adm.recompute(e["recipe"], caps).copy()
    bad[0] = np.nextafter(bad[0], np.float32(np.inf))
    qe["edited_vector_recompute"] = adm.vsha(bad) != e["sha256"]
    return qd, qe


def main(out: Path):
    if out.exists():
        raise SystemExit(f"FAIL CLOSED: {out} exists")
    out.mkdir(parents=False)
    t0 = time.time()
    hs = {k: sha(ROOT / p) for k, p in FILES.items()}
    for k, want in V1_QUALIFIED.items():
        if not hs[k].startswith(want):
            raise SystemExit(f"FAIL CLOSED: {k} is not the qualified v1 file ({hs[k]})")
    qa = {}
    for t in ("scripts/test_gwtemplate_test3_candidates.py", "scripts/test_gwtemplate_test3_stage2_analyze.py",
              "scripts/test_gwtemplate_test3_c2ab.py"):
        p = subprocess.run([sys.executable, t], capture_output=True, text=True, cwd=ROOT)
        qa[t] = {"returncode": p.returncode, "tail": p.stderr.strip().splitlines()[-1:]}
    cap_plan = json.loads((STAGE1B / "capture-plan.json").read_text())
    cap = v1.Capture.load(STAGE1B / "capture", cap_plan)
    dev = sorted({r["country"] for r in cap_plan["runs"].values()})
    fit, val = v1.split(dev)
    b = c2ab.Builder(cap, fit)
    t2 = json.loads((GF / "test2-02/plan.json").read_text())
    t2t = {t["run"]: t for t in t2["targets"]}
    caps = adm.Captures([STAGE1B / "capture"])
    qb = qb_preservation(cap, b, cap_plan, t2t)
    qc = qc_admission(caps, dev)
    qd, qe = qd_qe(cap, b, cap_plan, caps, dev, fit, val)
    gates = {
        "QA_tests": all(v["returncode"] == 0 for v in qa.values()),
        "QB_bit_exact_all_stage2_vectors": (qb["vectors"] == json.loads((STAGE2 / "audit-pre.json").read_text())["vector_references"]
                                            and not qb["failures"] and all(v["mismatches"] == 0 for v in qb["by_kind"].values())),
        "QB_covers_C2_C1A_C1B": all(qb["by_kind"].get(k, {}).get("vectors", 0) > 0 for k in ("C2", "C1A", "C1B")),
        "QC_admission_identical_zero": all(v["identical"] and v["c2ab_failures"] == 0 for v in qc.values()),
        "QD_real_c2ab": qd["membership_ok"] and not qd["admission_failures"] and qd["recompute_failures"] == 0 and qd["vectors"] > 0,
        "QE_planted_rejected": all(qe.values()),
    }
    q = {"schema": "larql.gwtemplate.test3-c2ab-qualification.v1",
         "status": "qualified" if all(gates.values()) else "FAILED",
         "scope": "C2A/C2B builder + admission extensions; v1 files unchanged; no model run",
         "inputs": hs, "gates": gates, "QA": qa, "QB": qb, "QC": qc, "QD": qd, "QE": qe,
         "seconds": time.time() - t0}
    (out / "qualification.json").write_text(json.dumps(q, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"status": q["status"], "gates": gates, "QB_by_kind": qb["by_kind"]}, indent=1))
    sys.exit(0 if q["status"] == "qualified" else 1)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    main(Path(sys.argv[1]).resolve())
