"""Test 3 amendment C2AB-1: independent inventory and provenance audit.

    gwtemplate_test3_c2ab_audit.py C2AB_DIR AUDIT.json [--with-output]

It shares no code with either builder. It independently re-derives the
population, the fit/validation split and the fit halves, and checks every shard
against the amendment document §2:

- **Inventory:** 236 development cells, each with exactly ID-window-L1,
  C2-window-L1, C2A-window-L1 and C2B-window-L1. Every arm starts at L1, its
  span is the run window, and only ID is identity.
- **Membership:**
  - ID is Y's own r window;
  - C2 is own Y, with plus and minus over the fit set minus Y;
  - C2A and C2B are own Y, with plus and minus over the matched half minus Y.
- **Replication anchor:** the C2-window-L1 vector ids equal Stage 2's
  C2-window-L1 vector ids for the same cell and key.
- **Information boundary:**
  - no holdout input;
  - no validation country as an aggregate member;
  - no candidate reads h(Y, r', p).
- **Runs:** match the Stage 1b capture plan and the Test 2 plan.
- **Admission:** independent admission through the C2AB-qualified extension,
  with outputs when `--with-output`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test3_derived_admit_c2ab as adm  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
STAGE2 = GF / "test3-stage2-02"
HALF_SALT = "gw-template-factorial/test3-fit-halves/v1|"
REL = ("capital", "currency_code_iso4217")
ARMS = [("ID-window-L1", "ID"), ("C2-window-L1", "C2"), ("C2A-window-L1", "C2A"), ("C2B-window-L1", "C2B")]


def halves(fit):
    o = sorted(fit, key=lambda c: hashlib.sha256((HALF_SALT + c).encode()).hexdigest())
    n = len(o) // 2
    return set(o[:n]), set(o[n:])


def audit(d: Path, with_output: bool) -> dict:
    cap_plan = json.loads((GF / "test3-capture-01/capture-plan.json").read_text())
    t2 = json.loads((GF / "test2-02/plan.json").read_text())
    dev = sorted({t["country"] for t in t2["targets"]})
    holdout = set(cap_plan["holdout"])
    fit = adm.fit_set(dev)
    ha, hb = halves(fit)
    caps = adm.Captures([GF / "test3-capture-01/capture"])
    s2b = json.loads((STAGE2 / "binding.json").read_text())
    f, seen = [], []
    n_arms = n_vec = n_anchor = 0
    for rel in REL:
        rp = REL[1 - REL.index(rel)]
        for ph in ("P2", "P3"):
            name = f"{'capital' if rel == 'capital' else 'currency'}-{ph}"
            plan = json.loads((d / f"plan-{name}.json").read_text())
            index = json.loads((d / f"index-{name}.json").read_text())
            s2plan = json.loads((STAGE2 / next(s["plan"] for s in s2b["shards"] if s["name"] == name)).read_text())
            s2c2 = {t["run"]: next(a["vectors"] for a in t["arms"] if a["name"] == "C2-window-L1") for t in s2plan["targets"]}
            if set(plan["holdout"]) != holdout or plan["kv_dump"] is not False:
                f.append(f"{name}: holdout list or kv_dump")
            if {k: {kk: e[kk] for kk in ("offset", "sha256", "recipe_sha256")} for k, e in index.items()} != plan["vector_store"]["index"]:
                f.append(f"{name}: index differs from the plan's")
            if "sha256:" + hashlib.sha256((d / Path(plan["vector_store"]["file"]).name).read_bytes()).hexdigest() != plan["vector_store"]["sha256"]:
                f.append(f"{name}: store sha")
            for rid, r in plan["runs"].items():
                c = cap_plan["runs"].get(rid)
                if c is None or any(r[k] != c[k] for k in ("tokens", "window", "window_ids", "expected_step_logit_sha256")):
                    f.append(f"{rid}: run differs from the capture plan")
                if r["tokens"] != t2["runs"][rid]["tokens"]:
                    f.append(f"{rid}: tokens differ from the test 2 plan")
                if r["country"] in holdout:
                    f.append(f"{rid}: holdout run")
            for t in plan["targets"]:
                rid = t["run"]
                r_, p_, Y = rid.split("|")
                seen.append(rid)
                if (r_, p_) != (rel, ph):
                    f.append(f"{rid}: in shard {name}")
                if [sorted(h) for h in t["halves"]] != [sorted(ha), sorted(hb)]:
                    f.append(f"{rid}: halves")
                if t["population"] != ("fit" if Y in fit else "validation"):
                    f.append(f"{rid}: population label")
                win = plan["runs"][rid]["window"]
                if [a["name"] for a in t["arms"]] != [n for n, _ in ARMS]:
                    f.append(f"{rid}: arm names")
                    continue
                for a, (nm, kind) in zip(t["arms"], ARMS):
                    n_arms += 1
                    if a["from_layer"] != 1 or a["target_span"] != win or bool(a.get("identity")) != (kind == "ID"):
                        f.append(f"{rid} {nm}: from_layer, span or identity flag")
                    if kind == "C2":
                        n_anchor += 1
                        if a["vectors"] != s2c2[rid]:
                            f.append(f"{rid} {nm}: C2 vectors differ from Stage 2's")
                    m = {"C2": fit - {Y}, "C2A": ha - {Y}, "C2B": hb - {Y}}.get(kind)
                    want = {"copy": [(rel, Y)]} if kind == "ID" else {
                        "own": [(rel, Y)], "plus": sorted((rp, c) for c in m), "minus": sorted((rel, c) for c in m)}
                    for key, vid in a["vectors"].items():
                        n_vec += 1
                        rec = index[vid]["recipe"]
                        ins = rec["inputs"]
                        roles = {}
                        for i in ins:
                            roles.setdefault(i[0], []).append((i[1], i[3]))
                            if i[3] in holdout:
                                f.append(f"{rid} {nm} {key}: holdout input")
                            if i[0] in ("plus", "minus") and i[3] not in fit:
                                f.append(f"{rid} {nm} {key}: non-fit aggregate member {i[3]}")
                        if kind != "ID" and (rp, Y) in [(i[1], i[3]) for i in ins]:
                            f.append(f"{rid} {nm} {key}: candidate reads h(Y, r', p)")
                        if {k: sorted(v) for k, v in roles.items()} != want:
                            f.append(f"{rid} {nm} {key}: membership or roles")
                        if rec["kind"] != kind:
                            f.append(f"{rid} {nm} {key}: recipe kind")
                        l, pos = map(int, key.split("|"))
                        if rec["source_slot"] != win.index(pos) or rec["slot"] != win.index(pos):
                            f.append(f"{rid} {nm} {key}: slot map")
            rows = None
            if with_output:
                rows = [json.loads(x) for x in (d / f"out-{name}.jsonl").read_text().splitlines() if x.strip()]
            f += [f"{name}: {x}" for x in adm.admit(plan, index, rows, caps, dev)]
    if sorted(seen) != sorted(cap_plan["runs"]) or len(seen) != 236:
        f.append("target cells are not exactly the 236 development runs")
    return {"schema": "larql.gwtemplate.test3-c2ab-audit.v1", "with_output": with_output, "arms": n_arms,
            "vector_references": n_vec, "c2_anchor_arms_checked_against_stage2": n_anchor, "fit": sorted(fit),
            "halves": [sorted(ha), sorted(hb)], "failures": f[:200], "n_failures": len(f),
            "status": "pass" if not f else "FAILED"}


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    r = audit(Path(sys.argv[1]), "--with-output" in sys.argv[3:])
    Path(sys.argv[2]).write_text(json.dumps(r, indent=1) + "\n")
    print(r["status"], r["n_failures"], r["arms"])
    sys.exit(0 if r["status"] == "pass" else 1)
