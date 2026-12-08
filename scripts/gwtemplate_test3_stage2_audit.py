"""GW-TEMPLATE-FACTORIAL Test 3 Stage 2: independent inventory and provenance audit.

    gwtemplate_test3_stage2_audit.py STAGE2_DIR AUDIT.json [--with-output]

This audit shares no code with the plan builder or the candidate builder. It
re-derives the following independently from their salts:
- the population;
- the fit/validation split;
- the fit halves.

It then checks every shard against `docs/gw-template-factorial-test3-stage2-analysis.md`
section 2:

- **Inventory:** 236 target cells across four shards, one per (relation, phrasing). Each
  has exactly the 17 declared arms, with the declared from-layer, a span
  equal to the run window, and identity only on `ID`.
- **Recipes:** every vector's recipe, recipe hash, kind, address and input
  hashes, via the independent admission checker
  (`gwtemplate_test3_derived_admit`). With `--with-output`, the runner's
  recorded vector and recipe hashes are checked too.
- **Membership:**
  - C1 and C1E are the fit set minus Y;
  - C1A and C1B are the independently derived halves minus Y;
  - C2's plus and minus terms are the fit set minus Y, and its own term is Y;
  - C0 donors equal the Test 2 donors in order;
  - S is Y's own r' window.
- **Information boundary:**
  - no holdout country is an input anywhere;
  - no non-fit country is an aggregate member;
  - no candidate reads h(Y, r', p).
- **Runs:** the target runs match the Stage 1b capture plan and the Test 2 plan
  (tokens, window and natural step hashes).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test3_derived_admit as adm  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
HALF_SALT = "gw-template-factorial/test3-fit-halves/v1|"
REL = ("capital", "currency_code_iso4217")


def halves(fit):
    o = sorted(fit, key=lambda c: hashlib.sha256((HALF_SALT + c).encode()).hexdigest())
    n = len(o) // 2
    return set(o[:n]), set(o[n:])


def expected_arms():
    names = [("ID-window-L1", 1, "ID")]
    for fl in (1, 16):
        names += [(f"S-window-L{fl}", fl, "S"), (f"C0-D1-L{fl}", fl, "C0"), (f"C0-D2-L{fl}", fl, "C0")]
        names += [(f"{k}-window-L{fl}", fl, k) for k in ("C1", "C1A", "C1B", "C2", "C1E")]
    return names


def audit(d: Path, with_output: bool) -> dict:
    cap_plan = json.loads((GF / "test3-capture-01/capture-plan.json").read_text())
    t2 = json.loads((GF / "test2-02/plan.json").read_text())
    t2t = {t["run"]: t for t in t2["targets"]}
    dev = sorted({t["country"] for t in t2["targets"]})
    holdout = set(cap_plan["holdout"])
    fit = adm.fit_set(dev)
    ha, hb = halves(fit)
    caps = adm.Captures([GF / "test3-capture-01/capture"])
    f = []
    seen_runs = []
    n_arms = n_vec = 0
    for rel in REL:
        for ph in ("P2", "P3"):
            name = f"{'capital' if rel == 'capital' else 'currency'}-{ph}"
            plan = json.loads((d / f"plan-{name}.json").read_text())
            index = json.loads((d / f"index-{name}.json").read_text())
            if set(plan["holdout"]) != holdout or plan["kv_dump"] is not False:
                f.append(f"{name}: holdout list or kv_dump")
            if {k: {kk: e[kk] for kk in ("offset", "sha256", "recipe_sha256")} for k, e in index.items()} != plan["vector_store"]["index"]:
                f.append(f"{name}: index differs from the plan's")
            data = (d / Path(plan["vector_store"]["file"]).name).read_bytes()
            if "sha256:" + hashlib.sha256(data).hexdigest() != plan["vector_store"]["sha256"]:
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
                seen_runs.append(rid)
                if (r_, p_) != (rel, ph):
                    f.append(f"{rid}: in shard {name}")
                if [sorted(h) for h in t["halves"]] != [sorted(ha), sorted(hb)]:
                    f.append(f"{rid}: halves")
                if t["population"] != ("fit" if Y in fit else "validation"):
                    f.append(f"{rid}: population label")
                win = plan["runs"][rid]["window"]
                exp = expected_arms()
                if [a["name"] for a in t["arms"]] != [e[0] for e in exp]:
                    f.append(f"{rid}: arm names")
                    continue
                rp = REL[1 - REL.index(rel)]
                for a, (nm, fl, kind) in zip(t["arms"], exp):
                    n_arms += 1
                    if a["from_layer"] != fl or a["target_span"] != win or bool(a.get("identity")) != (kind == "ID"):
                        f.append(f"{rid} {nm}: from_layer, span or identity flag")
                    for key, vid in a["vectors"].items():
                        n_vec += 1
                        rec = index[vid]["recipe"]
                        ins = rec["inputs"]
                        if any(i[3] in holdout for i in ins):
                            f.append(f"{rid} {nm} {key}: holdout input")
                        roles = {}
                        for i in ins:
                            roles.setdefault(i[0], []).append((i[1], i[3]))
                        if kind in ("C1", "C1A", "C1B", "C2", "C1E") and (rp, Y) in [(i[1], i[3]) for i in ins]:
                            f.append(f"{rid} {nm} {key}: candidate reads h(Y, r', p)")
                        want = {
                            "ID": {"copy": [(rel, Y)]},
                            "S": {"copy": [(rp, Y)]},
                            "C0": {"copy": [(rp, t2t[rid]["donors"][int(nm.split("-")[1][1:]) - 1])]} if kind == "C0" else None,
                            "C1": {"member": [(rp, c) for c in sorted(fit - {Y})]},
                            "C1A": {"member": [(rp, c) for c in sorted(ha - {Y})]},
                            "C1B": {"member": [(rp, c) for c in sorted(hb - {Y})]},
                            "C1E": {"member": [(rel, c) for c in sorted(fit - {Y})]},
                            "C2": {"own": [(rel, Y)], "plus": [(rp, c) for c in sorted(fit - {Y})],
                                   "minus": [(rel, c) for c in sorted(fit - {Y})]},
                        }[kind]
                        if {k: sorted(v) for k, v in roles.items()} != want:
                            f.append(f"{rid} {nm} {key}: membership or roles")
                        l, pos = map(int, key.split("|"))
                        if rec["source_slot"] != win.index(pos) or rec["slot"] != win.index(pos):
                            f.append(f"{rid} {nm} {key}: slot map")
            rows = None
            if with_output:
                rows = [json.loads(x) for x in (d / f"out-{name}.jsonl").read_text().splitlines() if x.strip()]
            f += [f"{name}: {x}" for x in adm.admit(plan, index, rows, caps, dev)]
    if sorted(seen_runs) != sorted(cap_plan["runs"]) or len(seen_runs) != 236:
        f.append("target cells are not exactly the 236 development runs")
    return {"schema": "larql.gwtemplate.test3-stage2-audit.v1", "with_output": with_output, "arms": n_arms,
            "vector_references": n_vec, "fit": sorted(fit), "halves": [sorted(ha), sorted(hb)],
            "failures": f[:200], "n_failures": len(f), "status": "pass" if not f else "FAILED"}


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    r = audit(Path(sys.argv[1]), "--with-output" in sys.argv[3:])
    Path(sys.argv[2]).write_text(json.dumps(r, indent=1) + "\n")
    print(r["status"], r["n_failures"], r["arms"])
    sys.exit(0 if r["status"] == "pass" else 1)
