"""TEST3-PILOT-1 independent audit (shares no code with the pilot builder or candidate builder).

    gwtemplate_test3_pilot1_audit.py PILOT_DIR AUDIT.json [--with-output]

It re-derives the following independently:
- the fit set;
- the six pilot countries;
- the C0 donor rule.

It then checks:
- **Inventory:** 24 cells × the 6 declared arms (L1, span = window, identity
  only on ID).
- **Membership:** every vector's recipe kind and members:
  - C1 and C1E: fit∖Y;
  - C2: own Y, and plus/minus fit∖Y;
  - C0: the declared donor;
  - S and ID: Y.
- **Information boundary:** no validation or holdout country among any input;
  no candidate reads h(Y, r', p).
- **Admission:** independent admission, with outputs when `--with-output`.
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
SALT = "gw-template-factorial/test3-pilot-1/v1|"
REL = ("capital", "currency_code_iso4217")
ARMS = [("ID-window-L1", "ID"), ("C0-D1-L1", "C0"), ("S-window-L1", "S"), ("C1-window-L1", "C1"),
        ("C2-window-L1", "C2"), ("C1E-window-L1", "C1E")]


def audit(d: Path, with_output: bool) -> dict:
    t2 = json.loads((GF / "test2-02/plan.json").read_text())
    t2t = {t["run"]: t for t in t2["targets"]}
    cap_plan = json.loads((GF / "test3-capture-01/capture-plan.json").read_text())
    dev = sorted({t["country"] for t in t2["targets"]})
    fit = adm.fit_set(dev)
    val = set(dev) - fit
    holdout = set(cap_plan["holdout"])
    six = sorted(sorted(fit, key=lambda c: hashlib.sha256((SALT + c).encode()).hexdigest())[:6])
    plan = json.loads((d / "plan.json").read_text())
    index = json.loads((d / "index.json").read_text())
    f = []
    want_runs = sorted(f"{r}|{p}|{c}" for r in REL for p in ("P2", "P3") for c in six)
    if sorted(t["run"] for t in plan["targets"]) != want_runs or sorted(plan["runs"]) != want_runs:
        f.append("cells are not the 24 pilot cells")
    if set(plan["holdout"]) != holdout:
        f.append("holdout list")
    n_arms = n_vec = 0
    for t in plan["targets"]:
        rid = t["run"]
        rel, ph, Y = rid.split("|")
        rp = REL[1 - REL.index(rel)]
        win = cap_plan["runs"][rid]["window"]
        r = plan["runs"][rid]
        if any(r[k] != cap_plan["runs"][rid][k] for k in ("tokens", "window", "window_ids", "expected_step_logit_sha256")):
            f.append(f"{rid}: run differs from the capture plan")
        if [a["name"] for a in t["arms"]] != [n for n, _ in ARMS]:
            f.append(f"{rid}: arms")
            continue
        donor_k, donor = next((k, x) for k, x in enumerate(t2t[rid]["donors"], 1) if x in fit)
        for a, (nm, kind) in zip(t["arms"], ARMS):
            n_arms += 1
            if a["from_layer"] != 1 or a["target_span"] != win or bool(a.get("identity")) != (kind == "ID"):
                f.append(f"{rid} {nm}: layer, span or identity")
            if kind == "C0" and (a.get("donor"), a.get("test2_donor_index")) != (donor, donor_k):
                f.append(f"{rid} {nm}: donor rule")
            want = {"ID": {"copy": [(rel, Y)]}, "S": {"copy": [(rp, Y)]}, "C0": {"copy": [(rp, donor)]},
                    "C1": {"member": sorted((rp, c) for c in fit - {Y})},
                    "C1E": {"member": sorted((rel, c) for c in fit - {Y})},
                    "C2": {"own": [(rel, Y)], "plus": sorted((rp, c) for c in fit - {Y}),
                           "minus": sorted((rel, c) for c in fit - {Y})}}[kind]
            for key, vid in a["vectors"].items():
                n_vec += 1
                ins = index[vid]["recipe"]["inputs"]
                roles = {}
                for i in ins:
                    roles.setdefault(i[0], []).append((i[1], i[3]))
                    if i[3] in val or i[3] in holdout:
                        f.append(f"{rid} {nm} {key}: validation or holdout input {i[3]}")
                if {k: sorted(v) for k, v in roles.items()} != want:
                    f.append(f"{rid} {nm} {key}: membership or roles")
                if kind in ("C1", "C2", "C1E") and (rp, Y) in [(i[1], i[3]) for i in ins]:
                    f.append(f"{rid} {nm} {key}: candidate reads h(Y, r', p)")
    rows = None
    if with_output:
        rows = [json.loads(x) for x in (d / "out.jsonl").read_text().splitlines() if x.strip()]
    f += adm.admit(plan, index, rows, adm.Captures([GF / "test3-capture-01/capture"]), dev)
    return {"schema": "larql.gwtemplate.test3-pilot1-audit.v1", "countries": six, "arms": n_arms,
            "vector_references": n_vec, "with_output": with_output, "failures": f[:200], "n_failures": len(f),
            "status": "pass" if not f else "FAILED"}


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    r = audit(Path(sys.argv[1]), "--with-output" in sys.argv[3:])
    Path(sys.argv[2]).write_text(json.dumps(r, indent=1) + "\n")
    print(r["status"], r["n_failures"], r["arms"])
    sys.exit(0 if r["status"] == "pass" else 1)
