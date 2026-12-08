"""GW-TEMPLATE-FACTORIAL test 1: the final intervention plan (model-free).

Builds, deterministically from the admitted baseline and the d2 population
(`test1-population-01.json`):

- `plan.json`: the cross-position runner plan;
- `seal-plan.json`: the generic seal plan for every target and donor run at
  its subject span.

The runner plan's donor runs carry declared carriers only after sealing.
The orchestrator adds them; this builder writes the unsealed plan.

**Per target cell (development target Y in phrasing Pj, relation r), arms
at L16:**

- `identity`: Y's own Pj state (bit-exact integrity arm);
- `x{d}-{Pi}`, for d in {1, 2} and each of P1, P2, P3: donor X_d's subject
  state from Pi, `replace`. This is the 3×3 matrix; the diagonal Pi = Pj is
  the same-template control;
- `self-{Pi}`, for each Pi ≠ Pj: Y's own state from Pi (same entity, other
  template);
- `nm{d}-{Pi}`, for each Pi ≠ Pj: donor X_d from Pi, `norm_match`
  (magnitude control).

That is 13 arms per target cell. Shifted-prefix variants are not in this
plan; they are a separate, later, supplementary analysis.

**Exclusions (ledgered in `ledger.json`):**

- the 28 test 3 holdout countries;
- the 7 subject-echo countries;
- targets with fewer than 2 length-matched donors (CD, SJ, VC for capital).

Usage: gwtemplate_test1_plan.py OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "output/gw-template-factorial/baseline-01"
POP = ROOT / "output/gw-template-factorial/test1-population-01.json"
RELATIONS = ("capital", "currency_code_iso4217")
PH = ("P1", "P2", "P3")
FROM = 16
LAYERS = 34
DONORS = 2


def sha(p) -> str:
    return "sha256:" + hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build():
    bplan = json.loads((BASE / "plan.json").read_text())
    cells = {c["id"]: c for c in bplan["cells"]}
    brec = {}
    for line in (BASE / "run/baseline-out.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            brec[r["id"]] = r["readout"]["next_logit_sha256"]
    pop = json.loads(POP.read_text())
    runs, targets, ledger = {}, [], {"holdout": pop["proposed_test3_entity_holdout"]["countries"],
                                     "subject_echo": pop["subject_echo"], "short_of_donors": {}}

    def add(cid):
        c = cells[cid]
        runs.setdefault(cid, {"tokens": c["token_ids"], "text": c["text"]})
        return c

    for rel in RELATIONS:
        d = pop["proposed_test1_donors"][rel]
        ledger["short_of_donors"][rel] = d["targets_short_of_donors"]
        for y in sorted(d["pairs"]):
            donors = d["pairs"][y]
            if len(donors) < DONORS:
                continue
            for pj in PH:
                tid = f"{rel}|{pj}|{y}"
                tc = add(tid)
                ts = tc["subject"]["tokens"]
                tids = [tc["token_ids"][i] for i in ts]

                def arm(name, did, mode="replace", identity=False):
                    dc = add(did)
                    ss = dc["subject"]["tokens"]
                    if len(ss) != len(ts):
                        raise ValueError(f"{tid} {name}: span lengths differ")
                    a = {"name": name, "donor_run": did, "source_span": ss, "target_span": ts,
                         "source_span_ids": [dc["token_ids"][i] for i in ss], "target_span_ids": tids,
                         "from_layer": FROM, "mode": mode}
                    if identity:
                        a["identity"] = True
                    return a

                arms = [arm("identity", tid, identity=True)]
                for k, x in enumerate(donors[:DONORS], 1):
                    arms += [arm(f"x{k}-{pi}", f"{rel}|{pi}|{x}") for pi in PH]
                arms += [arm(f"self-{pi}", f"{rel}|{pi}|{y}") for pi in PH if pi != pj]
                for k, x in enumerate(donors[:DONORS], 1):
                    arms += [arm(f"nm{k}-{pi}", f"{rel}|{pi}|{x}", mode="norm_match") for pi in PH if pi != pj]
                targets.append({"id": f"t1|{tid}", "run": tid, "candidate_set": tc["candidate_set"],
                                "relation": rel, "phrasing": pj, "country": y,
                                "donors": donors[:DONORS],
                                "expect_natural_logit_sha256": brec[tid], "arms": arms})
    plan = {"schema": "larql.gwtemplate.xpos-plan.v1", "container": bplan["container"],
            "tokenizer_sha256": bplan["tokenizer_sha256"], "layers": LAYERS, "top_k": bplan["top_k"],
            "kv_dump": False, "candidate_sets": bplan["candidate_sets"], "runs": runs, "targets": targets}
    spans = {}
    for t in targets:
        for a in t["arms"]:
            for rid, s in ((t["run"], a["target_span"]), (a["donor_run"], a["source_span"])):
                spans[rid] = (s[0], s[-1])
    seal = {"schema": "larql.gwbreadcrumb2.seal-plan.v1", "container": bplan["container"],
            "runs": [{"id": rid, "tokens": runs[rid]["tokens"], "positions": [lo, hi]}
                     for rid, (lo, hi) in sorted(spans.items())]}
    return plan, seal, ledger


def main(argv):
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=False)
    plan, seal, ledger = build()
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (out / "seal-plan.json").write_text(json.dumps(seal, indent=1) + "\n")
    summary = {}
    for rel in RELATIONS:
        ts = [t for t in plan["targets"] if t["relation"] == rel]
        summary[rel] = {"target_countries": len({t["country"] for t in ts}), "target_cells": len(ts),
                        "arms": sum(len(t["arms"]) for t in ts)}
    ledger["summary"] = summary
    ledger["inputs"] = {"baseline_plan": sha(BASE / "plan.json"), "baseline_out": sha(BASE / "run/baseline-out.jsonl"),
                        "population": sha(POP), "builder": sha(__file__)}
    ledger["plan_sha256"] = sha(out / "plan.json")
    ledger["seal_plan_sha256"] = sha(out / "seal-plan.json")
    (out / "ledger.json").write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1), f"\nruns {len(plan['runs'])}, seal runs {len(seal['runs'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
