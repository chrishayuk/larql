#!/usr/bin/env python3
"""GQ1 analysis: how the unedited model answers under admitted phrases and frames.

A diagnostic of model behaviour (GQ1-rules.md section 2). It is not an admission test and it does
not measure address decoding. Factual-answer accuracy is reported as its own quantity.
"""
import collections
import json
import os
from pathlib import Path

import numpy as np

OUT = Path(os.path.expanduser("~/chris-models/graph-addr-0-qual"))
SHARDS = 3
BOOT = 2000
rng = np.random.default_rng(20261121)
cells, sets, rec = {}, {}, {}
for k in range(SHARDS):
    plan = json.loads((OUT / f"gq1-shard{k}.json").read_text())
    sets.update(plan["candidate_sets"])
    cells.update({c["id"]: c for c in plan["cells"]})
    rec.update({r["id"]: r for r in map(json.loads, open(OUT / f"gq1-shard{k}.jsonl"))})
assert set(rec) == set(cells)
rows = []
for i, c in cells.items():
    r = rec[i]["readout"]
    logits = np.array(r["candidate_logits"])
    mass = float(logits.max() + np.log(np.exp(logits - logits.max()).sum()) - r["log_normalizer"])
    rows.append({**c["meta"], "mass": mass, "hit": r["next"] in sets[c["candidate_set"]], "next": r["next"],
                 "set": len(sets[c["candidate_set"]])})
by = collections.defaultdict(list)
for row in rows:
    by[(row["domain"], row["relation"])].append(row)
report = {"cells": len(rows), "relations": {}, "frames": {}, "tiers": {}}

# Relations whose answers all start with one token cannot be told apart by a first-token measure.
shared_first = {}
for key, rs in by.items():
    firsts = {tuple(sorted(sets[f"{r['entity']}/{r['relation']}"])) for r in rs}
    shared_first[key] = len(firsts) == 1

print("FACTUAL ANSWER (build phrase, six frames): share of prompts whose greedy token starts a valid answer")
print(f"{'relation':28} {'n':>3} {'top-1 valid':>11} {'mean P(valid)':>13}  note")
for key, rs in sorted(by.items()):
    b = [r for r in rs if r["tier"] == "build"]
    hit, p = np.mean([r["hit"] for r in b]), np.mean([np.exp(r["mass"]) for r in b])
    note = "answers share a first token: uninformative" if shared_first[key] else ""
    report["relations"]["/".join(key)] = {"n": len(b), "top1_valid": round(float(hit), 3),
                                          "mean_p_valid": round(float(p), 3), "shared_first_token": shared_first[key]}
    print(f"{'/'.join(key):28} {len(b):3d} {hit:11.2f} {p:13.2f}  {note}")

print("\nFRAMES (build phrase): top-1 valid, and agreement of the greedy token with frame B1")
ref = {(r["domain"], r["relation"], r["entity"]): r["next"] for r in rows if r["tier"] == "build" and r["frame"] == "B1"}
for f in ("B1", "B2", "B3", "H1", "H2", "H3"):
    b = [r for r in rows if r["tier"] == "build" and r["frame"] == f and not shared_first[(r["domain"], r["relation"])]]
    hit = np.mean([r["hit"] for r in b])
    agree = np.mean([r["next"] == ref[(r["domain"], r["relation"], r["entity"])] for r in b])
    report["frames"][f] = {"n": len(b), "top1_valid": round(float(hit), 3), "agree_with_B1": round(float(agree), 3)}
    print(f"  {f}: n={len(b):3d} top-1 valid {hit:.2f}  same greedy token as B1 {agree:.2f}")

print("\nPHRASES against the build phrase, same held-out frames and entities")
print(f"{'relation':28} {'tier':8} {'phrase':18} {'top-1 valid':>11} {'build':>6} {'d log P(valid)':>15} {'95% over entities':>19} {'same token':>10}")
build = {(r["domain"], r["relation"], r["entity"], r["frame"]): r for r in rows if r["tier"] == "build"}
for key, rs in sorted(by.items()):
    for tier in ("natural", "stress"):
        t = [r for r in rs if r["tier"] == tier]
        if not t:
            continue
        ents = sorted({r["entity"] for r in t})
        d = np.array([np.mean([r["mass"] - build[(*key, e, r["frame"])]["mass"] for r in t if r["entity"] == e]) for e in ents])
        boots = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        agree = np.mean([r["next"] == build[(*key, r["entity"], r["frame"])]["next"] for r in t])
        hit = np.mean([r["hit"] for r in t])
        bhit = np.mean([build[(*key, r["entity"], r["frame"])]["hit"] for r in t])
        flag = " FLAG" if agree < 0.5 else ""
        report["tiers"][f"{'/'.join(key)}/{tier}"] = {"phrase": t[0]["phrase"], "top1_valid": round(float(hit), 3),
            "build_top1_valid": round(float(bhit), 3), "delta_log_p": round(float(d.mean()), 3),
            "interval": [round(float(lo), 3), round(float(hi), 3)], "agree": round(float(agree), 3), "flag": bool(flag)}
        print(f"{'/'.join(key):28} {tier:8} {t[0]['phrase']:18} {hit:11.2f} {bhit:6.2f} {d.mean():15.2f} "
              f"[{lo:6.2f}, {hi:6.2f}] {agree:10.2f}{flag}")
Path(__file__).with_name("gq1_report.json").write_text(json.dumps(report, indent=1))
