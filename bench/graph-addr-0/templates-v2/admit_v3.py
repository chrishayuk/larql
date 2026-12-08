#!/usr/bin/env python3
"""Apply the UNCHANGED rule of REVIEW-rules-v2.md to review_v3_A.json / review_v3_B.json (the replacement
candidates), merge with admitted_v2.json, print the per-relation table and write admitted_v3.json.

v2 passes are carried over as they are; v2 failures stay failed. Nothing is admitted on the author's judgement.
"""
import collections
import json
from pathlib import Path

here = Path(__file__).parent
v2 = json.loads((here / "templates_v2.json").read_text())
adm2 = json.loads((here / "admitted_v2.json").read_text())
spec = json.loads((here / "templates_v3_candidates.json").read_text())
key = json.loads((here / "review_sheet_v3_key.json").read_text())["key"]
reviews = [json.loads((here / f"review_v3_{x}.json").read_text())["items"] for x in "AB"]
by_tid = {tid: iid for iid, tid in key.items()}
v2t = {t["id"]: t for r in v2["relations"] for t in r["templates"]}
MEAN = {"same", "narrower", "broader", "different"}
NAT = {"natural", "acceptable", "awkward"}

out = {"templates": {}, "relations": {}}
print(f"{'relation':28} {'build':>6} {'held':>6} {'stress':>7}  qualified  v3 failures")
for r in spec["relations"]:
    name = f"{r['domain']}/{r['relation']}"
    passed = collections.defaultdict(list)
    for tid in r["kept_v2"]:
        passed[v2t[tid]["tier"]].append(v2t[tid])
        out["templates"][tid] = {**adm2["templates"][tid], "source": "v2"}
    fails = []
    for t in r["templates"]:
        rs = [rv.get(by_tid[t["id"]]) or {} for rv in reviews]
        ok_form = all(x.get("meaning") in MEAN and x.get("naturalness") in NAT for x in rs)
        same = ok_form and all(x["meaning"] == "same" for x in rs)
        not_awk = ok_form and all(x["naturalness"] != "awkward" for x in rs)
        one_nat = ok_form and any(x["naturalness"] == "natural" for x in rs)
        multi = (not r["multi_valued"]) or all(x.get("any_value_ok") == "yes" for x in rs)
        ok = same and multi and not_awk and (one_nat or t["tier"] == "stress")
        why = [w for w, c in (("malformed", ok_form), ("meaning", same), ("awkward", not_awk),
                              ("not natural", one_nat or t["tier"] == "stress"), ("any-value", multi)) if not c]
        out["templates"][t["id"]] = {"pass": ok, "why_not": why, "text": t["text"], "tier": t["tier"], "source": "v3",
                                     "ratings": [[x.get("meaning"), x.get("naturalness"), x.get("any_value_ok"), x.get("note", "")] for x in rs]}
        if ok:
            passed[t["tier"]].append(t)
        else:
            fails.append(f"{t['id'].split('/')[-1]}({','.join(why)})")

    def split_ok(ts):
        return len(ts) >= 2 and any(t["question"] for t in ts) and any(not t["question"] for t in ts)
    q = split_ok(passed["build"]) and split_ok(passed["heldout"])
    early = {k: sum(t["subject_position"] == "early" for t in passed[k]) for k in ("build", "heldout")}
    out["relations"][name] = {"qualified": q, "subject_early": early,
                              **{k: [t["id"] for t in passed[k]] for k in ("build", "heldout", "stress")}}
    print(f"{name:28} {len(passed['build']):>6} {len(passed['heldout']):>6} {len(passed['stress']):>7}  {'yes' if q else 'NO ':9}  {' '.join(fails)}")
(here / "admitted_v3.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
n = sum(v["qualified"] for v in out["relations"].values())
print(f"\n{n} of {len(out['relations'])} relations template-qualified")
no_early = [k for k, v in out["relations"].items() if v["qualified"] and 0 in v["subject_early"].values()]
print("qualified but with no subject-early template in a split:", no_early or "none")
