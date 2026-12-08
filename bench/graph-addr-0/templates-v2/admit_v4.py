#!/usr/bin/env python3
"""Apply the UNCHANGED rule of REVIEW-rules-v2.md to review_v4_A.json / review_v4_B.json, merge with
admitted_v3.json, write admitted_v4.json and templates_final_v4.json (admitted templates only), and print
the per-relation table with the position contrasts that are still missing.

Earlier passes are carried over as they are; earlier failures stay failed. Nothing is admitted on the
author's judgement. Plug type is marked secondary_shared_only_control (owner, round 13).
"""
import json
from pathlib import Path

here = Path(__file__).parent
merged = json.loads((here / "templates_v3_merged.json").read_text())
adm3 = json.loads((here / "admitted_v3.json").read_text())
spec = json.loads((here / "templates_v4_candidates.json").read_text())
key = json.loads((here / "review_sheet_v4_key.json").read_text())["key"]
reviews = [json.loads((here / f"review_v4_{x}.json").read_text())["items"] for x in "AB"]
by_tid = {tid: iid for iid, tid in key.items()}
meta = {t["id"]: t for r in merged["relations"] for t in r["templates"]}
new = {(r["domain"], r["relation"]): r["templates"] for r in spec["relations"]}
MEAN = {"same", "narrower", "broader", "different"}
NAT = {"natural", "acceptable", "awkward"}
STRATUM = {"plug_type": "secondary_shared_only_control"}

out = {"templates": dict(adm3["templates"]), "relations": {}}
final = {"status": "Admitted templates only, after review rounds v2, v3 and v4 under the rule of REVIEW-rules-v2.md. "
                   "Reviewers were language models; the owner's reading is final. Not frozen.", "relations": []}
print(f"{'relation':28} {'build':>5} {'held':>5} {'stress':>6}  qual  missing contrasts | v4 failures")
for r in merged["relations"]:
    name = f"{r['domain']}/{r['relation']}"
    passed = [dict(meta[tid], source=adm3["templates"][tid].get("source", "v2"))
              for tid, a in adm3["templates"].items() if tid.startswith(name + "/") and a["pass"]]
    fails = []
    for t in new.get((r["domain"], r["relation"]), []):
        rs = [rv.get(by_tid[t["id"]]) or {} for rv in reviews]
        ok_form = all(x.get("meaning") in MEAN and x.get("naturalness") in NAT for x in rs)
        same = ok_form and all(x["meaning"] == "same" for x in rs)
        not_awk = ok_form and all(x["naturalness"] != "awkward" for x in rs)
        one_nat = ok_form and any(x["naturalness"] == "natural" for x in rs)
        multi = (not r["multi_valued"]) or all(x.get("any_value_ok") == "yes" for x in rs)
        ok = same and multi and not_awk and (one_nat or t["tier"] == "stress")
        why = [w for w, c in (("malformed", ok_form), ("meaning", same), ("awkward", not_awk),
                              ("not natural", one_nat or t["tier"] == "stress"), ("any-value", multi)) if not c]
        out["templates"][t["id"]] = {"pass": ok, "why_not": why, "text": t["text"], "tier": t["tier"], "source": "v4",
                                     "ratings": [[x.get("meaning"), x.get("naturalness"), x.get("any_value_ok"), x.get("note", "")] for x in rs]}
        if ok:
            passed.append(dict(t, source="v4"))
        else:
            fails.append(f"{t['id'].split('/')[-1]}({','.join(why)})")
    tier = {k: [t for t in passed if t["tier"] == k] for k in ("build", "heldout", "stress")}

    def split_ok(ts):
        return len(ts) >= 2 and any(t["question"] for t in ts) and any(not t["question"] for t in ts)
    q = split_ok(tier["build"]) and split_ok(tier["heldout"])
    missing = []
    for k in ("build", "heldout"):
        for label, f in (("subject-early", lambda t: t["subject_position"] == "early"),
                         ("subject-late", lambda t: t["subject_position"] == "late"),
                         ("statement", lambda t: not t["question"]), ("question", lambda t: t["question"])):
            if not any(f(t) for t in tier[k]):
                missing.append(f"{k}:{label}")
    out["relations"][name] = {"qualified": q, "missing_contrasts": missing,
                              "subject_early": {k: sum(t["subject_position"] == "early" for t in tier[k]) for k in ("build", "heldout")},
                              **{k: [t["id"] for t in tier[k]] for k in tier}}
    final["relations"].append({"domain": r["domain"], "relation": r["relation"],
                               "stratum": STRATUM.get(r["relation"], r["stratum"]), "multi_valued": r["multi_valued"],
                               "definition": r["definition"], "qualified": q, "missing_contrasts": missing,
                               "templates": [{k: t[k] for k in ("id", "text", "tier", "split", "question", "subject_position",
                                                                 "relation_words", "valid_answers", "source")} for t in passed]})
    print(f"{name:28} {len(tier['build']):>5} {len(tier['heldout']):>5} {len(tier['stress']):>6}  {'yes' if q else 'NO ':4}  "
          f"{','.join(missing) or '-'} | {' '.join(fails)}")
(here / "admitted_v4.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
(here / "templates_final_v4.json").write_text(json.dumps(final, indent=1, ensure_ascii=False) + "\n")
n = sum(v["qualified"] for v in out["relations"].values())
print(f"\n{n} of {len(out['relations'])} relations template-qualified; "
      f"{sum(len(r['templates']) for r in final['relations'])} templates admitted")
print("not qualified (dropped unless the owner decides otherwise):", [k for k, v in out["relations"].items() if not v["qualified"]] or "none")
