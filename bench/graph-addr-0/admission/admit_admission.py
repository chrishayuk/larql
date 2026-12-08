"""GRAPH-ADDR-0 GQ3: apply ADMISSION-review-rules.md to the two reviews. Model-free.
Usage: admit_admission.py   (reads admission_review_A.json, admission_review_B.json)
"""
import json, pathlib, collections
HERE = pathlib.Path(__file__).parent
cands = {c["id"]: c for c in json.load(open(HERE / "admission_candidates.json"))["candidates"]}
key = json.load(open(HERE / "admission_review_sheet_key.json"))["key"]
A = json.load(open(HERE / "admission_review_A.json"))["items"]; B = json.load(open(HERE / "admission_review_B.json"))["items"]
NAT = {"natural", "acceptable", "awkward"}; out = {}
for iid, cid in key.items():
    c = cands[cid]; a, b = A.get(iid) or {}, B.get(iid) or {}; why = []
    na, nb = a.get("naturalness"), b.get("naturalness")
    if na not in NAT or nb not in NAT: why.append("malformed")
    else:
        if "awkward" in (na, nb): why.append("awkward")
        if "natural" not in (na, nb): why.append("not natural")
    if c["kind"] == "carrier":
        if not (a.get("asks_fact") == "no" and b.get("asks_fact") == "no"): why.append("asks fact")
        if not (a.get("cues_topic") == "none" and b.get("cues_topic") == "none"): why.append("cues topic")
    else:
        if not (a.get("meaning") == "same" and b.get("meaning") == "same"): why.append("meaning")
        if c["multi_valued"] and not (a.get("any_value_ok") == "yes" and b.get("any_value_ok") == "yes"): why.append("any-value")
    out[cid] = {"pass": not why, "why_not": why, "text": c["text"], "kind": c["kind"], "relation": c.get("relation"),
                "subject_position": c["subject_position"], "question": c["question"]}
groups = collections.defaultdict(list)
for cid, o in out.items(): groups[o["relation"] or "carrier"].append((cid, o))
summary = {}
for g, rows in groups.items():
    ok = [cid for cid, o in rows if o["pass"]]; summary[g] = {"admitted": len(ok), "of": len(rows)}
    print(f"{g:14s} admitted {len(ok)} of {len(rows)}")
    for cid, o in rows:
        if not o["pass"]: print(f"   FAIL {cid:16s} {','.join(o['why_not']):28s} {o['text']}")
json.dump({"status": "Admission sentences after review under ADMISSION-review-rules.md. Reviewers were language models; the owner's reading is final. Not frozen.",
           "summary": summary, "sentences": out}, open(HERE / "admitted_admission.json", "w"), indent=1)
