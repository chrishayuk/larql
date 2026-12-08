#!/usr/bin/env python3
"""GQ1 step 1: apply the semantic-admission rule of GQ1-rules.md to the two blind reviews."""
import json
import os
from pathlib import Path

from tokenizers import Tokenizer

here = Path(__file__).parent
sheet = json.loads((here / "semantic_review_sheet.json").read_text())
reviews = [json.loads((here / f"semantic_review_{x}.json").read_text()) for x in "AB"]
drafted = json.loads((here.parent / "templates" / "templates.json").read_text())["relations"]
tok = Tokenizer.from_file(os.path.expanduser("~/chris-models/gemma3-4b-it.vindex3/tokenizer.json"))
STOP = {"the", "of", "a", "an"}


def words(p):
    return {w for w in p.lower().replace("-", " ").split() if w not in STOP}


out = {"relations": {}, "frames": {f: [r["frames"].get(f, {}) for r in reviews] for f in sheet["frames"]}}
print(f"{'relation':28} {'build':20} {'natural':20} {'stress':20} notes")
for key, entry in sheet["relations"].items():
    dom, name = key.split("/")
    d = drafted[dom][name]
    rated = {}
    for p in entry["phrases"]:
        rs = [r["relations"][key][p] for r in reviews]
        rated[p] = {"same": all(x["meaning"] == "same" for x in rs), "natural": all(x["natural"] == "yes" for x in rs),
                    "tokens": len(tok.encode(" " + p, add_special_tokens=False).ids),
                    "ratings": [(x["meaning"], x["natural"], x.get("note", "")) for x in rs]}
    full = [p for p in entry["phrases"] if rated[p]["same"] and rated[p]["natural"] and rated[p]["tokens"] == 2]
    notes = []
    build = d["build"] if d["build"] in full else (full[0] if full else None)
    if build != d["build"]:
        notes.append("build replaced" if build else "NO passing build phrase")
    rest = sorted((p for p in full if p != build), key=lambda p: (len(words(p) & words(build or "")), entry["phrases"].index(p)))
    natural = d["natural"] if d["natural"] in rest else (rest[0] if rest else None)
    if natural != d["natural"]:
        notes.append("natural replaced" if natural else "NO passing natural phrase")
    same2 = [p for p in entry["phrases"] if rated[p]["same"] and rated[p]["tokens"] == 2 and p not in (build, natural)]
    stress = d["stress"] if d["stress"] in same2 else None
    if stress is None:
        zero = [p for p in same2 if not (words(p) & words(build or ""))]
        stress = zero[0] if zero else None
        notes.append("stress replaced" if stress else "NO passing stress phrase")
    out["relations"][key] = {"build": build, "natural": natural, "stress": stress, "drafted": d,
                             "passing_two_token": full, "ratings": rated, "notes": notes}
    print(f"{key:28} {str(build):20} {str(natural):20} {str(stress):20} {'; '.join(notes)}")
(here / "admitted_phrases.json").write_text(json.dumps(out, indent=1))
print("\nframes:")
for f, rs in out["frames"].items():
    print(f"  {f:45} " + " | ".join(f"{r.get('natural')} c={r.get('country_ok')} p={r.get('person_ok')} {r.get('note','') or ''}" for r in rs))
