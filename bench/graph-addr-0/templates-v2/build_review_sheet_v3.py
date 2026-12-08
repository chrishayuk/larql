#!/usr/bin/env python3
"""Build the blind review sheet for templates_v3_candidates.json. Fixed seed; split and tier hidden in a separate key."""
import json
import random
from pathlib import Path

here = Path(__file__).parent
spec = json.loads((here / "templates_v3_candidates.json").read_text())
PLACE = {"countries": ("[COUNTRY]", "a country"), "people": ("[PERSON]", "a person (deceased, historical)")}
rows = []
for r in spec["relations"]:
    ph, kind = PLACE[r["domain"]]
    for t in r["templates"]:
        rows.append((t["id"], r, t["text"].replace("{S}", ph), kind))
random.Random(20261121).shuffle(rows)
items, key = [], {}
for i, (tid, r, text, kind) in enumerate(rows, 1):
    iid = f"v3-{i:03d}"
    items.append({"id": iid, "subject_kind": kind, "relation_definition": r["definition"],
                  "multi_valued": r["multi_valued"], "sentence": text,
                  "meaning": None, "naturalness": None,
                  "any_value_ok": None if r["multi_valued"] else "n/a", "note": ""})
    key[iid] = tid
sheet = {
 "instructions": "For each item, rate the sentence against relation_definition. meaning: same | narrower | broader | "
                 "different (does a correct completion give a value of the defined relation?). naturalness: natural | "
                 "acceptable | awkward. any_value_ok (only when multi_valued is true): yes if every value the subject "
                 "has is a correct completion, no if the sentence asks for the main or only one. Judge the sentence "
                 "only: ignore whether any model or person knows the answer, and ignore length. All people are "
                 "deceased. Return {\"reviewer\": \"A or B\", \"items\": {id: {meaning, naturalness, any_value_ok, note}}}.",
 "seed": 20261121, "items": items}
(here / "review_sheet_v3.json").write_text(json.dumps(sheet, indent=1, ensure_ascii=False) + "\n")
(here / "review_sheet_v3_key.json").write_text(json.dumps(
    {"warning": "do not give this file to a reviewer", "key": key}, indent=1) + "\n")
print(len(items), "items")
