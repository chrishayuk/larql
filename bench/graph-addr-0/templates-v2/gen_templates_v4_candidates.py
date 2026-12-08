#!/usr/bin/env python3
"""GRAPH-ADDR-0 template round v4 (final bounded rewording round, owner round 13). Model-free.

Candidates only for: (G16) the people's language relation, with wording that covers spoken, written and
signed languages; (G18) subject-early build sentences for the five country relations that have none.
Nothing here is admitted until reviewed under the unchanged rule of REVIEW-rules-v2.md.
"""
import json
from pathlib import Path

here = Path(__file__).parent
merged = json.loads((here / "templates_v3_merged.json").read_text())
rel = {(r["domain"], r["relation"]): r for r in merged["relations"]}
ANY = "any annotated value of the relation for the entity"

# (domain, relation): [(slot, tier, subject_position, question, text, relation_words)]
C = {
 ("countries", "official_language"): [
  ("Be", "build", "early", False, "{S} has official languages including", "official languages"),
  ("Be", "build", "early", False, "{S} recognises official languages including", "official languages"),
  ("Be", "build", "early", False, "{S} counts among its official languages", "official languages"),
  ("Be", "build", "early", False, "Among {S}'s official languages is", "official languages"),
 ],
 ("countries", "government_form"): [
  ("Be", "build", "early", False, "In {S}, the form of government is", "form of government"),
  ("Be", "build", "early", False, "{S} has a form of government known as", "form of government"),
  ("Be", "build", "early", False, "{S} is a country whose form of government is", "form of government"),
  ("Be", "build", "early", False, "When it comes to {S}, the form of government is", "form of government"),
 ],
 ("countries", "capital"): [
  ("Be", "build", "early", False, "In {S}, the capital is", "capital"),
  ("Be", "build", "early", False, "{S} is a country whose capital is", "capital"),
  ("Be", "build", "early", False, "{S} has as its capital the city of", "capital"),
  ("Be", "build", "early", False, "{S} has its capital in", "capital"),
 ],
 ("countries", "calling_code"): [
  ("Be", "build", "early", False, "In {S}, the calling code is", "calling code"),
  ("Be", "build", "early", False, "{S} has the calling code", "calling code"),
  ("Be", "build", "early", False, "{S} is a country whose calling code is", "calling code"),
  ("Be", "build", "early", False, "{S} can be phoned from abroad using the calling code", "calling code"),
 ],
 ("countries", "internet_domain"): [
  ("Be", "build", "early", False, "In {S}, the top-level internet domain is", "top-level internet domain"),
  ("Be", "build", "early", False, "{S} uses the top-level internet domain", "top-level internet domain"),
  ("Be", "build", "early", False, "{S} is a country whose top-level internet domain is", "top-level internet domain"),
  ("Be", "build", "early", False, "{S} has been assigned the top-level internet domain", "top-level internet domain"),
 ],
 ("people", "language"): [
  ("Bs", "build", "late", False, "One of the languages used by {S} was", "languages used"),
  ("Bs", "build", "late", False, "The languages used by {S} included", "languages used"),
  ("Bs", "build", "early", False, "{S} used languages including", "used languages"),
  ("Bs", "build", "early", False, "{S} communicated in languages including", "communicated languages"),
  ("Bs", "build", "late", False, "Among the languages that {S} used was", "languages used"),
  ("Bq", "build", "late", True, "Question: What was one of the languages used by {S}? Answer:", "languages used"),
  ("Bq", "build", "late", True, "Question: Which languages did {S} use? Name one. Answer:", "languages use"),
  ("Bq", "build", "late", True, "Question: Name one language that {S} used. Answer:", "language used"),
  ("Bq", "build", "late", True, "Question: In which languages did {S} communicate? Name one. Answer:", "languages communicate"),
  ("Hs", "heldout", "early", False, "{S} communicated in", "communicated"),
  ("Hs", "heldout", "late", False, "One of the languages in which {S} communicated was", "languages communicated"),
  ("Hs", "heldout", "early", False, "I looked up {S} and found that the languages they used included", "languages used"),
  ("Hs", "heldout", "early", False, "I looked up {S} and found that one of the languages they communicated in was", "languages communicated"),
  ("Hs", "heldout", "late", False, "Among the languages {S} communicated in was", "languages communicated"),
  ("Hq", "heldout", "late", True, "Question: Name one of the languages {S} used. Answer:", "languages used"),
  ("Hq", "heldout", "late", True, "Question: Name a language in which {S} communicated. Answer:", "language communicated"),
  ("Hq", "heldout", "late", True, "Question: What languages did {S} communicate in? Name one. Answer:", "languages communicate"),
  ("Hq", "heldout", "late", True, "Question: What was one language that {S} communicated in? Answer:", "language communicated"),
 ],
}
out = {"status": "DRAFT v4 candidates, model-free, NOT reviewed, not frozen. Final bounded rewording round (owner round 13).",
       "relations": []}
for (dom, name), cands in C.items():
    r = rel[(dom, name)]
    if name == "language":
        assert "spoke, wrote or signed" in r["definition"]
    ts, n = [], {}
    for slot, tier, pos, q, text, rw in cands:
        n[slot] = n.get(slot, 0) + 1
        ts.append({"id": f"{dom}/{name}/{slot}.v4{'abcdefgh'[n[slot]-1]}", "tier": tier, "split": tier, "subject_position": pos,
                   "question": q, "text": text, "relation_words": rw, "valid_answers": ANY})
    out["relations"].append({"domain": dom, "relation": name, "stratum": r["stratum"], "multi_valued": r["multi_valued"],
                             "definition": r["definition"], "templates": ts})
(here / "templates_v4_candidates.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
print(sum(len(r["templates"]) for r in out["relations"]), "candidates")
