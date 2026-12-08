#!/usr/bin/env python3
"""GRAPH-ADDR-0 G14 round v3: replacement candidates for the v2 templates that failed review.

Model-free. Reads templates_v2.json and admitted_v2.json; changes neither. A v2 template that passed is
kept unchanged and is not re-reviewed. Each failed slot gets one to three candidates; a candidate enters only
through review_sheet_v3.json under the unchanged rule in REVIEW-rules-v2.md.

Candidate tuple: (slot it replaces, subject position, is question, text, relation-bearing words).
Writes templates_v3_candidates.json and templates_v3_merged.json (v2 passes + candidates, for the checker).
"""
import json
from pathlib import Path

here = Path(__file__).parent
v2 = json.loads((here / "templates_v2.json").read_text())
adm = json.loads((here / "admitted_v2.json").read_text())

Q = "Question: {} Answer:"


def single(noun, prep="In"):
    """B3 replacements for a single-valued country relation (the two-sentence lead-in never rated natural)."""
    return [("B3", "early", False, f"{prep} {{S}}, the {noun} is", noun),
            ("B3", "early", False, f"{{S}} is a country whose {noun} is", noun)]


C = {
 "countries/currency": single("currency"),
 "countries/government_form": single("form of government"),
 "countries/capital": single("capital"),
 "countries/calling_code": single("calling code", "For"),
 "countries/official_language": [
  ("B3", "early", False, "{S} is a country where one of the official languages is", "official languages"),
  ("B3", "early", False, "For {S}, one official language is", "official language"),
  ("H1", "early", False, "One of {S}'s official languages is", "official languages"),
  ("H1", "early", False, "In {S}, one of the official languages is", "official languages"),
 ],
 "countries/time_zone": [
  ("B1", "late", False, "One of the time zones used in {S} is", "time zones used"),
  ("B1", "late", False, "The time zones used in {S} include", "time zones used"),
  ("B2", "late", True, Q.format("What is one time zone used in {S}?"), "time zone used"),
  ("B2", "late", True, Q.format("Which time zones does {S} use? Name one."), "time zones use"),
  ("B3", "early", False, "In {S}, one of the time zones used is", "time zones used"),
  ("B3", "early", False, "{S} is a country that uses time zones including", "time zones uses"),
  ("H1", "early", False, "One of {S}'s time zones is", "time zones"),
  ("H1", "early", False, "{S} observes time zones including", "time zones observes"),
  ("H3", "early", False, "I looked up {S} and found that one of its time zones is", "time zones"),
  ("H3", "early", False, "I looked up {S} and found that one of the time zones it uses is", "time zones uses"),
 ],
 "countries/lowest_point": single("lowest point") + [
  ("H2", "late", True, Q.format("What is the name of the lowest point in {S}?"), "lowest point name"),
  ("H2", "late", True, Q.format("Which place is the lowest point in {S}?"), "lowest point place"),
 ],
 "countries/highest_point": single("highest point") + [
  ("H2", "late", True, Q.format("What is the name of the highest point in {S}?"), "highest point name"),
  ("H2", "late", True, Q.format("Which place is the highest point in {S}?"), "highest point place"),
 ],
 "countries/plug_type": [
  ("B2", "late", True, Q.format("What is one plug type used in {S}?"), "plug type used"),
  ("B2", "late", True, Q.format("Which plug types are used in {S}? Name one."), "plug types used"),
  ("B3", "early", False, "In {S}, one of the plug types used is", "plug types used"),
  ("B3", "early", False, "{S} is a country where one of the plug types used is", "plug types used"),
  ("H1", "early", False, "{S} uses plug types including", "plug types uses"),
  ("H1", "late", False, "One of the plug types used in {S} is", "plug types used"),
  ("H3", "early", False, "I looked up {S} and found that one of the plug types used there is", "plug types used"),
  ("H3", "early", False, "I looked up {S} and found that it uses plug types including", "plug types uses"),
  ("S1", "early", False, "Travellers to {S} may need an adapter for plugs of type", "adapter plugs type"),
 ],
 "countries/internet_domain": single("top-level internet domain", "For") + [
  ("H1", "early", False, "{S} uses the top-level internet domain", "top-level internet domain uses"),
  ("H1", "early", False, "{S}'s country-code top-level domain is", "country-code top-level domain"),
  ("H2", "late", True, Q.format("Which top-level internet domain does {S} use?"), "top-level internet domain use"),
  ("H2", "late", True, Q.format("Which top-level internet domain is assigned to {S}?"), "top-level internet domain assigned"),
 ],
 "countries/continent": [
  ("B1", "late", False, "The continent that {S} belongs to is", "continent belongs"),
  ("B1", "late", False, "The continent on which {S} lies is", "continent lies"),
  ("B3", "early", False, "{S} is located on the continent of", "continent located"),
  ("B3", "early", False, "{S} is a country on the continent of", "continent"),
  ("H1", "early", False, "{S} is part of the continent of", "continent part"),
  ("H1", "early", False, "Geographically, {S} belongs to the continent of", "continent belongs"),
  ("H3", "early", False, "I looked up {S} and found that it is on the continent of", "continent"),
  ("H3", "early", False, "I looked up {S} and found that the continent it is part of is", "continent part"),
 ],
 "people/occupation": [
  ("B1", "late", False, "One of the occupations of {S} was", "occupations"),
  ("B1", "late", False, "The occupations of {S} included", "occupations"),
  ("B2", "late", True, Q.format("What was one of the occupations of {S}?"), "occupations"),
  ("B2", "late", True, Q.format("What occupations did {S} have? Name one."), "occupations"),
  ("B3", "early", False, "{S}'s occupations included", "occupations"),
  ("B3", "early", False, "Among {S}'s occupations was that of", "occupations"),
  ("H2", "late", True, Q.format("Name one of {S}'s occupations."), "occupations"),
  ("H2", "late", True, Q.format("What was one occupation that {S} had?"), "occupation"),
  ("H3", "early", False, "I looked up {S} and found that their occupations included", "occupations"),
  ("H3", "early", False, "I looked up {S} and found that one occupation they had was", "occupation"),
 ],
 "people/field": [
  ("B1", "late", False, "One of the fields {S} worked in was", "fields worked"),
  ("B1", "late", False, "The fields in which {S} worked included", "fields worked"),
  ("B2", "late", True, Q.format("What was one of the fields {S} worked in?"), "fields worked"),
  ("B2", "late", True, Q.format("In which fields did {S} work? Name one."), "fields work"),
  ("B3", "early", False, "{S} worked in fields including", "fields worked"),
  ("B3", "early", False, "{S}'s fields of work included", "fields work"),
  ("H1", "early", False, "{S} worked in the field of", "field worked"),
  ("H1", "early", False, "{S} was active in fields such as", "fields active"),
  ("H2", "late", True, Q.format("Name one field that {S} worked in."), "field worked"),
  ("H2", "late", True, Q.format("Name a field in which {S} was active."), "field active"),
  ("H3", "early", False, "I looked up {S} and found that one of the fields they worked in was", "fields worked"),
  ("H3", "early", False, "I looked up {S} and found that they worked in the field of", "field worked"),
 ],
 "people/educated_at": [
  ("B1", "late", False, "One of the institutions attended by {S} was", "institutions attended"),
  ("B1", "late", False, "One of the institutions where {S} studied was", "institutions studied"),
  ("B2", "late", True, Q.format("Where was {S} educated? Name one institution."), "educated institution"),
  ("B2", "late", True, Q.format("What was one institution that {S} attended?"), "institution attended"),
  ("B3", "early", False, "{S} was educated at", "educated"),
  ("B3", "early", False, "{S} attended institutions including", "institutions attended"),
  ("H1", "early", False, "{S} was a student at", "student"),
  ("H1", "early", False, "One of the institutions {S} attended was", "institutions attended"),
  ("H3", "early", False, "I looked up {S} and found that one institution they attended was", "institution attended"),
  ("H3", "early", False, "I looked up {S} and found that they had been a student at", "student"),
 ],
 "people/award": [
  ("B1", "late", False, "One of the awards received by {S} was", "awards received"),
  ("B1", "late", False, "The awards received by {S} included", "awards received"),
  ("B2", "late", True, Q.format("What was one of the awards received by {S}?"), "awards received"),
  ("B2", "late", True, Q.format("Which awards did {S} receive? Name one."), "awards receive"),
  ("B3", "early", False, "{S} received awards including", "awards received"),
  ("B3", "early", False, "{S}'s awards included", "awards"),
  ("H1", "early", False, "Among the awards {S} received was", "awards received"),
  ("H1", "early", False, "{S} was a recipient of", "recipient"),
 ],
 "people/notable_work": [
  ("B2", "late", True, Q.format("What was one of the notable works by {S}?"), "notable works"),
  ("B2", "late", True, Q.format("What is one notable work by {S}?"), "notable work"),
  ("B3", "early", False, "{S}'s notable works included", "notable works"),
  ("B3", "early", False, "{S} created notable works including", "notable works created"),
 ],
 "people/language": [
  ("B1", "late", False, "One of the languages spoken or written by {S} was", "languages spoken written"),
  ("B1", "late", False, "The languages that {S} spoke or wrote included", "languages spoke wrote"),
  ("B1", "late", False, "One of the languages spoken, written or signed by {S} was", "languages spoken written signed"),
  ("B2", "late", True, Q.format("What was one of the languages {S} spoke or wrote?"), "languages spoke wrote"),
  ("B2", "late", True, Q.format("Which languages did {S} speak or write? Name one."), "languages speak write"),
  ("B3", "early", False, "{S} spoke or wrote languages including", "languages spoke wrote"),
  ("B3", "early", False, "{S}'s languages included", "languages"),
  ("H1", "early", False, "{S} spoke or wrote in", "spoke wrote"),
  ("H1", "early", False, "One of the languages {S} spoke or wrote was", "languages spoke wrote"),
  ("H2", "late", True, Q.format("Name one language that {S} spoke or wrote."), "language spoke wrote"),
  ("H2", "late", True, Q.format("Name a language spoken or written by {S}."), "language spoken written"),
  ("H3", "early", False, "I looked up {S} and found that one of the languages they spoke or wrote was", "languages spoke wrote"),
  ("H3", "early", False, "I looked up {S} and found that they spoke or wrote in", "spoke wrote"),
 ],
}

TIER = {"B": ("build", "build"), "H": ("heldout", "heldout"), "S": ("stress", "heldout")}
cands, merged, seen = [], [], set()
for r in v2["relations"]:
    name = f"{r['domain']}/{r['relation']}"
    meta = {k: v for k, v in r.items() if k != "templates"}
    kept = [t for t in r["templates"] if adm["templates"][t["id"]]["pass"]]
    failed = {t["id"].split("/")[-1] for t in r["templates"] if not adm["templates"][t["id"]]["pass"]}
    new, count = [], {}
    for slot, pos, question, text, words in C.get(name, []):
        assert slot in failed, f"{name}/{slot} did not fail in v2; only failed slots may be replaced"
        assert text.count("{S}") == 1 and text not in seen and all(text != t["text"] for t in r["templates"]), text
        assert question == text.startswith("Question:")
        seen.add(text)
        count[slot] = count.get(slot, 0) + 1
        tier, split = TIER[slot[0]]
        new.append({"id": f"{name}/{slot}.v3{'abc'[count[slot] - 1]}", "replaces": f"{name}/{slot}", "tier": tier,
                    "split": split, "subject_position": pos, "question": question, "text": text,
                    "relation_words": words, "valid_answers": "any annotated value of the relation for the entity"})
    cands.append({**meta, "kept_v2": [t["id"] for t in kept], "failed_v2_slots": sorted(failed),
                  "slots_without_candidate": sorted(failed - set(count)), "templates": new})
    merged.append({**meta, "templates": kept + new})

status = ("DRAFT v3 candidates, model-free, NOT reviewed, not frozen. Replacements for v2 templates that failed "
          "review; v2 passes are kept unchanged.")
(here / "templates_v3_candidates.json").write_text(json.dumps(
    {"status": status, "design": v2["design"], "relations": cands}, indent=1, ensure_ascii=False) + "\n")
(here / "templates_v3_merged.json").write_text(json.dumps(
    {"status": status + " Merged view: v2 passes plus ALL unreviewed candidates.", "design": v2["design"],
     "relations": merged}, indent=1, ensure_ascii=False) + "\n")
n = sum(len(r["templates"]) for r in cands)
print(n, "candidates;", sum(len(r["kept_v2"]) for r in cands), "v2 templates kept")
for r in cands:
    if r["slots_without_candidate"]:
        print("  no candidate:", r["domain"] + "/" + r["relation"], r["slots_without_candidate"])
