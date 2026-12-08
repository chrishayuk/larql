#!/usr/bin/env python3
"""GRAPH-ADDR-0 G14: sentence-level templates, v2. Model-free. Writes templates_v2.json.

Each template is a complete sentence or question with one {S} slot. Tiers: build, heldout (natural),
stress (optional, lexically distinct, only where a natural form exists).
Tuple: (tier, declared subject position, text, relation-bearing words).
"""
import json
from pathlib import Path

ANY = "any annotated value of the relation for the entity"

def rel(domain, name, stratum, multi, definition, rows, note=""):
    out = []
    counts = {}
    for tier, pos, text, words in rows:
        counts[tier] = counts.get(tier, 0) + 1
        tid = f"{domain}/{name}/{tier[0].upper()}{counts[tier]}"
        out.append({"id": tid, "tier": tier, "split": "build" if tier == "build" else "heldout",
                    "subject_position": pos, "question": text.startswith("Question:"),
                    "text": text, "relation_words": words, "valid_answers": ANY})
    return {"domain": domain, "relation": name, "stratum": stratum, "multi_valued": multi,
            "definition": definition, "note": note, "templates": out}

C, P = "countries", "people"
R = [
 rel(C, "currency", "primary_shared_object", False, "the currency used by the country", [
  ("build", "late", "The currency of {S} is", "currency"),
  ("build", "late", "Question: What is the currency of {S}? Answer:", "currency"),
  ("build", "early", "{S} is a country. Its currency is", "currency"),
  ("heldout", "early", "{S}'s currency is", "currency"),
  ("heldout", "late", "Question: Which currency is used in {S}? Answer:", "currency used"),
  ("heldout", "early", "I looked up {S} and found that its currency is", "currency"),
  ("stress", "late", "The money used in {S} is called the", "money used"),
 ], note="A few countries have more than one annotated currency; any is valid. Answers contain the country name for 50 of 128 countries."),
 rel(C, "official_language", "primary_shared_object", True, "a language designated as official by the country", [
  ("build", "late", "An official language of {S} is", "official language"),
  ("build", "late", "Question: What is an official language of {S}? Answer:", "official language"),
  ("build", "early", "{S} is a country. An official language there is", "official language"),
  ("heldout", "early", "In {S}, an official language is", "official language"),
  ("heldout", "late", "Question: Name an official language of {S}. Answer:", "official language"),
  ("heldout", "early", "I looked up {S} and found that one of its official languages is", "official languages"),
 ]),
 rel(C, "government_form", "primary_shared_object", False, "the country's basic form of government (e.g. republic, constitutional monarchy)", [
  ("build", "late", "The form of government of {S} is", "form of government"),
  ("build", "late", "Question: What form of government does {S} have? Answer:", "form of government"),
  ("build", "early", "{S} is a country. Its form of government is", "form of government"),
  ("heldout", "early", "{S}'s form of government is", "form of government"),
  ("heldout", "late", "Question: What is the form of government in {S}? Answer:", "form of government"),
  ("heldout", "early", "I looked up {S} and found that its form of government is", "form of government"),
  ("stress", "early", "Politically, {S} is governed as a", "governed as"),
 ]),
 rel(C, "time_zone", "primary_shared_object", True, "a time zone the country is located in", [
  ("build", "late", "A time zone used in {S} is", "time zone"),
  ("build", "late", "Question: What time zone is {S} in? Answer:", "time zone"),
  ("build", "early", "{S} is a country. A time zone used there is", "time zone"),
  ("heldout", "early", "In {S}, a time zone in use is", "time zone"),
  ("heldout", "late", "Question: Name a time zone used in {S}. Answer:", "time zone"),
  ("heldout", "early", "I looked up {S} and found that a time zone used there is", "time zone"),
 ], note="One standard name; the sentence varies, not the noun."),
 rel(C, "lowest_point", "primary_shared_object", False, "the lowest physical point within the country (a named place or body of water)", [
  ("build", "late", "The lowest point of {S} is", "lowest point"),
  ("build", "late", "Question: What is the lowest point of {S}? Answer:", "lowest point"),
  ("build", "early", "{S} is a country. Its lowest point is", "lowest point"),
  ("heldout", "early", "{S}'s lowest point is", "lowest point"),
  ("heldout", "late", "Question: Where is the lowest point in {S}? Answer:", "lowest point"),
  ("heldout", "early", "I looked up {S} and found that its lowest point is", "lowest point"),
 ], note="One standard name; the sentence varies, not the noun."),
 rel(C, "plug_type", "primary_shared_object_RULE_NOT_MET", True, "a type of electrical plug used in the country", [
  ("build", "late", "A plug type used in {S} is", "plug type"),
  ("build", "late", "Question: What plug type is used in {S}? Answer:", "plug type"),
  ("build", "early", "{S} is a country. A plug type used there is", "plug type"),
  ("heldout", "early", "In {S}, a plug type in use is", "plug type"),
  ("heldout", "late", "Question: Name a plug type used in {S}. Answer:", "plug type"),
  ("heldout", "early", "I looked up {S} and found that a plug type used there is", "plug type"),
  ("stress", "late", "Electrical sockets in {S} accept plugs of", "electrical sockets plugs"),
 ], note="FLAG: fails the shared-object rule as written (every plug type is shared; no country has an unshared one). Kept so the owner can decide; not counted as primary until then."),
 rel(C, "capital", "single_object", False, "the country's capital (seat of government)", [
  ("build", "late", "The capital of {S} is", "capital"),
  ("build", "late", "Question: What is the capital of {S}? Answer:", "capital"),
  ("build", "early", "{S} is a country. Its capital is", "capital"),
  ("heldout", "early", "{S}'s capital is", "capital"),
  ("heldout", "late", "Question: Which city is the capital of {S}? Answer:", "capital city"),
  ("heldout", "early", "I looked up {S} and found that its capital is", "capital"),
  ("stress", "late", "The seat of government of {S} is", "seat of government"),
 ]),
 rel(C, "calling_code", "single_object", False, "the country's international telephone calling code", [
  ("build", "late", "The calling code of {S} is", "calling code"),
  ("build", "late", "Question: What is the calling code of {S}? Answer:", "calling code"),
  ("build", "early", "{S} is a country. Its calling code is", "calling code"),
  ("heldout", "early", "{S}'s calling code is", "calling code"),
  ("heldout", "late", "Question: Which calling code do you dial to phone {S}? Answer:", "calling code dial phone"),
  ("heldout", "early", "I looked up {S} and found that its calling code is", "calling code"),
  ("stress", "late", "To phone {S} from abroad, you first dial", "phone abroad dial"),
 ], note="One standard name; the sentence varies, not the noun."),
 rel(C, "internet_domain", "single_object", False, "the country's top-level internet domain", [
  ("build", "late", "The top-level internet domain of {S} is", "top-level internet domain"),
  ("build", "late", "Question: What is the top-level internet domain of {S}? Answer:", "top-level internet domain"),
  ("build", "early", "{S} is a country. Its top-level internet domain is", "top-level internet domain"),
  ("heldout", "early", "{S}'s top-level internet domain is", "top-level internet domain"),
  ("heldout", "late", "Question: Which top-level internet domain belongs to {S}? Answer:", "top-level internet domain"),
  ("heldout", "early", "I looked up {S} and found that its top-level internet domain is", "top-level internet domain"),
  ("stress", "late", "Web addresses registered in {S} usually end in", "web addresses end"),
 ]),
 rel(C, "highest_point", "single_object", False, "the highest physical point within the country (usually a named mountain)", [
  ("build", "late", "The highest point of {S} is", "highest point"),
  ("build", "late", "Question: What is the highest point of {S}? Answer:", "highest point"),
  ("build", "early", "{S} is a country. Its highest point is", "highest point"),
  ("heldout", "early", "{S}'s highest point is", "highest point"),
  ("heldout", "late", "Question: Where is the highest point in {S}? Answer:", "highest point"),
  ("heldout", "early", "I looked up {S} and found that its highest point is", "highest point"),
 ]),
 rel(C, "continent", "dependent_diagnostic", False, "the continent the country is on", [
  ("build", "late", "The continent where {S} is located is", "continent located"),
  ("build", "late", "Question: On which continent is {S}? Answer:", "continent"),
  ("build", "early", "{S} is a country. Its continent is", "continent"),
  ("heldout", "early", "{S}'s continent is", "continent"),
  ("heldout", "late", "Question: Which continent is {S} part of? Answer:", "continent part"),
  ("heldout", "early", "I looked up {S} and found that its continent is", "continent"),
  ("stress", "early", "{S} lies on the landmass of", "lies landmass"),
 ]),
 rel(P, "occupation", "people_core", True, "an occupation of the person", [
  ("build", "late", "An occupation of {S} was", "occupation"),
  ("build", "late", "Question: What was an occupation of {S}? Answer:", "occupation"),
  ("build", "early", "{S} was a historical figure. One of their occupations was", "occupations"),
  ("heldout", "early", "One of {S}'s occupations was", "occupations"),
  ("heldout", "late", "Question: Name one occupation of {S}. Answer:", "occupation"),
  ("heldout", "early", "I looked up {S} and found that one of their occupations was", "occupations"),
  ("stress", "early", "{S} worked as a", "worked as"),
 ], note="'worked as a' forces the article 'a'; values starting with a vowel need 'an'. It is stress-tier for that reason."),
 rel(P, "field", "people_core", True, "the person's field of work or specialisation", [
  ("build", "late", "A field of work of {S} was", "field of work"),
  ("build", "late", "Question: What was a field of work of {S}? Answer:", "field of work"),
  ("build", "early", "{S} was a historical figure. One of their fields of work was", "fields of work"),
  ("heldout", "early", "One of {S}'s fields of work was", "fields of work"),
  ("heldout", "late", "Question: Name one field of work of {S}. Answer:", "field of work"),
  ("heldout", "early", "I looked up {S} and found that one of their fields of work was", "fields of work"),
  ("stress", "early", "{S} specialised in", "specialised"),
 ]),
 rel(P, "educated_at", "people_core", True, "an educational institution the person attended", [
  ("build", "late", "An institution where {S} was educated was", "institution educated"),
  ("build", "late", "Question: What was an institution where {S} was educated? Answer:", "institution educated"),
  ("build", "early", "{S} was a historical figure. One institution where they were educated was", "institution educated"),
  ("heldout", "early", "One of {S}'s places of education was", "places of education"),
  ("heldout", "late", "Question: Name one institution where {S} was educated. Answer:", "institution educated"),
  ("heldout", "early", "I looked up {S} and found that one institution where they were educated was", "institution educated"),
  ("stress", "early", "{S} studied at", "studied at"),
 ]),
 rel(P, "award", "people_core", True, "an award the person received", [
  ("build", "late", "An award received by {S} was", "award received"),
  ("build", "late", "Question: What was an award received by {S}? Answer:", "award received"),
  ("build", "early", "{S} was a historical figure. One award they received was", "award received"),
  ("heldout", "early", "One of {S}'s awards was", "awards"),
  ("heldout", "late", "Question: Name one award received by {S}. Answer:", "award received"),
  ("heldout", "early", "I looked up {S} and found that one award they received was", "award received"),
  ("stress", "early", "{S} was honoured with the", "honoured with"),
 ]),
 rel(P, "notable_work", "people_core", True, "a notable work created by the person", [
  ("build", "late", "A notable work by {S} was", "notable work"),
  ("build", "late", "Question: What was a notable work by {S}? Answer:", "notable work"),
  ("build", "early", "{S} was a historical figure. One of their notable works was", "notable works"),
  ("heldout", "early", "One of {S}'s notable works was", "notable works"),
  ("heldout", "late", "Question: Name one notable work by {S}. Answer:", "notable work"),
  ("heldout", "early", "I looked up {S} and found that one of their notable works was", "notable works"),
  ("stress", "early", "{S} is best remembered for creating", "remembered creating"),
 ]),
 rel(P, "language", "people_core", True, "a language the person spoke, wrote or signed", [
  ("build", "late", "A language used by {S} was", "language used"),
  ("build", "late", "Question: What was a language used by {S}? Answer:", "language used"),
  ("build", "early", "{S} was a historical figure. One language they used was", "language used"),
  ("heldout", "early", "One of {S}'s languages was", "languages"),
  ("heldout", "late", "Question: Name one language used by {S}. Answer:", "language used"),
  ("heldout", "early", "I looked up {S} and found that one language they used was", "language used"),
  ("stress", "early", "{S} spoke and wrote in", "spoke wrote"),
 ]),
]
doc = {
 "status": "DRAFT v2, model-free, not validated, not frozen. Replaces the two-token noun-phrase design of templates/templates.json.",
 "design": {
  "unit": "a complete sentence or question with one {S} slot; no {R} slot",
  "splits": "build templates construct references; heldout templates are natural sentence-level paraphrases; stress is an optional secondary tier",
  "shapes": {"build": ["statement, subject late", "question (Question: ... Answer:), subject late", "two-sentence statement, subject early"],
             "heldout": ["possessive or locative statement, subject early", "question with a different interrogative, subject late", "reported statement, subject early"]},
  "multi_valued": "indefinite forms ('An ... of {S}', 'one of', 'Name one ...'); any annotated value is a valid answer",
  "tense": "present for countries; past for people (all deceased)",
  "scoring": "address decoding never scores the answer. Answer accuracy, if measured, uses full-string or likelihood scoring over every annotated value.",
 },
 "relations": R,
}
Path(__file__).with_name("templates_v2.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
print(len(R), "relations,", sum(len(r["templates"]) for r in R), "templates")
