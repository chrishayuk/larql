# GRAPH-ADDR-0 GQ3 admission sentences — review rules, fixed before any review exists

Written 2026-11-21, model-free, before any reviewer saw `admission_review_sheet.json` and before any model
saw an admission sentence.

## Purpose

An entity reference for the GQ3 pilot is built from prompts that contain the country and **none** of the
evaluated relations (currency, official language, form of government, time zone, lowest point, capital,
calling code, internet domain, highest point) nor continent or plug type. Two kinds of sentence:

- **carrier:** mentions the country and asks for or states no fact about it;
- **admission relation:** asks for a value of an admission-only relation (borders, driving side, national
  anthem).

The same sentences, in the same number, are used for every one of the 24 pilot countries.

## What a reviewer rates

For an **admission relation** sentence, exactly as in `../templates-v2/REVIEW-rules-v2.md`: `meaning`
(`same` | `narrower` | `broader` | `different`), `naturalness` (`natural` | `acceptable` | `awkward`),
`any_value_ok` (`yes` | `no`, multi-valued only; else `n/a`), `note`.

For a **carrier** sentence:
- `naturalness`: `natural` | `acceptable` | `awkward`;
- `asks_fact`: does the sentence ask for, state or presuppose any fact about the country itself? `yes` | `no`;
- `cues_topic`: does the wording bring to mind any of these topics: money or currency; language; government
  or politics; time or time zones; geography, elevation, mountains or coasts; capital or cities; telephones;
  the internet; continents; electricity or plugs? `none`, or the topic(s);
- `note`.

Two reviewers, independent, fresh contexts. They are language models; the owner's reading is final.

## Admission rule (strict)

- **Admission relation sentence:** the unchanged v2 rule. Both rate `meaning` = `same`; neither rates
  `awkward` and at least one rates `natural`; for a multi-valued relation both rate `any_value_ok` = `yes`.
- **Carrier sentence:** neither rates `awkward` and at least one rates `natural`; both rate `asks_fact` =
  `no`; both rate `cues_topic` = `none`.
- A missing or malformed rating fails. A failing sentence is dropped, not reworded on the author's judgement.

## Use

- The reference construction for the pilot uses only admitted sentences, the same set for all 24 countries.
- An admission relation is used only if it applies to every pilot country. Otherwise it is left out for all
  of them; it is never used for some countries and not others.
- `admit_admission.py` applies exactly these rules to `admission_review_A.json` and `admission_review_B.json`.

## Review file format

```json
{"reviewer": "A", "items": {"adm-001": {"meaning": "same", "naturalness": "natural", "any_value_ok": "n/a", "note": ""},
                             "adm-002": {"naturalness": "natural", "asks_fact": "no", "cues_topic": "none", "note": ""}}}
```
