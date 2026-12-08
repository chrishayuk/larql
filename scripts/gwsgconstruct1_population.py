#!/usr/bin/env python3
"""GW-SG-CONSTRUCT-1 confirmation-population feasibility: annotations only.

Asks one question: are there at least 30 country subjects, independent of
GW-V2 and therefore of GW-SG-BRIDGE-1B's held-out rows, that support both the
capital and the language relation under the existing single-valued rules?

It reads the pinned country source, the container tokenizer and the committed
populations of earlier experiments. It runs no model, captures no carrier and
reads no outcome. See docs/gw-sg-construct-1-population.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gwv2_population import (  # noqa: E402
    OLD_NAME_OVERRIDES, SOURCE_COMMIT, SOURCE_SHA256, SOURCE_URL, TEMPLATES, TOKENIZER_SHA256,
    PopulationError, aliases, canonical_bytes, old_subject_ids, read_jsonl, sha256, tokenize,
)

SCHEMA = "larql.gwsgconstruct1.population-feasibility.v1"
SPLIT_SEED = "larql-gwsgconstruct1-confirmation-split-v1"
RELATIONS = ("capital", "language")
FAMILIES = ("canonical", "question")
REQUIRED = 30
PER_SPLIT = 15
BRIDGE_1B_SPLITS = ("validation", "test")

# The semantic-graph (SG) line's country sets. They live in another
# repository (chrishayuk/chris-experiments, semantic_graph/), so they are
# recorded here by name with the file they were read from. The countries the
# mechanism was discovered and replicated on are excluded from confirmation;
# the three dropped at SG's precheck, before any causal measurement, are not.
SG_AUTHORITY = {
    "file": "semantic_graph/results/sg_rep2_entity_precheck.json",
    "sha256": "sha256:022261838b6763baeea661966af96d6f879b74bf7b697df8e7b2c2771b0e4fc2",
}
SG_SETS = {
    # the eight countries the causal arc was discovered on
    "arc": ("Austria", "Denmark", "France", "Germany", "Italy", "Japan", "Norway", "Vietnam"),
    # the disjoint countries the arc was replicated on (SG-REP-2, REP-3C)
    "replication": ("Finland", "Greece", "Russia", "Sweden", "Thailand", "Turkey"),
    # drawn for the replication and dropped at its entity precheck
    "precheck_only": ("Poland", "Portugal", "Spain"),
}

# Exclusion reasons, in the order they are recorded.
NOT_SOVEREIGN = "not_an_independent_un_member"
IN_GWV2 = "gwv2_subject"
IN_BRIDGE_1B = "bridge_1b_held_out_subject"
CAPITAL_COUNT = "capital_not_single_valued"
LANGUAGE_COUNT = "language_not_single_valued"
TOKENIZER = "prompt_target_boundary_retokenized"
SAME_FIRST_TOKEN = "capital_and_language_share_a_first_token"
SG_EXCLUDED = {"arc": "sg_causal_arc_country", "replication": "sg_replication_country"}


def answers(country: dict) -> dict[str, str]:
    return {"capital": country["capital"][0],
            "language": next(iter(country["languages"].values()))}


def annotate(country: dict, tokenizer) -> dict:
    """Prompts and answers for the four cells; raises if a boundary retokenizes."""
    subject, cells = country["name"]["common"], {}
    for relation, target in answers(country).items():
        for family in FAMILIES:
            prompt = TEMPLATES[relation][family].format(subject=subject)
            prompt_ids, continuation = tokenize(tokenizer, prompt, target)
            cells[f"{relation}-{family}"] = {
                "prompt": prompt, "token_ids": prompt_ids, "target": target,
                "target_token_ids": [continuation[0]],
                "target_continuation_token_ids": continuation,
            }
    return cells


def assess(country: dict, tokenizer, gwv2: dict[str, str],
           sg_line: dict[str, str] | None = None) -> tuple[list[str], dict | None]:
    """Every exclusion reason that applies, and the annotations if none does."""
    reasons = []
    if not (country.get("independent") and country.get("unMember")):
        reasons.append(NOT_SOVEREIGN)
    if country["cca3"] in gwv2:
        reasons.append(IN_GWV2)
        if gwv2[country["cca3"]] in BRIDGE_1B_SPLITS:
            reasons.append(IN_BRIDGE_1B)
    tier = (sg_line or {}).get(country["cca3"])
    if tier in SG_EXCLUDED:
        reasons.append(SG_EXCLUDED[tier])
    single_capital = len(country.get("capital") or []) == 1
    single_language = len(country.get("languages") or {}) == 1
    if not single_capital:
        reasons.append(CAPITAL_COUNT)
    if not single_language:
        reasons.append(LANGUAGE_COUNT)
    cells = None
    if single_capital and single_language:
        try:
            cells = annotate(country, tokenizer)
        except PopulationError:
            reasons.append(TOKENIZER)
        else:
            firsts = {relation: {tuple(cells[f"{relation}-{f}"]["target_token_ids"])
                                 for f in FAMILIES} for relation in RELATIONS}
            if firsts["capital"] & firsts["language"]:
                reasons.append(SAME_FIRST_TOKEN)
    return reasons, (cells if not reasons else None)


def sg_membership(countries: list[dict]) -> dict[str, str]:
    """Country id -> which SG set names it; refuses a name that does not resolve."""
    by_alias: dict[str, set[str]] = {}
    valid = {country["cca3"] for country in countries}
    for country in countries:
        for name in aliases(country):
            by_alias.setdefault(name, set()).add(country["cca3"])
    resolved = {}
    for tier, names in SG_SETS.items():
        for name in names:
            matches = ({OLD_NAME_OVERRIDES[name]} if name in OLD_NAME_OVERRIDES
                       else by_alias.get(name.casefold(), set()))
            if len(matches) != 1 or not matches <= valid:
                raise PopulationError(f"SG country does not resolve uniquely: {name}")
            resolved[next(iter(matches))] = tier
    return resolved


def order(country_id: str) -> str:
    return hashlib.sha256(canonical_bytes([SPLIT_SEED, country_id])).hexdigest()


def build(source: Path, tokenizer_path: Path, gwv2_input: Path, gw0_input: Path,
          car1b_protocol: Path) -> dict:
    if sha256(source) != SOURCE_SHA256 or sha256(tokenizer_path) != TOKENIZER_SHA256:
        raise PopulationError("pinned country source or tokenizer changed")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    countries = json.loads(source.read_text(encoding="utf-8"))
    gwv2 = {row["subject_id"]: row["split"] for row in read_jsonl(gwv2_input)}
    gw0 = set(old_subject_ids(read_jsonl(gw0_input), countries).values())
    car1b = {row["subject_id"] for row in
             json.loads(car1b_protocol.read_text(encoding="utf-8"))["confirmation_rows"]}
    sg_line = sg_membership(countries)

    inventory, eligible = [], {}
    for country in sorted(countries, key=lambda c: c["cca3"]):
        reasons, cells = assess(country, tokenizer, gwv2, sg_line)
        entry = {
            "country_id": country["cca3"],
            "subject": country["name"]["common"],
            "eligible": not reasons,
            "exclusion_reasons": reasons,
            "prior_populations": {
                "gw0": country["cca3"] in gw0,
                "gwv2_split": gwv2.get(country["cca3"]),
                "gwcar1b": country["cca3"] in car1b,
                "sg_line": sg_line.get(country["cca3"]),
            },
        }
        inventory.append(entry)
        if cells is not None:
            eligible[country["cca3"]] = cells

    ranked = sorted(eligible, key=order)
    feasible = len(ranked) >= REQUIRED
    split, entity_donor = {}, {}
    if feasible:
        for index, country_id in enumerate(ranked):
            split[country_id] = ("validation" if index < PER_SPLIT
                                 else "test" if index < 2 * PER_SPLIT else "reserve")
        for name in ("validation", "test"):
            members = [c for c in ranked if split[c] == name]
            for index, country_id in enumerate(members):
                entity_donor[country_id] = members[(index + 1) % len(members)]
    reasons = {}
    for entry in inventory:
        for reason in entry["exclusion_reasons"]:
            reasons[reason] = reasons.get(reason, 0) + 1
    sovereign = [e for e in inventory if NOT_SOVEREIGN not in e["exclusion_reasons"]]
    outside = [e for e in sovereign if IN_GWV2 not in e["exclusion_reasons"]]
    manifest = {
        "schema": SCHEMA,
        "status": "annotation_only_feasibility",
        "model_execution": {"prompts_executed": 0, "carriers_captured": 0,
                            "interventions": 0, "outcomes_read": 0},
        "source": {"url": SOURCE_URL, "commit": SOURCE_COMMIT, "sha256": SOURCE_SHA256},
        "tokenizer_sha256": TOKENIZER_SHA256,
        "authorities": {
            "gwv2_input_sha256": sha256(gwv2_input),
            "gw0_input_sha256": sha256(gw0_input),
            "gwcar1b_protocol_sha256": sha256(car1b_protocol),
            "sg_line": {**SG_AUTHORITY, "sets": {k: list(v) for k, v in SG_SETS.items()}},
        },
        "rule": {
            "relations": list(RELATIONS),
            "prompt_families": list(FAMILIES),
            "templates": {r: {f: TEMPLATES[r][f] for f in FAMILIES} for r in RELATIONS},
            "eligibility": [
                "independent UN member in the pinned source",
                "not a GW-V2 subject in any split (which excludes every GW-SG-BRIDGE-1B "
                "held-out subject)",
                "exactly one source capital",
                "exactly one source language",
                "every prompt/answer boundary tokenizes without retokenizing the prompt",
                "the capital's and the language's first answer tokens differ",
                "not a country the SG causal arc was discovered on or replicated on "
                "(the three dropped at SG's precheck are retained)",
            ],
            "required_subjects": REQUIRED,
            "per_split": PER_SPLIT,
            "split_seed": SPLIT_SEED,
            "split_rule": "eligible subjects ranked by sha256 of [seed, country id]; first 15 "
                          "validation, next 15 test, the remainder reserve and not executed",
            "entity_donor_rule": "within a split, the next subject in rank order, cyclically; "
                                 "the same donor subject for every relation and template",
        },
        "counts": {
            "source_countries": len(inventory),
            "independent_un_members": len(sovereign),
            "of_which_gwv2_subjects": len(sovereign) - len(outside),
            "outside_gwv2": len(outside),
            "eligible": len(ranked),
            "eligible_also_in_gw0": sum(e["prior_populations"]["gw0"] for e in inventory
                                        if e["eligible"]),
            "eligible_also_in_gwcar1b": sum(e["prior_populations"]["gwcar1b"] for e in inventory
                                            if e["eligible"]),
            "eligible_also_in_sg_line": {
                tier: sum(e["prior_populations"]["sg_line"] == tier for e in inventory
                          if e["eligible"]) for tier in SG_SETS},
            "eligible_with_no_prior_population": sum(
                not (e["prior_populations"]["gw0"] or e["prior_populations"]["gwcar1b"]
                     or e["prior_populations"]["sg_line"]) for e in inventory if e["eligible"]),
            "exclusion_reason_counts": dict(sorted(reasons.items())),
        },
        # What the eligible count would be under other rules. Recorded so the
        # choice stays visible; none of these is applied.
        "eligible_under_other_rules": {
            "without_the_sg_exclusion": sum(
                not (set(e["exclusion_reasons"]) - set(SG_EXCLUDED.values()))
                for e in inventory),
            "also_excluding_sg_precheck_only": sum(
                e["prior_populations"]["sg_line"] is None for e in inventory if e["eligible"]),
            "also_excluding_gw0": sum(
                not e["prior_populations"]["gw0"] for e in inventory if e["eligible"]),
        },
        "feasible": feasible,
        "split": split,
        "entity_donor": entity_donor,
        "eligible_subjects": [{"country_id": c, "rank_key": order(c), "cells": eligible[c]}
                              for c in ranked],
        "inventory": inventory,
    }
    return manifest


def main(argv: list[str]) -> int:
    if len(argv) not in (6, 7) or argv[0] not in ("build", "check"):
        print("usage: build|check SOURCE TOKENIZER GWV2_INPUT GW0_INPUT GWCAR1B_PROTOCOL MANIFEST",
              file=sys.stderr)
        return 2
    manifest = build(*(Path(a) for a in argv[1:6]))
    text = json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    path = Path(argv[6])
    if argv[0] == "build":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    elif path.read_text(encoding="utf-8") != text:
        print("committed manifest is not what the builder writes", file=sys.stderr)
        return 1
    print(json.dumps({"feasible": manifest["feasible"], **manifest["counts"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
