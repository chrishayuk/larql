#!/usr/bin/env python3
"""GW-SG-CONSTRUCT-2 rung 0: annotation-only inventory of candidate ontologies.

Counts, from a GeoNames snapshot and the container tokenizer alone, how many
entities each candidate domain would supply under single-valued rules and a
source-pinned, alias-aware first-token scoring rule. It runs no model and
reads no model output. It is a comparison for review: it selects nothing.
See docs/gw-sg-construct-2-rung0.md.
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

SCHEMA = "larql.gwsgconstruct2.ontology.v1"
# GeoNames `cities5000.txt` columns.
NAME, ASCII, FEATURE_CODE, COUNTRY, ADMIN1, POPULATION = 1, 2, 7, 8, 10, 14
SEAT_CODES = ("PPLA", "PPLC")
CITY_POPULATION_FLOOR = 100_000
PER_COUNTRY_CAP = 10
CAP_SEED = "larql-gwsgconstruct2-country-cap-v1"
# First words that also begin ordinary prose. An answer starting with one
# would let "The capital is ..." score as a correct first token.
FUNCTION_WORDS = frozenset(
    "the a an la le les el los las al il lo i de del da do dos das di du".split())
TEMPLATES = {
    "region": {
        "seat": "The capital of {subject} is",
        "country": "{subject} is a region of the country of",
    },
    "city": {
        "country": "The city of {subject} is in the country of",
        "region": "The city of {subject} is in the region of",
    },
}


def file_sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def load(directory: Path):
    countries = {}
    for line in (directory / "countryInfo.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            cols = line.split("\t")
            countries[cols[0]] = {"name": cols[4], "continent": cols[8]}
    regions = {}
    for line in (directory / "admin1CodesASCII.txt").read_text(encoding="utf-8").splitlines():
        code, name, ascii_name, _ = line.split("\t")
        regions[code] = {"name": name, "ascii": ascii_name, "country": code.split(".")[0]}
    cities = []
    for line in (directory / "cities5000.txt").read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        cities.append({"name": cols[NAME], "ascii": cols[ASCII], "code": cols[FEATURE_CODE],
                       "country": cols[COUNTRY], "admin1": cols[ADMIN1],
                       "population": int(cols[POPULATION] or 0)})
    return countries, regions, cities


def aliases(entry: dict) -> list[str]:
    """The source's two spellings of a name, in a fixed order, without repeats."""
    return list(dict.fromkeys([entry["name"], entry["ascii"]]))


def first_word(name: str) -> str:
    return name.split()[0].casefold() if name.split() else ""


class Scorer:
    """The proposed scoring contract, applied to annotations only."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def first_tokens(self, prompt: str, names: list[str]) -> list[int] | None:
        """One accepted first token per alias, or None if a boundary retokenizes."""
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True).ids
        accepted = []
        for name in names:
            ids = self.tokenizer.encode(prompt + " " + name, add_special_tokens=True).ids
            if ids[: len(prompt_ids)] != prompt_ids or len(ids) == len(prompt_ids):
                return None
            accepted.append(ids[len(prompt_ids)])
        return sorted(set(accepted))


def region_inventory(countries, regions, cities, scorer: Scorer) -> dict:
    seats = collections.defaultdict(list)
    for city in cities:
        if city["code"] in SEAT_CODES:
            seats[f"{city['country']}.{city['admin1']}"].append(city)
    name_counts = collections.Counter(r["ascii"].casefold() for r in regions.values())
    country_names = {c["name"].casefold() for c in countries.values()}

    funnel, eligible = collections.Counter(), []
    for code, region in sorted(regions.items()):
        funnel["admin1_units"] += 1
        reasons = []
        country = countries.get(region["country"])
        if country is None:
            reasons.append("country_not_in_source")
        found = seats.get(code, [])
        if len(found) != 1:
            reasons.append("seat_not_single_valued")
        if name_counts[region["ascii"].casefold()] > 1:
            reasons.append("region_name_not_unique")
        if region["ascii"].casefold() in country_names:
            reasons.append("region_name_is_a_country_name")
        if not reasons:
            seat = found[0]
            a, b = region["ascii"].casefold(), seat["ascii"].casefold()
            if a in b or b in a:
                reasons.append("seat_shares_the_region_name")
            if first_word(seat["ascii"]) in FUNCTION_WORDS \
                    or first_word(country["name"]) in FUNCTION_WORDS:
                reasons.append("answer_begins_with_a_function_word")
        if not reasons:
            templates = TEMPLATES["region"]
            seat_tokens = scorer.first_tokens(
                templates["seat"].format(subject=region["ascii"]), aliases(seat))
            country_tokens = scorer.first_tokens(
                templates["country"].format(subject=region["ascii"]), [country["name"]])
            if seat_tokens is None or country_tokens is None:
                reasons.append("prompt_answer_boundary_retokenized")
            elif set(seat_tokens) & set(country_tokens):
                reasons.append("relations_share_a_first_token")
        for reason in reasons:
            funnel[reason] += 1
        if not reasons:
            eligible.append({
                "code": code, "region": region["ascii"], "country_code": region["country"],
                "country": country["name"], "continent": country["continent"],
                "seat": seat["ascii"], "seat_aliases": aliases(seat),
                "seat_population": seat["population"],
                "seat_first_tokens": seat_tokens, "country_first_tokens": country_tokens,
            })
    funnel["eligible"] = len(eligible)
    return {"funnel": dict(funnel), "eligible": eligible}


def cap_per_country(eligible: list[dict], cap: int = PER_COUNTRY_CAP) -> list[dict]:
    """At most `cap` entities per country, chosen by a fixed hash order."""
    key = lambda e: hashlib.sha256(json.dumps([CAP_SEED, e["code"]]).encode()).hexdigest()
    by_country = collections.defaultdict(list)
    for entry in eligible:
        by_country[entry["country_code"]].append(entry)
    kept = []
    for entries in by_country.values():
        kept.extend(sorted(entries, key=key)[:cap])
    return sorted(kept, key=lambda e: e["code"])


def diversity(entries: list[dict], answer_tokens: str) -> dict:
    by_country = collections.Counter(e["country_code"] for e in entries)
    by_continent = collections.Counter(e["continent"] for e in entries)
    token_use = collections.Counter(t for e in entries for t in e[answer_tokens])
    shared = sum(any(token_use[t] > 1 for t in e[answer_tokens]) for e in entries)
    total = len(entries)
    return {
        "entities": total,
        "countries": len(by_country),
        "largest_country_share": max(by_country.values()) / total if total else 0.0,
        "top_countries": by_country.most_common(8),
        "by_continent": dict(sorted(by_continent.items())),
        "answers_whose_first_token_is_shared": shared,
        "share_with_a_shared_first_token": shared / total if total else 0.0,
        "answers_with_two_accepted_first_tokens": sum(len(e[answer_tokens]) > 1 for e in entries),
    }


def city_inventory(countries, regions, cities) -> dict:
    """Cities as entities, with country and admin-1 region as relations. Counts only."""
    big = [c for c in cities if c["population"] >= CITY_POPULATION_FLOOR]
    names = collections.Counter(c["ascii"].casefold() for c in big)
    unique = [c for c in big if names[c["ascii"].casefold()] == 1]
    with_region = [c for c in unique if f"{c['country']}.{c['admin1']}" in regions
                   and c["country"] in countries]
    by_country = collections.Counter(c["country"] for c in with_region)
    region_answers = collections.Counter(f"{c['country']}.{c['admin1']}" for c in with_region)
    return {
        "population_floor": CITY_POPULATION_FLOOR,
        "cities_at_or_above_floor": len(big),
        "with_a_globally_unique_name": len(unique),
        "with_country_and_region_in_source": len(with_region),
        "countries": len(by_country),
        "largest_country_share": max(by_country.values()) / len(with_region),
        "top_countries": by_country.most_common(8),
        "distinct_region_answers": len(region_answers),
        "distinct_country_answers": len(by_country),
    }


def build(directory: Path, tokenizer_path: Path) -> dict:
    from tokenizers import Tokenizer

    countries, regions, cities = load(directory)
    scorer = Scorer(Tokenizer.from_file(str(tokenizer_path)))
    region = region_inventory(countries, regions, cities, scorer)
    capped = cap_per_country(region["eligible"])
    prominent = [e for e in capped if e["seat_population"] >= CITY_POPULATION_FLOOR]
    return {
        "schema": SCHEMA,
        "status": "annotation_only_comparison",
        "model_execution": {"prompts_executed": 0, "outcomes_read": 0},
        "source": {name: file_sha(directory / name) for name in
                   ("admin1CodesASCII.txt", "countryInfo.txt", "cities5000.txt")},
        "tokenizer_sha256": file_sha(tokenizer_path),
        "rules": {"seat_feature_codes": list(SEAT_CODES),
                  "function_words": sorted(FUNCTION_WORDS),
                  "per_country_cap": PER_COUNTRY_CAP, "cap_seed": CAP_SEED,
                  "templates": TEMPLATES},
        "regions": {
            "funnel": region["funnel"],
            "all_eligible": diversity(region["eligible"], "seat_first_tokens"),
            "capped_per_country": diversity(capped, "seat_first_tokens"),
            "capped_and_seat_population_at_floor": diversity(prominent, "seat_first_tokens"),
            "country_answer_first_tokens_capped": diversity(capped, "country_first_tokens"),
        },
        "cities": city_inventory(countries, regions, cities),
        "capped_region_entities": capped,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: GEONAMES_DIR TOKENIZER OUTPUT", file=sys.stderr)
        return 2
    result = build(Path(argv[0]), Path(argv[1]))
    with open(argv[2], "x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result["regions"].items() if k == "funnel"}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
