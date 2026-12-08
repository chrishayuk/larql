#!/usr/bin/env python3
"""GW-BREADCRUMB-2: the confirmation inventory, from GeoNames admin2 alone.

Builds the second-level region inventory from a pinned GeoNames snapshot and
the container tokenizer. It runs no model and reads no model output. Every
exclusion is decided by rule from the source and the tokenizer, and every
excluded unit is kept in the record with all of its reasons.

    python3 -I scripts/gwbreadcrumb2_population.py GEONAMES_DIR TOKENIZER OUT

See docs/gw-breadcrumb-2-protocol.md ("Populations").
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA = "larql.gwbreadcrumb2.population.v1"
ROOT = Path(__file__).resolve().parent.parent
SOURCES = ("admin2Codes.txt", "admin1CodesASCII.txt", "countryInfo.txt")
TEMPLATE = "The country of {subject} is"
HEAD = [2, 818, 2891, 529]            # <bos> The country of
IS = 563                              # " is"
# Earlier populations whose regions have been put to the model. A name in
# any of them is not fresh.
PRIOR = ("bench/gw-sg-construct-2/population.json", "bench/gw-answer-path-1/pool.json")
# A plain Latin name: letters, with spaces, hyphens, apostrophes or periods
# inside it. No digits, brackets, commas or slashes.
PLAIN = re.compile(r"[A-Za-z](?:[A-Za-z .'\-]*[A-Za-z.])?")
# As GW-SG-CONSTRUCT-2's census: words that begin ordinary prose.
FUNCTION_WORDS = frozenset(
    "the a an la le les el los las al il lo i de del da do dos das di du "
    "as is it in on at to of for by this that there its one no so we he or and but if be"
    .split())


def file_sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def fold(name: str) -> str:
    return " ".join(name.casefold().split())


def words(name: str) -> list[str]:
    for separator in "-'’‘":
        name = name.replace(separator, " ")
    return fold(name).split()


def contains_phrase(name: str, phrase: str) -> bool:
    """`phrase` appears in `name` as whole words."""
    n, p = words(name), words(phrase)
    return bool(p) and any(n[i:i + len(p)] == p for i in range(len(n) - len(p) + 1))


def load(directory: Path):
    countries = {}
    for line in (directory / "countryInfo.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            cols = line.split("\t")
            countries[cols[0]] = {"name": cols[4], "continent": cols[8]}
    admin1 = {}
    for line in (directory / "admin1CodesASCII.txt").read_text(encoding="utf-8").splitlines():
        code, name, ascii_name, _ = line.split("\t")
        admin1[code] = {"name": name, "ascii": ascii_name}
    admin2 = []
    for line in (directory / "admin2Codes.txt").read_text(encoding="utf-8").splitlines():
        code, name, ascii_name, geonameid = line.split("\t")
        admin2.append({"code": code, "name": name, "ascii": ascii_name,
                       "geonameid": int(geonameid)})
    return countries, admin1, admin2


def prior_names(root: Path = ROOT) -> set[str]:
    names = set()
    for path in PRIOR:
        body = json.loads((root / path).read_text(encoding="utf-8"))
        for key in ("entities", "excluded", "excluded_under_final_templates"):
            for entry in body.get(key, []) or []:
                if isinstance(entry, dict) and entry.get("region"):
                    names.add(fold(entry["region"]))
    return names


class Tokens:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def prompt(self, subject: str) -> list[int]:
        return self.tokenizer.encode(TEMPLATE.format(subject=subject),
                                     add_special_tokens=True).ids

    def country(self, prompt_ids: list[int], prompt: str, name: str) -> int | None:
        """The country's first token after the prompt, or None if the boundary moves."""
        ids = self.tokenizer.encode(prompt + " " + name, add_special_tokens=True).ids
        if ids[: len(prompt_ids)] != prompt_ids or len(ids) == len(prompt_ids):
            return None
        return ids[len(prompt_ids)]

    def function_word_tokens(self, prompt: str) -> set[int]:
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True).ids
        out = set()
        for word in FUNCTION_WORDS:
            for form in (word, word.capitalize(), word.upper()):
                ids = self.tokenizer.encode(prompt + " " + form, add_special_tokens=True).ids
                if ids[: len(prompt_ids)] == prompt_ids and len(ids) == len(prompt_ids) + 1:
                    out.add(ids[-1])
        return out


def reasons_from_source(unit: dict, countries: dict, admin1: dict, context: dict) -> list[str]:
    """Every source-level exclusion that applies to one admin2 unit."""
    country_code, admin1_code = unit["code"].split(".")[:2]
    name = unit["ascii"]
    out = []
    if country_code not in countries:
        out.append("country_not_in_source")
    if f"{country_code}.{admin1_code}" not in admin1:
        out.append("parent_admin1_not_in_source")
    if not name or not PLAIN.fullmatch(name):
        out.append("name_not_plain_latin")
        if not name:
            return out
    f = fold(name)
    if f in context["country_names"]:
        out.append("name_is_a_country_name")
    elif any(contains_phrase(name, c) for c in context["country_names"]):
        out.append("name_contains_a_country_name")
    if f in context["admin1_names"]:
        out.append("name_is_a_first_level_name")
    if len(context["countries_by_name"][f]) > 1:
        out.append("name_shared_across_countries")
    if context["count_in_country"][(country_code, f)] > 1:
        out.append("name_duplicated_within_country")
    if f in context["prior"]:
        out.append("name_previously_run")
    return out


def build(directory: Path, tokenizer_path: Path, root: Path = ROOT) -> dict:
    from tokenizers import Tokenizer

    countries, admin1, admin2 = load(directory)
    tokens = Tokens(Tokenizer.from_file(str(tokenizer_path)))
    plain = [u for u in admin2 if u["ascii"] and PLAIN.fullmatch(u["ascii"])]
    context = {
        "country_names": {fold(c["name"]) for c in countries.values()},
        "admin1_names": {fold(a[k]) for a in admin1.values() for k in ("name", "ascii")},
        "countries_by_name": collections.defaultdict(set),
        "count_in_country": collections.Counter(),
        "prior": prior_names(root),
    }
    for u in plain:
        f, cc = fold(u["ascii"]), u["code"].split(".")[0]
        context["countries_by_name"][f].add(cc)
        context["count_in_country"][(cc, f)] += 1

    # The country's token depends only on the prompt's fixed ending, so one
    # representative prompt per country gives it; it is re-derived for every
    # region below and must agree.
    stop = tokens.function_word_tokens(TEMPLATE.format(subject="Paris"))
    entities, excluded, funnel = [], [], collections.Counter()
    for unit in sorted(admin2, key=lambda u: u["code"]):
        funnel["admin2_units"] += 1
        reasons = reasons_from_source(unit, countries, admin1, context)
        cc = unit["code"].split(".")[0]
        record = {"code": unit["code"], "geonameid": unit["geonameid"],
                  "region": unit["ascii"], "name": unit["name"], "country_code": cc}
        # The tokenizer checks run for every unit with a known country and a
        # name, so that every reason is recorded, not only the first.
        if cc in countries and unit["ascii"]:
            country = countries[cc]
            if words(country["name"]) and words(country["name"])[0] in FUNCTION_WORDS:
                reasons.append("country_name_begins_with_a_function_word")
            prompt = TEMPLATE.format(subject=unit["ascii"])
            ids = tokens.prompt(unit["ascii"])
            if ids[:4] != HEAD or ids[-1] != IS or len(ids) < 6:
                reasons.append("prompt_not_head_subject_is")
            else:
                first = tokens.country(ids, prompt, country["name"])
                if first is None:
                    reasons.append("prompt_answer_boundary_retokenized")
                elif first in stop:
                    reasons.append("country_token_is_a_function_word")
                elif first in ids:
                    reasons.append("country_token_in_prompt")
        if reasons:
            for reason in reasons:
                funnel[reason] += 1
            excluded.append({**record, "reasons": reasons})
            continue
        parent = admin1[f"{cc}.{unit['code'].split('.')[1]}"]
        entities.append({
            **record, "country": countries[cc]["name"],
            "continent": countries[cc]["continent"],
            "token_ids": ids, "length": len(ids), "subject_tokens": len(ids) - 5,
            "accepted": [first],
            # Reported, not excluded: a name that contains its parent region.
            "contains_parent_admin1_name": any(
                contains_phrase(unit["ascii"], parent[k]) for k in ("name", "ascii")),
        })
    funnel["included"] = len(entities)
    by_country = collections.defaultdict(set)
    for e in entities:
        by_country[e["country_code"]] |= set(e["accepted"])
    if any(len(v) > 1 for v in by_country.values()):
        raise ValueError("a country's first token differs between its regions")
    return {
        "schema": SCHEMA, "status": "draft_model_free",
        "model_execution": "none",
        "source": {name: file_sha(directory / name) for name in SOURCES},
        "tokenizer_sha256": file_sha(tokenizer_path),
        "rules": {"template": TEMPLATE, "head": HEAD, "is_token": IS,
                  "plain_latin": PLAIN.pattern, "function_words": sorted(FUNCTION_WORDS),
                  "prior_populations": list(PRIOR)},
        "funnel": dict(sorted(funnel.items())),
        "entities": entities, "excluded": excluded,
    }


SEALED_BREADCRUMB1 = "bench/gw-breadcrumb-1/sealed-protocol.json"


def candidate_set(inventory: dict, root: Path = ROOT) -> dict:
    """The confirmation candidate country set: GW-BREADCRUMB-1's sealed set,
    extended model-free with every admin2 country's accepted first token
    from the inventory. Also each admin2 country's token, for the record."""
    sealed = json.loads((root / SEALED_BREADCRUMB1).read_text(encoding="utf-8"))
    base = set(sealed["candidate_token_ids"])
    by_country = collections.defaultdict(set)
    for e in inventory["entities"]:
        by_country[e["country_code"]] |= set(e["accepted"])
    added = set().union(*by_country.values()) - base
    return {"schema": "larql.gwbreadcrumb2.candidate-set.v1", "model_execution": "none",
            "breadcrumb1_sealed_sha256": file_sha(root / SEALED_BREADCRUMB1),
            "breadcrumb1_tokens": len(base), "added_from_admin2": sorted(added),
            "candidate_token_ids": sorted(base | added),
            "admin2_country_tokens": {cc: sorted(v) for cc, v in sorted(by_country.items())}}


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "candidates":
        body = candidate_set(json.loads(Path(argv[1]).read_text(encoding="utf-8")))
        with open(argv[2], "x", encoding="utf-8") as handle:
            handle.write(json.dumps(body, indent=1, sort_keys=True) + "\n")
        print(f"{len(body['candidate_token_ids'])} candidate tokens "
              f"({body['breadcrumb1_tokens']} from GW-BREADCRUMB-1, "
              f"{len(body['added_from_admin2'])} added)")
        return 0
    if len(argv) != 3:
        print("usage: GEONAMES_DIR TOKENIZER OUTPUT", file=sys.stderr)
        return 2
    body = build(Path(argv[0]), Path(argv[1]))
    with open(argv[2], "x", encoding="utf-8") as handle:
        handle.write(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(json.dumps(body["funnel"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
