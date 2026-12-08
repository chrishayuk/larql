#!/usr/bin/env python3
"""GW-SG-CONSTRUCT-2 natural-only feasibility census on sub-national regions.

`freeze` fixes the population, its prompts, accepted answer tokens and roles
from annotations alone. `protocol` lists the unmodified prompts for the
runner, in shards. `report` scores the natural first tokens and returns the
feasibility verdict by rules fixed here, before any run.

No intervention, no observer, no carrier. Nothing in this file selects or
replaces an entity: an entity either survives the frozen rules or it does
not. See docs/gw-sg-construct-2-census.md.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import sys
from pathlib import Path

POPULATION_SCHEMA = "larql.gwsgconstruct2.population.v1"
# The runner is GW-SG-CONSTRUCT-1's natural-only census binary, which
# attaches no observer and arms no intervention; it reads this schema.
RUNNER_PROTOCOL_SCHEMA = "larql.gwsgconstruct1.census-protocol.v1"
RUNNER_MANIFEST_SCHEMA = "larql.gwsgconstruct1.census-manifest.v1"
RELATIONS = ("seat", "country")
FAMILIES = ("canonical", "question")
# The two relations' prompts are the same length in tokens by construction.
TEMPLATES = {
    "seat": {"canonical": "The capital of {subject} is",
             "question": "Question: What is the capital of {subject}?\nAnswer:"},
    "country": {"canonical": "The country of {subject} is",
                "question": "Question: What is the country of {subject}?\nAnswer:"},
}
RANK_SEED = "larql-gwsgconstruct2-region-rank-v1"
# Roles by rank, in the proportions the design needs (400 : 100 : 60 : 40).
ROLES = (("validation", 403), ("test", 403), ("construction", 202),
         ("selection", 121), ("site", 81))
CONFIRMATION = ("validation", "test")
# Donor-eligible survivors required, fixed before the census.
TARGET = {"validation": 200, "test": 200, "construction": 100, "selection": 60}
MINIMUM = {"validation": 150, "test": 150, "construction": 75, "selection": 45}
CONTINUATION_TOKENS = 1
FREEZE_SCHEMA = "larql.gwsgconstruct2.census-freeze.v1"
# Words that begin ordinary prose. An accepted token equal to one of these,
# as a whole token, would credit "A vibrant city..." or "It is..." as an
# answer. The list is fixed here, before any run.
FUNCTION_WORDS = frozenset(
    "the a an la le les el los las al il lo i de del da do dos das di du "
    "as is it in on at to of for by this that there its one no so we he or and but if be"
    .split())
SEAT_POPULATION_BANDS = (("under_100k", 0, 100_000), ("100k_to_1m", 100_000, 1_000_000),
                         ("over_1m", 1_000_000, None))


def file_sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def rank_key(code: str) -> str:
    return hashlib.sha256(json.dumps([RANK_SEED, code]).encode()).hexdigest()


def edge(code: str, relation: str, family: str) -> str:
    return f"{code}|{relation}|{family}"


def accepted(tokenizer, prompt: str, names: list[str]):
    """Prompt token ids and one accepted first token per alias; None if a boundary moves."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True).ids
    tokens = []
    for name in names:
        ids = tokenizer.encode(prompt + " " + name, add_special_tokens=True).ids
        if ids[: len(prompt_ids)] != prompt_ids or len(ids) == len(prompt_ids):
            return prompt_ids, None
        tokens.append(ids[len(prompt_ids)])
    return prompt_ids, sorted(set(tokens))


def function_word_tokens(tokenizer, prompt: str) -> set[int]:
    """Tokens that are a listed function word in full, as it would follow the prompt."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True).ids
    tokens = set()
    for word in FUNCTION_WORDS:
        for form in (word, word.capitalize(), word.upper()):
            ids = tokenizer.encode(prompt + " " + form, add_special_tokens=True).ids
            if ids[: len(prompt_ids)] == prompt_ids and len(ids) == len(prompt_ids) + 1:
                tokens.add(ids[-1])
    return tokens


def begins_with_function_word(name: str) -> bool:
    """The name's first word, split on spaces, hyphens and apostrophes, is listed."""
    for separator in "-'’‘":
        name = name.replace(separator, " ")
    words = name.split()
    return bool(words) and words[0].casefold() in FUNCTION_WORDS


def freeze(ontology_path: Path, tokenizer_path: Path) -> dict:
    """The approved inventory with final prompts, accepted tokens, rank and role.

    The approved entities are never replaced. One that fails a check under
    the final templates is kept in the record as excluded, with its reason.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    approved = json.loads(ontology_path.read_text(encoding="utf-8"))["capped_region_entities"]
    entities, excluded = [], []
    stop_cache: dict[tuple[str, str], set[int]] = {}

    def stop_tokens(relation: str, family: str, prompt: str) -> set[int]:
        # A word's token after a prompt depends on the prompt's ending, which
        # is the template's; one representative prompt per template suffices
        # and is checked against the entity's own prompt for the first entity.
        key = (relation, family)
        if key not in stop_cache:
            stop_cache[key] = function_word_tokens(tokenizer, prompt)
        return stop_cache[key]

    for entry in approved:
        names = {"seat": entry["seat_aliases"], "country": [entry["country"]]}
        cells, reasons, lengths = {}, [], {}
        for relation in RELATIONS:
            for family in FAMILIES:
                prompt = TEMPLATES[relation][family].format(subject=entry["region"])
                prompt_ids, tokens = accepted(tokenizer, prompt, names[relation])
                if tokens is None:
                    reasons.append("prompt_answer_boundary_retokenized")
                    continue
                if set(tokens) & stop_tokens(relation, family, prompt):
                    reasons.append("accepted_token_is_a_function_word")
                cells[f"{relation}|{family}"] = {"token_ids": prompt_ids, "accepted": tokens}
                lengths[(relation, family)] = len(prompt_ids)
        if any(begins_with_function_word(name) for group in names.values() for name in group):
            reasons.append("answer_begins_with_a_function_word")
        if not reasons:
            for family in FAMILIES:
                if set(cells[f"seat|{family}"]["accepted"]) \
                        & set(cells[f"country|{family}"]["accepted"]):
                    reasons.append("relations_share_a_first_token")
                if lengths[("seat", family)] != lengths[("country", family)]:
                    reasons.append("relation_prompts_differ_in_length")
        record = {k: entry[k] for k in ("code", "region", "country_code", "country",
                                        "continent", "seat", "seat_aliases",
                                        "seat_population")}
        if reasons:
            excluded.append({**record, "exclusion_reasons": sorted(set(reasons))})
        else:
            entities.append({**record, "cells": cells})

    entities.sort(key=lambda e: rank_key(e["code"]))
    # Roles are fixed shares of the approved inventory, assigned by rank.
    total = sum(size for _, size in ROLES)
    bounds, start = [], 0
    for name, size in ROLES:
        end = start + size * len(entities) / total
        bounds.append((name, math.floor(start + 0.5), math.floor(end + 0.5)))
        start = end
    for name, lo, hi in bounds:
        for rank in range(lo, hi):
            entities[rank].update({"rank": rank, "role": name})
    return {
        "schema": POPULATION_SCHEMA,
        "status": "frozen_before_census",
        "ontology": {"path": str(ontology_path), "sha256": file_sha(ontology_path)},
        "tokenizer_sha256": file_sha(tokenizer_path),
        "templates": TEMPLATES, "rank_seed": RANK_SEED,
        "function_words": sorted(FUNCTION_WORDS),
        "roles": {name: hi - lo for name, lo, hi in bounds},
        "requirements": {"target": TARGET, "minimum": MINIMUM},
        "approved_entities": len(approved),
        "entities": entities,
        "excluded_under_final_templates": excluded,
    }


def rows(population: dict) -> list[dict]:
    """Every prompt of the census, in rank order."""
    return [{"edge_id": edge(e["code"], relation, family),
             "token_ids": e["cells"][f"{relation}|{family}"]["token_ids"]}
            for e in population["entities"] for relation in RELATIONS for family in FAMILIES]


def protocols(population_path: Path, container: str, shards: int) -> list[dict]:
    population = json.loads(population_path.read_text(encoding="utf-8"))
    everything = rows(population)
    size = math.ceil(len(everything) / shards)
    return [{
        "schema": RUNNER_PROTOCOL_SCHEMA, "stage": "natural_only_census",
        "experiment": "gw-sg-construct-2", "shard": i, "shards": shards,
        "container": container,
        "population": {"path": str(population_path), "sha256": file_sha(population_path)},
        "continuation_tokens": CONTINUATION_TOKENS,
        "rows": everything[i * size:(i + 1) * size],
    } for i in range(shards)]


def freeze_index(population_path: Path, container: str, shards: int, directory: Path,
                 executable: Path) -> dict:
    """What the census is bound to: population, shard protocols, runner, this script."""
    return {
        "executable_sha256": file_sha(executable),
        "schema": FREEZE_SCHEMA,
        "population": {"path": str(population_path), "sha256": file_sha(population_path)},
        "container": container, "shards": shards,
        "protocols": {f"census-protocol-{i}.json":
                      file_sha(directory / f"census-protocol-{i}.json") for i in range(shards)},
        "script_sha256": file_sha(Path(__file__)),
        "requirements": {"target": TARGET, "minimum": MINIMUM},
    }


def check_freeze(freeze_path: Path) -> dict:
    """Refuse unless the frozen index still describes the files and code present."""
    index = json.loads(freeze_path.read_text(encoding="utf-8"))
    if index.get("schema") != FREEZE_SCHEMA:
        raise ValueError("not a census freeze index")
    if index["script_sha256"] != file_sha(Path(__file__)):
        raise ValueError("the census script changed since the freeze")
    if index["requirements"] != {"target": TARGET, "minimum": MINIMUM}:
        raise ValueError("requirements changed since the freeze")
    population_path = Path(index["population"]["path"])
    if file_sha(population_path) != index["population"]["sha256"]:
        raise ValueError("the population changed since the freeze")
    directory = freeze_path.parent
    regenerated = protocols(population_path, index["container"], index["shards"])
    for body in regenerated:
        name = f"census-protocol-{body['shard']}.json"
        text = json.dumps(body, sort_keys=True) + "\n"
        digest = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
        if index["protocols"].get(name) != digest or file_sha(directory / name) != digest:
            raise ValueError(f"shard protocol is not its frozen derivation: {name}")
    if len(index["protocols"]) != len(regenerated):
        raise ValueError("frozen shard list changed")
    return index


def load_natural(census_dirs: list[Path], population_path: Path,
                 index: dict | None = None) -> dict[str, int]:
    """First emitted token per prompt, from complete natural-only shards.

    With a freeze index, every shard must have run under one of the frozen
    protocols, each exactly once, with one plan and one executable.
    """
    first, seen, identities = {}, [], set()
    for directory in census_dirs:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != RUNNER_MANIFEST_SCHEMA \
                or manifest.get("status") != "complete":
            raise ValueError("only a complete census shard admits evidence")
        if manifest.get("interventions") != 0 or manifest.get("observers") != 0:
            raise ValueError("not a natural-only census")
        if manifest.get("population_sha256") != file_sha(population_path):
            raise ValueError("a shard was not run on this population")
        if manifest.get("lines_sha256") != file_sha(directory / "natural.jsonl"):
            raise ValueError("shard rows do not match their manifest")
        if manifest.get("stage") != "natural_only_census":
            raise ValueError("not a natural-only census")
        seen.append(manifest.get("protocol_sha256"))
        identities.add((manifest.get("plan_sha256"), manifest.get("executable_sha256")))
        lines = 0
        with open(directory / "natural.jsonl", encoding="utf-8") as handle:
            for record in map(json.loads, handle):
                if record["edge_id"] in first:
                    raise ValueError(f"prompt run twice: {record['edge_id']}")
                if len(record["continuation"]) != CONTINUATION_TOKENS:
                    raise ValueError("a prompt generated more or fewer tokens than registered")
                first[record["edge_id"]] = record["continuation"][0]
                lines += 1
        if manifest.get("rows") != lines:
            raise ValueError("shard row count does not match its manifest")
    if index is not None:
        if sorted(str(x) for x in seen) != sorted(index["protocols"].values()):
            raise ValueError("shards were not run under the frozen protocols, each once")
        if len(identities) != 1 or not all(isinstance(x, str) for x in next(iter(identities))):
            raise ValueError("shards were run with more than one plan or executable")
        if next(iter(identities))[1] != index["executable_sha256"]:
            raise ValueError("shards were not run by the frozen executable")
    return first


def scan(parent: Path) -> tuple[list[Path], list[str]]:
    """Complete shard directories under `parent`, and every incomplete attempt.

    All of a census's attempts live under one parent, so a second complete
    run of a shard is seen here and refused by the admission checks instead
    of being silently preferred.
    """
    complete, incomplete = [], []
    for directory in sorted(p for p in parent.iterdir() if p.is_dir()):
        if (directory / "manifest.json").exists():
            complete.append(directory)
        elif any(directory.iterdir()):
            incomplete.append(directory.name)
    return complete, incomplete


def correct_cells(entity: dict, first: dict[str, int]) -> dict[str, bool]:
    return {key: first[edge(entity["code"], *key.split("|"))] in cell["accepted"]
            for key, cell in entity["cells"].items()}


def collide(a: dict, b: dict) -> bool:
    """Whether any two of the four candidate answers of a pairing share a token."""
    for family in FAMILIES:
        sets = [set(x["cells"][f"{r}|{family}"]["accepted"]) for x in (a, b) for r in RELATIONS]
        if any(sets[i] & sets[j] for i in range(4) for j in range(i + 1, 4)):
            return True
    return False


def assign_donors(members: list[dict]) -> dict[str, str | None]:
    """Each member's donor: the next in rank order, cyclically, from another
    country, whose candidates share no token with the member's. None if no
    member qualifies."""
    ordered = sorted(members, key=lambda e: e["rank"])
    donors = {}
    for i, entity in enumerate(ordered):
        donors[entity["code"]] = None
        for step in range(1, len(ordered)):
            candidate = ordered[(i + step) % len(ordered)]
            if candidate["country_code"] != entity["country_code"] \
                    and not collide(entity, candidate):
                donors[entity["code"]] = candidate["code"]
                break
    return donors


def donor_audit(members: list[dict], donors: dict[str, str | None]) -> dict:
    """What the collision-aware rule did, against plain next-in-rank pairing."""
    ordered = sorted(members, key=lambda e: e["rank"])
    by_code = {e["code"]: e for e in ordered}
    position = {e["code"]: i for i, e in enumerate(ordered)}
    paired = [(by_code[c], by_code[d]) for c, d in donors.items() if d is not None]
    plain = [(e, ordered[(i + 1) % len(ordered)]) for i, e in enumerate(ordered)] \
        if len(ordered) > 1 else []
    skips = [(position[d["code"]] - position[e["code"]]) % len(ordered) - 1 for e, d in paired]
    reuse = collections.Counter(d["code"] for _, d in paired)
    log_ratio = lambda pairs: [abs(math.log10(max(d["seat_population"], 1))
                                   - math.log10(max(e["seat_population"], 1)))
                               for e, d in pairs]
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    same = lambda pairs: mean([e["continent"] == d["continent"] for e, d in pairs])
    return {
        "members": len(ordered),
        "with_a_donor": len(paired),
        "took_the_next_in_rank": sum(s == 0 for s in skips),
        "mean_skips": mean(skips), "max_skips": max(skips, default=None),
        "donor_reuse_distribution": dict(sorted(collections.Counter(reuse.values()).items())),
        "max_donor_reuse": max(reuse.values(), default=None),
        "mutual_pairs": sum(donors.get(d["code"]) == e["code"] for e, d in paired) // 2,
        "same_continent_rate": same(paired),
        "same_continent_rate_plain_pairing": same(plain),
        "mean_abs_log10_seat_population_gap": mean(log_ratio(paired)),
        "mean_abs_log10_seat_population_gap_plain_pairing": mean(log_ratio(plain)),
    }


def verdict(counts: dict[str, int]) -> str:
    if all(counts[role] >= need for role, need in TARGET.items()):
        return "qualifies_at_target"
    if all(counts[role] >= need for role, need in MINIMUM.items()):
        return "qualifies_at_minimum"
    return "infeasible"


def report(population: dict, first: dict[str, int]) -> dict:
    entities = population["entities"]
    expected = {r["edge_id"] for r in rows(population)}
    if set(first) != expected:
        raise ValueError("the census does not cover exactly the frozen prompts")
    cells = {e["code"]: correct_cells(e, first) for e in entities}
    survives = {code: all(c.values()) for code, c in cells.items()}

    accuracy = {}
    for relation in RELATIONS:
        for family in FAMILIES:
            key = f"{relation}|{family}"
            accuracy[key] = sum(c[key] for c in cells.values()) / len(entities)

    by_role, counts = {}, {}
    for role, _ in ROLES:
        members = [e for e in entities if e["role"] == role]
        survivors = [e for e in members if survives[e["code"]]]
        donors = assign_donors(survivors)
        eligible = [e for e in survivors if donors[e["code"]] is not None]
        counts[role] = len(eligible)
        by_role[role] = {
            "entities": len(members),
            "all_four_prompts_correct": len(survivors),
            "survival_rate": len(survivors) / len(members),
            "donor_eligible": len(eligible),
            "countries_among_donor_eligible": len({e["country_code"] for e in eligible}),
            "by_continent": dict(sorted(collections.Counter(
                e["continent"] for e in eligible).items())),
            "correct_prompts_per_entity": dict(sorted(collections.Counter(
                sum(cells[e["code"]].values()) for e in members).items())),
            "donor_audit": donor_audit(survivors, donors),
            "donors": donors,
        }
    survivors = [e for e in entities if survives[e["code"]]]

    def strata(label_of) -> dict:
        """Entities and survivors per stratum. Descriptive; never gating."""
        tally = collections.defaultdict(lambda: [0, 0])
        for e in entities:
            tally[label_of(e)][0] += 1
            tally[label_of(e)][1] += survives[e["code"]]
        return {label: {"entities": n, "survive": k} for label, (n, k) in sorted(tally.items())}

    def band(e):
        return next(name for name, lo, hi in SEAT_POPULATION_BANDS
                    if e["seat_population"] >= lo and (hi is None or e["seat_population"] < hi))

    def copies(e):
        cell = e["cells"]["seat|canonical"]
        return ("seat_token_in_prompt" if set(cell["accepted"]) & set(cell["token_ids"])
                else "seat_token_not_in_prompt")
    return {
        "schema": "larql.gwsgconstruct2.census-report.v1",
        "entities": len(entities), "prompts": len(first),
        "natural_first_token_accuracy": accuracy,
        "entities_with_all_four_correct": len(survivors),
        "survival_by_seat_population": strata(band),
        "survival_by_seat_alias_count": strata(
            lambda e: f"{len(e['seat_aliases'])}_alias"),
        "survival_by_seat_token_copy": strata(copies),
        "survival_by_continent": strata(lambda e: e["continent"]),
        "countries_among_survivors": len({e["country_code"] for e in survivors}),
        "requirements": {"target": TARGET, "minimum": MINIMUM},
        "donor_eligible_by_role": counts,
        "verdict": verdict(counts),
        "roles": by_role,
    }


def main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[0] == "freeze":
        body = freeze(Path(argv[1]), Path(argv[2]))
        with open(argv[3], "x", encoding="utf-8") as handle:
            handle.write(json.dumps(body, ensure_ascii=False, sort_keys=True) + "\n")
        print(json.dumps({"entities": len(body["entities"]), "roles": body["roles"],
                          "excluded": len(body["excluded_under_final_templates"])}))
        return 0
    if len(argv) == 6 and argv[0] == "protocol":
        directory, shards = Path(argv[4]), int(argv[3])
        for body in protocols(Path(argv[1]), argv[2], shards):
            path = directory / f"census-protocol-{body['shard']}.json"
            with open(path, "x", encoding="utf-8") as handle:
                handle.write(json.dumps(body, sort_keys=True) + "\n")
        with open(directory / "census-freeze.json", "x", encoding="utf-8") as handle:
            handle.write(json.dumps(
                freeze_index(Path(argv[1]), argv[2], shards, directory, Path(argv[5])),
                sort_keys=True, indent=1) + "\n")
        print(json.dumps({"shards": shards, "freeze": str(directory / "census-freeze.json")}))
        return 0
    if len(argv) == 4 and argv[0] == "report":
        freeze_path = Path(argv[1])
        index = check_freeze(freeze_path)
        population_path = Path(index["population"]["path"])
        population = json.loads(population_path.read_text(encoding="utf-8"))
        directories, incomplete = scan(Path(argv[3]))
        result = report(population, load_natural(directories, population_path, index))
        result["population_sha256"] = file_sha(population_path)
        result["freeze_sha256"] = file_sha(freeze_path)
        result["script_sha256"] = index["script_sha256"]
        manifests = [json.loads((d / "manifest.json").read_text()) for d in directories]
        result["plan_sha256"] = manifests[0]["plan_sha256"]
        result["executable_sha256"] = manifests[0]["executable_sha256"]
        result["shard_manifest_sha256"] = {d.name: file_sha(d / "manifest.json")
                                           for d in directories}
        result["incomplete_attempts"] = incomplete
        with open(argv[2], "x", encoding="utf-8") as handle:
            handle.write(json.dumps(result, sort_keys=True, indent=1) + "\n")
        print(json.dumps({"verdict": result["verdict"],
                          "donor_eligible_by_role": result["donor_eligible_by_role"]}))
        return 0
    print("usage: freeze ONTOLOGY TOKENIZER OUTPUT"
          " | protocol POPULATION CONTAINER SHARDS DIR EXECUTABLE"
          " | report FREEZE OUTPUT CENSUS_PARENT", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
