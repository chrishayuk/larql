#!/usr/bin/env python3
"""GW-ANSWER-PATH-1 rung 1: pool, path discovery, readout protocol and analysis.

Observation only. `pool` builds the entity pool from annotations; `discover`
lists natural-continuation prompts for the development half; `freeze` indexes
every fixed identity before that stage runs; `paths` fixes each template's
path from those continuations by a rule written here; `readout` lists the
prompts for the held-out half; `analyze` computes the registered statements. See docs/gw-answer-path-1-rung1.md.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwsgconstruct2_census as census  # noqa: E402
import gwsgconstruct2_ontology as ontology  # noqa: E402

SCHEMA = "larql.gwanswerpath1.protocol.v1"
MANIFEST_SCHEMA = "larql.gwanswerpath1.manifest.v1"
POOL_SCHEMA = "larql.gwanswerpath1.pool.v1"
RANK_SEED = "larql-gwanswerpath1-pool-rank-v1"
RELATIONS = ("seat", "country")
FAMILIES = ("canonical", "question")
# The word that names the relation, and a neutral word of equal token length.
RELATION_WORD = {"seat": "capital", "country": "country", "neutral": "topic"}
TEMPLATES = {"canonical": "The {word} of {subject} is",
             "question": "Question: What is the {word} of {subject}?\nAnswer:"}
OTHER = {"seat": "country", "country": "seat"}
CONTINUATION = 12
# Path discovery, fixed before the development run.
MAX_PATH = 6               # the answer must begin within this many path tokens
MIN_PATH_SHARE = 0.20      # of development entities, for a template to be used
# Readout statements, fixed before the held-out run.
DELTA = 0.20
HIT_FLOOR = 0.50
MIN_ENTITIES = 40
MIN_COUNTRIES = 10
DRAWS = 10_000
SEED = 20261117
CONFIDENCE = 0.95


def file_sha(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def rank_key(code: str) -> str:
    return hashlib.sha256(json.dumps([RANK_SEED, code]).encode()).hexdigest()


def prompt(word_of: str, family: str, subject: str) -> str:
    return TEMPLATES[family].format(word=RELATION_WORD[word_of], subject=subject)


def build_pool(geonames: Path, tokenizer_path: Path, capped_path: Path) -> dict:
    """Rung-0-eligible regions the CONSTRUCT-2 inventory left out, never run."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    countries, regions, cities = ontology.load(geonames)
    eligible = ontology.region_inventory(
        countries, regions, cities, ontology.Scorer(tokenizer))["eligible"]
    used = {e["code"] for e in json.loads(
        capped_path.read_text(encoding="utf-8"))["capped_region_entities"]}
    entities, excluded, stop = [], collections.Counter(), {}
    for entry in eligible:
        if entry["code"] in used:
            continue
        names = {"seat": entry["seat_aliases"], "country": [entry["country"]]}
        if any(census.begins_with_function_word(n) for group in names.values() for n in group):
            excluded["answer_begins_with_a_function_word"] += 1
            continue
        cells, reason = {}, None
        for family in FAMILIES:
            lengths = set()
            for word_of in ("seat", "country", "neutral"):
                text = prompt(word_of, family, entry["region"])
                prompt_ids = tokenizer.encode(text, add_special_tokens=True).ids
                lengths.add(len(prompt_ids))
                cell = {"token_ids": prompt_ids}
                if word_of in names:
                    _, tokens = census.accepted(tokenizer, text, names[word_of])
                    if tokens is None:
                        reason = "prompt_answer_boundary_retokenized"
                        break
                    key = (word_of, family)
                    if key not in stop:
                        stop[key] = census.function_word_tokens(tokenizer, text)
                    if set(tokens) & stop[key]:
                        reason = "accepted_token_is_a_function_word"
                        break
                    cell["accepted"] = tokens
                cells[f"{word_of}|{family}"] = cell
            if reason is None and len(lengths) != 1:
                reason = "prompts_differ_in_length"
            if reason is None and set(cells[f"seat|{family}"]["accepted"]) \
                    & set(cells[f"country|{family}"]["accepted"]):
                reason = "relations_share_a_first_token"
            if reason:
                break
        if reason:
            excluded[reason] += 1
            continue
        entities.append({k: entry[k] for k in ("code", "region", "country_code", "country",
                                               "continent", "seat", "seat_aliases",
                                               "seat_population")} | {"cells": cells})
    entities.sort(key=lambda e: rank_key(e["code"]))
    half = len(entities) // 2
    for rank, entity in enumerate(entities):
        entity.update({"rank": rank, "half": "development" if rank < half else "held_out"})
    candidates = {r: sorted({t for e in entities for f in FAMILIES
                             for t in e["cells"][f"{r}|{f}"]["accepted"]}) for r in RELATIONS}
    return {"schema": POOL_SCHEMA, "status": "frozen_before_any_run",
            "source": {name: file_sha(geonames / name) for name in
                       ("admin1CodesASCII.txt", "countryInfo.txt", "cities5000.txt")},
            "tokenizer_sha256": file_sha(tokenizer_path),
            "construct2_inventory_sha256": file_sha(capped_path),
            "templates": TEMPLATES, "relation_word": RELATION_WORD, "rank_seed": RANK_SEED,
            "excluded": dict(sorted(excluded.items())), "candidates": candidates,
            "entities": entities}


def own(entity: dict, family: str) -> dict:
    return {r: entity["cells"][f"{r}|{family}"]["accepted"] for r in RELATIONS}


def _protocol(pool_path: Path, container: str, rows: list[dict], stage_note: str) -> dict:
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    return {"schema": SCHEMA, "stage": "observation_only", "rung": stage_note,
            "container": container,
            "pool": {"path": str(pool_path), "sha256": file_sha(pool_path)},
            "candidates": pool["candidates"], "rows": rows}


def discovery_protocol(pool_path: Path, container: str) -> dict:
    """Natural greedy continuations for the development half, both relations."""
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    rows = []
    for e in pool["entities"]:
        if e["half"] != "development":
            continue
        for relation in RELATIONS:
            for family in FAMILIES:
                tokens = e["cells"][f"{relation}|{family}"]["token_ids"]
                rows.append({"row_id": f"{e['code']}|{relation}|{family}|natural",
                             "token_ids": tokens, "read_from": len(tokens) - 1,
                             "own": own(e, family), "greedy": CONTINUATION})
    return _protocol(pool_path, container, rows, "discovery")


def first_complete(stage_dir: Path) -> tuple[Path, dict]:
    """The first complete attempt of a stage, by name, and what else is there.

    An attempt is a subdirectory; it is complete when it has a manifest, which
    the runner writes last. No later attempt is read, whatever it holds.
    """
    attempts = sorted(p for p in Path(stage_dir).iterdir() if p.is_dir())
    if any(not re.fullmatch(r"attempt-\d{2}", p.name) for p in attempts):
        raise ValueError("attempts are named attempt-NN")
    complete = [p for p in attempts if (p / "manifest.json").exists()]
    if not complete:
        raise ValueError("the stage has no complete attempt")
    return complete[0], {
        "admitted": complete[0].name,
        "incomplete": [p.name for p in attempts if p not in complete],
        "later_complete_not_read": [p.name for p in complete[1:]]}


def load_run(protocol_path: Path, run_dir: Path, expected: dict,
             pool_sha: str, executable_sha: str) -> tuple[dict[str, dict], dict]:
    """Rows and manifest of a complete observation run made under this protocol.

    `expected` is the protocol this script generates for the stage; the file
    must hold exactly its rows, candidate sets and container.
    """
    body = json.loads(protocol_path.read_text(encoding="utf-8"))
    if any(body[k] != expected[k] for k in ("rows", "candidates", "container", "schema")):
        raise ValueError("the protocol is not the one this script generates")
    if body["pool"]["sha256"] != pool_sha:
        raise ValueError("the protocol was not built from the frozen pool")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("status") != "complete":
        raise ValueError("only a complete observation run admits evidence")
    if manifest.get("interventions") != 0 or manifest.get("stage") != "observation_only":
        raise ValueError("not an observation-only run")
    if manifest.get("protocol_sha256") != file_sha(protocol_path):
        raise ValueError("the run was not made under this protocol")
    if manifest.get("pool_sha256") != pool_sha:
        raise ValueError("the run was not made on the frozen pool")
    if manifest.get("executable_sha256") != executable_sha:
        raise ValueError("the run was not made by the frozen executable")
    if manifest.get("lines_sha256") != file_sha(run_dir / "observations.jsonl"):
        raise ValueError("observations do not match their manifest")
    with open(run_dir / "observations.jsonl", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    if len(records) != len(body["rows"]) or manifest.get("rows") != len(records):
        raise ValueError("the run does not cover the protocol's rows")
    out = {}
    for expected, record in zip(body["rows"], records):
        if record["row_id"] != expected["row_id"]:
            raise ValueError("observations are not the protocol's rows in order")
        out[record["row_id"]] = record
    return out, manifest


def path_of(continuation: list[int], accepted: list[int]) -> tuple[int, ...] | None:
    """Tokens before the first accepted answer token, if it comes within reach."""
    for index, token in enumerate(continuation[: MAX_PATH + 1]):
        if token in accepted:
            return tuple(continuation[:index])
    return None


def fix_paths(pool: dict, natural: dict[str, dict]) -> dict:
    """Each template's modal path and equal-length alternative, from development only."""
    out = {}
    development = [e for e in pool["entities"] if e["half"] == "development"]
    for relation in RELATIONS:
        for family in FAMILIES:
            tally, direct = collections.Counter(), 0
            for e in development:
                record = natural[f"{e['code']}|{relation}|{family}|natural"]
                found = path_of(record["continuation"],
                                e["cells"][f"{relation}|{family}"]["accepted"])
                if found is None:
                    continue
                if not found:
                    direct += 1
                else:
                    tally[found] += 1
            entry = {"development_entities": len(development), "answer_first": direct,
                     "answer_within_reach": direct + sum(tally.values()),
                     "paths_seen": len(tally), "modal_path": None, "alternative_path": None,
                     "eligible": False}
            if tally:
                # Most frequent; ties broken by the shorter, then the smaller, path.
                ordered = sorted(tally.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))
                modal, count = ordered[0]
                entry.update({"modal_path": list(modal), "modal_count": count,
                              "modal_share": count / len(development),
                              "eligible": count / len(development) >= MIN_PATH_SHARE})
                same_length = [(p, c) for p, c in ordered[1:] if len(p) == len(modal)]
                if same_length:
                    entry.update({"alternative_path": list(same_length[0][0]),
                                  "alternative_count": same_length[0][1]})
            out[f"{relation}|{family}"] = entry
    return out


def check_alignment(trio: dict[str, dict], path: list[int]) -> None:
    """A query, cross and neutral row must differ in the relation word alone."""
    tokens = [trio[v]["token_ids"] for v in ("query", "cross", "neutral")]
    reads = {trio[v]["read_from"] for v in trio}
    if len({len(t) for t in tokens}) != 1 or len(reads) != 1:
        raise ValueError("a trio differs in length or in where it is read")
    read_from = reads.pop()
    differing = [i for i in range(len(tokens[0])) if len({t[i] for t in tokens}) > 1]
    if len(differing) != 1 or len({t[differing[0]] for t in tokens}) != 3:
        raise ValueError("a trio differs in more than the relation word")
    if differing[0] >= read_from or any(t[read_from + 1:] != path for t in tokens):
        raise ValueError("a trio does not share its path after the prompt")


def readout_protocol(pool_path: Path, container: str, paths: dict) -> dict:
    """Held-out rows: a natural run on every template, forced runs on eligible ones."""
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    rows = []
    for e in pool["entities"]:
        if e["half"] != "held_out":
            continue
        for key, entry in paths.items():
            relation, family = key.split("|")
            base = e["cells"][f"{relation}|{family}"]["token_ids"]
            rows.append({"row_id": f"{e['code']}|{key}|natural", "token_ids": base,
                         "read_from": len(base) - 1, "own": own(e, family),
                         "greedy": CONTINUATION})
            if not entry["eligible"]:
                continue
            variants = {"query": relation, "cross": OTHER[relation], "neutral": "neutral"}
            forced = {"modal": entry["modal_path"]}
            if entry["alternative_path"]:
                forced["alternative"] = entry["alternative_path"]
            for name, path in forced.items():
                trio = {}
                for variant, word_of in variants.items():
                    tokens = e["cells"][f"{word_of}|{family}"]["token_ids"]
                    trio[variant] = {"row_id": f"{e['code']}|{key}|{variant}|{name}",
                                     "token_ids": tokens + path, "read_from": len(tokens) - 1,
                                     "own": own(e, family), "greedy": 0}
                check_alignment(trio, path)
                rows.extend(trio.values())
    return _protocol(pool_path, container, rows, "readout")


def lower_bound(values: np.ndarray, clusters: list[str], rng) -> float:
    """One-sided cluster-bootstrap lower bound of a mean over rows."""
    names = sorted(set(clusters))
    index = np.array([names.index(c) for c in clusters])
    sums = np.bincount(index, weights=values, minlength=len(names))
    counts = np.bincount(index, minlength=len(names)).astype(float)
    point = values.mean()
    weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=DRAWS)
    denominators = weights @ counts
    estimates = (weights @ sums)[denominators > 0] / denominators[denominators > 0]
    se = estimates.std(ddof=1)
    if se <= 1e-15:
        return float(point)
    t = np.sort((estimates - point) / se)
    return float(point - max(t[math.ceil(CONFIDENCE * len(t)) - 1], 0.0) * se)


def natural_tally(held_out: list[dict], runs: dict, key: str, modal) -> tuple[dict, list]:
    """How held-out entities continue naturally, and those that begin with the modal path."""
    relation, family = key.split("|")
    counts = collections.Counter({"begins_with_the_modal_path": 0, "of_which_then_the_answer": 0,
                                  "answer_first": 0, "neither": 0,
                                  "excluded_answer_token_in_the_modal_path": 0})
    cohort = []
    for e in held_out:
        continuation = runs[f"{e['code']}|{key}|natural"]["continuation"]
        accepted = e["cells"][f"{relation}|{family}"]["accepted"]
        found = path_of(continuation, accepted)
        if modal and set(accepted) & set(modal):
            # Forcing the path would force the answer itself.
            counts["excluded_answer_token_in_the_modal_path"] += 1
        elif modal and continuation[:len(modal)] == modal:
            counts["begins_with_the_modal_path"] += 1
            counts["of_which_then_the_answer"] += int(found is not None and list(found) == modal)
            cohort.append(e)
        elif found == ():
            counts["answer_first"] += 1
        else:
            counts["neither"] += 1
    return dict(counts), cohort


def analyze(pool: dict, paths: dict, runs: dict[str, dict]) -> dict:
    """The registered statements, per path-eligible template, at the last layer."""
    report = {"schema": "larql.gwanswerpath1.report.v2", "templates": {}}
    held_out = [e for e in pool["entities"] if e["half"] == "held_out"]
    for t_index, (key, entry) in enumerate(sorted(paths.items())):
        relation, family = key.split("|")
        which = RELATIONS.index(relation)
        column = 2 * which                            # rank of the queried relation's answer
        modal = entry["modal_path"]
        natural, cohort = natural_tally(held_out, runs, key, modal)
        result = {"held_out_entities": len(held_out), "natural": natural,
                  "modal_path": modal, "alternative_path": entry["alternative_path"]}
        report["templates"][key] = result
        if not entry["eligible"]:
            result["status"] = "path_not_eligible"
            continue
        clusters = [e["country_code"] for e in cohort]
        result.update({"cohort": len(cohort), "countries": len(set(clusters))})
        if len(cohort) < MIN_ENTITIES or result["countries"] < MIN_COUNTRIES:
            result["status"] = "insufficient_coverage"
            continue

        def cells(variant: str, path: str, position: int) -> list[dict]:
            return [runs[f"{e['code']}|{key}|{variant}|{path}"]["positions"][position]
                    for e in cohort]

        def hits(variant: str, path: str, position: int, layer: int = -1) -> np.ndarray:
            return np.array([float(r["layers"][layer][column] == 1)
                             for r in cells(variant, path, position)])

        rng = np.random.default_rng([SEED, t_index])
        last = len(modal)
        profile = {}
        for position in range(last + 1):
            q, c, n = (hits(v, "modal", position) for v in ("query", "cross", "neutral"))
            said = [float(r["vocab_rank"][which] == 1) for r in cells("query", "modal", position)]
            profile[str(position)] = {"hit": q.mean(), "cross": c.mean(), "neutral": n.mean(),
                                      "contrast": (q - c).mean(),
                                      "answer_is_the_next_token": float(np.mean(said))}
        q0, c0, n0 = (hits(v, "modal", 0) for v in ("query", "cross", "neutral"))
        qe, ce, ne = (hits(v, "modal", last) for v in ("query", "cross", "neutral"))
        registered = {"S1_separable_at_emission": qe - ce, "S2_before_generation": q0 - c0,
                      "S3_gained_along_path": (qe - ce) - (q0 - c0)}
        statements = {name: {"contrast": float(values.mean()),
                             "lower": lower_bound(values, clusters, rng)}
                      for name, values in registered.items()}
        s1 = statements["S1_separable_at_emission"]
        s1["hit_at_emitting"] = float(qe.mean())
        s1["holds"] = bool(s1["hit_at_emitting"] >= HIT_FLOOR and s1["lower"] > DELTA)
        for name in ("S2_before_generation", "S3_gained_along_path"):
            # Not read when the relation is not separable where the answer is said.
            statements[name]["holds"] = (
                bool(statements[name]["lower"] > DELTA) if s1["holds"] else None)

        # Descriptive: reported, with no statement attached.
        side = np.random.default_rng([SEED, t_index, 1])
        size = collections.Counter(clusters)
        largest = min(size, key=lambda c: (-size[c], c))
        keep = np.array([c != largest for c in clusters])
        kept = [c for c in clusters if c != largest]
        in_prompt = np.array([bool(
            set(e["cells"][f"{relation}|{family}"]["accepted"])
            & set(e["cells"][f"{relation}|{family}"]["token_ids"])) for e in cohort])
        answered = np.array([
            path_of(runs[f"{e['code']}|{key}|natural"]["continuation"],
                    e["cells"][f"{relation}|{family}"]["accepted"]) == tuple(modal)
            for e in cohort])
        descriptive = {
            "largest_country": {"code": largest, "share": size[largest] / len(cohort)},
            "leave_largest_country_out": {
                name: {"contrast": float(values[keep].mean()),
                       "lower": lower_bound(values[keep], kept, side)}
                for name, values in registered.items()},
            "hit_minus_neutral": {
                where: {"contrast": float(values.mean()),
                        "lower": lower_bound(values, clusters, side)}
                for where, values in (("P0", q0 - n0), ("emitting", qe - ne))},
            "answer_token_in_prompt": {
                "cohort_entities": int(in_prompt.sum()),
                "contrast_at_emitting_without_them": (
                    float((qe - ce)[~in_prompt].mean()) if (~in_prompt).any() else None)},
            "natural_run_then_gives_the_answer": {
                "cohort_entities": int(answered.sum()),
                "hit_at_emitting_among_them": (
                    float(qe[answered].mean()) if answered.any() else None),
                "hit_at_emitting_among_the_rest": (
                    float(qe[~answered].mean()) if (~answered).any() else None)},
        }
        out = descriptive["leave_largest_country_out"]
        out["S1_separable_at_emission"]["hit_at_emitting"] = float(qe[keep].mean())
        s1_out = bool(qe[keep].mean() >= HIT_FLOOR
                      and out["S1_separable_at_emission"]["lower"] > DELTA)
        out["S1_separable_at_emission"]["holds"] = s1_out
        for name in ("S2_before_generation", "S3_gained_along_path"):
            out[name]["holds"] = bool(out[name]["lower"] > DELTA) if s1_out else None
        if entry["alternative_path"]:
            qa, ca = hits("query", "alternative", last), hits("cross", "alternative", last)
            difference = (qe - ce) - (qa - ca)
            descriptive["path_identity"] = {
                "alternative_count_in_development": entry["alternative_count"],
                "hit_under_alternative": float(qa.mean()),
                "contrast_under_alternative": float((qa - ca).mean()),
                "difference": float(difference.mean()),
                "lower": lower_bound(difference, clusters, side)}
        layers = len(cells("query", "modal", 0)[0]["layers"])
        result.update({
            "status": "analysed" if s1["holds"] else "relation_not_separable_at_emission",
            "statements": statements, "descriptive": descriptive,
            "by_position_last_layer": profile,
            "contrast_by_layer": {
                str(position): [float((hits("query", "modal", position, l)
                                       - hits("cross", "modal", position, l)).mean())
                                for l in range(layers)]
                for position in (0, last)},
        })
    return report


ROOT = Path(__file__).resolve().parent.parent
POOL = "bench/gw-answer-path-1/pool.json"
DISCOVERY = "bench/gw-answer-path-1/discovery-protocol.json"
FROZEN_FILES = (
    POOL, DISCOVERY, "docs/gw-answer-path-1-rung1.md", "scripts/gwanswerpath1.py",
    "scripts/gwsgconstruct2_census.py", "scripts/gwsgconstruct2_ontology.py",
    "crates/larql-demos/examples/inference/gwanswerpath1_observe.rs")


def check_pool(pool: dict) -> None:
    """Every entity's three prompts have one length and differ in one token."""
    for e in pool["entities"]:
        for family in FAMILIES:
            cells = [e["cells"][f"{w}|{family}"]["token_ids"]
                     for w in ("seat", "country", "neutral")]
            if len({len(c) for c in cells}) != 1 or sum(
                    len({c[i] for c in cells}) > 1 for i in range(len(cells[0]))) != 1:
                raise ValueError(f"{e['code']}: prompts differ beyond the relation word")


def build_freeze(executable: Path, root: Path = ROOT) -> dict:
    """Every identity fixed before the discovery stage, in one index."""
    import subprocess

    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    pool = json.loads((root / POOL).read_text(encoding="utf-8"))
    discovery = json.loads((root / DISCOVERY).read_text(encoding="utf-8"))
    check_pool(pool)
    container = Path(discovery["container"])
    return {"schema": "larql.gwanswerpath1.freeze.v1",
            "container_files": {name: file_sha(container / name)
                                for name in ("index.json", "system_graph.json")},
            "status": "frozen_before_the_discovery_stage",
            "git_head": head,
            "note": "the files are not committed at this head; each is identified by its hash",
            "files": {name: file_sha(root / name) for name in FROZEN_FILES},
            "executable_sha256": file_sha(executable),
            "tokenizer_sha256": pool["tokenizer_sha256"],
            "container": discovery["container"]}


def load_freeze(path: Path, root: Path = ROOT) -> dict:
    """The freeze index, refused if any file it names has changed."""
    frozen = json.loads(Path(path).read_text(encoding="utf-8"))
    changed = [name for name, digest in frozen["files"].items()
               if file_sha(root / name) != digest]
    if set(frozen["files"]) != set(FROZEN_FILES) or changed:
        raise ValueError(f"changed since the freeze: {sorted(changed) or 'the file list'}")
    return frozen


def main(argv: list[str]) -> int:
    write = lambda path, body, **kw: open(path, "x", encoding="utf-8").write(
        json.dumps(body, sort_keys=True, **kw) + "\n")
    if len(argv) == 5 and argv[0] == "pool":
        body = build_pool(Path(argv[1]), Path(argv[2]), Path(argv[3]))
        write(argv[4], body, ensure_ascii=False)
        halves = collections.Counter(e["half"] for e in body["entities"])
        print(json.dumps({"entities": len(body["entities"]), "halves": halves,
                          "excluded": body["excluded"],
                          "candidates": {k: len(v) for k, v in body["candidates"].items()}}))
        return 0
    if len(argv) == 4 and argv[0] == "discover":
        write(argv[3], discovery_protocol(Path(argv[1]), argv[2]))
        return 0
    if len(argv) == 3 and argv[0] == "freeze":
        write(argv[2], build_freeze(Path(argv[1])), indent=1)
        print(file_sha(argv[2]))
        return 0
    if len(argv) == 4 and argv[0] == "paths":
        frozen = load_freeze(Path(argv[1]))
        pool_path, protocol = ROOT / POOL, ROOT / DISCOVERY
        run_dir, attempts = first_complete(Path(argv[2]))
        expected = discovery_protocol(pool_path, frozen["container"])
        runs, manifest = load_run(protocol, run_dir, expected, frozen["files"][POOL],
                                  frozen["executable_sha256"])
        paths = fix_paths(json.loads(pool_path.read_text(encoding="utf-8")), runs)
        write(argv[3], {"freeze_sha256": file_sha(argv[1]), "attempts": attempts,
                        "discovery_manifest_sha256": file_sha(run_dir / "manifest.json"),
                        "plan_sha256": manifest["plan_sha256"], "paths": paths}, indent=1)
        print(json.dumps({k: (v["eligible"], v.get("modal_share")) for k, v in paths.items()}))
        return 0
    if len(argv) == 4 and argv[0] == "readout":
        frozen = load_freeze(Path(argv[1]))
        fixed = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        if fixed["freeze_sha256"] != file_sha(argv[1]):
            raise ValueError("the paths were not fixed under this freeze")
        # The pool path is recorded relative to the worktree root, as in discovery.
        out = Path(argv[3]).resolve()
        os.chdir(ROOT)
        write(out, readout_protocol(Path(POOL), frozen["container"], fixed["paths"]))
        return 0
    if len(argv) == 6 and argv[0] == "analyze":
        frozen = load_freeze(Path(argv[1]))
        fixed = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        if fixed["freeze_sha256"] != file_sha(argv[1]):
            raise ValueError("the paths were not fixed under this freeze")
        pool_path = ROOT / POOL
        run_dir, attempts = first_complete(Path(argv[4]))
        expected = readout_protocol(pool_path, frozen["container"], fixed["paths"])
        runs, manifest = load_run(Path(argv[3]), run_dir, expected, frozen["files"][POOL],
                                  frozen["executable_sha256"])
        if manifest["plan_sha256"] != fixed["plan_sha256"]:
            raise ValueError("the stages did not run the same plan")
        report = analyze(json.loads(pool_path.read_text(encoding="utf-8")), fixed["paths"], runs)
        report.update({"freeze_sha256": file_sha(argv[1]), "paths_sha256": file_sha(argv[2]),
                       "readout_protocol_sha256": file_sha(argv[3]), "attempts": attempts,
                       "readout_manifest_sha256": file_sha(run_dir / "manifest.json")})
        write(argv[5], report, indent=1)
        print(json.dumps({k: v["status"] for k, v in report["templates"].items()}))
        return 0
    print("usage: pool GEONAMES TOKENIZER CONSTRUCT2_ONTOLOGY OUT | discover POOL CONTAINER OUT"
          " | freeze EXECUTABLE OUT | paths FREEZE STAGE_DIR OUT | readout FREEZE PATHS OUT"
          " | analyze FREEZE PATHS READOUT_PROTOCOL STAGE_DIR OUT", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
