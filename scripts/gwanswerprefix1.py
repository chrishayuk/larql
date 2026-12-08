#!/usr/bin/env python3
"""GW-ANSWER-PREFIX-1: prefix rule, readout protocol and analysis.

Observation only. `protocol` fixes the prefix and its alternative from the
development continuations of GW-ANSWER-PATH-1 stage D and lists the forced
prompts for every held-out region; `freeze` indexes every fixed identity;
`analyze` computes the registered statements. See docs/gw-answer-prefix-1.md.
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwanswerpath1 as path1  # noqa: E402

ROOT = path1.ROOT
POOL = path1.POOL
PROTOCOL = "bench/gw-answer-prefix-1/protocol.json"
PATH1_FREEZE = "bench/gw-answer-path-1/freeze.json"
PATH1_STAGE_D = "output/gw-answer-path-1/discovery"
FROZEN_FILES = (
    POOL, PROTOCOL, PATH1_FREEZE, "docs/gw-answer-prefix-1.md", "scripts/gwanswerprefix1.py",
    "scripts/gwanswerpath1.py", "scripts/gwsgconstruct2_census.py",
    "scripts/gwsgconstruct2_ontology.py",
    "crates/larql-demos/examples/inference/gwanswerpath1_observe.rs")
# The one surface: the country relation on the statement template.
RELATION, FAMILY = "country", "canonical"
KEY = f"{RELATION}|{FAMILY}"
PREFIX_TOKENS = 2
MIN_PREFIX_SHARE = 0.20    # of development regions, for the prefix to be used
VARIANTS = {"query": RELATION, "cross": path1.OTHER[RELATION], "neutral": "neutral"}
ARMS = ("prefix", "alternative")
DELTA = 0.20
HIT_FLOOR = 0.50
SEED = 20261118
COUNTRY, SEAT = 2 * path1.RELATIONS.index("country"), 2 * path1.RELATIONS.index("seat")


def fix_prefix(pool: dict, natural: dict[str, dict]) -> dict:
    """The most frequent opening of development continuations, and the runner-up."""
    development = [e for e in pool["entities"] if e["half"] == "development"]
    tally = collections.Counter(
        tuple(natural[f"{e['code']}|{KEY}|natural"]["continuation"][:PREFIX_TOKENS])
        for e in development)
    # Most frequent; ties broken by the smaller token ids.
    ordered = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ordered) < 2:
        raise ValueError("no alternative opening exists")
    (prefix, count), (alternative, other) = ordered[0], ordered[1]
    if count / len(development) < MIN_PREFIX_SHARE:
        raise ValueError("no opening is shared by enough development regions")
    return {"development_entities": len(development), "openings_seen": len(tally),
            "prefix": list(prefix), "prefix_count": count,
            "alternative": list(alternative), "alternative_count": other}


def build_protocol(pool_path: Path, container: str, fixed: dict) -> dict:
    """Every held-out region: one natural run, and three prompts under each opening."""
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    forced = {"prefix": fixed["prefix"], "alternative": fixed["alternative"]}
    answers = set(pool["candidates"]["seat"]) | set(pool["candidates"]["country"])
    if answers & (set(fixed["prefix"]) | set(fixed["alternative"])):
        raise ValueError("an opening contains a candidate answer token")
    rows = []
    for e in pool["entities"]:
        if e["half"] != "held_out":
            continue
        base = e["cells"][f"{KEY}"]["token_ids"]
        rows.append({"row_id": f"{e['code']}|natural", "token_ids": base,
                     "read_from": len(base) - 1, "own": path1.own(e, FAMILY),
                     "greedy": path1.CONTINUATION})
        for arm in ARMS:
            trio = {}
            for variant, word_of in VARIANTS.items():
                tokens = e["cells"][f"{word_of}|{FAMILY}"]["token_ids"]
                trio[variant] = {"row_id": f"{e['code']}|{variant}|{arm}",
                                 "token_ids": tokens + forced[arm], "read_from": len(tokens) - 1,
                                 "own": path1.own(e, FAMILY), "greedy": 0}
            path1.check_alignment(trio, forced[arm])
            rows.extend(trio.values())
    body = path1._protocol(pool_path, container, rows, "prefix_readout")
    body["openings"] = fixed
    return body


def analyze(pool: dict, runs: dict[str, dict]) -> dict:
    """The registered statements over every held-out region, at the last layer."""
    cohort = [e for e in pool["entities"] if e["half"] == "held_out"]
    clusters = [e["country_code"] for e in cohort]
    size = collections.Counter(clusters)
    largest = min(size, key=lambda c: (-size[c], c))
    last = PREFIX_TOKENS

    def commonest(rows: np.ndarray) -> np.ndarray:
        """1 for regions of the commonest country among `rows`: the best a reading
        that names one country for every region could score there."""
        inside = collections.Counter(k for k, kept in zip(clusters, rows) if kept)
        top = min(inside, key=lambda k: (-inside[k], k))
        return np.array([float(k == top) for k in clusters])

    def cells(variant: str, arm: str, position: int) -> list[dict]:
        return [runs[f"{e['code']}|{variant}|{arm}"]["positions"][position] for e in cohort]

    def hits(variant: str, arm: str, position: int, layer: int = -1,
             column: int = COUNTRY) -> np.ndarray:
        return np.array([float(r["layers"][layer][column] == 1)
                         for r in cells(variant, arm, position)])

    q = [hits("query", "prefix", p) for p in range(last + 1)]
    c = [hits("cross", "prefix", p) for p in range(last + 1)]
    qa = hits("query", "alternative", last)

    def read(rows: np.ndarray, groups: list[str], rng) -> dict:
        values = {
            "S1_entity_evidence_after_the_prefix": q[last] - commonest(rows),
            "S2_relation_evidence_before_generation": q[0] - c[0],
            "S3_relation_evidence_after_the_prefix": q[last] - c[last],
            "S4_evidence_rises_along_the_prefix": q[last] - q[0],
            "S5_higher_under_the_prefix_than_the_alternative": q[last] - qa,
        }
        out = {name: {"contrast": float(v[rows].mean()),
                      "lower": path1.lower_bound(v[rows], groups, rng)}
               for name, v in values.items()}
        for name, entry in out.items():
            entry["holds"] = bool(entry["lower"] > DELTA)
        s1 = out["S1_entity_evidence_after_the_prefix"]
        s1["hit"] = float(q[last][rows].mean())
        s1["holds"] = bool(s1["holds"] and s1["hit"] >= HIT_FLOOR)
        return out

    everyone = np.ones(len(cohort), dtype=bool)
    statements = read(everyone, clusters, np.random.default_rng([SEED, 0]))

    # Descriptive: reported, with no statement attached.
    side = np.random.default_rng([SEED, 1])
    keep = np.array([k != largest for k in clusters])
    profile = {}
    for arm in ARMS:
        for position in range(last + 1):
            seen = {v: hits(v, arm, position) for v in VARIANTS}
            said = [float(r["vocab_rank"][1] == 1) for r in cells("query", arm, position)]
            profile[f"{arm}|{position}"] = {
                "hit": seen["query"].mean(), "cross": seen["cross"].mean(),
                "neutral": seen["neutral"].mean(),
                "hit_minus_cross": (seen["query"] - seen["cross"]).mean(),
                "country_is_the_next_token": float(np.mean(said)),
                # Which candidate country token the query reading puts first, by count.
                "top_country_tokens": collections.Counter(
                    r["layers"][-1][COUNTRY + 1]
                    for r in cells("query", arm, position)).most_common(8),
                # The seat answer, in the seat set, under the prompt that asks for it
                # (this surface's cross prompt) and under the country prompt.
                "seat_hit_under_seat_word": hits("cross", arm, position, column=SEAT).mean(),
                "seat_hit_under_country_word": hits("query", arm, position, column=SEAT).mean()}
    steps = {"after_first_token_minus_P0": q[1] - q[0], "after_second_minus_first": q[2] - q[1],
             "relation_contrast_after_prefix_minus_P0": (q[2] - c[2]) - (q[0] - c[0]),
             "hit_minus_neutral_after_prefix": q[2] - hits("neutral", "prefix", 2),
             "cross_after_prefix_minus_P0": c[2] - c[0],
             "relation_contrast_prefix_minus_alternative":
                 (q[2] - c[2]) - (qa - hits("cross", "alternative", 2))}
    begins = np.array([runs[f"{e['code']}|natural"]["continuation"][:PREFIX_TOKENS]
                       == runs[f"{e['code']}|query|prefix"]["forced"] for e in cohort])

    def split(mask: np.ndarray) -> dict:
        return {"entities": int(mask.sum()),
                "hit_after_prefix": float(q[last][mask].mean()) if mask.any() else None,
                "hit_at_P0": float(q[0][mask].mean()) if mask.any() else None,
                "hit_minus_cross_after_prefix":
                    float((q[last] - c[last])[mask].mean()) if mask.any() else None}

    layers = len(cells("query", "prefix", 0)[0]["layers"])
    return {
        "schema": "larql.gwanswerprefix1.report.v1",
        "cohort": len(cohort), "countries": len(size),
        "largest_country": {"code": largest, "share": size[largest] / len(cohort)},
        "statements": statements,
        "descriptive": {
            "leave_largest_country_out": read(
                keep, [k for k in clusters if k != largest], side),
            "steps": {name: {"contrast": float(v.mean()),
                             "lower": path1.lower_bound(v, clusters, side)}
                      for name, v in steps.items()},
            "by_position_last_layer": profile,
            "natural_run_begins_with_the_prefix": split(begins),
            "natural_run_does_not": split(~begins),
            "by_layer": {str(position): {
                "hit": [float(hits("query", "prefix", position, l).mean())
                        for l in range(layers)],
                "hit_minus_cross": [float((hits("query", "prefix", position, l)
                                           - hits("cross", "prefix", position, l)).mean())
                                    for l in range(layers)]}
                for position in range(last + 1)},
        },
    }


def attach_forced(protocol: dict, runs: dict[str, dict]) -> None:
    """Give each forced run the opening it was given, from the protocol's own rows."""
    for row in protocol["rows"]:
        runs[row["row_id"]]["forced"] = row["token_ids"][row["read_from"] + 1:]


def build_freeze(executable: Path, root: Path = ROOT) -> dict:
    """Every identity fixed before the held-out run, in one index."""
    import subprocess

    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    pool = json.loads((root / POOL).read_text(encoding="utf-8"))
    protocol = json.loads((root / PROTOCOL).read_text(encoding="utf-8"))
    path1.check_pool(pool)
    runs, manifest, before = stage_d(root)
    if path1.file_sha(executable) != before["executable_sha256"]:
        raise ValueError("not the executable frozen for GW-ANSWER-PATH-1")
    derived = fix_prefix(pool, runs) | {"stage_d_lines_sha256": manifest["lines_sha256"],
                                        "stage_d_plan_sha256": manifest["plan_sha256"]}
    if protocol["openings"] != derived or protocol["container"] != before["container"]:
        raise ValueError("the protocol's openings are not the ones stage D gives")
    container = Path(protocol["container"])
    return {"schema": "larql.gwanswerprefix1.freeze.v1",
            "status": "frozen_before_any_held_out_run",
            "git_head": head,
            "note": "the files are not committed at this head; each is identified by its hash",
            "files": {name: path1.file_sha(root / name) for name in FROZEN_FILES},
            "executable_sha256": path1.file_sha(executable),
            "tokenizer_sha256": pool["tokenizer_sha256"],
            "container": protocol["container"],
            "container_files": {name: path1.file_sha(container / name)
                                for name in ("index.json", "system_graph.json")}}


def load_freeze(path: Path, root: Path = ROOT) -> dict:
    """The freeze index, refused if any file it names has changed."""
    frozen = json.loads(Path(path).read_text(encoding="utf-8"))
    changed = [name for name, digest in frozen["files"].items()
               if path1.file_sha(root / name) != digest]
    if set(frozen["files"]) != set(FROZEN_FILES) or changed:
        raise ValueError(f"changed since the freeze: {sorted(changed) or 'the file list'}")
    return frozen


def stage_d(root: Path = ROOT) -> tuple[dict, dict, dict]:
    """GW-ANSWER-PATH-1's admitted stage D rows, its manifest and its freeze."""
    frozen = path1.load_freeze(root / PATH1_FREEZE, root)
    run_dir, _ = path1.first_complete(root / PATH1_STAGE_D)
    expected = path1.discovery_protocol(root / POOL, frozen["container"])
    runs, manifest = path1.load_run(root / path1.DISCOVERY, run_dir, expected,
                                    frozen["files"][POOL], frozen["executable_sha256"])
    return runs, manifest, frozen


def main(argv: list[str]) -> int:
    write = lambda path, body, **kw: open(path, "x", encoding="utf-8").write(
        json.dumps(body, sort_keys=True, **kw) + "\n")
    if len(argv) == 2 and argv[0] == "protocol":
        out = Path(argv[1]).resolve()
        os.chdir(ROOT)                      # the pool path is recorded relative to the root
        runs, manifest, frozen = stage_d()
        pool = json.loads(Path(POOL).read_text(encoding="utf-8"))
        fixed = fix_prefix(pool, runs)
        fixed["stage_d_lines_sha256"] = manifest["lines_sha256"]
        fixed["stage_d_plan_sha256"] = manifest["plan_sha256"]
        body = build_protocol(Path(POOL), frozen["container"], fixed)
        write(out, body)
        print(json.dumps(fixed | {"rows": len(body["rows"])}))
        return 0
    if len(argv) == 3 and argv[0] == "freeze":
        write(argv[2], build_freeze(Path(argv[1])), indent=1)
        print(path1.file_sha(argv[2]))
        return 0
    if len(argv) == 4 and argv[0] == "analyze":
        frozen = load_freeze(Path(argv[1]))
        protocol = json.loads((ROOT / PROTOCOL).read_text(encoding="utf-8"))
        expected = build_protocol(ROOT / POOL, frozen["container"], protocol["openings"])
        run_dir, attempts = path1.first_complete(Path(argv[2]))
        runs, manifest = path1.load_run(ROOT / PROTOCOL, run_dir, expected,
                                        frozen["files"][POOL], frozen["executable_sha256"])
        if manifest["plan_sha256"] != protocol["openings"]["stage_d_plan_sha256"]:
            raise ValueError("not the plan stage D ran")
        container = Path(frozen["container"])
        if any(path1.file_sha(container / name) != digest
               for name, digest in frozen["container_files"].items()):
            raise ValueError("the container changed since the freeze")
        attach_forced(protocol, runs)
        report = analyze(json.loads((ROOT / POOL).read_text(encoding="utf-8")), runs)
        report.update({"freeze_sha256": path1.file_sha(argv[1]), "attempts": attempts,
                       "openings": protocol["openings"],
                       "manifest_sha256": path1.file_sha(run_dir / "manifest.json"),
                       "plan_sha256": manifest["plan_sha256"]})
        write(argv[3], report, indent=1)
        print(json.dumps({k: v["holds"] for k, v in report["statements"].items()}))
        return 0
    print("usage: protocol OUT | freeze EXECUTABLE OUT | analyze FREEZE STAGE_DIR OUT",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
