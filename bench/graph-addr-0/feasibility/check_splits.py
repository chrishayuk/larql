#!/usr/bin/env python3
"""GRAPH-ADDR-0: do the proposed splits give unseen combinations, and can an answer stand in for an address?

Annotation-only. For each domain: counts the cells of each generalisation kind under a seeded split,
checks that no admission pair is an evaluated pair, and lists relation pairs whose objects coincide
for the same entity (so that a reference built from one could carry the other's answer).
"""
import itertools
import json
import random
from pathlib import Path

SEED = 20261121
COLLISION_FLAG = 0.02
here = Path(__file__).parent

DOMAINS = {
    "countries": {
        "file": "countries_snapshot.json", "key": "countries",
        "core": ["currency", "official_language", "government_form", "time_zone", "lowest_point",
                 "plug_type"],                                  # shared-object: the primary stratum
        "single_object": ["capital", "calling_code", "internet_domain", "highest_point"],
        "admission_only": ["borders", "driving_side", "anthem"],
        "entities_per_split": 20, "reserve": 30},     # reserve: worst-case exclusion, never read
    "people": {
        "file": "snapshot.json", "key": "people",
        "core": ["occupation", "field", "educated_at", "award", "notable_work", "language"],
        "single_object": [],
        "admission_only": ["citizenship", "birthplace", "deathplace", "burial_place"],
        "entities_per_split": 40, "reserve": 0},
}

report = {}
for name, d in DOMAINS.items():
    snap = json.loads((here / d["file"]).read_text())[d["key"]]
    rels = d["core"] + d["single_object"] + d["admission_only"]
    ents = sorted(e for e, v in snap.items() if all(r in v.get("values", {}) for r in rels))
    rng = random.Random(SEED)
    rng.shuffle(ents)
    n = d["entities_per_split"]
    usable = len(ents) - d["reserve"]
    e_con, e_adm, e_eval = ents[:n], ents[n:2 * n], ents[2 * n:3 * n]
    core = d["core"][:]
    rng.shuffle(core)
    half = len(core) // 2
    r_con, r_new = core[:half], core[half:]
    single = d["single_object"][:]
    rng.shuffle(single)
    s_con, s_new = single[:len(single) // 2], single[len(single) // 2:]
    # G-pair: hold out one construction relation per construction entity, rotating.
    held = {(e, r_con[i % len(r_con)]) for i, e in enumerate(e_con)}
    build = {(e, r) for e in e_con for r in r_con} - held
    kinds = {"G-pair": held,
             "G-entity": {(e, r) for e in e_eval for r in r_con},
             "G-relation": {(e, r) for e in e_con for r in r_new},
             "G-joint": {(e, r) for e in e_eval for r in r_new},
             "single-object stratum, new relation": {(e, r) for e in e_con + e_eval for r in s_new}}
    evaluated = set().union(*kinds.values())
    admission = ({(e, r) for e in e_eval for r in d["admission_only"]}      # entity references
                 | {(e, r) for e in e_adm for r in r_new})                  # relation references
    assert not (admission & evaluated) and not (build & evaluated)
    per_entity = min(sum((e, r) in build for r in r_con) for e in e_con)
    per_relation = min(sum((e, r) in build for e in e_con) for r in r_con)
    collisions = []
    for a, b in itertools.combinations(rels, 2):
        hit = sum(bool(set(snap[e]["values"][a]) & set(snap[e]["values"][b])) for e in ents)
        if hit / len(ents) >= COLLISION_FLAG:
            collisions.append([a, b, hit, len(ents)])
    report[name] = {"entities_with_all_relations": len(ents), "usable_after_reserve": usable,
                    "needed": 3 * n, "construction_relations": r_con, "new_relations": r_new,
                    "cells": {k: len(v) for k, v in kinds.items()},
                    "build_pairs": len(build), "min_build_relations_per_entity": per_entity,
                    "min_build_entities_per_relation": per_relation,
                    "admission_pairs": len(admission), "object_collisions": collisions}
    print(f"\n{name}: {len(ents)} entities have all {len(rels)} relations; "
          f"{usable} after reserve; {3 * n} needed")
    print(f"  construction relations {r_con}; new relations {r_new}")
    print(f"  cells {report[name]['cells']}; build pairs {len(build)} "
          f"(min {per_entity} relations per entity, {per_relation} entities per relation)")
    print(f"  admission pairs {len(admission)}, none evaluated; object collisions: {collisions or 'none'}")
(here / "split_check.json").write_text(json.dumps(report, indent=1))
