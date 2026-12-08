#!/usr/bin/env python3
"""GQ1 step 2: build the template-behaviour bank from semantically admitted phrases only.

Unedited model, natural inference, no activation kept. Construction-only entities (GQ1-rules.md).
A relation enters only with an admitted build phrase; natural and stress phrases enter only if
admitted. Valid answers are every annotated value of the (entity, relation) pair.
"""
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "qual_common"))
from plan import Builder  # noqa: E402

SEED = 20261121
ENTITIES_PER_DOMAIN = 8
SHARDS = 3
CONTAINER = os.path.expanduser("~/chris-models/gemma3-4b-it.vindex3")
here = Path(__file__).parent
feas = here.parent / "feasibility"
admitted = json.loads((here / "admitted_phrases.json").read_text())
frames = json.loads((here.parent / "templates" / "templates.json").read_text())["frames"]
PEOPLE_RELS = ["occupation", "field", "educated_at", "award", "notable_work", "language",
               "citizenship", "birthplace", "deathplace", "burial_place"]

rng = random.Random(SEED)
countries = json.loads((feas / "countries_snapshot.json").read_text())["countries"]
people = json.loads((feas / "snapshot.json").read_text())["people"]
train = json.loads((here / "country_entities_allowed.json").read_text())["gwv2_train_qids"]
complete_people = sorted(p for p, v in people.items() if all(r in v.get("values", {}) for r in PEOPLE_RELS)
                         and v["label"] != p)          # drop entries with no English label
chosen = {"countries": rng.sample(sorted(train), ENTITIES_PER_DOMAIN),
          "people": rng.sample(complete_people, ENTITIES_PER_DOMAIN)}
source = {"countries": countries, "people": people}

b = Builder(CONTAINER, continuation_tokens=4, top_k=16)
for key, rel in admitted["relations"].items():
    dom, name = key.split("/")
    if not rel["build"]:
        continue
    for qid in chosen[dom]:
        ent = source[dom][qid]
        valid = [b.first_token(label) for label in ent["values"][name].values()]
        for frame in frames:
            for tier in ("build", "natural", "stress"):
                phrase = rel[tier]
                if not phrase or (tier != "build" and frame["split"] != "heldout"):
                    continue
                text = frame["text"].replace("{R}", phrase).replace("{S}", ent["label"])
                b.add(f"{key}/{qid}/{frame['id']}/{tier}", text, ent["label"], phrase, f"{qid}/{name}", valid,
                      {"domain": dom, "relation": name, "entity": qid, "frame": frame["id"], "tier": tier,
                       "phrase": phrase, "valid_values": len(ent["values"][name])})
out = Path(os.path.expanduser("~/chris-models/graph-addr-0-qual"))
cells = b.cells
manifest = {"seed": SEED, "cells": len(cells), "skipped": b.skipped, "construction_entities": chosen,
            "labels": {d: [source[d][q]["label"] for q in qs] for d, qs in chosen.items()},
            "tokens": sum(len(c["token_ids"]) for c in cells), "shards": {}}
rng.shuffle(cells)
for k in range(SHARDS):
    b.cells = cells[k::SHARDS]
    manifest["shards"][f"gq1-shard{k}.json"] = b.write(out / f"gq1-shard{k}.json")
(here / "gq1_bank_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in manifest.items() if k != "shards"}, indent=1, ensure_ascii=False)[:1800])
