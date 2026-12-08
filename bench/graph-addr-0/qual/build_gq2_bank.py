"""GRAPH-ADDR-0 GQ2: build the 20-prompt capture smoke bank. Model-free, seeded, deterministic.

Entities: the GQ1 construction entities only. Sentences: admitted, tagged templates. DRAFT until the owner freezes it.
Usage: build_gq2_bank.py OUT.json
"""
import json, hashlib, random, sys, pathlib
from tokenizers import Tokenizer
HERE = pathlib.Path(__file__).parent; SEED = 20261121
TPL = HERE.parent / "templates-v2/templates_final_v4_tagged.json"
TOK = pathlib.Path.home() / "chris-models/gemma3-4b-it.vindex3/tokenizer.json"
T = json.load(open(TPL)); m = json.load(open(HERE / "gq1_bank_manifest.json"))
ent = {d: m["labels"][d] for d in ("countries", "people")}
tok = Tokenizer.from_file(str(TOK)); rng = random.Random(SEED); cells = []
for dom, k in (("countries", 12), ("people", 8)):
    rels = [r for r in T["relations"] if r["domain"] == dom]; rng.shuffle(rels)
    want = [("build", False), ("heldout", False), ("build", True), ("heldout", True)]
    for i in range(k):
        r = rels[i % len(rels)]; tier, q = want[i % 4]
        c = [t for t in r["templates"] if t["tier"] == tier and t["question"] == q] or [t for t in r["templates"] if t["tier"] == tier]
        t = rng.choice(c); s = ent[dom][i % len(ent[dom])]; text = t["text"].replace("{S}", s)
        cells.append({"id": f"gq2/{len(cells):02d}", "template": t["id"], "domain": dom, "relation": r["relation"], "subject": s, "text": text,
                      "token_ids": tok.encode(text, add_special_tokens=True).ids, "tier": tier, "question": t["question"],
                      "subject_position": t["subject_position"], "stratum": r["stratum"], "final_token_unique": t["final_token_unique_in_domain"]})
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
doc = {"status": "DRAFT, NOT FROZEN. Not to be run before the owner has inspected and frozen it.", "seed": SEED,
       "container": str(TOK.parent), "templates_sha256": sha(TPL), "tokenizer_sha256": sha(TOK), "cells": cells}
json.dump(doc, open(sys.argv[1], "w"), indent=1)
