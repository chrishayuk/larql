"""GRAPH-ADDR-0 GQ3: fix the 24 pilot countries, the split and the prompt counts. Model-free, seeded.

Pool: GW-V2 training subjects that are allowed (all relations annotated, not GW-V2 held-out), minus the 8 GQ1
construction countries (their answers were already seen in GQ1). Nothing about any model is read.
Usage: select_entities.py OUT.json
"""
import json, random, sys, pathlib, collections, math
from tokenizers import Tokenizer
H = pathlib.Path(__file__).parent; SEED = 20261122
PRIMARY = ["currency", "official_language", "government_form", "time_zone", "lowest_point"]
SINGLE = ["capital", "calling_code", "internet_domain", "highest_point"]
ADM = ["anthem", "driving_side"]
snap = json.load(open(H.parent / "feasibility/countries_snapshot.json"))["countries"]
allowed = json.load(open(H.parent / "qual/country_entities_allowed.json"))
gq1 = set(json.load(open(H.parent / "qual/gq1_bank_manifest.json"))["construction_entities"]["countries"])
pool = sorted(q for q in allowed["gwv2_train_qids"] if q in set(allowed["allowed_qids"]) and q not in gq1)
# Surface-form exclusions, fixed before any run (r2): a name that needs the article "the" does not fit the
# sentences ("The capital of United Kingdom is"), and a name shared with another well-known entity is ambiguous.
NEEDS_ARTICLE = {"United Kingdom", "United Arab Emirates"}
AMBIGUOUS = {"Georgia"}
excluded_names = sorted(snap[q]["label"] for q in pool if snap[q]["label"] in NEEDS_ARTICLE | AMBIGUOUS)
pool = [q for q in pool if snap[q]["label"] not in NEEDS_ARTICLE | AMBIGUOUS]
assert all(all(snap[q]["values"].get(r) for r in PRIMARY + SINGLE + ADM) for q in pool)
rng = random.Random(SEED); order = pool[:]; rng.shuffle(order)
build, held = order[:16], order[16:24]
tok = Tokenizer.from_file(str(pathlib.Path.home() / "chris-models/gemma3-4b-it.vindex3/tokenizer.json"))
ntok = lambda q: len(tok.encode(" " + snap[q]["label"], add_special_tokens=False).ids)
ntok0 = lambda q: len(tok.encode(snap[q]["label"], add_special_tokens=False).ids)
T = json.load(open(H.parent / "templates-v2/templates_final_v5.json"))["relations"]
rels = {r["relation"]: r for r in T if r["domain"] == "countries" and r["relation"] in PRIMARY + SINGLE}
counts = {r: {"build": sum(t["tier"] == "build" for t in rels[r]["templates"]), "heldout": sum(t["tier"] == "heldout" for t in rels[r]["templates"]),
              "stress_not_used": sum(t["tier"] == "stress" for t in rels[r]["templates"])} for r in PRIMARY + SINGLE}
per_entity = sum(c["build"] + c["heldout"] for c in counts.values())
share = {}
for r in PRIMARY + SINGLE:
    owners = collections.defaultdict(set)
    for q in build + held:
        for v in snap[q]["values"][r]: owners[v].add(q)
    share[r] = {"entities_sharing_an_object": len({q for o in owners.values() if len(o) > 1 for q in o}), "distinct_objects": len(owners)}
out = {"seed": SEED, "pool_size": len(pool), "build": build, "heldout": held,
       "labels": {q: snap[q]["label"] for q in build + held}, "name_tokens": {q: ntok(q) for q in build + held}, "name_tokens_sentence_initial": {q: ntok0(q) for q in build + held}, "excluded_surface_form": excluded_names,
       "relations": {"primary": PRIMARY, "single_object": SINGLE, "admission": ADM}, "sentences_per_relation": counts,
       "prompts": {"evaluated_per_entity": per_entity, "admission_per_entity": 19, "total": 24 * (per_entity + 19)},
       "object_sharing_in_pilot": share,
       "interaction_test_units": {"build_pairs": 16 * 9, "entity_permutations": math.factorial(16), "relation_permutations": math.factorial(9)}}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: out[k] for k in ("pool_size", "prompts", "sentences_per_relation", "object_sharing_in_pilot")}, indent=1))
print("build", [out["labels"][q] for q in build]); print("held", [out["labels"][q] for q in held])
print("name tokens", collections.Counter(out["name_tokens"].values()), "initial", collections.Counter(out["name_tokens_sentence_initial"].values()), excluded_names)
