#!/usr/bin/env python3
"""GRAPH-ADDR-0 G7: does the people snapshot support a crossed entity x relation design?

Annotation-only. Optionally counts name tokens with a tokenizer file (no model is loaded).
"""
import collections
import itertools
import json
import sys
from pathlib import Path

MIN_RELATIONS = 6
MAX_RELATIONS_SEARCHED = 8
MIN_SHARED_OBJECTS = 2      # objects held by at least two entities, per relation
DEPENDENCE_FLAG = 0.15      # leave-one-out accuracy gain that marks a dependent pair
TARGET_ENTITIES = 120       # construction + admission-only + evaluation, about 40 each

here = Path(__file__).parent
snap = json.loads((here / "snapshot.json").read_text())
people = snap["people"]


def century(stamp):
    sign = -1 if stamp.startswith("-") else 1
    year = int(stamp.lstrip("+-").split("-")[0]) * sign
    return str((year - 1) // 100 + 1) if year > 0 else f"BC{(-year) // 100 + 1}"


table = {}
for pid, person in people.items():
    values = {k: dict(v) for k, v in person.get("values", {}).items()}
    for src, dst in (("birth_date", "birth_century"), ("death_date", "death_century")):
        cents = {century(v) for v in values.get(src, {}) if v[:1] in "+-0123456789" and "T" in v}
        if cents:
            values[dst] = {c: c for c in cents}
        values.pop(src, None)
    table[pid] = values

relations = sorted({r for v in table.values() for r in v})
n = len(table)
report = {"people": n, "relations": {}}
print(f"people {n}")
print(f"{'relation':16} {'any':>5} {'single':>6} {'objects':>7} {'shared>=2':>9} {'top share':>9}")
for r in relations:
    has = [v[r] for v in table.values() if r in v]
    single = [next(iter(v.values())) for v in has if len(v) == 1]
    counts = collections.Counter(single)
    shared = sum(1 for c in counts.values() if c >= 2)
    top = max(counts.values()) / len(single) if single else 0
    report["relations"][r] = {"any": len(has), "single": len(single), "objects": len(counts),
                              "shared_objects": shared, "top_share": round(top, 3)}
    print(f"{r:16} {len(has):5d} {len(single):6d} {len(counts):7d} {shared:9d} {top:9.2f}")


def single_value(pid, r):
    v = table[pid].get(r, {})
    return next(iter(v.values())) if len(v) == 1 else None


def complete(rels):
    return [p for p in table if all(single_value(p, r) is not None for r in rels)]


best = {}
for size in range(MIN_RELATIONS, MAX_RELATIONS_SEARCHED + 1):
    scored = sorted(((len(complete(c)), c) for c in itertools.combinations(relations, size)), reverse=True)
    best[size] = scored[:3]
    print(f"\nbest sets of {size} relations (entities with exactly one value for every relation):")
    for count, combo in scored[:3]:
        print(f"  {count:4d}  {', '.join(combo)}")
report["best_sets"] = {str(k): [[c, list(s)] for c, s in v] for k, v in best.items()}


def loo_gain(ents, a, b):
    """How much better b's object is predicted from a's object than from b's majority alone."""
    pairs = [(single_value(p, a), single_value(p, b)) for p in ents]
    overall = collections.Counter(y for _, y in pairs)
    by_a = collections.defaultdict(collections.Counter)
    for x, y in pairs:
        by_a[x][y] += 1
    cond = base = 0
    for x, y in pairs:
        rest = overall.copy(); rest[y] -= 1
        base += rest.most_common(1)[0][0] == y
        local = by_a[x].copy(); local[y] -= 1
        guess = local.most_common(1)[0][0] if sum(local.values()) else rest.most_common(1)[0][0]
        cond += guess == y
    return (cond - base) / len(pairs), base / len(pairs)


count, chosen = best[MIN_RELATIONS][0]
ents = complete(chosen)
print(f"\nchosen set ({count} entities): {', '.join(chosen)}")
print("dependence: gain in leave-one-out accuracy predicting column from row")
print(" " * 16 + "".join(f"{r[:9]:>10}" for r in chosen))
flags = []
for a in chosen:
    row = []
    for b in chosen:
        if a == b:
            row.append("        - "); continue
        gain, _ = loo_gain(ents, a, b)
        row.append(f"{gain:10.2f}")
        if gain >= DEPENDENCE_FLAG:
            flags.append((a, b, round(gain, 2)))
    print(f"{a:16}" + "".join(row))
report["chosen"] = {"relations": list(chosen), "entities": count, "dependent_pairs": flags,
                    "meets_target": count >= TARGET_ENTITIES}
print("dependent pairs (gain >= %.2f): %s" % (DEPENDENCE_FLAG, flags or "none"))
for r in chosen:
    counts = collections.Counter(single_value(p, r) for p in ents)
    shared = sum(1 for c in counts.values() if c >= 2)
    solo = sum(1 for c in counts.values() if c == 1)
    print(f"  {r:16} objects={len(counts):3d} shared>=2={shared:3d} singletons={solo:3d} "
          f"ok={shared >= MIN_SHARED_OBJECTS}")

labels = [people[p]["label"] for p in ents]
print(f"\nnames: {len(labels)} entities, {len(set(labels))} distinct labels")
via = collections.Counter(v for p in ents for v in people[p]["selected_via"])
print("selected via:", dict(via.most_common()))
if len(sys.argv) > 1:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(sys.argv[1])
    lens = collections.Counter(len(tok.encode(" " + name, add_special_tokens=False).ids) for name in labels)
    print("name token counts:", dict(sorted(lens.items())))
    report["name_token_counts"] = dict(sorted(lens.items()))
# --- Applicability-based crossing -------------------------------------------------------------
# Decoding an address needs the relation to APPLY to the entity (at least one annotated value).
# A unique object matters only for the object-sharing control and for a later encode stage.
NON_PLACE_TIME = ["occupation", "field", "educated_at", "employer", "award", "movement",
                  "notable_work", "influenced_by", "language", "native_language"]


def applicable(rels):
    return [p for p in table if all(r in table[p] for r in rels)]


print("\napplicability-based crossing (entities with at least one value for every relation):")
app = {}
for size in (6, 8, 9, 10, 12):
    scored = sorted(((len(applicable(c)), c) for c in itertools.combinations(relations, size)),
                    reverse=True)[:1]
    for count, combo in scored:
        app[size] = [count, list(combo)]
        print(f"  {size:2d} relations: {count:4d}  {', '.join(combo)}")
print("restricted to relations whose objects are neither places nor dates:")
kind = {}
for size in (4, 5, 6, 7):
    count, combo = max((len(applicable(c)), c) for c in itertools.combinations(NON_PLACE_TIME, size))
    kind[size] = [count, list(combo)]
    print(f"  {size:2d} relations: {count:4d}  {', '.join(combo)}")
one_class = sum(1 for p in people.values() if len(p["selected_via"]) == 1)
print(f"people selected through exactly one occupation class: {one_class} of {n}")
print("occupation values per person:", dict(sorted(collections.Counter(
    min(len(v.get("occupation", {})), 6) for v in table.values()).items())), "(6 = six or more)")
report["applicability"] = {"all_relations": app, "non_place_time": kind,
                           "single_occupation_class": one_class}
(here / "people_feasibility.json").write_text(json.dumps(report, indent=1, sort_keys=True))
