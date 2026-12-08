#!/usr/bin/env python3
"""GRAPH-ADDR-0: does the country snapshot give enough independently usable relations?

Annotation-only. Optionally counts name tokens with a tokenizer file (no model is loaded).
No exclusion list is opened: the excluded held-out subjects are handled as a worst-case bound.
"""
import collections
import itertools
import json
import sys
from pathlib import Path

HELD_OUT_BOUND = 30          # GW-V2 held-out subjects, subtracted as a worst case, never read
TARGET_ENTITIES = 60
DEPENDENCE_FLAG = 0.15
MIN_APPLY = 150

here = Path(__file__).parent
snap = json.loads((here / "countries_snapshot.json").read_text())
countries = snap["countries"]
table = {}
for cid, c in countries.items():
    values = {k: dict(v) for k, v in c.get("values", {}).items()}
    dates = [v for v in values.pop("inception", {}) if "T" in v and v[:1] in "+-0123456789"]
    cents = {str((int(v.lstrip("+-").split("-")[0]) - 1) // 100 + 1) for v in dates if not v.startswith("-")}
    if cents:
        values["inception_century"] = {x: x for x in cents}
    table[cid] = values
relations = sorted({r for v in table.values() for r in v})
n = len(table)
report = {"countries": n, "relations": {}}


def single(cid, r):
    v = table[cid].get(r, {})
    return next(iter(v.values())) if len(v) == 1 else None


print(f"countries {n}")
print(f"{'relation':18} {'any':>4} {'single':>6} {'objects':>7} {'shared':>6} {'solo':>5} {'top':>5} {'name-in-obj':>11}")
for r in relations:
    has = [(c, v[r]) for c, v in table.items() if r in v]
    singles = [next(iter(v.values())) for _, v in has if len(v) == 1]
    counts = collections.Counter(o for _, v in has for o in v.values())
    shared = sum(1 for x in counts.values() if x >= 2)
    solo = sum(1 for x in counts.values() if x == 1)
    top = max(counts.values()) / len(has)
    leak = sum(any(countries[c]["label"].lower() in o.lower() for o in v.values()) for c, v in has) / len(has)
    report["relations"][r] = {"any": len(has), "single": len(singles), "objects": len(counts),
                              "shared_objects": shared, "singleton_objects": solo,
                              "top_share": round(top, 3), "subject_name_in_object": round(leak, 3)}
    print(f"{r:18} {len(has):4d} {len(singles):6d} {len(counts):7d} {shared:6d} {solo:5d} {top:5.2f} {leak:11.2f}")

usable = [r for r in relations if report["relations"][r]["any"] >= MIN_APPLY]
print(f"\nrelations applying to at least {MIN_APPLY} countries: {len(usable)}: {', '.join(usable)}")
ranked = sorted(usable, key=lambda r: -report["relations"][r]["any"])
for size in (6, 8, 10, 12, 14):
    if size > len(ranked):
        continue
    combo = ranked[:size]            # the most widely applying relations; not an exhaustive search
    count = sum(all(r in table[c] for r in combo) for c in table)
    print(f"  top {size:2d} relations all apply to {count} countries (>= {count - HELD_OUT_BOUND} after the worst-case exclusion)")
    report.setdefault("applicability", {})[size] = [count, list(combo)]

def loo_gain(a, b):
    pairs = [(single(c, a), single(c, b)) for c in table if single(c, a) and single(c, b)]
    if len(pairs) < 40:
        return None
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
    return (cond - base) / len(pairs)


print("\ndependence (leave-one-out gain predicting column object from row object), flagged pairs:")
flags = []
for a, b in itertools.permutations(usable, 2):
    g = loo_gain(a, b)
    if g is not None and g >= DEPENDENCE_FLAG:
        flags.append((a, b, round(g, 2)))
        print(f"  {a} -> {b}: {g:.2f}")
report["dependent_pairs"] = flags

print("\nsame object under two relations of one country (answer could stand in for the other relation):")
collide = []
for a, b in itertools.combinations(usable, 2):
    both = [c for c in table if a in table[c] and b in table[c]]
    hit = sum(bool(set(table[c][a]) & set(table[c][b])) for c in both)
    if both and hit / len(both) >= 0.02:
        collide.append((a, b, round(hit / len(both), 3)))
        print(f"  {a} / {b}: {hit}/{len(both)}")
report["object_collisions"] = collide

if len(sys.argv) > 1:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(sys.argv[1])
    lens = collections.Counter(len(tok.encode(" " + c["label"], add_special_tokens=False).ids)
                               for c in countries.values())
    print("\nname token counts:", dict(sorted(lens.items())))
    report["name_token_counts"] = dict(sorted(lens.items()))
(here / "countries_feasibility.json").write_text(json.dumps(report, indent=1, sort_keys=True))
