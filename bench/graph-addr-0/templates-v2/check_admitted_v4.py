#!/usr/bin/env python3
"""GRAPH-ADDR-0: length / position / final-token baselines on the ADMITTED template set only.

Usage: check_admitted_v4.py TOKENIZER.json     (run after admit_v4.py; reads templates_final_v4.json)
Tokenizer only; no model. Only template-qualified relations are scored. For each group (a whole domain, and
the countries' primary shared-object stratum alone) it reports how well prompt length, final token,
subject-to-end distance, and all three together identify the relation: fitted on build templates and scored
on held-out templates, and within each split by leave-one-template-out, for placeholder subjects of 1, 2
and 4 tokens and for mixed subject lengths, against chance.
"""
import collections
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

here = Path(__file__).parent
spec = json.loads((here / "templates_final_v4.json").read_text())
tok = Tokenizer.from_file(sys.argv[1])
SUBJECTS = {1: "Entity", 2: "Zzq", 4: "Vexlorinth"}     # neutral strings, in no bank


def measure(text, subj):
    enc = tok.encode(text.replace("{S}", subj), add_special_tokens=True)
    s0 = text.index("{S}")
    s1 = s0 + len(subj)
    span = [i for i, (a, b) in enumerate(enc.offsets) if b > a and a < s1 and b > s0]
    return {"length": len(enc.ids), "subject_tokens": len(span), "distance": len(enc.ids) - 1 - span[-1], "final": enc.tokens[-1]}


rows, skipped = [], []
for r in spec["relations"]:
    if not r["qualified"]:
        skipped.append(f"{r['domain']}/{r['relation']}")
        continue
    for t in r["templates"]:
        if t["tier"] == "stress":
            continue
        m = {n: measure(t["text"], s) for n, s in SUBJECTS.items()}
        for n in SUBJECTS:
            assert m[n]["subject_tokens"] == n, (t["id"], n, m[n])
        rows.append({"id": t["id"], "domain": r["domain"], "relation": r["relation"], "stratum": r["stratum"],
                     "tier": t["tier"], "text": t["text"], "m": m})


def credit(counter, relation, nrel):
    if not counter:
        return 1 / nrel
    top = max(counter.values())
    best = [k for k, v in counter.items() if v == top]
    return (relation in best) / len(best)


def loo(items, key):
    nrel = len({y["relation"] for y in items})
    return sum(credit(collections.Counter(y["relation"] for j, y in enumerate(items) if j != i and key(y) == key(x)),
                      x["relation"], nrel) for i, x in enumerate(items)) / len(items)


def transfer(fit, score, key):
    groups = collections.defaultdict(collections.Counter)
    for x in fit:
        groups[key(x)][x["relation"]] += 1
    nrel = len({x["relation"] for x in fit})
    return sum(credit(groups.get(key(x)), x["relation"], nrel) for x in score) / len(score)


FEATS = {"length": lambda n: (lambda x: x["m"][n]["length"]),
         "final token": lambda n: (lambda x: x["m"][n]["final"]),
         "subject-to-end distance": lambda n: (lambda x: x["m"][n]["distance"]),
         "all three": lambda n: (lambda x: (x["m"][n]["length"], x["m"][n]["distance"], x["m"][n]["final"]))}
GROUPS = [("countries, all qualified relations", lambda x: x["domain"] == "countries"),
          ("countries, primary shared-object stratum", lambda x: x["stratum"] == "primary_shared_object"),
          ("countries, single-object stratum", lambda x: x["stratum"] == "single_object"),
          ("people, all qualified relations", lambda x: x["domain"] == "people")]
report = {"subjects": SUBJECTS, "skipped_not_qualified": skipped, "groups": {}, "unique": {}}
out = [f"admitted core templates scored: {len(rows)}; relations not qualified and left out: {skipped or 'none'}"]
P = out.append
for gname, sel in GROUPS:
    core = [x for x in rows if sel(x)]
    b = [x for x in core if x["tier"] == "build"]
    h = [x for x in core if x["tier"] == "heldout"]
    rels = sorted({x["relation"] for x in core})
    if len(rels) < 2:
        continue
    chance = 1 / len(rels)
    P(f"\n== {gname}: {len(rels)} relations, {len(b)} build + {len(h)} held-out templates, chance {chance:.3f}")
    P(f"{'feature':26} {'subj':>5} {'build LOO':>10} {'held LOO':>9} {'build->held':>12}")
    g = report["groups"][gname] = {"relations": rels, "chance": chance, "build": len(b), "heldout": len(h), "baselines": {}}
    for name, mk in FEATS.items():
        for n in SUBJECTS:
            k = mk(n)
            v = [loo(b, k), loo(h, k), transfer(b, h, k)]
            g["baselines"][f"{name} | subject {n} tok"] = dict(zip(["build_loo", "heldout_loo", "build_to_heldout"], v))
            P(f"{name:26} {n:>5} {v[0]:>10.3f} {v[1]:>9.3f} {v[2]:>12.3f}")
        k = mk(0)
        bm = [dict(x, m={0: x["m"][n]}) for x in b for n in SUBJECTS]
        hm = [dict(x, m={0: x["m"][n]}) for x in h for n in SUBJECTS]
        v = transfer(bm, hm, k)
        g["baselines"][f"{name} | mixed subject lengths"] = {"build_to_heldout": v}
        P(f"{name:26} {'mixed':>5} {'':>10} {'':>9} {v:>12.3f}")
    worst = max(d["build_to_heldout"] for d in g["baselines"].values())
    g["worst_build_to_heldout"] = worst
    P(f"strongest build->held-out baseline: {worst:.3f} against chance {chance:.3f}")
    flags = []
    for split, items in (("build", b), ("heldout", h)):
        for feat in ("final", "length"):
            by = collections.defaultdict(set)
            for x in items:
                by[x["m"][2][feat]].add(x["relation"])
            flags += [{"id": x["id"], "split": split, "feature": feat, "value": x["m"][2][feat], "text": x["text"]}
                      for x in items if len(by[x["m"][2][feat]]) == 1]
    report["unique"][gname] = flags
    P(f"admitted templates whose final token or length (2-token subject) is unique to one relation in its split: "
      f"final {sum(f['feature'] == 'final' for f in flags)}, length {sum(f['feature'] == 'length' for f in flags)}")
    for f in flags:
        P(f"   {f['id']:36} {f['split']:8} {f['feature']:7} {f['value']!r:12} {f['text']}")
text = "\n".join(out)
print(text)
(here / "check_output_v4.txt").write_text(text + "\n")
(here / "template_check_v4.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
