#!/usr/bin/env python3
"""GRAPH-ADDR-0 G14: tokenizer-only checks of templates_v3_merged.json (v2 passes plus ALL unreviewed v3 candidates). No model is loaded.

Usage: check_templates_v3.py TOKENIZER.json
Reports token length, subject-to-end distance and final token for placeholder subjects of 1, 2 and 4
tokens, and how well each of those features alone identifies the relation (the strength a
length-only or position-only baseline will have), per domain.
"""
import collections
import itertools
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

here = Path(__file__).parent
spec = json.loads((here / "templates_v3_merged.json").read_text())
tok = Tokenizer.from_file(sys.argv[1])
SUBJECTS = {1: "Entity", 2: "Zzq", 4: "Vexlorinth"}     # neutral strings, in no bank
STOP = set("the of a an in to at for by is was its it their they there one that and you do does did what which "
           "where on as with from name question answer country historical figure looked up found i used use".split())
CORE = ("build", "heldout")


def measure(text, subj):
    full = text.replace("{S}", subj)
    enc = tok.encode(full, add_special_tokens=True)
    s0 = text.index("{S}")
    s1 = s0 + len(subj)
    span = [i for i, (a, b) in enumerate(enc.offsets) if b > a and a < s1 and b > s0]
    return {"length": len(enc.ids), "subject_tokens": len(span), "subject_first": span[0],
            "distance": len(enc.ids) - 1 - span[-1], "final": enc.tokens[-1]}


def words(text):
    t = text.replace("{S}'s", " ").replace("{S}", " ").lower()
    for ch in "?:.,":
        t = t.replace(ch, " ")
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in t.split()} - STOP


rows = []
for r in spec["relations"]:
    for t in r["templates"]:
        m = {n: measure(t["text"], s) for n, s in SUBJECTS.items()}
        for n in SUBJECTS:
            assert m[n]["subject_tokens"] == n, (t["id"], n, m[n])
        rows.append({"id": t["id"], "domain": r["domain"], "relation": r["relation"], "tier": t["tier"],
                     "declared": t["subject_position"], "question": t["question"], "text": t["text"],
                     "m": m, "words": sorted(words(t["text"]))})


def in_sample(items, key):
    """Best accuracy of any rule relation = f(feature), fitted and scored on the same templates."""
    groups = collections.defaultdict(collections.Counter)
    for x in items:
        groups[key(x)][x["relation"]] += 1
    return sum(max(c.values()) for c in groups.values()) / len(items)


def leave_one_out(items, key):
    hit = 0.0
    for i, x in enumerate(items):
        c = collections.Counter(y["relation"] for j, y in enumerate(items) if j != i and key(y) == key(x))
        if c:
            top = max(c.values())
            best = [k for k, v in c.items() if v == top]
            hit += (x["relation"] in best) / len(best)
        else:
            hit += 1 / len({y["relation"] for y in items})
    return hit / len(items)


def transfer(fit, score, key):
    """Fit feature -> most common relation on `fit`, score on `score`; ties and unseen values share credit."""
    groups = collections.defaultdict(collections.Counter)
    for x in fit:
        groups[key(x)][x["relation"]] += 1
    nrel = len({x["relation"] for x in fit})
    hit = 0.0
    for x in score:
        c = groups.get(key(x))
        if not c:
            hit += 1 / nrel
            continue
        top = max(c.values())
        best = [k for k, v in c.items() if v == top]
        hit += (x["relation"] in best) / len(best)
    return hit / len(score)


report = {"subjects": SUBJECTS, "templates": rows, "baselines": {}, "flags": {}, "overlap": {}}
out = []
P = out.append
for dom in ("countries", "people"):
    core = [x for x in rows if x["domain"] == dom and x["tier"] in CORE]
    rels = sorted({x["relation"] for x in core})
    P(f"\n== {dom}: {len(rels)} relations, {len(core)} core templates, chance {1/len(rels):.3f}")
    P(f"{'feature':30} {'subj':>5} {'build in':>9} {'build LOO':>10} {'held in':>8} {'held LOO':>9} {'build->held':>12}")
    feats = {"length": lambda n: (lambda x: x["m"][n]["length"]),
             "final token": lambda n: (lambda x: x["m"][n]["final"]),
             "subject-to-end distance": lambda n: (lambda x: x["m"][n]["distance"]),
             "length + distance + final": lambda n: (lambda x: (x["m"][n]["length"], x["m"][n]["distance"], x["m"][n]["final"]))}
    report["baselines"][dom] = {"chance": 1 / len(rels)}
    b = [x for x in core if x["tier"] == "build"]
    h = [x for x in core if x["tier"] == "heldout"]
    for name, mk in feats.items():
        for n in SUBJECTS:
            k = mk(n)
            vals = [in_sample(b, k), leave_one_out(b, k), in_sample(h, k), leave_one_out(h, k), transfer(b, h, k)]
            report["baselines"][dom][f"{name} | subject {n} tok"] = dict(zip(
                ["build_in_sample", "build_loo", "heldout_in_sample", "heldout_loo", "build_to_heldout"], vals))
            P(f"{name:30} {n:>5} {vals[0]:>9.3f} {vals[1]:>10.3f} {vals[2]:>8.3f} {vals[3]:>9.3f} {vals[4]:>12.3f}")
    # mixed subject lengths: every template with every subject length, feature without knowing the subject length
    def expand(items):
        return [dict(x, m={0: x["m"][n]}) for x in items for n in SUBJECTS]
    bm, hm = expand(b), expand(h)
    for name, mk in feats.items():
        k = mk(0)
        v = transfer(bm, hm, k)
        report["baselines"][dom][f"{name} | mixed subject lengths"] = {"build_to_heldout": v}
        P(f"{name:30} {'mixed':>5} {'':>9} {'':>10} {'':>8} {'':>9} {v:>12.3f}")

    # flags: a final token or a length (2-token subject) that only one relation has within a split
    flags = []
    for split, items in (("build", b), ("heldout", h)):
        for feat in ("final", "length"):
            by = collections.defaultdict(set)
            for x in items:
                by[x["m"][2][feat]].add(x["relation"])
            for x in items:
                if len(by[x["m"][2][feat]]) == 1:
                    flags.append({"id": x["id"], "split": split, "feature": feat, "value": x["m"][2][feat]})
    report["flags"][dom] = flags
    P(f"templates whose final token or length is unique to one relation in its split: "
      f"final {sum(f['feature']=='final' for f in flags)}, length {sum(f['feature']=='length' for f in flags)}")
    for f in flags:
        P(f"   {f['id']:36} {f['feature']:7} {f['value']}")
    finals = collections.Counter((x["tier"], x["m"][2]["final"]) for x in core)
    P("final tokens (core): " + ", ".join(f"{t}:{f!r}x{c}" for (t, f), c in sorted(finals.items())))
    stress = [x for x in rows if x["domain"] == dom and x["tier"] == "stress"]
    P("stress-tier final tokens: " + ", ".join(f"{x['relation']}:{x['m'][2]['final']!r}" for x in stress))

    # lexical overlap
    ov = {}
    P("content words, build vs held-out, per relation (shared / build-only / held-only):")
    for r in rels:
        bw = set().union(*(x["words"] for x in b if x["relation"] == r))
        hw = set().union(*(x["words"] for x in h if x["relation"] == r))
        sw = set().union(*(x["words"] for x in stress if x["relation"] == r)) if any(x["relation"] == r for x in stress) else set()
        ov[r] = {"shared": sorted(bw & hw), "build_only": sorted(bw - hw), "heldout_only": sorted(hw - bw),
                 "jaccard": len(bw & hw) / max(1, len(bw | hw)), "stress_shared_with_build": sorted(sw & bw)}
        P(f"   {r:18} J={ov[r]['jaccard']:.2f} shared={sorted(bw & hw)} build-only={sorted(bw - hw)} held-only={sorted(hw - bw)} stress∩build={sorted(sw & bw)}")
    cross = {}
    allw = {r: set().union(*(x["words"] for x in core if x["relation"] == r)) for r in rels}
    for a, c in itertools.combinations(rels, 2):
        s = allw[a] & allw[c]
        if s:
            cross[f"{a} / {c}"] = sorted(s)
    P("content words shared between relations: " + (json.dumps(cross) if cross else "none"))
    report["overlap"][dom] = {"per_relation": ov, "between_relations": cross}

P("\nper template (2-token subject): length, distance, final")
for x in rows:
    m = x["m"][2]
    P(f"  {x['id']:36} len={m['length']:>3} dist={m['distance']:>3} final={m['final']!r:10} {x['text']}")
text = "\n".join(out)
print(text)
(here / "check_output_v3.txt").write_text(text + "\n")
(here / "template_check_v3.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
