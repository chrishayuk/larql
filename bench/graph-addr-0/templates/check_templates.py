#!/usr/bin/env python3
"""GRAPH-ADDR-0: tokenizer-only checks of the draft paraphrase templates.

No model is loaded. Reads templates.json and a tokenizer file. Reports, per domain:
token length of every relation phrase, how well prompt length alone identifies the relation,
words each held-out phrase shares with the build phrase, words shared across relations,
the distance from the subject to the final position, and the final token.
"""
import collections
import itertools
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

STOP = {"the", "of", "a", "an", "in", "to", "at", "for", "by", "most", "that", "is", "used"}
KINDS = ("build", "natural", "stress")
PRIMARY = {"build": "build", "heldout": "natural"}
PROBE_SUBJECT = "Zzq"          # placeholder; only its position is used, never its length

here = Path(__file__).parent
spec = json.loads((here / "templates.json").read_text())
tok = Tokenizer.from_file(sys.argv[1])


def ids(text):
    return tok.encode(text, add_special_tokens=False).ids


def words(phrase):
    return {w for w in phrase.lower().replace("-", " ").split() if w not in STOP}


def frame_stats(frame, phrase):
    """Tokens before the subject, tokens after it, and the final token, for one filled template."""
    text = frame.replace("{R}", phrase)
    before, after = text.split("{S}")
    probe = ids(before + PROBE_SUBJECT + after)
    lead = len(ids(before.rstrip())) if before.strip() else 0
    subject_len = len(ids((" " if before else "") + PROBE_SUBJECT))
    return lead, len(probe) - lead - subject_len, tok.decode(probe[-1:])


report = {}
for domain, relations in spec["relations"].items():
    print(f"\n== {domain}: {len(relations)} relations ==")
    out = {"relations": {}, "frames": {}}
    print(f"{'relation':18} {'stratum':20} {'build':20} {'natural (primary)':20} {'stress':22} tok  natural/stress words shared with build")
    for name, rel in relations.items():
        lens = [len(ids(" " + rel[k])) for k in KINDS]
        shared = {k: sorted(words(rel["build"]) & words(rel[k])) for k in KINDS[1:]}
        out["relations"][name] = {"stratum": rel["stratum"], "tokens": dict(zip(KINDS, lens)), "shared_with_build": shared}
        print(f"{name:18} {rel['stratum']:20} {rel['build']:20} {rel['natural']:20} {rel['stress']:22} {lens}  "
              f"{shared['natural'] or '-'} / {shared['stress'] or '-'}")
    cross = []
    for (n1, r1), (n2, r2) in itertools.combinations(relations.items(), 2):
        both = set().union(*(words(r1[k]) for k in KINDS)) & set().union(*(words(r2[k]) for k in KINDS))
        if both:
            cross.append((n1, n2, sorted(both)))
    out["words_shared_across_relations"] = cross
    print("words shared across relations:", cross or "none")

    print(f"\n{'frame':4} {'split':8} {'phrase':8} {'len-only acc':>12} {'chance':>7} {'after-subject':>14}  final token")
    for frame in spec["frames"]:
        for kind in KINDS:
            stats = {n: frame_stats(frame["text"], r[kind]) for n, r in relations.items()}
            totals = collections.Counter(lead + after for lead, after, _ in stats.values())
            acc = sum(1 for _ in totals) / len(stats)      # one correct guess per distinct length
            after = sorted({s[1] for s in stats.values()})
            finals = sorted({s[2] for s in stats.values()})
            primary = PRIMARY[frame["split"]] == kind
            out["frames"][f"{frame['id']}/{kind}"] = {
                "primary": primary, "length_only_accuracy": round(acc, 3),
                "chance": round(1 / len(stats), 3), "tokens_after_subject": after, "final_tokens": finals}
            print(f"{frame['id']:4} {frame['split']:8} {kind:8} {acc:12.2f} {1 / len(stats):7.2f} "
                  f"{str(after):>14}  {finals}{'   PRIMARY' if primary else ''}")
    report[domain] = out
(here / "template_check.json").write_text(json.dumps(report, indent=1))
