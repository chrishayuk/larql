#!/usr/bin/env python3
"""GQ1 supplement, added AFTER the first-token results were seen (not in the pre-fixed rules).

First-token scoring fails when the model begins with an article or a quotation mark. This rescoring
decodes the four-token greedy continuation and counts it valid if it contains a distinctive word of
any annotated value. Four tokens can still be too few for long answers.
"""
import collections
import json
import os
from pathlib import Path

from tokenizers import Tokenizer

OUT = Path(os.path.expanduser("~/chris-models/graph-addr-0-qual"))
feas = Path(__file__).parent.parent / "feasibility"
tok = Tokenizer.from_file(os.path.expanduser("~/chris-models/gemma3-4b-it.vindex3/tokenizer.json"))
ents = {**json.loads((feas / "countries_snapshot.json").read_text())["countries"],
        **json.loads((feas / "snapshot.json").read_text())["people"]}
STOP = {"the", "of", "and", "a", "in", "de", "la", "for", "to", "university", "prize", "award", "medal", "national", "type"}


def keys(label):
    return {w for w in label.lower().replace(",", " ").replace("(", " ").replace(")", " ").split() if w not in STOP and len(w) > 2}


rows, show = [], collections.defaultdict(list)
for k in range(3):
    cells = {c["id"]: c for c in json.loads((OUT / f"gq1-shard{k}.json").read_text())["cells"]}
    for r in map(json.loads, open(OUT / f"gq1-shard{k}.jsonl")):
        m = cells[r["id"]]["meta"]
        text = tok.decode(r["continuation"])
        valid = set().union(*(keys(l) for l in ents[m["entity"]]["values"][m["relation"]].values()))
        hit = any(w in text.lower() for w in valid)
        rows.append({**m, "hit": hit, "text": text})
        if m["tier"] == "build" and m["frame"] == "B1" and len(show[m["relation"]]) < 3:
            show[m["relation"]].append((ents[m["entity"]]["label"], text.strip(), hit))
report = {}
print(f"{'relation':20} {'tier':8} {'phrase':18} {'n':>3} {'answer in continuation':>22}")
for rel in sorted({r["relation"] for r in rows}):
    for tier in ("build", "natural", "stress"):
        sel = [r for r in rows if r["relation"] == rel and r["tier"] == tier and (tier == "build" or True)]
        held = [r for r in sel if r["frame"].startswith("H")]
        if not sel:
            continue
        rate = sum(r["hit"] for r in held) / len(held)
        report[f"{rel}/{tier}"] = {"phrase": sel[0]["phrase"], "n_heldout_frames": len(held), "answer_in_continuation": round(rate, 3)}
        print(f"{rel:20} {tier:8} {sel[0]['phrase']:18} {len(held):3d} {rate:22.2f}")
print("\nby frame (build phrase):", {f: round(sum(r["hit"] for r in rows if r["tier"] == "build" and r["frame"] == f) / sum(1 for r in rows if r["tier"] == "build" and r["frame"] == f), 2) for f in ("B1", "B2", "B3", "H1", "H2", "H3")})
print("\nexamples, frame B1, build phrase:")
for rel, ex in show.items():
    print(f"  {rel}: " + " | ".join(f"{s} -> {t!r} {'ok' if h else '--'}" for s, t, h in ex))
Path(__file__).with_name("gq1_text_report.json").write_text(json.dumps(report, indent=1))
