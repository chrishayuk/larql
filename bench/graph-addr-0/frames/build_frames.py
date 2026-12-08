"""GRAPH-ADDR-0 G22: assign every admitted sentence a frame by an explicit hand-written mapping. Model-free.

Definitions are in FRAMES.md, written first. No fuzzy matching: an unmapped or doubly mapped sentence fails.
Usage: build_frames.py
"""
import json, pathlib, collections
HERE = pathlib.Path(__file__).parent
SRC = HERE.parent / "templates-v2/templates_final_v4_tagged.json"
REJECTED = {"{S} has its capital in", "{S} counts among its official languages"}
NAMES = {"F01": "NP-COP", "F02": "NP-INCLUDE", "F03": "NP-CALLED", "F04": "POSS-COP", "F05": "POSS-INCLUDE", "F06": "IN-S",
         "F07": "AMONG", "F08": "S-PRED", "F09": "S-WHOSE", "F10": "LOOKUP-COP", "F11": "LOOKUP-INCLUDE", "F12": "LOOKUP-PRED",
         "F13": "Q-WHAT-COP", "F14": "Q-WHICH-COP", "F15": "Q-WH-VERB", "F16": "Q-WH-NAMEONE", "F17": "Q-NAME"}
M = """
F01 countries/currency/B1 countries/official_language/B1 countries/government_form/B1 countries/time_zone/B1.v3a
F01 countries/lowest_point/B1 countries/plug_type/B1 countries/plug_type/H1.v3b countries/capital/B1 countries/capital/S1
F01 countries/calling_code/B1 countries/internet_domain/B1 countries/highest_point/B1
F01 people/field/B1.v3a people/educated_at/B1.v3b people/award/B1.v3a people/notable_work/B1 people/language/Bs.v4a people/language/Hs.v4b
F02 countries/time_zone/B1.v3b people/occupation/B1.v3b people/field/B1.v3b people/award/B1.v3b people/language/Bs.v4b
F03 countries/currency/S1
F04 countries/currency/H1 countries/official_language/H1.v3a countries/government_form/H1 countries/time_zone/H1.v3a
F04 countries/lowest_point/H1 countries/capital/H1 countries/calling_code/H1 countries/internet_domain/H1.v3b countries/highest_point/H1
F04 people/occupation/H1 people/notable_work/H1
F05 people/occupation/B3.v3a people/field/B3.v3b people/award/B3.v3b people/notable_work/B3.v3a
F06 countries/currency/B3.v3a countries/official_language/H1.v3b countries/time_zone/B3.v3a countries/lowest_point/B3.v3a
F06 countries/plug_type/B3.v3a countries/highest_point/B3.v3a
F07 countries/official_language/Be.v4d people/award/H1.v3a people/language/Bs.v4e people/language/Hs.v4e
F08 countries/government_form/S1 countries/plug_type/H1.v3a countries/calling_code/Be.v4b countries/internet_domain/Be.v4b
F08 countries/internet_domain/Be.v4d countries/continent/B3.v3a countries/continent/B3.v3b countries/continent/H1.v3a countries/continent/H1.v3b
F08 people/field/H1.v3a people/field/H1.v3b people/educated_at/S1 people/educated_at/B3.v3a people/educated_at/H1.v3a people/award/B3.v3a
F09 countries/capital/Be.v4b
F10 countries/currency/H3 countries/official_language/H3 countries/government_form/H3 countries/time_zone/H3.v3a countries/time_zone/H3.v3b
F10 countries/lowest_point/H3 countries/plug_type/H3.v3a countries/capital/H3 countries/calling_code/H3 countries/internet_domain/H3
F10 countries/highest_point/H3 people/field/H3.v3a people/award/H3 people/notable_work/H3 people/language/Hs.v4d
F11 people/occupation/H3.v3a
F12 countries/plug_type/H3.v3b countries/continent/H3.v3a people/field/H3.v3b people/educated_at/H3.v3b
F13 countries/currency/B2 countries/official_language/B2 countries/government_form/H2 countries/time_zone/B2.v3a
F13 countries/lowest_point/B2 countries/lowest_point/H2.v3a countries/plug_type/B2.v3a countries/capital/B2 countries/calling_code/B2
F13 countries/internet_domain/B2 countries/highest_point/B2 countries/highest_point/H2.v3a
F13 people/occupation/B2.v3a people/field/B2.v3a people/award/B2.v3a people/notable_work/B2.v3a people/notable_work/B2.v3b
F13 people/language/Bq.v4a people/language/Hq.v4d
F14 countries/lowest_point/H2.v3b countries/capital/H2 countries/highest_point/H2.v3b
F15 countries/currency/H2 countries/government_form/B2 countries/calling_code/H2 countries/internet_domain/H2.v3a
F15 countries/internet_domain/H2.v3b countries/continent/B2 countries/continent/H2
F16 countries/time_zone/B2.v3b countries/plug_type/B2.v3b people/occupation/B2.v3b people/field/B2.v3b people/educated_at/B2.v3a
F16 people/award/B2.v3b people/language/Bq.v4b people/language/Bq.v4d people/language/Hq.v4c
F17 countries/official_language/H2 countries/time_zone/H2 countries/plug_type/H2 people/occupation/H2.v3a people/field/H2.v3a
F17 people/field/H2.v3b people/educated_at/H2 people/award/H2 people/notable_work/H2 people/language/Bq.v4c people/language/Hq.v4a
F17 people/language/Hq.v4b
"""
frame = {}
for line in M.strip().splitlines():
    f, *ids = line.split()
    for i in ids:
        assert i not in frame, f"{i} mapped twice"
        frame[i] = f
T = json.load(open(SRC)); sents = []
for r in T["relations"]:
    for t in r["templates"]:
        if t["text"] in REJECTED: continue
        sents.append({"id": t["id"], "domain": r["domain"], "relation": r["relation"], "stratum": r["stratum"], "tier": t["tier"], "text": t["text"]})
ids = {s["id"] for s in sents}
assert len(sents) == 135, len(sents)
assert ids == set(frame), (sorted(ids - set(frame)), sorted(set(frame) - ids))
for s in sents: s["frame"] = frame[s["id"]]
PILOT = {"primary_shared_object", "single_object"}
scopes = {"countries": lambda s: s["domain"] == "countries", "people": lambda s: s["domain"] == "people",
          "gq3_pilot": lambda s: s["domain"] == "countries" and s["stratum"] in PILOT}
out = {"status": "Fixed 2026-11-21 before any activation was decoded. Not to be used to select a decoder.", "frames": NAMES,
       "sentences": {s["id"]: {"frame": s["frame"], "tier": s["tier"], "text": s["text"]} for s in sents}, "scopes": {}}
lines = []
for name, pred in scopes.items():
    sc = [s for s in sents if pred(s)]
    build_frames = {s["frame"] for s in sc if s["tier"] == "build"}
    per = collections.OrderedDict(); novel = {}
    for s in sc:
        if s["tier"] != "heldout": continue
        n = s["frame"] not in build_frames; novel[s["id"]] = n
        d = per.setdefault(s["relation"], {"heldout": 0, "frame_novel": 0}); d["heldout"] += 1; d["frame_novel"] += n
    for r in {s["relation"] for s in sc} - set(per): per[r] = {"heldout": 0, "frame_novel": 0}
    unavailable = [r for r, d in per.items() if d["frame_novel"] == 0]
    out["scopes"][name] = {"build_frames": sorted(build_frames), "frame_novel": novel, "per_relation": per, "unavailable": unavailable,
                           "heldout": sum(d["heldout"] for d in per.values()), "frame_novel_total": sum(novel.values())}
    lines.append(f"== {name}: build frames {sorted(build_frames)}")
    lines.append(f"   held-out sentences {out['scopes'][name]['heldout']}, frame-novel {sum(novel.values())}")
    for r, d in per.items(): lines.append(f"   {r:20s} held-out {d['heldout']}  frame-novel {d['frame_novel']}")
    lines.append(f"   unavailable for the frame-novel analysis: {unavailable or 'none'}")
cnt = collections.Counter(s["frame"] for s in sents)
lines.insert(0, "frames: " + ", ".join(f"{f} {NAMES[f]} {cnt[f]}" for f in NAMES))
json.dump(out, open(HERE / "frames.json", "w"), indent=1)
open(HERE / "frames_output.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
