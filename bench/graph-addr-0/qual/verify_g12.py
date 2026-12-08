#!/usr/bin/env python3
"""GRAPH-ADDR-0 G12: mechanical verification of the primary shared-object country relations.

Annotation-only. Applies the GW-V2 held-out exclusion by name from the split labels of the public
population file (subject names and split labels only; no prompt, result or outcome is read).
Prints counts, never the excluded names.
"""
import collections
import json
import sys
from pathlib import Path

PRIMARY = ["currency", "official_language", "government_form", "time_zone", "lowest_point", "plug_type"]
SINGLE = ["capital", "calling_code", "internet_domain", "highest_point"]
ADMISSION = ["borders", "driving_side", "anthem"]
MIN_COVERAGE = 150
MIN_SHARED_OBJECTS = 2
MIN_ENTITIES_EACH_WAY = 2

here = Path(__file__).parent
snap = json.loads((here.parent / "feasibility" / "countries_snapshot.json").read_text())["countries"]
split = collections.defaultdict(set)
for line in open(sys.argv[1]):
    row = json.loads(line)
    split[row["split"]].add(row["semantic_edge"]["subject"])
held_out = split["test"] | split["validation"]
labels = {c["label"] for c in snap.values()}
print(f"GW-V2 subjects: train {len(split['train'])}, held out {len(held_out)}; "
      f"matched to the snapshot by name: train {len(split['train'] & labels)}, held out {len(held_out & labels)}")
allrels = PRIMARY + SINGLE + ADMISSION
complete = {q: c for q, c in snap.items() if all(r in c.get("values", {}) for r in allrels)}
allowed = {q: c for q, c in complete.items() if c["label"] not in held_out}
train = {q: c for q, c in complete.items() if c["label"] in split["train"]}
print(f"countries with all {len(allrels)} relations: {len(complete)}; after the held-out exclusion: "
      f"{len(allowed)}; of which GW-V2 training subjects: {len(train)}")
report = {"complete": len(complete), "allowed": len(allowed), "train_complete": len(train), "relations": {}}
print(f"\n{'relation':18} {'coverage':>8} {'objects':>7} {'shared':>6} {'ents sharing':>12} {'ents alone':>10} "
      f"{'distinct sets':>13} {'name-in-obj':>11}  verdict")
for r in PRIMARY + SINGLE:
    coverage = sum(r in c.get("values", {}) for c in snap.values())
    counts = collections.Counter(o for c in allowed.values() for o in c["values"][r].values())
    shared = {o for o, n in counts.items() if n >= 2}
    sharing = sum(any(o in shared for o in c["values"][r].values()) for c in allowed.values())
    alone = sum(all(o not in shared for o in c["values"][r].values()) for c in allowed.values())
    sets = collections.Counter(frozenset(c["values"][r]) for c in allowed.values())
    leak = sum(any(c["label"].lower() in o.lower() for o in c["values"][r].values()) for c in allowed.values())
    ok = (coverage >= MIN_COVERAGE and len(shared) >= MIN_SHARED_OBJECTS
          and sharing >= MIN_ENTITIES_EACH_WAY and alone >= MIN_ENTITIES_EACH_WAY)
    verdict = "shared-object rule met" if ok else "NOT met"
    report["relations"][r] = {"coverage": coverage, "objects": len(counts), "shared_objects": len(shared),
                              "entities_sharing": sharing, "entities_alone": alone,
                              "distinct_value_sets": len(sets), "subject_name_in_object": leak, "rule_met": ok}
    print(f"{r:18} {coverage:8d} {len(counts):7d} {len(shared):6d} {sharing:12d} {alone:10d} "
          f"{len(sets):13d} {leak:11d}  {verdict}")
(here / "g12_verification.json").write_text(json.dumps(report, indent=1))
(here / "country_entities_allowed.json").write_text(json.dumps(
    {"rule": "all thirteen relations annotated; not a GW-V2 held-out subject",
     "allowed_qids": sorted(allowed), "gwv2_train_qids": sorted(train)}, indent=1))
