"""GRAPH-ADDR-0 GQ3: build and validate the 1,920-prompt pilot bank. Model-free, deterministic. NOT FROZEN.

Reads pilot_entities.json, templates_final_v5.json, admitted_admission.json, frames.json, the snapshot and
the tokenizer file. Writes gq3_bank.json, bank_check.json and gq3_timing_pilot.json (not to be run).
Usage: build_bank.py [OUT_DIR]
"""
import collections, hashlib, json, pathlib, random, sys
from tokenizers import Tokenizer

H = pathlib.Path(__file__).parent
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else H
G = H.parent
TOKP = pathlib.Path.home() / "chris-models/gemma3-4b-it.vindex3/tokenizer.json"
SEED = 20261122
LAYERS, HIDDEN = 34, 2560

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

P = json.load(open(H / "pilot_entities.json"))
T = json.load(open(G / "templates-v2/templates_final_v5.json"))
A = json.load(open(G / "admission/admitted_admission.json"))["sentences"]
F = json.load(open(G / "frames/frames.json"))
snap = json.load(open(G / "feasibility/countries_snapshot.json"))["countries"]
tok = Tokenizer.from_file(str(TOKP))
PRIMARY, SINGLE = P["relations"]["primary"], P["relations"]["single_object"]
RELS = PRIMARY + SINGLE
ENTS = P["build"] + P["heldout"]

# pilot-scope frame novelty: no BUILD sentence of any pilot relation has the same frame
rel_of = lambda sid: sid.split("/")[1]
pilot_build_frames = {v["frame"] for k, v in F["sentences"].items() if k.startswith("countries/") and rel_of(k) in RELS and v["tier"] == "build"}

ev = []
for r in T["relations"]:
    if r["domain"] == "countries" and r["relation"] in RELS:
        for t in r["templates"]:
            if t["tier"] in ("build", "heldout"):
                fr = F["sentences"][t["id"]]["frame"]
                ev.append({"sentence": t["id"], "text": t["text"], "relation": r["relation"], "tier": t["tier"], "question": t["question"],
                           "stratum": "primary" if r["relation"] in PRIMARY else "single_object", "frame": fr,
                           "frame_novel": (t["tier"] == "heldout" and fr not in pilot_build_frames) if t["tier"] == "heldout" else None,
                           "final_token_unique": t["final_token_unique_in_domain"]})
ev.sort(key=lambda s: (RELS.index(s["relation"]), s["tier"], s["sentence"]))
adm = [{"sentence": "admission/" + k, "text": v["text"], "admission_kind": ("carrier" if v["kind"] == "carrier" else v["relation"]), "question": bool(v.get("question", False))}
       for k, v in sorted(A.items()) if v["pass"] and v.get("relation") != "borders"]
assert len(ev) == 61 and sum(s["tier"] == "build" for s in ev) == 29, len(ev)
assert collections.Counter(a["admission_kind"] for a in adm) == {"carrier": 11, "driving_side": 4, "anthem": 4}, collections.Counter(a["admission_kind"] for a in adm)

def cell(q, s, kind):
    name = snap[q]["label"]; text = s["text"].replace("{S}", name)
    assert s["text"].count("{S}") == 1
    c0 = s["text"].index("{S}"); c1 = c0 + len(name)
    enc = tok.encode(text, add_special_tokens=True)
    span = [i for i, (a, b) in enumerate(enc.offsets) if b > a and a < c1 and b > c0]
    assert span and span == list(range(span[0], span[-1] + 1))
    lo, hi = enc.offsets[span[0]][0], enc.offsets[span[-1]][1]
    # the span must cover the name exactly, allowing one leading space absorbed into the first token
    assert hi == c1 and (lo == c0 or (lo == c0 - 1 and text[lo] == " ")), (text, lo, hi, c0, c1)
    decoded = tok.decode([enc.ids[i] for i in span]).strip()
    n = len(enc.ids)
    d = {"id": None, "kind": kind, "entity": q, "label": name, "entity_split": "build" if q in P["build"] else "heldout",
         "sentence": s["sentence"], "text": text, "token_ids": enc.ids, "n_tokens": n,
         "subject_span": [span[0], span[-1]], "subject_position": span[-1], "final_position": n - 1,
         "subject_initial": c0 == 0, "ends_with_subject": span[-1] == n - 1, "subject_decodes_to_name": decoded == name,
         "prefix_text": s["text"][:c0], "anything_follows_subject": s["text"][c0 + 3:].strip() != "",
         "length_excluding_subject": n - len(span), "subject_to_end": n - 1 - span[-1],
         "final_token": enc.tokens[-1], "question": s["question"]}
    if kind == "evaluated":
        d.update({k: s[k] for k in ("relation", "tier", "stratum", "frame", "frame_novel", "final_token_unique")})
        d["objects"] = sorted(snap[q]["values"][s["relation"]].keys())
        d["object_labels"] = sorted(set(snap[q]["values"][s["relation"]].values()))
    else:
        d["admission_kind"] = s["admission_kind"]
    return d

cells = []
for q in ENTS:
    for s in ev: cells.append(cell(q, s, "evaluated"))
    for s in adm: cells.append(cell(q, s, "admission"))
for i, c in enumerate(cells): c["id"] = f"gq3/{i:04d}"

bank = {"status": "DRAFT, NOT FROZEN. GQ3 pilot bank; not to be run without a freeze and a GO.", "seed": SEED,
        "container": str(TOKP.parent), "tokenizer_sha256": sha(TOKP),
        "inputs_sha256": {"pilot_entities.json": sha(H / "pilot_entities.json"), "templates_final_v5.json": sha(G / "templates-v2/templates_final_v5.json"),
                          "admitted_admission.json": sha(G / "admission/admitted_admission.json"), "frames.json": sha(G / "frames/frames.json"),
                          "countries_snapshot.json": sha(G / "feasibility/countries_snapshot.json")},
        "entities": {"build": P["build"], "heldout": P["heldout"]}, "relations": {"primary": PRIMARY, "single_object": SINGLE},
        "cells": cells}
OUT.mkdir(parents=True, exist_ok=True)
json.dump(bank, open(OUT / "gq3_bank.json", "w"), indent=0, sort_keys=True)

# ---------------------------------------------------------------- validation
E = [c for c in cells if c["kind"] == "evaluated"]; AD = [c for c in cells if c["kind"] == "admission"]
allowed = json.load(open(G / "qual/country_entities_allowed.json"))
gq1 = set(json.load(open(G / "qual/gq1_bank_manifest.json"))["construction_entities"]["countries"])
excl_names = set(P["excluded_surface_form"])
def avail(rel):
    out = {}
    for tier in ("build", "heldout"):
        ss = {c["sentence"]: c for c in E if c["relation"] == rel and c["tier"] == tier and c["entity"] == ENTS[0]}
        out[tier] = {"non_initial_statement": sum(1 for c in ss.values() if not c["subject_initial"] and not c["question"]),
                     "non_initial_question": sum(1 for c in ss.values() if not c["subject_initial"] and c["question"]),
                     "initial": sum(1 for c in ss.values() if c["subject_initial"])}
    return out
av = {r: avail(r) for r in RELS}
unavailable = [r for r in RELS if any(av[r][t][k] == 0 for t in ("build", "heldout") for k in ("non_initial_statement", "non_initial_question"))]
tokens = sum(c["n_tokens"] for c in cells)
one = {c["sentence"]: c for c in cells if c["entity"] == ENTS[0]}
check = {
 "cells": len(cells), "evaluated": len(E), "admission": len(AD),
 "per_tier": dict(collections.Counter(c["tier"] for c in E)),
 "per_relation": {r: dict(collections.Counter(c["tier"] for c in E if c["relation"] == r and c["entity"] == ENTS[0])) for r in RELS},
 "admission_per_entity": dict(collections.Counter(c["admission_kind"] for c in AD if c["entity"] == ENTS[0])),
 "entities": {"build": len(P["build"]), "heldout": len(P["heldout"])},
 "all_subject_spans_decode_to_name": all(c["subject_decodes_to_name"] for c in cells),
 "no_excluded_entity": {"all_in_gwv2_train_and_allowed": all(q in allowed["gwv2_train_qids"] and q in allowed["allowed_qids"] for q in ENTS),
                        "none_gq1_construction": not (set(ENTS) & gq1), "none_surface_form_excluded": not ({snap[q]["label"] for q in ENTS} & excl_names)},
 "evaluated_sentences_ending_with_subject": sum(c["ends_with_subject"] for c in E),
 "evaluated_sentences_subject_initial": sum(c["subject_initial"] for c in one.values() if c["kind"] == "evaluated"),
 "evaluated_sentences_non_initial": sum(not c["subject_initial"] for c in one.values() if c["kind"] == "evaluated"),
 "admission_sentences": {"subject_initial": sum(c["subject_initial"] for c in one.values() if c["kind"] == "admission"),
                         "ending_with_subject": sum(c["ends_with_subject"] for c in one.values() if c["kind"] == "admission"),
                         "final_position_reference_pool": dict(collections.Counter(c["admission_kind"] for c in one.values() if c["kind"] == "admission" and not c["ends_with_subject"])),
                         "subject_reference_pool_non_initial": dict(collections.Counter(c["admission_kind"] for c in one.values() if c["kind"] == "admission" and not c["subject_initial"])),
                         "subject_reference_pool_initial": dict(collections.Counter(c["admission_kind"] for c in one.values() if c["kind"] == "admission" and c["subject_initial"]))},
 "interaction_availability": av, "relations_unavailable_for_interaction": unavailable,
 "frame_novel_heldout_sentences": sum(1 for c in one.values() if c["kind"] == "evaluated" and c["frame_novel"]),
 "tagged_sentences": sum(1 for c in one.values() if c["kind"] == "evaluated" and c["final_token_unique"]),
 "names_changing_token_length_when_initial": sum(P["name_tokens"][q] != P["name_tokens_sentence_initial"][q] for q in ENTS),
 "token_positions": tokens, "longest_prompt": max(c["n_tokens"] for c in cells),
 "projected_capture_bytes": {"ffn_in.f32": tokens * LAYERS * HIDDEN * 4, "resid.f32": tokens * LAYERS * HIDDEN * 4, "a_rows.f32 (one layer)": tokens * 10240 * 4},
 "projected_capture_gb_two_row_files": round(2 * tokens * LAYERS * HIDDEN * 4 / 1e9, 2),
 "bank_sha256": sha(OUT / "gq3_bank.json"),
}
json.dump(check, open(OUT / "bank_check.json", "w"), indent=1)

# 40-prompt timing pilot: seeded, spread across prompt lengths (5 per length octile), not to be run
rng = random.Random(SEED); order = sorted(cells, key=lambda c: (c["n_tokens"], c["id"])); pick = []
for b in range(8):
    seg = order[b * len(order) // 8:(b + 1) * len(order) // 8]; pick += rng.sample(seg, 5)
pick.sort(key=lambda c: c["id"])
json.dump({"status": "NOT TO BE RUN without its own GO (rules section 8 step 6).", "seed": SEED, "container": bank["container"],
           "tokenizer_sha256": bank["tokenizer_sha256"], "source_bank_sha256": check["bank_sha256"],
           "cells": [{"id": c["id"], "token_ids": c["token_ids"], "n_tokens": c["n_tokens"], "kind": c["kind"]} for c in pick],
           "token_positions": sum(c["n_tokens"] for c in pick), "full_bank_token_positions": tokens},
          open(OUT / "gq3_timing_pilot.json", "w"), indent=0, sort_keys=True)
print(json.dumps(check, indent=1))
