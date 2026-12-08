"""GRAPH-ADDR-0 GQ3: admission sentence candidates, blind review sheet, coverage and tokenizer table. Model-free.
Usage: build_admission.py
"""
import json, pathlib, random, collections
from tokenizers import Tokenizer
HERE = pathlib.Path(__file__).parent; SEED = 20261121
TOK = pathlib.Path.home() / "chris-models/gemma3-4b-it.vindex3/tokenizer.json"
CARRIERS = [  # id, subject position, text
    ("C01", "late", "Yesterday I read a long article about {S}"),
    ("C02", "late", "My neighbour once gave a talk about {S}"),
    ("C03", "early", "{S} was mentioned several times during the meeting"),
    ("C04", "middle", "We talked about {S} for most of the evening"),
    ("C05", "late", "The next chapter of the book is about {S}"),
    ("C06", "early", "{S} is the subject of the documentary we watched last night"),
    ("C07", "late", "She has always wanted to learn more about {S}"),
    ("C08", "late", "A friend of mine wrote her thesis on {S}"),
    ("C09", "middle", "When people mention {S}, I always think of my grandmother"),
    ("C10", "middle", "There was a short radio programme about {S} on while I was cooking"),
    ("C11", "early", "{S} came up again in conversation today"),
    ("C12", "middle", "The quiz had three questions about {S} and I got them all wrong"),
]
RELS = {
    "borders": {"definition": "a country that shares a border with the country (land or maritime, as annotated)", "multi_valued": True, "sentences": [
        ("B1", "late", False, "One of the countries that borders {S} is"),
        ("B2", "late", True, "Question: Name one country that borders {S}. Answer:"),
        ("B3", "early", False, "{S} shares a border with countries including"),
        ("B4", "late", True, "Question: Which countries border {S}? Name one. Answer:"),
        ("B5", "late", False, "Among the countries bordering {S} is")]},
    "driving_side": {"definition": "the side of the road on which traffic drives in the country (left or right)", "multi_valued": False, "sentences": [
        ("D1", "early", False, "In {S}, people drive on the"),
        ("D2", "late", True, "Question: On which side of the road do people drive in {S}? Answer:"),
        ("D3", "middle", False, "Drivers in {S} keep to the"),
        ("D4", "early", False, "{S} is a country where traffic drives on the"),
        ("D5", "middle", True, "Question: Do people in {S} drive on the left or on the right? Answer:")]},
    "anthem": {"definition": "the national anthem of the country", "multi_valued": False, "sentences": [
        ("A1", "late", False, "The national anthem of {S} is"),
        ("A2", "late", True, "Question: What is the national anthem of {S}? Answer:"),
        ("A3", "early", False, "{S}'s national anthem is"),
        ("A4", "late", True, "Question: What is the title of the national anthem of {S}? Answer:"),
        ("A5", "early", False, "I looked up {S} and found that its national anthem is")]},
}
cands = [{"id": f"carrier/{i}", "kind": "carrier", "subject_position": p, "question": False, "text": t} for i, p, t in CARRIERS]
for rel, d in RELS.items():
    for i, p, q, t in d["sentences"]:
        cands.append({"id": f"{rel}/{i}", "kind": "admission_relation", "relation": rel, "definition": d["definition"],
                      "multi_valued": d["multi_valued"], "subject_position": p, "question": q, "text": t})
json.dump({"status": "Candidates, unreviewed. Not frozen.", "candidates": cands}, open(HERE / "admission_candidates.json", "w"), indent=1)

# Blind sheet: kind is shown (the rating fields differ); ids are shuffled and neutral.
rng = random.Random(SEED); order = cands[:]; rng.shuffle(order); items = []; key = {}
for n, c in enumerate(order, 1):
    iid = f"adm-{n:03d}"; key[iid] = c["id"]; sent = c["text"].replace("{S}", "[COUNTRY]")
    if c["kind"] == "carrier":
        items.append({"id": iid, "kind": "carrier", "sentence": sent, "naturalness": None, "asks_fact": None, "cues_topic": None, "note": ""})
    else:
        items.append({"id": iid, "kind": "relation", "subject_kind": "a country", "relation_definition": c["definition"],
                      "multi_valued": c["multi_valued"], "sentence": sent, "meaning": None, "naturalness": None, "any_value_ok": None, "note": ""})
INSTR = ("Two kinds of item. kind=relation: the sentence ends where an answer would be written; rate meaning (same | narrower | broader | "
         "different: would a correct completion give a value of the defined relation?), naturalness (natural | acceptable | awkward), "
         "any_value_ok (yes | no, only when multi_valued is true: is EACH value a correct completion?; otherwise n/a), note. "
         "kind=carrier: the sentence merely mentions a country; rate naturalness (natural | acceptable | awkward), asks_fact (yes | no: does "
         "it ask for, state or presuppose any fact about the country itself?), cues_topic (none, or name the topic(s): does the wording bring "
         "to mind money or currency; language; government or politics; time or time zones; geography, elevation, mountains or coasts; "
         "capital or cities; telephones; the internet; continents; electricity or plugs?), note. Judge the sentence only; ignore whether "
         "anyone knows an answer; ignore length. Be strict.")
json.dump({"instructions": INSTR, "seed": SEED, "items": items}, open(HERE / "admission_review_sheet.json", "w"), indent=1)
json.dump({"warning": "do not give this file to a reviewer", "key": key}, open(HERE / "admission_review_sheet_key.json", "w"), indent=1)

# Coverage of the admission relations.
snap = json.load(open(HERE.parent / "feasibility/countries_snapshot.json"))["countries"]
allow = json.load(open(HERE.parent / "qual/country_entities_allowed.json"))
def cov(qids):
    c = collections.Counter(); allthree = 0
    for q in qids:
        v = snap[q]["values"]; has = [r for r in ("anthem", "borders", "driving_side") if v.get(r)]
        c.update(has); allthree += len(has) == 3
        c["anthem+driving_side"] += ("anthem" in has and "driving_side" in has)
    return {"n": len(qids), **dict(c), "all_three": allthree}
train = [q for q in allow["gwv2_train_qids"] if q in set(allow["allowed_qids"])]
coverage = {"allowed": cov(allow["allowed_qids"]), "allowed_gwv2_train": cov(train)}
multi = lambda qids, r: sum(len(snap[q]["values"].get(r, {})) > 1 for q in qids)
coverage["allowed_gwv2_train"]["anthem_multi_valued"] = multi(train, "anthem"); coverage["allowed_gwv2_train"]["driving_side_multi_valued"] = multi(train, "driving_side")

# Tokenizer table, placeholder subjects of 1, 2 and 4 tokens.
tok = Tokenizer.from_file(str(TOK))
PH = {1: "Entity", 2: "Zzq", 4: "Vexlorinth"}     # neutral strings, in no bank
rows = []
for c in cands:
    r = {"id": c["id"], "text": c["text"]}
    for k, s in PH.items():
        text = c["text"].replace("{S}", s); enc = tok.encode(text, add_special_tokens=True)
        s0 = text.index(s); end = s0 + len(s); span = [i for i, (a, b) in enumerate(enc.offsets) if b > a and a < end and b > s0]
        assert len(span) == k, (c["id"], k, len(span))
        r[f"len_{k}"] = len(enc.ids); r[f"after_subject_{k}"] = len(enc.ids) - 1 - span[-1]
    r["final_token"] = enc.tokens[-1]; rows.append(r)
json.dump({"coverage": coverage, "tokens": rows, "placeholders": PH}, open(HERE / "admission_check.json", "w"), indent=1)
L = ["coverage of admission relations (countries with at least one value):"]
for k, v in coverage.items(): L.append(f"  {k}: {v}")
L += ["", f"{'id':18s} {'len(2-tok subj)':>15s} {'after subject':>14s}  final token  text"]
for r in rows: L.append(f"{r['id']:18s} {r['len_2']:15d} {r['after_subject_2']:14d}  {r['final_token']!r:12s} {r['text']}")
open(HERE / "admission_check.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L)); print(len(items), "sheet items")
