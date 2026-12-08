"""GRAPH-ADDR-0 GQ3: synthetic capture directories for the planted tests. No model.

Writes ffn_in.f32, resid.f32, index.jsonl, manifest.json in the graphaddr_capture layout for the real bank.
Usage: synth_capture.py BANK.json OUT_ROOT [CASE ...]
Cases: A B C+ C- C2+ C2- D E E-low G F  S N1 EA B-adm, and amplitude variants "E@0.2", "D@0.2".
Cases F and G use a copy of the bank with changed annotation fields (bank_F, bank_G below); case EA also
has an answers file (answers_EA). See SYNTH-expectations.md.

`planted()` is the one place that says what a case puts at a prompt's subject and final rows in layers 1
and above. `build()` writes whole capture directories with it; `final_rows()` returns only the evaluated
prompts' final-position rows of one planted layer, for the many-seed runs (run_synth_rates.py).
"""
import collections, hashlib, json, pathlib, sys
import numpy as np

H, L, SD = 96, 4, 0.15
SEED = 20261122
CASES = ["A", "B", "C+", "C-", "C2+", "C2-", "D", "E", "E-low", "G", "F", "S", "N1", "EA", "B-adm"]
BASE = {"A": 0, "B": 1, "C+": 2, "C-": 3, "C2+": 4, "C2-": 5, "D": 6, "E": 7, "E-low": 8, "G": 9, "F": 10,
        "S": 11, "N1": 12, "EA": 13, "B-adm": 14}


def split_case(case):
    """'E@0.2' -> ('E', 0.2); 'E' -> ('E', 1.0). The amplitude scales the pair or object component."""
    if "@" in case:
        k, a = case.split("@")
        return k, float(a)
    return case, 1.0


def bank_F(bank):
    """Copy of the bank whose text features are relation-predictive on every second sentence: per relation
    and split, sentences in sorted id order; even index -> relation-specific final token and prefix, odd
    index -> a final token and prefix unique to the sentence. Tokens and positions are unchanged."""
    b = json.loads(json.dumps(bank))
    sents = collections.defaultdict(set)
    for c in b["cells"]:
        if c["kind"] == "evaluated":
            sents[(c["relation"], c["tier"])].add(c["sentence"])
    predictive = {s for k, v in sents.items() for i, s in enumerate(sorted(v)) if i % 2 == 0}
    for c in b["cells"]:
        if c["kind"] == "evaluated":
            if c["sentence"] in predictive:
                c["final_token"], c["prefix_text"] = "FT_" + c["relation"], "PFX_" + c["relation"] + " "
            else:
                c["final_token"], c["prefix_text"] = "U_" + c["sentence"], "PU_" + c["sentence"] + " "
    b["status"] = "SYNTHETIC bank F: text features replaced; not a real bank"
    return b


def bank_G(bank):
    """Copy of the bank with objects reassigned at controlled frequencies: per relation, the 16 build
    entities in draw order rotated by the relation's index; entities 1-4 share one object, 5-8 another,
    9-16 have unique objects; held-out entities have unique objects."""
    b = json.loads(json.dumps(bank))
    rels = b["relations"]["primary"] + b["relations"]["single_object"]
    build = b["entities"]["build"]
    obj = {}
    for k, r in enumerate(rels):
        order = build[k:] + build[:k]
        for i, e in enumerate(order):
            obj[(e, r)] = [f"S1_{r}"] if i < 4 else ([f"S2_{r}"] if i < 8 else [f"U_{r}_{e}"])
        for e in b["entities"]["heldout"]:
            obj[(e, r)] = [f"U_{r}_{e}"]
    for c in b["cells"]:
        if c["kind"] == "evaluated":
            c["objects"] = obj[(c["entity"], c["relation"])]
            c["object_labels"] = c["objects"]
    b["status"] = "SYNTHETIC bank G: objects reassigned; not a real bank"
    return b


def bank_for(bank, case):
    k = split_case(case)[0]
    return bank_F(bank) if k == "F" else (bank_G(bank) if k == "G" else bank)


def answered_entities(bank):
    """Case EA: build entities at even draw index carry the pair component and are marked answered."""
    return set(bank["entities"]["build"][0::2])


def answers_EA(bank):
    yes = answered_entities(bank)
    return {c["id"]: ("match" if c["entity"] in yes else "no match") for c in bank["cells"] if c["kind"] == "evaluated"}


class Vecs:
    """Random unit vectors keyed by anything hashable, reproducible per (seed, namespace)."""
    def __init__(self, seed):
        self.seed, self.t = seed, {}
    def __call__(self, ns, key, amp=1.0):
        k = (ns, key)
        if k not in self.t:
            h = int(hashlib.sha256(repr((self.seed, ns, key)).encode()).hexdigest()[:16], 16)
            v = np.random.default_rng(h).standard_normal(H)
            self.t[k] = v / np.linalg.norm(v)
        return amp * self.t[k]


class Context:
    """What planted() needs to know about the whole bank."""
    def __init__(self, bank):
        one = {}
        for c in bank["cells"]:
            if c["kind"] == "evaluated":
                one.setdefault(c["sentence"], c)
        self.prefix_rels = collections.defaultdict(set)
        for c in one.values():
            self.prefix_rels[c["prefix_text"]].add(c["relation"])
        rels = sorted(bank["relations"]["primary"] + bank["relations"]["single_object"])
        self.sign = {r: (1.0 if i % 2 == 0 else -1.0) for i, r in enumerate(rels)}      # case N1
        self.answered = answered_entities(bank)                                          # case EA
        # case S: the admitted templates' own subject-position label (early / late), by sentence id
        tpl = json.load(open(pathlib.Path(__file__).parent.parent / "templates-v2/templates_final_v5.json"))
        pos = {t["id"]: t["subject_position"] for r in tpl["relations"] for t in r["templates"]}
        self.early = lambda c: pos[c["sentence"]] == "early"


def planted(c, case, V, ctx):
    """(vector at the subject row, vector at the final row) for layers 1 and above. When a prompt ends with
    its subject the two rows are one row, and the caller uses the subject vector only."""
    kind, amp = split_case(case)
    sub, fin = np.zeros(H), np.zeros(H)
    if kind == "A":
        return sub, fin
    if kind == "F":
        return V("prefix", c["prefix_text"]), V("ftok", c["final_token"])
    e = c["entity"]
    main = 0.3 if kind == "E-low" else 1.0                      # amplitude of the entity and relation vectors
    if c["kind"] == "admission":
        ent_amp, adm_amp = (0.3, 3.0) if kind == "B-adm" else (main, 0.5)
        both = V("ent", e, ent_amp) + V("adm", c["sentence"], adm_amp)
        return both, both.copy()
    both = V("ent", e, main)
    r = c["relation"]
    fin = fin + V("rel", r, main)
    if c["prefix_text"] and len(ctx.prefix_rels[c["prefix_text"]]) == 1:
        sub = sub + V("rel", r, main)
    if kind in ("C+", "C-"):
        sign = 1.0 if kind == "C+" else -1.0
        both = both + V("entq", e) * (sign if c["question"] else -sign)
        fin = fin + V("frame", c["frame"]) + V("sent", c["sentence"], 0.5)
    if kind in ("C2+", "C2-"):
        sign = -1.0 if (kind == "C2-" and c["tier"] == "heldout") else 1.0
        fin = fin + sign * V("entframe", (e, c["frame"]))
    if kind == "S":
        both = both + V("entpos", e) * (1.0 if ctx.early(c) else -1.0)
    if kind in ("D", "G"):
        fin = fin + amp * np.mean([V("obj", (r, o)) for o in c["objects"]], axis=0)
    if kind in ("E", "E-low"):
        fin = fin + V("pair", (e, r), amp)
    if kind == "EA" and e in ctx.answered:
        fin = fin + V("pair", (e, r))
    if kind == "N1":
        fin = fin + ctx.sign[r] * V("entsign", e)
    return sub + both, fin + both


def noise_seed(seed, case, i):
    kind, amp = split_case(case)
    return [seed, BASE[kind], i] if amp == 1.0 else [seed, BASE[kind], int(round(amp * 1000)), i]


def final_rows(bank, case, seed, ctx=None):
    """Evaluated prompts' final-position rows of one planted layer (FFN-input noise stream), in bank order:
    the same planting as build(), without writing a directory. For the many-seed runs."""
    ctx = ctx or Context(bank)
    V = Vecs(seed)
    ev = [c for c in bank["cells"] if c["kind"] == "evaluated"]
    x = np.stack([planted(c, case, V, ctx)[1] for c in ev])
    return x + np.random.default_rng(noise_seed(seed, case, 0)).standard_normal(x.shape) * SD


def build(bank, case, out, seed=SEED, bank_path=None):
    """bank_path: the bank FILE the analysis will read for this case; its hash goes into the manifest."""
    cells = bank["cells"]
    out.mkdir(parents=True, exist_ok=False)
    V = Vecs(seed)
    ctx = Context(bank)
    kind = split_case(case)[0]
    npos = sum(c["n_tokens"] for c in cells)
    signal = np.zeros((npos, L, H), dtype=np.float64)
    first, index = 0, []
    for c in cells:
        n = c["n_tokens"]
        index.append({"id": c["id"], "n": n, "token_ids": c["token_ids"], "first_position": first})
        sp, fp = first + c["subject_position"], first + c["final_position"]
        if kind != "A":
            for p in range(n):                                   # token layer
                signal[first + p, 0] += V("tok", c["token_ids"][p])
        sub, fin = planted(c, case, V, ctx)
        for l in range(1, L):
            signal[sp, l] += sub
            if fp != sp:                                         # a prompt that ends with its subject has one row
                signal[fp, l] += fin
        first += n
    sha = {}
    for i, name in enumerate(("ffn_in.f32", "resid.f32")):
        noise = np.random.default_rng(noise_seed(seed, case, i)).standard_normal(signal.shape) * SD
        arr = (signal + noise).astype("<f4")
        arr.tofile(out / name)
        sha[name] = "sha256:" + hashlib.sha256(arr.tobytes()).hexdigest()
    with open(out / "index.jsonl", "w") as f:
        for r in index:
            f.write(json.dumps(r) + "\n")
    sha["index.jsonl"] = "sha256:" + hashlib.sha256(open(out / "index.jsonl", "rb").read()).hexdigest()
    json.dump({"schema": "graphaddr.capture.manifest.v1", "status": "synthetic", "synthetic_case": case, "cells": len(cells),
               "positions": npos, "layers": L, "hidden": H, "layout": "position-major, layer-minor; f32 little-endian", "sha256": sha,
               "bank_sha256": "sha256:" + hashlib.sha256(open(bank_path, "rb").read()).hexdigest(),
               "tokenizer_sha256": "sha256:" + bank["tokenizer_sha256"],
               "noise_sd": SD, "seed": seed}, open(out / "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    bank = json.load(open(sys.argv[1]))
    root = pathlib.Path(sys.argv[2])
    root.mkdir(parents=True, exist_ok=True)
    for case in (sys.argv[3:] or CASES):
        cb, cbp = bank_for(bank, case), sys.argv[1]
        if cb is not bank:                                       # cases F and G read their own bank file
            cbp = str(root / f"bank-{case}.json")
            json.dump(cb, open(cbp, "w"))
        build(cb, case, root / f"case-{case}", bank_path=cbp)
        print("wrote", root / f"case-{case}")
