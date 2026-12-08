"""GRAPH-ADDR-0 GQ3: decoding analysis, implementing GQ3-rules-draft.md (r7). No fitting beyond means.

Reads a capture directory in the graphaddr_capture layout (ffn_in.f32, resid.f32, index.jsonl,
manifest.json; rows position-major, layer-minor) and the bank. Only the subject and final positions of each
prompt are read. Points where the rules are ambiguous are marked "NOTE n" and listed in
IMPLEMENTATION-NOTES.md.

Usage: gq3_analysis.py BANK.json CAPTURE_DIR OUT.json [--answers ANSWERS.json] [--rates SYNTH_RATES.json] [--fast] [--synthetic]
  --fast       fewer resamples (for the synthetic tests): 200 shuffles, 400 bootstrap, 2,000 permutations.
  --synthetic  accept a capture whose manifest status is "synthetic". Without it only "complete" is read.
  --rates      the synthetic rate measurements, quoted (with their limit) beside every interaction result.
The capture is checked against expectations pinned in this file (REAL_PINS, SYNTH_PINS), not against its own
manifest alone. Anything that does not fit is refused with a message starting "REFUSED:" and no report is
written.
The main report holds no timing and no absolute path, so two runs on the same inputs are byte-identical;
timings and paths go to OUT.log.json.
"""
import collections, hashlib, itertools, json, math, pathlib, sys, time
import numpy as np

SEED = 20261122
ALPHA = 0.01
MIN_SHARING_PAIRS = 10          # rules §6 step 7: object-sharing diagnostic available only at or above this
COMPOSITE_CEILING = 0.95        # rules §6 step 6: at or above this the DP comparison is uninformative
ENUMERATE_UP_TO = 10000         # a permutation null with at most this many arrangements is enumerated
UNRESOLVED = "unresolved (object vs pair cannot be separated)"
NOT_APPLICABLE = "not applicable: no pair effect noted"
SECONDARY = "secondary, not a finding: "
RULES = "GQ3-rules-draft.md r7"
OUTCOMES = ("match", "no match", "unresolved")

# Expectations pinned here, independently of any capture's manifest (rules §3).
REAL_PINS = {"layers": 34, "hidden": 2560,
             "bank_sha256": "sha256:4e3f03f2de077671f7e24149db9b2936e3c2473cb4b04e73f6d86100a7cbc6fb"}
SYNTH_PINS = {"layers": 4, "hidden": 96, "bank_sha256": None}    # synthetic banks differ by case; see check_capture
MANIFEST_SCHEMA = "graphaddr.capture.manifest.v1"
ROW_FILES = ("ffn_in.f32", "resid.f32")

# Caveats the report always carries (rules §6 step 5; owner, r7). They are part of the result.
CAVEAT_ABSENCE = "A failure to detect an interaction does not establish that none is present."
CAVEAT_POWER = ("Detection rates measured on the synthetic generator describe that generator only; they do not establish "
                "an equivalent detection threshold for real model activations.")
CAVEAT_SECONDARY = ("This test is exploratory or on the residual rows: it is secondary, not a finding, and contributes nothing "
                    "to the primary result or to any choice of layer, position or row type.")
TIE = 1e-12                     # tolerance for "at least as large as the observed statistic"


# ------------------------------------------------------------------ pure functions

def unit(x):
    """Rows scaled to unit length; a zero row stays zero."""
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


def cos_matrix(a, b):
    """Cosine similarity of every row of a with every row of b."""
    return unit(a.astype(np.float64)) @ unit(b.astype(np.float64)).T


def argmax_first(sims, allowed=None):
    """Index of the largest value per row; ties go to the lowest index. Columns that are not allowed, or
    that are NaN (no reference), are never chosen."""
    s = np.array(sims, dtype=np.float64, copy=True)
    s[np.isnan(s)] = -np.inf
    if allowed is not None:
        s[:, ~np.asarray(allowed, dtype=bool)] = -np.inf
    return np.argmax(s, axis=1)


def two_way_interaction(m):
    """m[e, r, :] pair means -> interaction vectors after removing entity and relation main effects."""
    m = m.astype(np.float64)
    return m - m.mean(axis=1, keepdims=True) - m.mean(axis=0, keepdims=True) + m.mean(axis=(0, 1), keepdims=True)


def lookup_baseline(train_feats, train_labels, test_feats, labels_sorted):
    """Majority label per feature value from the training items; the global majority for an unseen value.
    Ties go to the first label in labels_sorted."""
    order = {l: i for i, l in enumerate(labels_sorted)}
    def majority(ls):
        c = collections.Counter(ls)
        return min(c, key=lambda l: (-c[l], order[l]))
    glob = majority(train_labels)
    table = collections.defaultdict(list)
    for f, l in zip(train_feats, train_labels):
        table[f].append(l)
    table = {f: majority(ls) for f, ls in table.items()}
    return [table.get(f, glob) for f in test_feats]


def perm_p(observed, null):
    """One-sided p = (1 + count >= observed) / (1 + draws)."""
    null = np.asarray(null)
    return float((1 + np.sum(null >= observed - TIE)) / (1 + null.size))


def percentile_ci(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def bootstrap_matrix(c, n, rng):
    """c[entity, sentence] of 0/1 (NaN = absent). Percentile intervals resampling sentences and, separately,
    entities. References are fixed."""
    out = {}
    ne, ns = c.shape
    idx = rng.integers(0, ns, size=(n, ns))
    out["over_sentences"] = percentile_ci(np.array([np.nanmean(c[:, i]) for i in idx]))
    idx = rng.integers(0, ne, size=(n, ne))
    out["over_entities"] = percentile_ci(np.array([np.nanmean(c[i, :]) for i in idx]))
    return out


def interaction_statistics(ib, ih, draws, rng):
    """ib, ih: interaction vectors [entity, relation, hidden] from build and held-out sentences.
    Statistic: mean over pairs of cos(ib[e, r], ih[e, r]). Nulls: one entity permutation applied to every
    relation; one relation permutation applied to every entity."""
    ne, nr, _ = ib.shape
    ub, uh = unit(ib), unit(ih)
    c_ent = np.einsum("erh,frh->ref", ub, uh)      # [r, e, e'] within relation
    c_rel = np.einsum("erh,esh->ers", ub, uh)      # [e, r, r'] within entity
    obs = float(np.mean(np.einsum("ree->re", c_ent)))
    ar_e, ar_r = np.arange(ne), np.arange(nr)
    def null_of(n, stat):
        """Sampled null with p = (1 + count >= obs) / (1 + draws); or, when there are at most
        ENUMERATE_UP_TO arrangements, every arrangement with p = count >= obs / total (identity included)."""
        if math.factorial(n) <= ENUMERATE_UP_TO:
            vals = np.array([stat(np.array(p)) for p in itertools.permutations(range(n))])
            p = float(np.sum(vals >= obs - TIE) / vals.size)
            return vals, p, "enumerated", int(vals.size)
        vals = np.array([stat(rng.permutation(n)) for _ in range(draws)])
        return vals, perm_p(obs, vals), "sampled", draws
    ne_vals, pe, me, de = null_of(ne, lambda p: c_ent[:, ar_e, p].mean())
    nr_vals, pr, mr, dr = null_of(nr, lambda q: c_rel[:, ar_r, q].mean())
    desc = lambda v, p, m, d: {"mean": float(v.mean()), "p97.5": float(np.percentile(v, 97.5)), "max": float(v.max()), "p": p, "method": m, "arrangements_used": d}
    return {"statistic": obs, "null_entity_permutation": desc(ne_vals, pe, me, de),
            "null_relation_permutation": desc(nr_vals, pr, mr, dr), "pairs": ne * nr}, c_ent


def object_sharing_relation(c, share, draws, rng):
    """One relation. c[e, e'] = cos(build interaction of e, held-out interaction of e').
    share[e, e'] True when e != e' and the two entities share an annotated object.
    Statistic: mean cosine over sharing different-entity pairs minus mean over non-sharing ones, both
    directions. Null: the entities' object sets are permuted (rows and columns of share together)."""
    ne = c.shape[0]
    off = ~np.eye(ne, dtype=bool)
    sym = (c + c.T) / 2
    def stat(sh):
        a = sym[sh & off]; b = sym[(~sh) & off]
        return float(a.mean() - b.mean()) if a.size and b.size else float("nan")
    obs = stat(share)
    null = np.empty(draws)
    for i in range(draws):
        p = rng.permutation(ne)
        null[i] = stat(share[np.ix_(p, p)])
    null = null[~np.isnan(null)]
    return {"difference": obs, "null_mean": float(null.mean()) if null.size else None,
            "null_p97.5": float(np.percentile(null, 97.5)) if null.size else None,
            "p": perm_p(obs, null) if null.size and not np.isnan(obs) else None, "draws": draws}


def object_reading(c_ent, shares, rel_names, draws, rng, pair_effect=True, tag=""):
    """Per-relation object-sharing diagnostic and interpretation (rules §6 step 7).
    c_ent[r, e, e']; shares[r][e, e'] as above. Returns {relation: {...}}. Without a pair effect there is
    nothing to interpret: the numbers are kept and every interpretation is NOT_APPLICABLE."""
    out = {}
    for k, name in enumerate(rel_names):
        share = shares[k]
        ne = share.shape[0]
        n_share = int(share.sum() // 2)
        has_shared = share.any(axis=1)                        # entity's object is shared with another build entity
        diag = np.diag(c_ent[k])
        r = {"sharing_entity_pairs": n_share, "minimum_required": MIN_SHARING_PAIRS,
             "pairs_with_shared_object": int(has_shared.sum()), "pairs_with_unique_object": int((~has_shared).sum()),
             "mean_cosine_shared_object_pairs": float(diag[has_shared].mean()) if has_shared.any() else None,
             "mean_cosine_unique_object_pairs": float(diag[~has_shared].mean()) if (~has_shared).any() else None}
        if n_share >= MIN_SHARING_PAIRS:
            t = object_sharing_relation(c_ent[k], share, draws, rng)
            positive = bool(t["p"] is not None and t["p"] < ALPHA)
            r.update(status="available", positive=positive, **t)
            r["interpretation"] = "object-like" if positive else UNRESOLVED
        else:
            r.update(status="unavailable", positive=None, difference=None, p=None)
            r["interpretation"] = "unavailable"
        r["interpretation_shared_object_pairs"] = r["interpretation"] if has_shared.any() else None
        r["interpretation_unique_object_pairs"] = UNRESOLVED if (~has_shared).any() else None
        for key in ("interpretation", "interpretation_shared_object_pairs", "interpretation_unique_object_pairs"):
            if r[key] is not None:
                r[key] = tag + (r[key] if pair_effect else NOT_APPLICABLE)
        out[name] = r
    return out


# ------------------------------------------------------------------ data

class Bank:
    def __init__(self, path):
        b = json.load(open(path))
        self.raw = b
        self.sha256 = file_sha(path)
        self.cells = b["cells"]
        self.rels = b["relations"]["primary"] + b["relations"]["single_object"]
        self.rel_sorted = sorted(self.rels)                      # fixed alphabetical order for ties
        self.primary = set(b["relations"]["primary"])
        ents = b["entities"]["build"] + b["entities"]["heldout"]
        label = {c["entity"]: c["label"] for c in self.cells}
        self.ent_sorted = sorted(ents, key=lambda q: label[q])   # alphabetical by label
        self.ent_label = [label[q] for q in self.ent_sorted]
        self.build_ents = [self.ent_sorted.index(q) for q in b["entities"]["build"]]     # in draw order
        self.held_ents = [self.ent_sorted.index(q) for q in b["entities"]["heldout"]]
        ev = [c for c in self.cells if c["kind"] == "evaluated"]
        ad = [c for c in self.cells if c["kind"] == "admission"]
        self.ev, self.ad = ev, ad
        A = lambda f, cs, dt=None: np.array([f(c) for c in cs], dtype=dt)
        self.sent_ids = sorted({c["sentence"] for c in ev})
        self.e_ent = A(lambda c: self.ent_sorted.index(c["entity"]), ev)
        self.e_rel = A(lambda c: self.rel_sorted.index(c["relation"]), ev)
        self.e_sent = A(lambda c: self.sent_ids.index(c["sentence"]), ev)
        self.e_build_sent = A(lambda c: c["tier"] == "build", ev, bool)
        self.e_question = A(lambda c: c["question"], ev, bool)
        self.e_initial = A(lambda c: c["subject_initial"], ev, bool)
        self.e_novel = A(lambda c: bool(c["frame_novel"]), ev, bool)
        self.e_tagged = A(lambda c: c["final_token_unique"], ev, bool)
        self.e_primary = A(lambda c: c["relation"] in self.primary, ev, bool)
        self.adm_ids = sorted({c["sentence"] for c in ad})
        self.a_ent = A(lambda c: self.ent_sorted.index(c["entity"]), ad)
        self.a_carrier = A(lambda c: c["admission_kind"] == "carrier", ad, bool)
        self.a_initial = A(lambda c: c["subject_initial"], ad, bool)
        self.a_ends = A(lambda c: c["ends_with_subject"], ad, bool)
        self.rel_is_primary = np.array([r in self.primary for r in self.rel_sorted])
        # objects per (entity, relation), for the object-sharing diagnostic
        self.objects = {}
        for c in ev:
            self.objects[(self.ent_sorted.index(c["entity"]), self.rel_sorted.index(c["relation"]))] = set(c["objects"])


LAYOUT = "position-major, layer-minor; f32 little-endian"


def refuse(capdir, why):
    raise SystemExit(f"REFUSED: capture {capdir}: {why}")


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _is_count(x):
    return type(x) is int and x > 0


def _check_capture(capdir, bank, name, synthetic, pins):
    no = lambda why: refuse(capdir, why)
    if name not in ROW_FILES:
        no(f"{name} is not a row file")
    man = json.load(open(capdir / "manifest.json"))
    if type(man) is not dict:
        no("the manifest is not an object")
    need = ["schema", "status", "cells", "positions", "layers", "hidden", "layout", "sha256", "bank_sha256", "tokenizer_sha256"]
    if not synthetic:
        need += ["steps_differing_with_capture", "bytes", "expected_bytes"]
    missing = [k for k in need if k not in man]
    if missing:
        no(f"the manifest lacks {missing}")
    if man["schema"] != MANIFEST_SCHEMA:
        no("manifest schema differs")
    want = "synthetic" if synthetic else "complete"
    if man["status"] != want:
        no(f"manifest status is {man['status']!r}; expected {want!r}")
    if man["layout"] != LAYOUT:
        no("layout string differs")
    for k in ("cells", "positions", "layers", "hidden"):
        if not _is_count(man[k]):
            no(f"manifest {k} is not a positive integer")
    L, H = man["layers"], man["hidden"]
    if L != pins["layers"] or H != pins["hidden"]:
        no(f"layers x hidden is {L} x {H}; the pinned expectation is {pins['layers']} x {pins['hidden']}")
    sha = man["sha256"]
    if type(sha) is not dict or any(type(sha.get(k)) is not str for k in ROW_FILES + ("index.jsonl",)):
        no("the manifest does not give a sha256 for both row files and the index")
    if sha[ROW_FILES[0]] == sha[ROW_FILES[1]]:
        no("the FFN-input rows and the residual rows are the same bytes")
    if pins["bank_sha256"] is not None and bank.sha256 != pins["bank_sha256"]:
        no("the bank read is not the pinned bank")
    if man["bank_sha256"] != bank.sha256:
        no("the capture was made from a different bank (bank_sha256)")
    if man["tokenizer_sha256"] != "sha256:" + bank.raw["tokenizer_sha256"]:
        no("the capture was made with a different tokenizer")
    if not synthetic and not (type(man["steps_differing_with_capture"]) is int and man["steps_differing_with_capture"] == 0):
        no("the capture changed the model's outputs (steps_differing_with_capture is not 0)")
    # index: hash, one well-formed line per bank cell, in bank order, contiguous, matching tokens, positions in bounds
    if file_sha(capdir / "index.jsonl") != sha["index.jsonl"]:
        no("index.jsonl: sha256 differs from the manifest")
    text = open(capdir / "index.jsonl").read()
    lines = text.split("\n")
    if lines[-1] != "" or any(l == "" for l in lines[:-1]):
        no("index.jsonl has a blank or unterminated line")
    idx = [json.loads(l) for l in lines[:-1]]
    if len(idx) != len(bank.cells) or man["cells"] != len(bank.cells):
        no("the index or the manifest does not have one entry per bank cell")
    firsts, expect = [], 0
    for r, c in zip(idx, bank.cells):
        if type(r) is not dict or any(k not in r for k in ("id", "n", "token_ids", "first_position")):
            no("an index line lacks a field")
        if r["id"] != c["id"]:
            no(f"index order differs from the bank at {c['id']} (found {r['id']!r})")
        if not _is_count(r["n"]) or type(r["first_position"]) is not int or type(r["token_ids"]) is not list:
            no(f"index line {c['id']} is malformed")
        if r["n"] != len(r["token_ids"]) or r["n"] != c["n_tokens"] or r["token_ids"] != c["token_ids"]:
            no(f"token ids of {c['id']} differ between capture and bank")
        if r["first_position"] != expect:
            no(f"index is not contiguous at {c['id']}")
        for k in ("subject_position", "final_position"):
            if type(c[k]) is not int or not 0 <= c[k] < r["n"]:
                no(f"{k} of {c['id']} lies outside its prompt")
        if not synthetic and not (type(r.get("steps_differing_with_capture")) is int and r["steps_differing_with_capture"] == 0):
            no(f"{c['id']}: the capture changed the model's outputs")
        firsts.append(expect)
        expect += r["n"]
    if expect != man["positions"]:
        no("index row count differs from manifest positions")
    size = (capdir / name).stat().st_size
    if size != expect * L * H * 4:
        no(f"{name}: size {size} is not positions x layers x hidden x 4")
    if not synthetic and (man["bytes"].get(name) != size or man["expected_bytes"].get(name) != size):
        no(f"{name}: the manifest's byte counts differ from the file")
    h = hashlib.sha256()
    with open(capdir / name, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
            if not np.isfinite(np.frombuffer(chunk, dtype="<f4")).all():
                no(f"{name} holds a value that is not finite")
    if "sha256:" + h.hexdigest() != sha[name]:
        no(f"{name}: sha256 differs from the manifest")
    return man, firsts


def check_capture(capdir, bank, name, synthetic=False, pins=None):
    """Refuse unless the capture is complete, well formed, made from this bank and tokenizer, and of the
    pinned shape (rules §3). The shape and, for a real capture, the bank hash come from the pins in this
    file, never from the manifest alone. A synthetic capture is read only when the caller says so. Every
    failure, including a malformed file, is a refusal; none is an uncontrolled error."""
    capdir = pathlib.Path(capdir)
    pins = pins or (SYNTH_PINS if synthetic else REAL_PINS)
    try:
        return _check_capture(capdir, bank, name, synthetic, pins)
    except SystemExit:
        raise
    except Exception as e:
        refuse(capdir, f"malformed capture ({type(e).__name__}: {e})")


def load_rows(capdir, bank, name, synthetic=False, pins=None):
    """Rows of one file at the subject and final positions: two arrays [cells, layers, hidden]."""
    capdir = pathlib.Path(capdir)
    man, firsts = check_capture(capdir, bank, name, synthetic, pins)
    L, H = man["layers"], man["hidden"]
    first = {c["id"]: f for c, f in zip(bank.cells, firsts)}
    mm = np.memmap(capdir / name, dtype="<f4", mode="r").reshape(-1, L, H)
    out = {}
    for group, cells in (("ev", bank.ev), ("ad", bank.ad)):
        for pos in ("subject", "final"):
            idx = np.array([first[c["id"]] + c[pos + "_position"] for c in cells])
            rows = np.asarray(mm[idx], dtype=np.float32)
            if not (np.abs(rows).max(axis=2) > 0).all():
                refuse(capdir, f"{name}: a row that is read is entirely zero")
            out[(group, pos)] = rows
    return out, L, H


def check_answers(bank, answers):
    """An answers file must score every evaluated prompt, and nothing else, with one of the three outcomes."""
    if type(answers) is not dict or set(answers) != {c["id"] for c in bank.ev} or any(v not in OUTCOMES for v in answers.values()):
        raise SystemExit("REFUSED: the answers file is not one outcome (match, no match, unresolved) for every evaluated prompt and nothing else")


# ------------------------------------------------------------------ decoding at one layer and class

CLASSES = {
    # name: (position, evaluated-sentence filter, admission pool filter)
    "final": ("final", lambda b: np.ones(len(b.ev), bool), lambda b: ~b.a_ends),
    "subject_non_initial": ("subject", lambda b: ~b.e_initial, lambda b: ~b.a_initial),
    "subject_initial": ("subject", lambda b: b.e_initial, lambda b: b.a_initial),
}


def decode(b, xe, xa, ev_mask, ad_mask, ref_ents, drop_sentence=None):
    """Centre, build references from ref_ents, and return similarities for every evaluated row in ev_mask.
    xe [N_ev, H], xa [N_ad, H] at one layer. Returns dict with row index array and similarity matrices."""
    ref = np.isin(b.e_ent, ref_ents)
    bs = ev_mask & b.e_build_sent & ref
    if drop_sentence is not None:
        bs = bs & (b.e_sent != drop_sentence)
    nR = len(b.rel_sorted)
    out = {"rows": np.flatnonzero(ev_mask)}
    if not bs.any():
        return None
    # centring: every build sentence counts once (NOTE 1: all sentences have the same number of entities)
    sents = np.unique(b.e_sent[bs])
    m_s = np.stack([xe[bs & (b.e_sent == s)].mean(axis=0, dtype=np.float64) for s in sents])
    mu = m_s.mean(axis=0)
    m_s = m_s - mu
    s_rel = np.array([b.e_rel[np.flatnonzero(b.e_sent == s)[0]] for s in sents])
    relref = np.full((nR, xe.shape[1]), np.nan)
    for r in range(nR):
        if (s_rel == r).any():
            relref[r] = m_s[s_rel == r].mean(axis=0)
    z = xe[ev_mask].astype(np.float64) - mu
    out["z"] = z
    out["relref"] = relref
    out["has_rel"] = ~np.isnan(relref[:, 0])
    out["sim_rel"] = cos_matrix(z, np.nan_to_num(relref))
    out["sim_rel"][:, ~out["has_rel"]] = np.nan
    out["m_s"], out["sents"], out["s_rel"] = m_s, sents, s_rel
    # entity references from admission prompts only, centred by the reference entities' admission mean
    for key, pool in (("all", ad_mask), ("carriers", ad_mask & b.a_carrier)):
        refs = entity_references(b, xa, pool, ref_ents)
        out["entref_" + key] = refs
        out["sim_ent_" + key] = cos_matrix(z, np.nan_to_num(refs)) if not np.isnan(refs).all() else np.full((z.shape[0], len(b.ent_sorted)), np.nan)
    return out


def entity_references(b, xa, pool, ref_ents):
    """One reference per entity: the mean of its admission rows in pool, centred by the mean over the
    reference (build) entities of exactly those prompts (rules §3, r4: each version by its own mean)."""
    refs = np.full((len(b.ent_sorted), xa.shape[1]), np.nan)
    centre = pool & np.isin(b.a_ent, ref_ents)
    if not centre.any():
        return refs
    mu = xa[centre].mean(axis=0, dtype=np.float64)
    for e in range(len(b.ent_sorted)):
        sel = pool & (b.a_ent == e)
        if sel.any():
            refs[e] = xa[sel].mean(axis=0, dtype=np.float64) - mu
    return refs


def admission_baseline(b, xa, ad_mask, ref_ents, groups):
    """Admission-reference baseline (rules §4): leave one admission sentence out, rebuild the 24
    references from the rest (centred by the build entities' mean over the rest), identify the left-out
    sentence's prompts, centred by the same mean. For the all-prompt and carriers-only versions."""
    a_sent = np.array([b.adm_ids.index(c["sentence"]) for c in b.ad])
    out = {}
    for key, pool in (("all_admission", ad_mask), ("carriers_only", ad_mask & b.a_carrier)):
        sents = np.unique(a_sent[pool])
        ok = np.zeros(len(b.ad), bool); scored = np.zeros(len(b.ad), bool)
        if len(sents) >= 2:
            for s_ in sents:
                rest = pool & (a_sent != s_)
                centre = rest & np.isin(b.a_ent, ref_ents)
                mu = xa[centre].mean(axis=0, dtype=np.float64)
                refs = entity_references(b, xa, rest, ref_ents)
                test = np.flatnonzero(pool & (a_sent == s_))
                sims = cos_matrix(xa[test].astype(np.float64) - mu, np.nan_to_num(refs))
                sims[:, np.isnan(refs[:, 0])] = np.nan
                ok[test] = argmax_first(sims) == b.a_ent[test]
                scored[test] = True
        out[key] = {g: (float(ok[scored & np.isin(b.a_ent, ents)].mean()) if (scored & np.isin(b.a_ent, ents)).any() else None) for g, ents in groups.items()}
        out[key]["sentences"] = int(len(sents))
    return out


def accuracies(b, d, groups):
    """Every reported accuracy for one layer and class. groups: name -> entity indices to score."""
    rows = d["rows"]
    rel, ent, sent = b.e_rel[rows], b.e_ent[rows], b.e_sent[rows]
    held_s = ~b.e_build_sent[rows]
    prim = b.e_primary[rows]
    pred9 = argmax_first(d["sim_rel"])
    pred_st = np.where(prim, argmax_first(d["sim_rel"], b.rel_is_primary), argmax_first(d["sim_rel"], ~b.rel_is_primary))
    ok9 = pred9 == rel
    okst = pred_st == rel
    scorable = d["has_rel"][rel]                       # the true relation has a reference in this class
    pe = {k: argmax_first(d["sim_ent_" + k]) for k in ("all", "carriers")}
    oke = {k: pe[k] == ent for k in pe}
    res = {"correct": {"rel9": ok9, "rel_stratum": okst, "ent_all": oke["all"], "ent_carriers": oke["carriers"]},
           "pred": {"rel9": pred9, "ent_all": pe["all"]}, "scorable": scorable}
    acc = lambda m, v: (float(v[m].mean()) if m.any() else None)
    subsets = {"all": np.ones(len(rows), bool), "frame_novel": b.e_novel[rows], "statements": ~b.e_question[rows],
               "questions": b.e_question[rows], "primary": prim, "single_object": ~prim}
    table = {}
    for g, ents in groups.items():
        ge = np.isin(ent, ents)
        t = {"relation": {}, "entity": {}, "joint": {}}
        for sn, sm in subsets.items():
            m = ge & held_s & sm & scorable
            t["relation"][sn] = {"candidates_9": acc(m, ok9), "candidates_stratum": acc(m, okst), "n": int(m.sum())}
            # joint: NOTE 2 - entity references from all admission prompts, relation with 9 candidates
            j = ok9 & oke["all"]
            t["joint"][sn] = {"joint": acc(m, j), "product": (acc(m, ok9) * acc(m, oke["all"]) if m.any() else None), "n": int(m.sum())}
        for scope, sm in (("heldout_sentences", held_s), ("build_sentences", ~held_s), ("all_sentences", np.ones(len(rows), bool))):
            m = ge & sm
            t["entity"][scope] = {"all_admission": acc(m, oke["all"]), "carriers_only": acc(m, oke["carriers"]), "n": int(m.sum())}
        t["entity"]["by_relation_heldout_sentences"] = {b.rel_sorted[r]: {"all_admission": acc(ge & held_s & (rel == r), oke["all"]),
                                                                           "carriers_only": acc(ge & held_s & (rel == r), oke["carriers"])} for r in range(len(b.rel_sorted))}
        table[g] = t
    res["table"] = table
    return res


def shuffle_bands(b, d, groups, n, rng):
    """Empirical chance: relation labels permuted across build sentences; entity labels across entities."""
    rows = d["rows"]
    rel, ent = b.e_rel[rows], b.e_ent[rows]
    held_s = ~b.e_build_sent[rows]
    z = d["z"]
    g_mat = z @ d["m_s"].T                     # [N, S_b]
    k_mat = d["m_s"] @ d["m_s"].T
    zn = np.linalg.norm(z, axis=1)
    out = {}
    rel_null = {g: np.empty(n) for g in groups}
    ent_null = {g: np.empty(n) for g in groups}
    nE = len(b.ent_sorted)
    have = np.flatnonzero(d["has_rel"])
    for i in range(n):
        lab = rng.permutation(d["s_rel"])
        sims = np.full((z.shape[0], len(b.rel_sorted)), -np.inf)
        for r in have:
            sel = lab == r
            num = g_mat[:, sel].mean(axis=1)
            den = np.sqrt(max(k_mat[np.ix_(sel, sel)].mean(), 1e-300)) * np.where(zn == 0, 1, zn)
            sims[:, r] = num / den
        ok = np.argmax(sims, axis=1) == rel
        p = rng.permutation(nE)                # reference of entity p[e] stands in for entity e
        oke = p[argmax_first(d["sim_ent_all"])] == ent if not np.isnan(d["sim_ent_all"]).all() else np.zeros(len(ent), bool)
        for g, ents in groups.items():
            m = np.isin(ent, ents) & held_s
            rel_null[g][i] = ok[m & d["has_rel"][rel]].mean() if (m & d["has_rel"][rel]).any() else np.nan
            ent_null[g][i] = oke[m].mean() if m.any() else np.nan
    for g in groups:
        out[g] = {"relation_9": {"mean": float(np.nanmean(rel_null[g])), "band": percentile_ci(rel_null[g][~np.isnan(rel_null[g])]) if not np.isnan(rel_null[g]).all() else None},
                  "entity_all": {"mean": float(np.nanmean(ent_null[g])), "band": percentile_ci(ent_null[g][~np.isnan(ent_null[g])]) if not np.isnan(ent_null[g]).all() else None}}
    return out


def loo_layer_scores(b, xe_layers, xa_layers, cls, what):
    """Leave-one-build-sentence-out on build entities and build sentences only.
    what = 'relation': relation accuracy with 9 candidates; 'entity': entity accuracy (all admission prompts)."""
    pos, evf, adf = CLASSES[cls]
    ev_mask, ad_mask = evf(b), adf(b)
    L = xe_layers.shape[1]
    build_rows = ev_mask & b.e_build_sent & np.isin(b.e_ent, b.build_ents)
    sents = np.unique(b.e_sent[build_rows])
    scores = np.zeros(L)
    build_only = np.zeros(len(b.ent_sorted), bool)
    build_only[b.build_ents] = True              # candidates: build entities only (rules §4); no held-out reference is read
    for l in range(L):
        hit = tot = 0
        for s in sents:
            d = decode(b, xe_layers[:, l], xa_layers[:, l], ev_mask, ad_mask, b.build_ents, drop_sentence=s)
            rows = d["rows"]
            m = (b.e_sent[rows] == s) & np.isin(b.e_ent[rows], b.build_ents)
            if what == "relation":
                m = m & d["has_rel"][b.e_rel[rows]]
                ok = argmax_first(d["sim_rel"]) == b.e_rel[rows]
            else:
                ok = argmax_first(d["sim_ent_all"], build_only) == b.e_ent[rows]
            hit += int(ok[m].sum()); tot += int(m.sum())
        scores[l] = hit / tot if tot else np.nan
    return scores


# ------------------------------------------------------------------ text baselines (layer-independent)

def text_baselines(b):
    ev = b.ev
    one = {}
    for c in ev:
        one.setdefault(c["sentence"], c)       # features exclude the subject, so one entity suffices
    feats = {"final_token": lambda c: c["final_token"],
             "final_token+length+distance": lambda c: (c["final_token"], c["length_excluding_subject"], c["subject_to_end"]),
             "prefix": lambda c: (c["prefix_text"], c["anything_follows_subject"])}
    def score(cells_filter, relset, name):
        tr = [c for c in one.values() if c["tier"] == "build" and c["relation"] in relset and cells_filter(c)]
        have = {c["relation"] for c in tr}        # r4: scored on the relations the decoder can be scored on
        te = [c for c in one.values() if c["tier"] == "heldout" and c["relation"] in have and cells_filter(c)]
        if not tr or not te:
            return None
        f = feats[name]
        pred = lookup_baseline([f(c) for c in tr], [c["relation"] for c in tr], [f(c) for c in te], sorted(relset))
        ok = np.array([p == c["relation"] for p, c in zip(pred, te)])
        sub = lambda m: (float(ok[m].mean()) if m.any() else None)
        return {"all": sub(np.ones(len(te), bool)), "frame_novel": sub(np.array([bool(c["frame_novel"]) for c in te])),
                "statements": sub(np.array([not c["question"] for c in te])), "questions": sub(np.array([c["question"] for c in te])),
                "per_sentence": {c["sentence"]: bool(o) for c, o in zip(te, ok)}, "n_sentences": len(te),
                "relations_scored": sorted(have)}
    allr, prim, sing = set(b.rels), set(b.primary), set(b.rels) - set(b.primary)
    out = {}
    for cls, flt, names in (("final", lambda c: True, ["final_token", "final_token+length+distance"]),
                            ("subject_non_initial", lambda c: not c["subject_initial"], ["prefix"]),
                            ("subject_initial", lambda c: c["subject_initial"], ["prefix"])):
        out[cls] = {n: {"candidates_9": score(flt, allr, n), "primary": score(flt, prim, n), "single_object": score(flt, sing, n)} for n in names}
        best = [(v["candidates_9"]["all"], n) for n, v in out[cls].items() if v["candidates_9"]]
        out[cls]["bar_candidates_9"] = max(best)[0] if best else None
    # a prefix is "neutral" when build sentences of at least two relations share it, or it is empty (NOTE 9)
    pre = collections.defaultdict(set)
    for c in one.values():
        if c["tier"] == "build":
            pre[c["prefix_text"]].add(c["relation"])
    out["neutral_prefixes"] = sorted(p for p, r in pre.items() if len(r) >= 2 or p == "")
    return out


# ------------------------------------------------------------------ pair-specific information

def pair_means(b, x, rows_mask, ents):
    """Step 0: pair mean = average of its statement mean and its question mean, non-initial sentences."""
    nR, H = len(b.rel_sorted), x.shape[1]
    m = np.full((len(ents), nR, H), np.nan)
    for i, e in enumerate(ents):
        for r in range(nR):
            sel = rows_mask & (b.e_ent == e) & (b.e_rel == r) & ~b.e_initial
            st, qu = sel & ~b.e_question, sel & b.e_question
            if st.any() and qu.any():
                m[i, r] = (x[st].mean(axis=0, dtype=np.float64) + x[qu].mean(axis=0, dtype=np.float64)) / 2
    return m


def caveats_for(res, secondary, rates):
    """The caveats that travel with an interaction result (rules §6 steps 4 and 5)."""
    out = []
    nr = res.get("null_relation_permutation")
    if nr and nr["method"] == "enumerated":
        n = nr["arrangements_used"]
        out.append(f"The relation-permutation null has only {n} arrangements, so its smallest possible p is 1/{n} = {1 / n:.4f}; "
                   + (f"at {ALPHA} a pair effect needs the observed pairing to equal or beat every other arrangement."
                      if 1 / n < ALPHA else f"a pair effect at {ALPHA} cannot be reached in this test."))
    if not res.get("pair_effect"):
        out.append(CAVEAT_ABSENCE)
    if rates:
        for name, key in (("a pair component", "pair_component"), ("an object component", "object_component")):
            cells = [(a, v) for a, v in rates["power"][key].items() if isinstance(v, dict)]
            out.append(f"Under the tested synthetic generator (hidden {rates['hidden']}, noise {rates['noise_sd']} per dimension), {name} "
                       "was flagged in " + "; ".join(f"{v['flags']} of {v['seeds']} runs at relative amplitude {a}" for a, v in cells) + ".")
    out.append(CAVEAT_POWER)
    if secondary:
        out.append(CAVEAT_SECONDARY)
    return out


def interaction_test(b, x, draws, rng, held_mask, answers=None, secondary=False, rates=None):
    """x: evaluated rows [N_ev, H] at the pre-chosen layer, final position. Build entities only.
    held_mask selects the held-out sentences of this test (frame-novel only for the primary test).
    secondary: the all-held-out test, or any test on the residual rows; its reading is prefixed."""
    tag = SECONDARY if secondary else ""
    ents = sorted(b.build_ents)                 # alphabetical by label
    mb = pair_means(b, x, b.e_build_sent, ents)
    mh = pair_means(b, x, held_mask, ents)
    avail = ~(np.isnan(mb[:, :, 0]).any(axis=0) | np.isnan(mh[:, :, 0]).any(axis=0))
    rels = np.flatnonzero(avail)
    names = [b.rel_sorted[r] for r in rels]
    res = {"relations_used": names, "relations_unavailable": [b.rel_sorted[r] for r in np.flatnonzero(~avail)]}
    if len(rels) < 2:
        res.update(statistic=None, pair_effect=False, reading=tag + "unavailable: fewer than two relations")
        res["caveats"] = caveats_for(res, secondary, rates)
        return res
    ib, ih = two_way_interaction(mb[:, rels]), two_way_interaction(mh[:, rels])
    st, c_ent = interaction_statistics(ib, ih, draws, rng)
    res.update(st)
    res["pair_effect"] = bool(res["null_entity_permutation"]["p"] < ALPHA and res["null_relation_permutation"]["p"] < ALPHA)
    res["reading"] = tag + ("stable pair-specific information detected; the answer itself (the object) is the leading explanation"
                            if res["pair_effect"] else "no pair-specific component detected; this does not establish absence")
    res["finding_status"] = "secondary, not a finding" if secondary else "primary"
    res["caveats"] = caveats_for(res, secondary, rates)
    # object-sharing diagnostic, per relation
    shares = []
    for r in rels:
        sh = np.zeros((len(ents), len(ents)), bool)
        for a, ea in enumerate(ents):
            for c, ec in enumerate(ents):
                sh[a, c] = a != c and bool(b.objects[(ea, r)] & b.objects[(ec, r)])
        shares.append(sh)
    obj = object_reading(c_ent, shares, names, draws, rng, res["pair_effect"], tag)
    res["object_sharing"] = {"by_relation": obj,
                             "note": "a null diagnostic is not evidence that the component is unrelated to the object; "
                                     "pairs with a unique object are always unresolved"}
    res["interpretation_by_relation"] = {n: obj[n]["interpretation"] for n in names}
    # split by answer outcome: a pair counts as answered when at least half of the prompts that entered
    # its two means are scored "match"
    if answers is None:
        res["by_answer"] = "unavailable: no answers file"
    else:
        ans = np.array([answers[c["id"]] for c in b.ev])
        diag = np.einsum("ree->re", c_ent)      # [r, e]
        yes, no = np.zeros_like(diag, bool), np.zeros_like(diag, bool)
        for k, r in enumerate(rels):
            for a, e in enumerate(ents):
                sel = (b.e_ent == e) & (b.e_rel == r) & ~b.e_initial & (b.e_build_sent | held_mask)
                yes[k, a] = (ans[sel] == "match").mean() >= 0.5
                no[k, a] = not yes[k, a] and (ans[sel] == "no match").mean() >= 0.5
        und = ~(yes | no)                       # too many unresolved prompts to say either way
        mean = lambda m: float(diag[m].mean()) if m.any() else None
        res["by_answer"] = {"answered_pairs": int(yes.sum()), "mean_cosine_answered": mean(yes),
                            "unanswered_pairs": int(no.sum()), "mean_cosine_unanswered": mean(no),
                            "undetermined_pairs": int(und.sum()), "mean_cosine_undetermined": mean(und),
                            "rule": "answered: at least half of the pair's prompts score match; unanswered: otherwise, at least half score no match; "
                                    "undetermined: neither (unresolved prompts decide nothing)"}
    return res


def pair_decoders(b, d):
    """DP, DC and the supplementary additive composite DA, on build pairs' held-out sentences. Descriptive
    only; flagged uninformative when the composite is at ceiling (rules §6 step 6)."""
    rows = d["rows"]
    ents = np.array(sorted(b.build_ents))       # alphabetical by label: ties go to the first
    rel, ent = b.e_rel[rows], b.e_ent[rows]
    isb = np.isin(ent, ents)
    bs, hs = b.e_build_sent[rows] & isb, (~b.e_build_sent[rows]) & isb
    z = d["z"]
    nR = len(b.rel_sorted)
    use = np.flatnonzero(d["has_rel"])
    ref = np.full((len(ents), nR, z.shape[1]), np.nan)
    for i, e in enumerate(ents):
        for r in use:
            sel = bs & (ent == e) & (rel == r)
            if sel.any():
                sents = np.unique(b.e_sent[rows][sel])
                ref[i, r] = np.mean([z[sel & (b.e_sent[rows] == s)].mean(axis=0) for s in sents], axis=0)   # each sentence once
    ok_rel = ~np.isnan(ref[:, :, 0]).any(axis=0)
    rr = np.flatnonzero(ok_rel)
    if not len(rr):
        return None
    flat = ref[:, rr].reshape(len(ents) * len(rr), -1)
    m = hs & np.isin(rel, rr)
    true_e = np.array([np.flatnonzero(ents == e)[0] for e in ent[m]])
    true_r = np.array([np.flatnonzero(rr == r)[0] for r in rel[m]])
    truth = true_e * len(rr) + true_r
    dp = argmax_first(cos_matrix(z[m], flat)) == truth
    # DC: the pair with the highest sum of entity and relation similarities; the sum separates, so it is
    # the best entity together with the best relation
    se, sr = d["sim_ent_all"][m], d["sim_rel"][m][:, rr]
    dc144 = (argmax_first(se[:, ents]) == true_e) & (argmax_first(sr) == true_r)
    dc_all = (argmax_first(se) == ent[m]) & (argmax_first(sr) == true_r)
    # DA (supplementary, not in the rules' primary set): entity main effect + relation main effect of the
    # build-sentence pair references
    add = ref[:, rr].mean(axis=1, keepdims=True) + ref[:, rr].mean(axis=0, keepdims=True) - ref[:, rr].mean(axis=(0, 1), keepdims=True)
    da = argmax_first(cos_matrix(z[m], add.reshape(len(ents) * len(rr), -1))) == truth
    comp = float(dc144.mean())
    informative = comp < COMPOSITE_CEILING
    return {"n": int(m.sum()), "candidates": int(flat.shape[0]), "DP_pair_reference": float(dp.mean()),
            "DC_composite_same_candidates": comp, "DC_composite_entity_24_candidates": float(dc_all.mean()),
            "DA_additive_composite_supplementary": float(da.mean()), "DP_minus_DC": float(dp.mean() - comp),
            "DP_minus_DA_supplementary": float(dp.mean() - da.mean()),
            "composite_ceiling": COMPOSITE_CEILING, "informative": bool(informative),
            "status": "descriptive only" if informative else "uninformative: the composite is at ceiling",
            "note": "never read as a test of pair-specific information"}


# ------------------------------------------------------------------ driver

def analyse_rowtype(b, rows, L, text, n_shuffle, n_boot, n_perm, answers, rng, primary_rowtype, rates=None):
    groups = {"build_entities": b.build_ents, "heldout_entities": b.held_ents}
    out = {"curves": {}, "shuffled_label_bands": {}, "admission_reference_baseline": {}}
    keep = {}
    for cls, (pos, evf, adf) in CLASSES.items():
        ev_mask, ad_mask = evf(b), adf(b)
        curves, bands, adm = [], [], []
        for l in range(L):
            d = decode(b, rows[("ev", pos)][:, l], rows[("ad", pos)][:, l], ev_mask, ad_mask, b.build_ents)
            a = accuracies(b, d, groups)
            curves.append(a["table"])
            bands.append(shuffle_bands(b, d, groups, n_shuffle, rng))
            adm.append(admission_baseline(b, rows[("ad", pos)][:, l], ad_mask, b.build_ents, groups))
            keep[(cls, l)] = (d, a)
        out["curves"][cls] = curves
        out["shuffled_label_bands"][cls] = bands
        out["admission_reference_baseline"][cls] = adm
        out.setdefault("relations_with_reference", {})[cls] = [b.rel_sorted[r] for r in np.flatnonzero(keep[(cls, 0)][0]["has_rel"])]
    # layer selection: build entities and build sentences only; ties to the lower layer.
    # Entity: separately per position, and never layer 0 (the token layer) when another layer exists.
    s_rel = loo_layer_scores(b, rows[("ev", "final")], rows[("ad", "final")], "final", "relation")
    l_rel = int(np.nanargmax(s_rel))
    ent_sel = {}
    for cls, pos in (("subject_non_initial", "subject"), ("final", "final")):
        sc = loo_layer_scores(b, rows[("ev", pos)], rows[("ad", pos)], cls, "entity")
        elig = sc.copy()
        if L > 1:
            elig[0] = np.nan
        ent_sel[cls] = (int(np.nanargmax(elig)), sc)
    out["layer_selection"] = {"relation_layer": l_rel, "relation_scores": s_rel.tolist(),
                              "entity_layer_subject_non_initial": ent_sel["subject_non_initial"][0], "entity_scores_subject_non_initial": ent_sel["subject_non_initial"][1].tolist(),
                              "entity_layer_final": ent_sel["final"][0], "entity_scores_final": ent_sel["final"][1].tolist(),
                              "layer_0_eligible_for_entity": L == 1,
                              "rule": "leave-one-build-sentence-out on build entities; relation: 9 candidates, final position, all layers; "
                                      "entity: all admission prompts, the 16 build entities as the only candidates, separately at the subject position (non-initial) and the final position, layer 0 not eligible; ties to the lower layer"}
    # quoted numbers, read on held-out entities and held-out sentences
    q = {}
    def matrix(ok, rws, ents, mask):
        c = np.full((len(ents), len(b.sent_ids)), np.nan)
        for i, e in enumerate(ents):
            m = mask & (b.e_ent[rws] == e)
            c[i, b.e_sent[rws][m]] = ok[m]
        return c[:, ~np.isnan(c).all(axis=0)]
    d, a = keep[("final", l_rel)]
    rws = d["rows"]
    held_s = ~b.e_build_sent[rws]
    cm = matrix(a["correct"]["rel9"], rws, b.held_ents, held_s & a["scorable"])
    q["relation_final"] = {"layer": l_rel, "heldout_entities_heldout_sentences": a["table"]["heldout_entities"]["relation"]["all"],
                           "by_subset": a["table"]["heldout_entities"]["relation"], "build_entities": a["table"]["build_entities"]["relation"]["all"],
                           "bootstrap_9": bootstrap_matrix(cm, n_boot, rng), "per_entity_9": {b.ent_label[e]: float(np.nanmean(cm[i])) for i, e in enumerate(b.held_ents)},
                           "range_over_entities": [float(np.nanmin(np.nanmean(cm, axis=1))), float(np.nanmax(np.nanmean(cm, axis=1)))],
                           "text_bar_9": text["final"]["bar_candidates_9"], "token_baseline_DT_9": keep[("final", 0)][1]["table"]["heldout_entities"]["relation"]["all"]["candidates_9"],
                           "shuffled_band": out["shuffled_label_bands"]["final"][l_rel]["heldout_entities"]["relation_9"]}
    conf = np.zeros((len(b.rel_sorted), len(b.rel_sorted)), int)
    m = held_s & np.isin(b.e_ent[rws], b.held_ents) & a["scorable"]
    np.add.at(conf, (b.e_rel[rws][m], a["pred"]["rel9"][m]), 1)
    q["relation_final"]["confusion_true_by_predicted"] = {"labels": b.rel_sorted, "counts": conf.tolist()}
    jm = matrix(a["correct"]["rel9"] & a["correct"]["ent_all"], rws, b.held_ents, held_s & a["scorable"])
    q["joint_final"] = {"layer": l_rel, **a["table"]["heldout_entities"]["joint"]["all"], "bootstrap": bootstrap_matrix(jm, n_boot, rng),
                        "note": "descriptive; entity from all admission prompts, relation with 9 candidates; not a test of pair-specific information"}
    # entity: three numbers at each position (absolute; minus layer 0; minus the admission-reference baseline)
    def diff(x, y):
        return None if x is None or y is None else float(x - y)
    for cls in ("subject_non_initial", "final"):
        l_ent = ent_sel[cls][0]
        d2, a2 = keep[(cls, l_ent)]
        rws = d2["rows"]
        held_s = ~b.e_build_sent[rws]
        absolute = a2["table"]["heldout_entities"]["entity"]["heldout_sentences"]
        layer0 = keep[(cls, 0)][1]["table"]["heldout_entities"]["entity"]["heldout_sentences"]
        adm = out["admission_reference_baseline"][cls][l_ent]
        e = {"layer": l_ent, "chance": 1 / len(b.ent_sorted), "candidates": len(b.ent_sorted),
             "absolute": {"all_admission": absolute["all_admission"], "carriers_only": absolute["carriers_only"], "n": absolute["n"]},
             "layer_0_same_prompts_DT": {"all_admission": layer0["all_admission"], "carriers_only": layer0["carriers_only"]},
             "difference_from_layer_0": {k: diff(absolute[k], layer0[k]) for k in ("all_admission", "carriers_only")},
             "admission_reference_baseline": {k: adm[k]["heldout_entities"] for k in ("all_admission", "carriers_only")},
             "admission_reference_baseline_build_entities": {k: adm[k]["build_entities"] for k in ("all_admission", "carriers_only")},
             "difference_from_admission_reference_baseline": {k: diff(absolute[k], adm[k]["heldout_entities"]) for k in ("all_admission", "carriers_only")},
             "heldout_entities": a2["table"]["heldout_entities"]["entity"], "build_entities": a2["table"]["build_entities"]["entity"],
             "shuffled_band": out["shuffled_label_bands"][cls][l_ent]["heldout_entities"]["entity_all"]}
        for k in ("ent_all", "ent_carriers"):
            cm = matrix(a2["correct"][k], rws, b.held_ents, held_s)
            e["bootstrap_" + k] = bootstrap_matrix(cm, n_boot, rng)
            e["per_entity_" + k] = {b.ent_label[x]: float(np.nanmean(cm[i])) for i, x in enumerate(b.held_ents)}
        conf = np.zeros((len(b.ent_sorted), len(b.ent_sorted)), int)
        np.add.at(conf, (b.e_ent[rws][held_s], a2["pred"]["ent_all"][held_s]), 1)
        e["confusion_true_by_predicted"] = {"labels": b.ent_label, "heldout_entities": [b.ent_label[x] for x in b.held_ents], "counts": conf.tolist()}
        q["entity_" + cls] = e
    out["quoted"] = q
    l_ent = ent_sel["subject_non_initial"][0]
    # relation under a change of entity: references from one half of the build entities (draw order)
    h1, h2 = b.build_ents[:8], b.build_ents[8:]
    half = {}
    for name, ref, other in (("references_1_8", h1, h2), ("references_9_16", h2, h1)):
        d = decode(b, rows[("ev", "final")][:, l_rel], rows[("ad", "final")][:, l_rel], np.ones(len(b.ev), bool), ~b.a_ends, ref)
        a = accuracies(b, d, {"other_half": other, "heldout_entities": b.held_ents})
        half[name] = {g: a["table"][g]["relation"]["all"] for g in a["table"]}
    out["relation_under_entity_change"] = {"layer": l_rel, "position": "final", **half}
    # ablation without the tagged sentences, references rebuilt
    abl = {}
    for cls, l in (("final", l_rel), ("subject_non_initial", l_ent)):
        pos, evf, adf = CLASSES[cls]
        d = decode(b, rows[("ev", pos)][:, l], rows[("ad", pos)][:, l], evf(b) & ~b.e_tagged, adf(b), b.build_ents)
        a = accuracies(b, d, groups)
        abl[cls] = {"layer": l, "tagged_sentences_removed": int(len(set(b.e_sent[b.e_tagged]))),
                    "heldout_entities": {"relation": a["table"]["heldout_entities"]["relation"]["all"], "entity": a["table"]["heldout_entities"]["entity"]["heldout_sentences"]}}
    out["ablation_without_tagged"] = abl
    # causal-order diagnostic: relation decoding at the subject position against the prefix baseline
    diag = {}
    for cls in ("subject_non_initial", "subject_initial"):
        d, a = keep[(cls, l_rel)]
        rws = d["rows"]
        per = {}
        for s in np.unique(b.e_sent[rws]):
            c = b.ev[np.flatnonzero(b.e_sent == s)[0]]
            if c["tier"] != "heldout":
                continue
            m = (b.e_sent[rws] == s)
            pb = (text[cls]["prefix"]["candidates_9"] or {}).get("per_sentence", {}).get(c["sentence"])
            per[c["sentence"]] = {"decoder": float(a["correct"]["rel9"][m].mean()), "prefix_baseline": pb, "prefix": c["prefix_text"],
                                  "neutral_prefix": c["prefix_text"] in text["neutral_prefixes"], "has_reference": bool(d["has_rel"][b.rel_sorted.index(c["relation"])])}
        neutral = [v for v in per.values() if v["neutral_prefix"] and v["has_reference"]]
        diag[cls] = {"layer": l_rel, "decoder_mean_neutral_prefix": float(np.mean([v["decoder"] for v in neutral])) if neutral else None,
                     "prefix_baseline_mean_neutral_prefix": float(np.mean([bool(v["prefix_baseline"]) for v in neutral])) if neutral else None,
                     "n_neutral_sentences": len(neutral), "per_sentence": per}
    out["causal_order_diagnostic"] = diag
    # pair-specific information: primary = frame-novel held-out sentences; secondary = all held-out sentences
    x = rows[("ev", "final")][:, l_rel]
    label = "primary" if primary_rowtype else "secondary row type"
    out["interaction_test"] = {
        "layer": l_rel, "position": "final", "row_type_status": label,
        "primary_frame_novel": {"heldout_sentences": "frame-novel only",
                                **interaction_test(b, x, n_perm, rng, (~b.e_build_sent) & b.e_novel, answers, secondary=not primary_rowtype, rates=rates)},
        "secondary_all_heldout": {"heldout_sentences": "all; open to an entity-by-frame effect; never substitutes for the primary test",
                                  **interaction_test(b, x, n_perm, rng, ~b.e_build_sent, answers, secondary=True, rates=rates)}}
    out["pair_decoders"] = {"layer": l_rel, "position": "final", **(pair_decoders(b, keep[("final", l_rel)][0]) or {})}
    if answers is None:
        out["by_answer"] = "unavailable: no answers file"
    else:
        d, a = keep[("final", l_rel)]
        ans = np.array([answers[c["id"]] for c in b.ev])[d["rows"]]
        m0 = (~b.e_build_sent[d["rows"]]) & np.isin(b.e_ent[d["rows"]], b.held_ents)
        out["by_answer"] = {k: {"n": int((m0 & (ans == k)).sum()), "relation_9": float(a["correct"]["rel9"][m0 & (ans == k)].mean()) if (m0 & (ans == k)).any() else None,
                                "entity_all": float(a["correct"]["ent_all"][m0 & (ans == k)].mean()) if (m0 & (ans == k)).any() else None} for k in ("match", "no match", "unresolved")}
    return out


def summary_text(rep):
    lines = []
    for rt in ("ffn_in", "resid"):
        r = rep["rowtypes"][rt]; q = r["quoted"]
        pd = r["pair_decoders"]
        lines += [f"== {rt} ({'primary' if rt == 'ffn_in' else 'secondary'})",
                  f"relation, final position, layer {q['relation_final']['layer']}: held-out entities x held-out sentences "
                  f"{q['relation_final']['heldout_entities_heldout_sentences']['candidates_9']:.3f} (9 candidates); text bar {q['relation_final']['text_bar_9']}; "
                  f"layer 0 {q['relation_final']['token_baseline_DT_9']}; shuffled band {q['relation_final']['shuffled_band']['band']}"]
        for cls in ("subject_non_initial", "final"):
            e = q["entity_" + cls]
            lines.append(f"entity, {cls}, layer {e['layer']} (24 candidates, chance {e['chance']:.3f}): absolute {e['absolute']['all_admission']} "
                         f"(carriers only {e['absolute']['carriers_only']}); minus layer 0 {e['difference_from_layer_0']['all_admission']}; "
                         f"minus admission-reference baseline {e['difference_from_admission_reference_baseline']['all_admission']} "
                         f"(baseline {e['admission_reference_baseline']['all_admission']})")
        lines.append(f"joint (descriptive): {q['joint_final']['joint']} product {q['joint_final']['product']}")
        for key in ("primary_frame_novel", "secondary_all_heldout"):
            it = r["interaction_test"][key]
            if it.get("statistic") is None:
                lines.append(f"interaction {key}: {it['reading']}")
                lines += ["  caveat: " + c for c in it["caveats"]]
                continue
            lines.append(f"interaction {key} ({len(it['relations_used'])} relations, {it['pairs']} pairs): statistic {it['statistic']:.4f}; "
                         f"entity-permutation p {it['null_entity_permutation']['p']:.4g}; relation-permutation p {it['null_relation_permutation']['p']:.4g} "
                         f"({it['null_relation_permutation']['method']}); {it['reading']}")
            lines.append(f"  unavailable relations: {it['relations_unavailable']}; object reading: {it['interpretation_by_relation']}")
            lines += ["  caveat: " + c for c in it["caveats"]]
            ba = it.get("by_answer")
            if isinstance(ba, dict):                              # the counts come before any answer-conditioned number
                lines.append(f"  pairs by answer outcome: answered {ba['answered_pairs']}, unanswered {ba['unanswered_pairs']}, undetermined {ba['undetermined_pairs']}")
                lines.append(f"  mean cosine by answer outcome (diagnostic): answered {ba['mean_cosine_answered']}, unanswered {ba['mean_cosine_unanswered']}, undetermined {ba['mean_cosine_undetermined']}")
        lines += [f"pair decoders ({pd.get('status')}): DP {pd.get('DP_pair_reference')} composite {pd.get('DC_composite_same_candidates')}", ""]
    ao = rep.get("answer_outcomes_by_relation")
    if isinstance(ao, dict):
        lines.append("answer outcomes by relation (match / no match / unresolved; unresolved rate):")
        lines += [f"  {r}: {v['match']} / {v['no match']} / {v['unresolved']}; {v['unresolved_rate']:.3f}" for r, v in ao.items()]
    else:
        lines.append(f"answer outcomes by relation: {ao}")
    return "\n".join(lines)


def answer_outcomes(b, answers):
    """Counts of the three outcomes per relation over every evaluated prompt, with the unresolved rate."""
    out = {}
    for r in b.rel_sorted + ["all"]:
        v = {k: sum(1 for c in b.ev if (r == "all" or c["relation"] == r) and answers[c["id"]] == k) for k in OUTCOMES}
        v["unresolved_rate"] = v["unresolved"] / max(1, sum(v[k] for k in OUTCOMES))
        out[r] = v
    return out


def main(argv):
    bank_p, cap, out_p = argv[0], argv[1], argv[2]
    fast = "--fast" in argv
    synthetic = "--synthetic" in argv
    if not str(out_p).endswith(".json"):
        raise SystemExit("REFUSED: the report path must end in .json")
    def side(flag, what):
        """An optional JSON input; unreadable or malformed is a refusal."""
        if flag not in argv:
            return None
        try:
            return json.load(open(argv[argv.index(flag) + 1]))
        except Exception as e:
            raise SystemExit(f"REFUSED: the {what} file cannot be read ({type(e).__name__})")
    answers, rates = side("--answers", "answers"), side("--rates", "rates")
    if rates is not None:
        try:
            caveats_for({"pair_effect": False}, False, rates)
        except Exception as e:
            raise SystemExit(f"REFUSED: the rates file is not in the expected form ({type(e).__name__})")
    if not (pathlib.Path(cap) / "manifest.json").is_file():
        refuse(cap, "there is no manifest.json")
    n_shuffle, n_boot, n_perm = (200, 400, 2000) if fast else (1000, 2000, 10000)
    t0 = time.time()
    b = Bank(bank_p)
    if answers is not None:
        check_answers(b, answers)
    text = text_baselines(b)
    rep = {"schema": "graphaddr.gq3.report.v4", "rules": RULES, "seed": SEED,
           "inputs": {"bank_sha256": file_sha(bank_p), "analysis_script_sha256": file_sha(__file__),
                      "capture_manifest_sha256": file_sha(pathlib.Path(cap) / "manifest.json"),
                      "answers_sha256": file_sha(argv[argv.index("--answers") + 1]) if answers is not None else None,
                      "synthetic_rates_sha256": file_sha(argv[argv.index("--rates") + 1]) if rates is not None else None,
                      "synthetic": synthetic},
           "resamples": {"shuffles": n_shuffle, "bootstrap": n_boot, "permutations": n_perm, "fast": fast},
           "entities": {"build": [b.ent_label[e] for e in b.build_ents], "heldout": [b.ent_label[e] for e in b.held_ents]},
           "caveats": [CAVEAT_ABSENCE, CAVEAT_POWER, CAVEAT_SECONDARY],
           "answer_outcomes_by_relation": answer_outcomes(b, answers) if answers is not None else "unavailable: no answers file",
           "text_baselines": text, "rowtypes": {}}
    for rt, fname in (("ffn_in", "ffn_in.f32"), ("resid", "resid.f32")):
        rows, L, H = load_rows(cap, b, fname, synthetic)
        rng = np.random.default_rng(SEED)
        rep["rowtypes"][rt] = analyse_rowtype(b, rows, L, text, n_shuffle, n_boot, n_perm, answers, rng, rt == "ffn_in", rates)
        rep["layers"], rep["hidden"] = L, H
        del rows
    json.dump(rep, open(out_p, "w"), indent=1)
    txt = summary_text(rep)
    open(str(out_p).replace(".json", ".txt"), "w").write(txt)
    json.dump({"seconds": round(time.time() - t0, 1), "bank": str(pathlib.Path(bank_p).resolve()),
               "capture": str(pathlib.Path(cap).resolve()), "report": str(pathlib.Path(out_p).resolve())},
              open(str(out_p).replace(".json", ".log.json"), "w"), indent=1)
    print(txt)
    return rep


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
