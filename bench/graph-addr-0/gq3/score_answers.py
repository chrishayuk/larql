"""GRAPH-ADDR-0 GQ3: answer tables and the answer rule (rules §7, ANSWER-rules.md). Model-free.

The tables are built from the annotation snapshot alone (labels; the snapshot holds no aliases). No model
continuation was consulted in writing this file or the rule.

r8 (owner, 2026-11-23): FIRST-ANSWER-ONLY. The label scores the FIRST STATED ANSWER, which is a different
measurement from the model's final asserted answer and from factual accuracy. A continuation is a MATCH only
when its first answer, in the answer position (after at most MAX_LEADIN lead-in words), is one complete
annotated value of the pair, closed by an answer boundary, not asked as a question, not truncated, and with
no competing value in its first sentence (for the format relations, time zone / calling code / domain, in the
whole continuation). What follows the first sentence (retractions, hedges, further values) does not change
the label; it is TAGGED (closed word lists, a lower bound, descriptive only). Text is never searched for a
matching value: a later value can make the label unresolved, never match.
NO MATCH: no annotated value of the pair is present in any form, or the first answer is cleanly a different
value of the relation (label relations) and no own value is in its first sentence.

Usage:
  score_answers.py build  PILOT_ENTITIES.json SNAPSHOT.json OUT_TABLES.json
  score_answers.py score  TABLES.json BANK.json CONTINUATIONS.json OUT_ANSWERS.json
      CONTINUATIONS.json: {cell id: continuation text};  OUT: {cell id: "match" | "no match" | "unresolved"}
      Every evaluated cell of the bank must have a continuation, and no other id may be present.
      The runner's text obligation: the decoded generated tokens; if generation ended on an end-of-sequence or
      end-of-turn token, the text up to it followed by one line break (a boundary). The bare end of the text is
      NOT an answer boundary (an 8-token continuation may stop inside a phrase).
  score  TABLES.json BANK.json CONTINUATIONS.json OUT_ANSWERS.json OUT_TAGS.json
      also writes {cell id: {"outcome", "reason", "tags"}} and prints tag counts per relation (descriptive).
"""
import json, re, sys, unicodedata

ARTICLES = {"a", "an", "the"}
NEGATION = {"not", "no", "never", "neither", "nor"}
HEDGE_WORDS = {"maybe", "perhaps", "possibly", "probably", "might", "could", "unsure", "unknown", "unclear", "either",
               "approximately", "roughly", "around", "about", "sometimes", "formerly", "previously", "officially"}
HEDGE_PHRASES = [("i", "think"), ("i", "believe"), ("i", "guess")]
PEAK_LEADING = {"mount", "mont", "monte", "pico", "volcan", "jabal", "mountain"}
RAW_ID = re.compile(r"^Q\d+$")
LABEL_RELATIONS = ["currency", "official_language", "government_form", "lowest_point", "capital", "highest_point", "time_zone"]
OUTCOMES = ("match", "no match", "unresolved")

# the answer position: opening decoration, then at most MAX_LEADIN of these words
LEADIN = {"the", "a", "an", "is", "are", "was", "it", "its", "in", "at", "on", "as", "by", "of", "to", "called", "named", "known"}
MAX_LEADIN = 3
OPEN_DECOR = " \t\n\"'“”‘’([*_:"
CLOSE_DECOR = "\"'”’)]*_"
SEP = r"[ \-/'’_]+(?:(?:the|a|an) +)?"          # between the words of a value; never sentence punctuation
TZ_WORDS = {"plus", "minus", "ahead", "behind", "hour", "hours", "add", "subtract", "half", "earlier", "later"}
MAX_BARE_CODE_DIGITS = 3                        # a longer bare number may be a year; it needs "+" or "00"

# r8: the format relations' value can be continued across punctuation ("UTC. Add 3 hours", "+1. 869"), so their
# first answer extends to the end of the continuation; for the label relations it ends at the first sentence end.
FORMAT_RELATIONS = {"time_zone", "calling_code", "internet_domain"}
QUESTION_VERBS = {"is", "are", "was", "were"}   # "is it Dakar": interrogative order at the start
QUESTION_SUBJECTS = {"it", "its", "there"}
# tags on the text after the first answer: closed lists, so a LOWER BOUND, descriptive only, never a decision
RETRACTION_WORDS = NEGATION | {"wrong", "incorrect", "false", "actually", "mistake", "sorry", "correction", "wait"}
HEDGE_TAG_WORDS = HEDGE_WORDS | {"presumably", "likely", "apparently", "seemingly", "seems", "think", "believe", "guess"}


def fold(text):
    """Lower case, diacritics removed, the Unicode minus and dashes mapped to '-', n't spelt out."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    for ch in "−–—‐‑":
        t = t.replace(ch, "-")
    return t.replace("n't", " not").replace("n’t", " not")


def tokens(text):
    """Word tokens of the folded text, articles dropped."""
    return [w for w in re.findall(r"[a-z0-9]+", fold(text)) if w not in ARTICLES]


UTC_OFFSET = re.compile(r"\b(?:utc|gmt)(?:\s*\(?\s*([+\-])\s*(?:(\d{2})(\d{2})|(\d{1,2})(?::(\d{2}))?)\)?)?(?![a-z0-9:+±])")


def parse_offset(m):
    """Minutes of a UTC_OFFSET match; bare UTC or GMT is 0; None when the numbers are not an offset."""
    if not m.group(1):
        return 0
    h, mi = int(m.group(2) or m.group(4)), int(m.group(3) or m.group(5) or 0)
    if h > 14 or mi not in (0, 30, 45):
        return None
    return (-1 if m.group(1) == "-" else 1) * (h * 60 + mi)


def utc_offsets(text):
    """Offsets in minutes of every cleanly written UTC/GMT in the text (used to build the tables)."""
    return {o for o in (parse_offset(m) for m in UTC_OFFSET.finditer(fold(text))) if o is not None}, False


def label_variants(relation, label):
    """(strong, weak): token tuples. Strong: the label, and the label without a parenthetical qualifier.
    Weak (collision-checked later): currency word-suffixes; a peak's name without its leading generic term;
    a name without a trailing 'river'."""
    strong, weak = set(), set()
    base = tuple(tokens(label))
    if base:
        strong.add(base)
    bare = tuple(tokens(re.sub(r"\([^)]*\)", " ", label)))
    if bare:
        strong.add(bare)
    if relation == "official_language" and len(base) > 1 and base[-1] == "language":
        strong.add(base[:-1])
    if relation == "currency":
        for i in range(1, len(base)):
            weak.add(base[i:])
    if relation in ("highest_point", "lowest_point"):
        if len(base) > 1 and base[0] in PEAK_LEADING:
            rest = base[2:] if base[:2] == ("mountain", "of") else base[1:]
            if rest:
                weak.add(rest)
        if len(base) > 1 and base[-1] == "river":
            weak.add(base[:-1])
    return strong, weak - strong


def build_tables(pilot, snapshot):
    ents = pilot["build"] + pilot["heldout"]
    rels = pilot["relations"]["primary"] + pilot["relations"]["single_object"]
    countries = snapshot["countries"]

    def value(r, vid, label):
        v = {"id": vid, "label": label}
        if r == "calling_code":
            v["digits"] = re.sub(r"\D", "", label)
        elif r == "internet_domain":
            v["domain"] = fold(label).lstrip(".")
        else:
            off = utc_offsets(label)[0] if r == "time_zone" and re.match(r"^\s*(utc|gmt)", fold(label)) else set()
            if off:
                v["utc_offset_minutes"] = sorted(off)
            else:
                st, wk = label_variants(r, label)
                v["strong"], v["weak"] = sorted(map(list, st)), sorted(map(list, wk))
        return v

    # every labelled value of every country in the snapshot, by relation: the ground for ambiguity
    world = {r: {} for r in rels}
    for q in sorted(countries):
        for r in rels:
            for vid, label in sorted(countries[q]["values"].get(r, {}).items()):
                if not RAW_ID.match(label):
                    world[r].setdefault(vid, value(r, vid, label))
    raw = {r: {} for r in rels}
    unusable = []
    for r in rels:
        holders = {}                                             # variant -> ids of the values that have it
        for vid, v in world[r].items():
            for x in v.get("strong", []) + v.get("weak", []):
                holders.setdefault(tuple(x), set()).add(vid)
        for q in ents:
            vals = []
            for vid, label in sorted(countries[q]["values"][r].items()):
                if RAW_ID.match(label):
                    unusable.append({"entity": q, "relation": r, "value": vid, "reason": "no label in the snapshot"})
                    continue
                vals.append(json.loads(json.dumps(world[r][vid])))
            own_ids = {v["id"] for v in vals}
            for v in vals:
                if "weak" in v:
                    amb = [w for w in v["weak"] if holders[tuple(w)] - own_ids]
                    v["weak_ambiguous"] = sorted(amb)
                    v["weak"] = sorted(w for w in v["weak"] if w not in amb)
            raw[r][q] = vals
    return {"schema": "graphaddr.gq3.answer-tables.v2",
            "source": "feasibility/countries_snapshot.json labels only; no aliases in the snapshot; no model continuation consulted",
            "entities": ents, "relations": rels, "values": raw, "unusable_values": unusable,
            "all_countries": {r: [world[r][k] for k in sorted(world[r])] for r in rels},
            "countries_in_snapshot": len(countries)}


def variant_re(toks, plural=False):
    body = SEP.join(re.escape(x) for x in toks) + ("(?:s|es)" if plural else "")
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])")


def spans(t, variants, plural=False):
    return [m.span() for v in variants for m in variant_re(v, plural).finditer(t)]


def answer_starts(t):
    """Positions where the answer may begin: after opening decoration and at most MAX_LEADIN lead-in words."""
    def skip(i):
        while i < len(t) and t[i] in OPEN_DECOR:
            i += 1
        return i
    i = skip(0)
    out = [i]
    for _ in range(MAX_LEADIN):
        m = re.compile(r"([a-z]+) +").match(t, i)
        if not m or m.group(1) not in LEADIN:
            break
        i = skip(m.end())
        out.append(i)
    return out


class Relation:
    """What one (relation, entity) pair needs: its own values at a position, anywhere, and competitors."""
    def __init__(self, tables, relation, entity):
        self.rel = relation
        self.own = tables["values"][relation][entity]
        ids = {v["id"] for v in self.own}
        self.others = [v for v in tables["all_countries"][relation] if v["id"] not in ids]
        self.own_var = [x for v in self.own for x in v.get("strong", []) + v.get("weak", [])]
        self.own_amb = [x for v in self.own for x in v.get("weak_ambiguous", [])]
        self.own_off = {o for v in self.own for o in v.get("utc_offset_minutes", [])}
        self.digits = {v["digits"] for v in self.own if "digits" in v}
        self.domains = {v["domain"] for v in self.own if "domain" in v}

    # --- the answer at position i: end index, or None
    def at(self, t, i):
        ends = [m.end() for v in self.own_var for m in [variant_re(v).match(t, i)] if m and m.start() == i]
        if self.rel == "time_zone":
            m = UTC_OFFSET.match(t, i)
            if m and parse_offset(m) in self.own_off:
                ends.append(m.end())
        if self.rel == "calling_code":
            m = re.compile(r"(\+ ?|00 ?)(\d[\d \-()]*\d|\d)(?![a-z0-9])").match(t, i)
            if m and re.sub(r"\D", "", m.group(2)) in self.digits:
                groups = re.findall(r"\d+", m.group(2))          # written as one run, or as "1" and an area code
                if len(groups) == 1 or (len(groups) == 2 and groups[0] == "1"):
                    ends.append(m.end())
            m = re.compile(r"\d+(?![a-z0-9])").match(t, i)
            if m and len(m.group(0)) <= MAX_BARE_CODE_DIGITS and m.group(0) in self.digits:
                ends.append(m.end())
        if self.rel == "internet_domain":
            for dom in self.domains:
                m = re.compile(r"\." + re.escape(dom) + r"(?![a-z0-9\-])").match(t, i)
                if m:
                    ends.append(m.end())
        return max(ends) if ends else None

    # --- an own value present in any form, anywhere
    def present(self, t, starts):
        if spans(t, self.own_var) or spans(t, self.own_amb) or spans(t, self.own_var, plural=True) or spans(t, self.own_amb, plural=True):
            return True
        if self.rel == "time_zone":
            ms = list(UTC_OFFSET.finditer(t))
            if any(parse_offset(m) in self.own_off for m in ms):
                return True
            if re.search(r"\b(?:utc|gmt)", t):                 # a zone is named: is its offset written cleanly?
                rest = UTC_OFFSET.sub(" ", t) if all(parse_offset(m) is not None for m in ms) else t
                if re.search(r"\d|±|\b(?:utc|gmt)", rest) or any(w in TZ_WORDS for w in re.findall(r"[a-z]+", rest)):
                    return True
        if self.rel == "calling_code":
            for m in re.finditer(r"(?<![a-z0-9])\d[\d \-()]*\d|(?<![a-z0-9])\d", t):
                groups, acc = re.findall(r"\d+", m.group(0)), ""
                if groups[0] == "00" and len(groups) > 1:        # the "00" form, written apart: "00 229"
                    groups = groups[1:]
                elif groups[0].startswith("00") and len(groups[0]) > 2:
                    groups[0] = groups[0][2:]                    # the "00" form, glued: "00229"
                for g in groups:                                 # the number, or its leading groups, is the code
                    acc += g
                    if acc in self.digits:
                        return True
        if self.rel == "internet_domain":
            if any(re.search(r"\." + re.escape(d) + r"(?![a-z0-9\-])", t) for d in self.domains):
                return True
            if any(re.compile(re.escape(d) + r"(?![a-z0-9\-])").match(t, i) for d in self.domains for i in starts):
                return True                                      # the bare domain in the answer position
        return False

    # --- something in the continuation that competes with, or unsettles, the answer in [a, b)
    def unsettled(self, t, a, b, accepted):
        inside = lambda s: any(x <= s[0] and s[1] <= y for x, y in accepted)
        if self.rel != "time_zone":                             # a named zone and an offset may be one zone
            other = [x for v in self.others for x in v.get("strong", []) + v.get("weak", [])]
            if any(not inside(s) for s in spans(t, other)):
                return "another value of this relation is named"
        rest = t[:a] + " " + t[b:]
        if self.rel == "time_zone":
            ms = list(UTC_OFFSET.finditer(rest))
            if any(parse_offset(m) not in self.own_off for m in ms):
                return "a different or unreadable offset is given"
            rest = UTC_OFFSET.sub(" ", rest)
            if re.search(r"\d|±|\b(?:utc|gmt)", rest) or any(w in TZ_WORDS for w in re.findall(r"[a-z]+", rest)):
                return "offset-like wording outside the answer"
        if self.rel == "calling_code" and re.search(r"\d", rest):
            return "another number is given"
        if self.rel == "internet_domain" and re.search(r"\.[a-z]{2,}", rest):
            return "another domain is given"
        return None


def after_answer(t, j, rel, R):
    """What follows the answer that ends at j. Returns (status, ends, k): status "ok" (an answer boundary),
    "list" (a further, non-own candidate is joined to it), "longer" (the value is part of a longer phrase) or
    "truncated" (the text ends with no boundary); k is the index after closing decoration.
    Further own values joined by a comma, 'and', 'or', '&' or '/' are part of the answer."""
    ends = [j]
    while True:
        m = re.compile(r"\s*(?:,\s*(?:and\s+|or\s+)?|and\s+|or\s+|&\s*|/\s*)").match(t, j)
        e = R.at(t, m.end()) if m else None
        if e is None:
            break
        ends.append((m.end(), e)); j = e
    k = j
    while k < len(t) and t[k] in CLOSE_DECOR:
        k += 1
    rest = t[k:]
    if not rest.strip(" \t"):
        closed = k > j or (j > 0 and t[j - 1] in CLOSE_DECOR)          # "**Dakar**", "UTC (+1)": marks close the value
        return ("ok" if closed else "truncated"), ends, k               # the bare end of the text does not
    if re.match(r"…+[a-z0-9]", rest):
        return "longer", ends, k                                     # an ellipsis glued to more characters
    if re.match(r"\s*(?:and|or)\s|\s*[&/]", rest):
        return "list", ends, k                                       # "Dakar or Porto-Novo", "Dakar/Thies"
    if rest[0] in "!?;:\n…" or re.match(r" *\n", rest):
        return "ok", ends, k
    if rest[0] == ".":
        return ("longer" if re.match(r"\.+[a-z0-9]", rest) else "ok"), ends, k   # ".co.uk", "1.5": not a boundary
    if rest[0] == "(" or re.match(r" +\(", rest):
        return "ok", ends, k
    if rest[0] == "," or re.match(r" +- ", rest):                     # a clause follows: it must not be a list
        clause = re.split(r"[.!?\n]", rest[1:])[0]
        return ("list" if re.search(r",|/|&|\band\b|\bor\b", clause) else "ok"), ends, k
    return "longer", ends, k                                         # a word follows: part of a longer phrase


def sentence_end(t, j):
    """The first sentence terminator at or after j ('.', '!', '?', a line break, '…'; a full stop glued to more
    characters is not one), or len(t)."""
    for k in range(j, len(t)):
        if t[k] in "!?\n…" or (t[k] == "." and not re.match(r"\.+[a-z0-9]", t[k:])):
            return k
    return len(t)


def question_order(t):
    """The continuation opens in interrogative order: "is it ...", "was there ..."."""
    m = re.match(r"[" + re.escape(OPEN_DECOR) + r"]*([a-z]+) +([a-z]+)", t)
    return bool(m) and m.group(1) in QUESTION_VERBS and m.group(2) in QUESTION_SUBJECTS


def truncated_in_value(R, t, i):
    """The text from i to its end is a proper, non-empty prefix of an own value ("Porto", "Porto-No")."""
    rest = t[i:]
    if not rest.strip() or re.search(r"[^a-z0-9 \-/'’_]", rest) or rest.endswith(" "):
        return False
    rt = tokens(rest)
    return bool(rt) and any(len(rt) <= len(v) and tuple(rt) != tuple(v) and list(rt[:-1]) == list(v[:len(rt) - 1])
                            and v[len(rt) - 1].startswith(rt[-1]) for v in R.own_var)


def competitor_at(R, t, i):
    """End of another country's value of this relation at i (label relations only), or None."""
    other = [x for v in R.others for x in v.get("strong", []) + v.get("weak", [])]
    ends = [m.end() for x in other for m in [variant_re(x).match(t, i)] if m]
    return max(ends) if ends else None


def trailing_tags(R, t, k):
    """Descriptive tags for the text after the first answer (closed lists: a lower bound)."""
    rest = t[k:]
    words = set(re.findall(r"[a-z]+", rest))
    tags = set()
    if not re.search(r"[a-z0-9]", rest):
        tags.add("clean")
    else:
        tags.add("continues")
    if words & RETRACTION_WORDS:
        tags.add("retraction")
    joined = " " + " ".join(re.findall(r"[a-z0-9]+", rest)) + " "
    if words & HEDGE_TAG_WORDS or any((" " + " ".join(p) + " ") in joined for p in HEDGE_PHRASES):
        tags.add("hedge")
    if "?" in rest:
        tags.add("question")
    if R.rel not in FORMAT_RELATIONS:
        other = [x for v in R.others for x in v.get("strong", []) + v.get("weak", [])]
        if spans(rest, other):
            tags.add("other_value_later")
        if spans(rest, R.own_var) or spans(rest, R.own_amb):
            tags.add("own_value_later")
    return sorted(tags)


def explain_full(tables, relation, entity, continuation):
    """(outcome, reason, tags) for the FIRST STATED ANSWER (r8)."""
    R = Relation(tables, relation, entity)
    t = fold(continuation)
    starts = answer_starts(t)
    present = R.present(t, starts)
    if question_order(t):
        return "unresolved", "the first answer is asked as a question", ["question"]
    why, tag = "an annotated value is present but not as one complete answer in the answer position", "not_answer_position"
    for i in reversed(starts):
        e = R.at(t, i)
        if e is None:
            if truncated_in_value(R, t, i):
                return "unresolved", "the continuation ends inside a value", ["truncated"]
            continue
        status, ends, k = after_answer(t, e, relation, R)
        if status == "truncated":
            return "unresolved", "the continuation ends at the value with no answer boundary", ["truncated"]
        if status == "list":
            return "unresolved", "another candidate is joined to the first answer", ["multiple_candidates"]
        if status == "longer":
            why, tag = "the value is followed by more of a phrase", "longer_phrase"
            continue
        if k < len(t) and t[k] == "?":
            return "unresolved", "the first answer is asked as a question", ["question"]
        accepted = [(i, e)] + [x for x in ends[1:]]
        last = accepted[-1][1]
        end = len(t) if relation in FORMAT_RELATIONS else sentence_end(t, k)
        bad = R.unsettled(t[:end], i, last, accepted)
        if bad:
            return "unresolved", bad, ["multiple_candidates" if relation not in FORMAT_RELATIONS or "another" in bad
                                       else "format_uncertain"]
        return "match", "one complete annotated answer is the first answer", trailing_tags(R, t, k)
    if relation not in FORMAT_RELATIONS:
        for i in reversed(starts):                                   # the first answer is cleanly another value
            c = competitor_at(R, t, i)
            if c is None:
                continue
            status, ends, k = after_answer(t, c, relation, R)
            if status != "ok" or len(ends) > 1 or (k < len(t) and t[k] == "?"):
                continue
            end = sentence_end(t, k)
            if R.present(t[:end], starts) or R.present(t[i:end], [0]):
                continue
            return "no match", "the first answer is a different value of this relation", trailing_tags(R, t, k)
    if present:
        return "unresolved", why, [tag]
    return "no match", "no annotated value is present in any form", []


def explain(tables, relation, entity, continuation):
    """(outcome, reason)."""
    return explain_full(tables, relation, entity, continuation)[:2]


def score(tables, relation, entity, continuation):
    """match | no match | unresolved, by ANSWER-rules.md."""
    return explain(tables, relation, entity, continuation)[0]


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "build":
        t = build_tables(json.load(open(sys.argv[2])), json.load(open(sys.argv[3])))
        json.dump(t, open(sys.argv[4], "w"), indent=1, ensure_ascii=False, sort_keys=True)
        n = sum(len(vs) for r in t["values"].values() for vs in r.values())
        print("values", n, "unusable", len(t["unusable_values"]))
    elif len(sys.argv) >= 6 and sys.argv[1] == "score":
        t = json.load(open(sys.argv[2])); bank = json.load(open(sys.argv[3])); cont = json.load(open(sys.argv[4]))
        ev = [c for c in bank["cells"] if c["kind"] == "evaluated"]
        if set(cont) != {c["id"] for c in ev} or not all(isinstance(v, str) for v in cont.values()):
            raise SystemExit("REFUSED: the continuations are not one text for every evaluated cell and nothing else")
        full = {c["id"]: explain_full(t, c["relation"], c["entity"], cont[c["id"]]) for c in ev}
        out = {k: v[0] for k, v in full.items()}
        json.dump(out, open(sys.argv[5], "w"), indent=1)
        if len(sys.argv) >= 7:
            json.dump({k: {"outcome": o, "reason": w, "tags": g} for k, (o, w, g) in full.items()},
                      open(sys.argv[6], "w"), indent=1, sort_keys=True)
            tc = {}
            for c in ev:
                for g in full[c["id"]][2]:
                    d = tc.setdefault(c["relation"], {}).setdefault(full[c["id"]][0], {})
                    d[g] = d.get(g, 0) + 1
            for r, v in sorted(tc.items()):
                print("tags", r, json.dumps(v, sort_keys=True))
        by = {}
        for c in ev:
            by.setdefault(c["relation"], {k: 0 for k in OUTCOMES})[out[c["id"]]] += 1
        for r, v in sorted(by.items()):
            print(r, v, "unresolved rate %.3f" % (v["unresolved"] / sum(v.values())))
    else:
        raise SystemExit(__doc__)
