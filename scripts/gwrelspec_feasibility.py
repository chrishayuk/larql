"""GW-RELSPEC-1 feasibility, model-free: airport -> {airport code, host country, opening year/city}.

    gwrelspec_feasibility.py OUT_DIR

Tokenizer only (the pinned Gemma 3 4B tokenizer). No model is loaded, no prompt is run, no entity is
screened for eligibility, and no split is assigned. Entities and answers come from the public-domain
OurAirports dataset, fetched into output/gw-relspec-1/source-ourairports/ (sha256 recorded).

Checks, per the RELSPEC-1 r1 reviews:
- relation phrases: each candidate is exactly 2 tokens, so the A2/A3 windows are 4 tokens with slots 0-1
  shared; slots 2 and 3 differ pairwise between the source relation and both target relations;
- airport code answers: single-token share, first-token multiplicity, entity-unique first tokens;
- host country answers: first token, and collisions with code first tokens;
- subject echo: the code's first token, or the country's first token, appearing in the subject's tokens;
- population counts by airport class, after each exclusion.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_baseline_plan as bp  # noqa: E402

SRC = ROOT / "output/gw-relspec-1/source-ourairports"
PHRASINGS = {"A2": "For {x}, the {rel} is", "A3": "{x}'s {rel} is"}
RELATIONS = {"source:opening_year": " opening year", "source:city_served": " city served",
             "target:code": " airport code", "target:country": " host country"}
CLASSES = ("large_airport", "medium_airport")


def sha(p):
    return "sha256:" + hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists")
    tok = bp.tokenizer()

    def toks(s):
        return [tok.id_to_token(i) for i in tok.encode(s, add_special_tokens=False).ids]

    countries = {r["code"]: r["name"] for r in csv.DictReader(open(SRC / "countries.csv", encoding="utf-8"))}
    rows = [r for r in csv.DictReader(open(SRC / "airports.csv", encoding="utf-8"))
            if r["type"] in CLASSES and r["scheduled_service"] == "yes" and len(r["iata_code"]) == 3]
    rep = {"schema": "larql.gwrelspec.feasibility.v1", "model_free": True, "tokenizer_sha256": "sha256:" + bp.feas.TOKENIZER_SHA,
           "source": {"airports_sha256": sha(SRC / "airports.csv"), "countries_sha256": sha(SRC / "countries.csv"),
                      "fetched_utc": (SRC / "fetched_utc.txt").read_text().strip(),
                      "url": "https://davidmegginson.github.io/ourairports-data/"},
           "filters": {"types": CLASSES, "scheduled_service": "yes", "iata_code": "3 letters"}}

    # relation windows
    win = {}
    for ph, t in PHRASINGS.items():
        for rel, phrase in RELATIONS.items():
            full = toks(t.format(x="Heathrow Airport", rel=phrase.strip()).replace("Heathrow Airport", "X"))
            win[f"{ph}|{rel}"] = {"phrase_tokens": toks(phrase), "two_tokens": len(toks(phrase)) == 2}
    pairs = {}
    srcs = [r for r in RELATIONS if r.startswith("source")]
    tgts = [r for r in RELATIONS if r.startswith("target")]
    for s in srcs:
        for t in tgts:
            a, b = toks(RELATIONS[s]), toks(RELATIONS[t])
            pairs[f"{s}->{t}"] = {"slot2_differs": a[0] != b[0], "slot3_differs": len(a) > 1 and len(b) > 1 and a[1] != b[1]}
    a, b = toks(RELATIONS["target:code"]), toks(RELATIONS["target:country"])
    pairs["code<->country"] = {"slot2_differs": a[0] != b[0], "slot3_differs": a[1] != b[1]}
    rep["windows"], rep["window_pairs"] = win, pairs

    # per-entity answers
    ent = []
    for r in rows:
        code = toks(" " + r["iata_code"])
        cname = countries.get(r["iso_country"], "")
        ctry = toks(" " + cname) if cname else []
        city = toks(" " + r["municipality"]) if r["municipality"] else []
        subj = {ph: toks(PHRASINGS[ph].split("{x}")[0] + r["name"]) for ph in PHRASINGS}
        echo = {ph: {"code": code[0] in subj[ph], "country": bool(ctry) and ctry[0] in subj[ph],
                     "city": bool(city) and city[0] in subj[ph]} for ph in PHRASINGS}
        ent.append({"iata": r["iata_code"], "name": r["name"], "type": r["type"], "country": cname,
                    "city": r["municipality"], "code_tokens": code, "country_tokens": ctry, "echo": echo})
    def derivability(e):
        """'prefix': the code begins a word of the name or city; 'subsequence': its letters occur in order in
        one word; 'neither'. Case-insensitive, letters only."""
        c = e["iata"].lower()
        words = [re.sub("[^a-z]", "", w.lower()) for w in re.findall(r"[^\W\d_]+", e["name"] + " " + (e["city"] or ""))]
        if any(w.startswith(c) for w in words):
            return "prefix"
        if any(re.search(".*".join(map(re.escape, c)), w) for w in words):
            return "subsequence"
        return "neither"
    for e in ent:
        e["derivability"] = derivability(e)
    first = collections.Counter(e["code_tokens"][0] for e in ent)
    for e in ent:
        e["code_first_unique"] = first[e["code_tokens"][0]] == 1
        e["code_first_vs_country_first"] = bool(e["country_tokens"]) and e["code_tokens"][0] == e["country_tokens"][0]

    def summary(es):
        n = len(es)
        return {"n": n,
                "code_single_token": sum(len(e["code_tokens"]) == 1 for e in es),
                "code_first_unique_in_class": sum(e["code_first_unique"] for e in es),
                "code_first_token_classes": len({e["code_tokens"][0] for e in es}),
                "code_first_max_multiplicity": max(collections.Counter(e["code_tokens"][0] for e in es).values()) if es else 0,
                "code_echo_any_phrasing": sum(any(v["code"] for v in e["echo"].values()) for e in es),
                "country_echo_any_phrasing": sum(any(v["country"] for v in e["echo"].values()) for e in es),
                "city_echo_any_phrasing": sum(any(v["city"] for v in e["echo"].values()) for e in es),
                "country_missing": sum(not e["country_tokens"] for e in es),
                "code_first_equals_country_first": sum(e["code_first_vs_country_first"] for e in es),
                "countries": len({e["country"] for e in es})}
    rep["populations"] = {c: summary([e for e in ent if e["type"] == c]) for c in CLASSES}
    rep["populations"]["large+medium"] = summary(ent)
    # the strictest usable subset: single-token code, no code or country echo
    clean = [e for e in ent if len(e["code_tokens"]) == 1 and not any(v["code"] or v["country"] for v in e["echo"].values())]
    rep["populations"]["single_token_code_no_echo"] = summary(clean)
    rep["pool_derivability"] = dict(collections.Counter(e["derivability"] for e in clean))
    rep["pool_derivability_by_type"] = {d: dict(collections.Counter(e["type"] for e in clean if e["derivability"] == d))
                                        for d in ("prefix", "subsequence", "neither")}
    rep["single_token_codes_examples"] = sorted(e["iata"] for e in clean)[:60]
    rep["most_common_code_first_tokens"] = first.most_common(15)
    rep["opening_year"] = "NOT in OurAirports: no model-free ground truth; would need a separate sourced list"
    out.mkdir(parents=True)
    (out / "feasibility.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    (out / "entities.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in ent))
    print(json.dumps({k: rep[k] for k in ("windows", "window_pairs", "populations", "most_common_code_first_tokens")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
