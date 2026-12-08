"""GW-TEMPLATE-FACTORIAL: analysis of the natural baseline (bound before
inference).

Inputs: the bound population plan and the admitted baseline records.
Nothing here is chosen by hand.

**Per cell:**

- **first_token_accepted:** the greedy first answer token is in the
  country's accepted first-token set.
- **eligible (CUR-F definition, applied to every relation, capital
  included):** first_token_accepted, and the best accepted candidate logit
  exceeds the best candidate logit outside the accepted set by at least
  `GAP_NATS`. Candidates are the relation's candidate set in the plan.
- **exact_answer:** the decoded greedy continuation, with leading whitespace
  removed, begins with one of the answer's surface forms. The forms are the
  ones the plan's accepted set was built from, with no curation.
  `continuation_exhausted` marks a continuation that is a proper prefix of a
  form (the answer is longer than the continuation).

**Per relation and phrasing:** counts of each, plus the most common greedy
first tokens among cells that are not first_token_accepted. That last count
separates formatting from retrieval failures descriptively.

**Per relation:** countries eligible in all three phrasings.

- **Capital (reference relation):** that set is reported. Capital
  first-token collisions are listed.
- **Second relations:** the frozen cohort rule (`gwtemplate_cohort.select`)
  runs on each, in `FALLBACK_ORDER`, and `decide` picks the first feasible
  one or STOP. Ledgers, conflict edges and per-country donor counts are kept
  for every relation, feasible or not.

Usage: gwtemplate_baseline_analyze.py PLAN.json OUT.jsonl REPORT.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_cohort as cohort  # noqa: E402

GAP_NATS = 1.0
PHRASINGS = ("P1", "P2", "P3")
TOP_FAILURE_TOKENS = 12


def eligibility(cell: dict, row: dict, candidates: list[int]) -> dict:
    acc = set(cell["accepted_first_tokens"])
    ro = row["readout"]
    logits = dict(zip(candidates, ro["candidate_logits"]))
    inside = [v for t, v in logits.items() if t in acc]
    outside = [v for t, v in logits.items() if t not in acc]
    if not inside:
        raise ValueError(f"{cell['id']}: no accepted token in the candidate set")
    gap = max(inside) - (max(outside) if outside else float("-inf"))
    first_ok = ro["next"] in acc
    return {"first_token_accepted": first_ok, "gap": gap, "eligible": first_ok and gap >= GAP_NATS}


def exact(continuation_text: str, forms: list[str]) -> dict:
    s = continuation_text.lstrip()
    hit = any(s.startswith(f) for f in forms)
    exhausted = (not hit) and any(f.startswith(s) and len(s) < len(f) for f in forms if s)
    return {"exact_answer": hit, "continuation_exhausted": exhausted}


def answer_forms(relation: str, country: dict) -> list[str]:
    """The surface forms the plan's accepted set was built from (r3, no curation)."""
    if relation == "capital":
        return [country["capital"]]
    if relation == "currency_name":
        n = country["currency_name"]
        return sorted({n, n.lower(), n + "s", n.lower() + "s"})
    if relation == "currency_code_iso4217":
        return [country["currency_code"]]
    return [country["iso3"]]


def class_of(relation: str, country: dict) -> str:
    return {"currency_name": country["currency_name"], "currency_code_iso4217": country["currency_code"],
            "country_code_iso3166_alpha3": country["iso3"], "capital": country["capital"]}[relation]


def analyse(plan: dict, rows: list[dict], countries: dict, decode) -> dict:
    """`countries`: iso -> the pinned GeoNames record. `decode`: token ids -> text."""
    if [r["id"] for r in rows] != [c["id"] for c in plan["cells"]]:
        raise ValueError("records do not match the plan's cells in order")
    per_cell = []
    for c, r in zip(plan["cells"], rows):
        country = countries[c["country"]]
        e = eligibility(c, r, plan["candidate_sets"][c["candidate_set"]])
        x = exact(decode(r["continuation"]), answer_forms(c["relation_name"], country))
        per_cell.append({"id": c["id"], "relation": c["relation_name"], "phrasing": c["phrasing"],
                         "country": c["country"], "next": r["readout"]["next"], **e, **x})

    relations = list(dict.fromkeys(c["relation"] for c in per_cell))
    matrix, intersections, failures = {}, {}, {}
    for rel in relations:
        cells = [c for c in per_cell if c["relation"] == rel]
        matrix[rel] = {}
        for p in PHRASINGS:
            cs = [c for c in cells if c["phrasing"] == p]
            matrix[rel][p] = {k: sum(c[k] for c in cs) for k in
                              ("first_token_accepted", "eligible", "exact_answer", "continuation_exhausted")}
            matrix[rel][p]["n"] = len(cs)
            failures[f"{rel} {p}"] = collections.Counter(
                decode([c["next"]]) for c in cs if not c["first_token_accepted"]).most_common(TOP_FAILURE_TOKENS)
        by_country = collections.defaultdict(dict)
        for c in cells:
            by_country[c["country"]][c["phrasing"]] = c
        all3 = sorted(k for k, v in by_country.items() if all(v[p]["eligible"] for p in PHRASINGS))
        exact3 = sorted(k for k, v in by_country.items() if all(v[p]["exact_answer"] for p in PHRASINGS))
        pattern = collections.Counter("".join("E" if v[p]["eligible"] else "-" for p in PHRASINGS)
                                      for v in by_country.values())
        intersections[rel] = {"countries": len(by_country), "eligible_all_three": len(all3),
                              "exact_all_three": len(exact3), "eligibility_patterns_P1P2P3": dict(pattern),
                              "eligible_countries": all3}

    # Capital: the reference relation. Report its intersection and collisions.
    capital = None
    if "capital" in relations:
        elig = set(intersections["capital"]["eligible_countries"])
        acc = {c["country"]: tuple(c["accepted_first_tokens"]) for c in plan["cells"]
               if c["relation_name"] == "capital"}
        shared = collections.defaultdict(list)
        for k in sorted(elig):
            for t in acc[k]:
                shared[t].append(k)
        capital = {"eligible_all_three": len(elig),
                   "first_token_collisions": {decode([t]): ks for t, ks in shared.items() if len(ks) > 1}}

    # Second relation: the frozen rule, in the frozen order.
    second = []
    for rel in cohort.FALLBACK_ORDER:
        if rel not in relations:
            raise ValueError(f"relation {rel} missing from the baseline; the fallback order cannot be applied")
        classes, firsts = collections.defaultdict(list), {}
        for c in plan["cells"]:
            if c["relation_name"] != rel or c["phrasing"] != PHRASINGS[0]:
                continue
            k = class_of(rel, countries[c["country"]])
            classes[k].append(c["country"])
            f = tuple(c["accepted_first_tokens"])
            if firsts.setdefault(k, f) != f:
                raise ValueError(f"{rel}: class {k} has two accepted sets")
        res = cohort.select(dict(classes), {k: list(v) for k, v in firsts.items()},
                            set(intersections[rel]["eligible_countries"]))
        donors = {}
        total = sum(len(v) for v in res["members"].values())
        for k, v in res["members"].items():
            for country in v:
                donors[country] = total - len(v)
        res["donors_available"] = donors
        second.append((rel, res))
    decision = cohort.decide(second)
    return {
        "gap_nats": GAP_NATS,
        "eligibility_matrix": matrix,
        "intersections": intersections,
        "first_tokens_when_not_accepted": failures,
        "capital_reference": capital,
        "second_relation_cohorts": {rel: res for rel, res in second},
        "fallback_order": list(cohort.FALLBACK_ORDER),
        "decision": {"relation": decision["relation"],
                     "reason": decision.get("reason"),
                     "n_countries": decision.get("cohort", {}).get("n_countries"),
                     "n_classes": decision.get("cohort", {}).get("n_classes")},
        "per_cell": per_cell,
    }


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    import gwtemplate_baseline_plan as tplan
    plan = json.loads(Path(argv[0]).read_text())
    rows = [json.loads(l) for l in Path(argv[1]).read_text().splitlines() if l.strip()]
    tok = tplan.tokenizer()
    countries = {c["iso"]: c for c in tplan.feas.countries()}
    rep = analyse(plan, rows, countries, lambda ids: tok.decode(ids, skip_special_tokens=False))
    Path(argv[2]).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"matrix": rep["eligibility_matrix"], "decision": rep["decision"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
