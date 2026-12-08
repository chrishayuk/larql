"""GW-TEMPLATE-FACTORIAL test 1: model-free population facts and a proposed
split, from the admitted natural baseline (baseline-01). No inference.

Reads the bound plan and report, writes one JSON with:
- the capital x ISO 4217 joint population;
- subject start positions and span lengths per relation and phrasing;
- subject-echo countries (the accepted first answer token is a subject token);
- capital first-token collisions inside each population;
- a PROPOSED entity-disjoint test-3 holdout, drawn deterministically from the
  joint population before any transplant (sizes are an open owner decision);
- PROPOSED test-1 donor pairs per relation (length-matched, disjoint accepted
  first-token sets, no subject-echo, never a holdout country).

Usage: gwtemplate_test1_population.py OUT.json [HOLDOUT_N] [DONORS_PER_TARGET]
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "output/gw-template-factorial/baseline-01"
PHRASINGS = ("P1", "P2", "P3")
RELATIONS = ("capital", "currency_code_iso4217")
HOLDOUT_SALT = "gw-template-factorial/test3-entity-holdout/v1|"
DONOR_SALT = "gw-template-factorial/test1-donors/v1|"


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(p: Path) -> str:
    return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv):
    if len(argv) not in (1, 2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    holdout_n = int(argv[1]) if len(argv) > 1 else 28
    k = int(argv[2]) if len(argv) > 2 else 2
    plan = json.loads((BASE / "plan.json").read_text())
    rep = json.loads((BASE / "report.json").read_text())
    cells = {c["id"]: c for c in plan["cells"]}

    def cell(rel, p, iso):
        return cells[f"{rel}|{p}|{iso}"]

    pops = {"capital": set(rep["intersections"]["capital"]["eligible_countries"]),
            "currency_code_iso4217": set(rep["second_relation_cohorts"]["currency_code_iso4217"]["countries"])}
    joint = sorted(pops["capital"] & pops["currency_code_iso4217"])
    iso_class = {c: k_ for k_, v in rep["second_relation_cohorts"]["currency_code_iso4217"]["members"].items()
                 for c in v}

    def accepted(rel, iso):
        return set(cell(rel, "P1", iso)["accepted_first_tokens"])

    def subj_ids(rel, p, iso):
        c = cell(rel, p, iso)
        return [c["token_ids"][i] for i in c["subject"]["tokens"]]

    echo = {rel: sorted(i for i in pops[rel] if accepted(rel, i) & set(subj_ids(rel, "P1", i))) for rel in RELATIONS}

    geometry = {}
    for rel in RELATIONS:
        geometry[rel] = {}
        for p in PHRASINGS:
            cs = [cell(rel, p, i) for i in sorted(pops[rel])]
            geometry[rel][p] = {
                "template_example": cell(rel, p, "FR")["text"],
                "subject_start": dict(collections.Counter(c["subject"]["tokens"][0] for c in cs)),
                "subject_len": dict(sorted(collections.Counter(len(c["subject"]["tokens"]) for c in cs).items())),
                "relation_token": dict(collections.Counter(c["relation"]["tokens"][0] for c in cs)),
            }
        same_ids = sum(len({tuple(subj_ids(rel, p, i)) for p in PHRASINGS}) == 1 for i in pops[rel])
        geometry[rel]["subject_ids_identical_across_phrasings"] = f"{same_ids}/{len(pops[rel])}"

    # Proposed entity-disjoint holdout for test 3, from the joint population,
    # excluding subject-echo countries, by salted hash order.
    eligible_for_holdout = [i for i in joint if i not in echo["capital"]]
    holdout = sorted(sorted(eligible_for_holdout, key=lambda i: h(HOLDOUT_SALT + i))[:holdout_n])

    donors = {}
    for rel in RELATIONS:
        dev = sorted(i for i in pops[rel] if i not in holdout and i not in echo[rel])
        pairs, short = {}, []
        for y in dev:
            ly = len(cell(rel, "P1", y)["subject"]["tokens"])
            cands = [x for x in dev if x != y and len(cell(rel, "P1", x)["subject"]["tokens"]) == ly
                     and not (accepted(rel, x) & accepted(rel, y))
                     and (rel != "currency_code_iso4217" or iso_class[x] != iso_class[y])]
            cands.sort(key=lambda x: h(f"{DONOR_SALT}{rel}|{y}|{x}"))
            pairs[y] = cands[:k]
            if len(cands) < k:
                short.append(y)
        donors[rel] = {"development_targets": len(dev), "donors_per_target": k, "pairs": pairs,
                       "targets_short_of_donors": short,
                       "transplant_cells_full_3x3": sum(len(v) for v in pairs.values()) * 9}

    col = {}
    for name, pop in (("capital_all", pops["capital"]), ("joint", set(joint))):
        shared = collections.defaultdict(list)
        for i in sorted(pop):
            for t in accepted("capital", i):
                shared[t].append(i)
        col[name] = {str(t): v for t, v in shared.items() if len(v) > 1}

    res = {
        "schema": "larql.gwtemplate.test1-population.v1",
        "status": "MODEL-FREE PROPOSAL for the test 1 design; nothing here is frozen or authorised",
        "inputs": {"plan_sha256": sha_file(BASE / "plan.json"), "report_sha256": sha_file(BASE / "report.json"),
                   "script_sha256": sha_file(Path(__file__))},
        "populations": {"capital_all_three": len(pops["capital"]),
                        "iso4217_cohort": len(pops["currency_code_iso4217"]),
                        "joint": len(joint), "joint_countries": joint,
                        "joint_iso_classes": len({iso_class[i] for i in joint}),
                        "iso_cohort_not_capital_eligible": sorted(pops["currency_code_iso4217"] - pops["capital"])},
        "geometry": geometry,
        "subject_echo": echo,
        "capital_first_token_collisions": col,
        "proposed_test3_entity_holdout": {"n": len(holdout), "salt": HOLDOUT_SALT, "countries": holdout},
        "proposed_test1_donors": donors,
    }
    out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k_: v for k_, v in res.items() if k_ not in ("proposed_test1_donors",)}, indent=1)[:4000])
    for rel, d in donors.items():
        print(rel, {k_: v for k_, v in d.items() if k_ != "pairs"})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
