#!/usr/bin/env python3
"""GW-BREADCRUMB-2 stage 2: the population freeze manifest.

Every value is derived from the files and modules it describes, never
retyped: file hashes are computed, constants and seeds are imported from the
code that uses them, and the envelope is read from the verified calibration
output by `gwbreadcrumb2_feasibility.load_envelope`. Self-checks run before
anything is written.

    python3 -I scripts/gwbreadcrumb2_freeze.py population CALIBRATION_SHA256 OUT
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import gwbreadcrumb1 as design  # noqa: E402
import gwbreadcrumb2_feasibility as feas  # noqa: E402
import gwbreadcrumb2_population as pop  # noqa: E402
import gwbreadcrumb2_score as score  # noqa: E402

SCHEMA = "larql.gwbreadcrumb2.population-freeze.v1"
GEONAMES = "output/gw-breadcrumb-2-sources/geonames-20261115"
TOKENIZER = "/Users/christopherhay/chris-models/gemma3-4b-it.vindex3/tokenizer.json"
INVENTORY = "bench/gw-breadcrumb-2/population.draft.json"
FEASIBILITY = "bench/gw-breadcrumb-2/feasibility.draft.json"
CANDIDATES = "bench/gw-breadcrumb-2/candidate-set.json"
CALIBRATION = "bench/gw-breadcrumb-2/calibration.modelfree.json"
IMPLEMENTATION = (
    "scripts/gwbreadcrumb2_population.py", "scripts/test_gwbreadcrumb2_population.py",
    "scripts/gwbreadcrumb2_feasibility.py", "scripts/test_gwbreadcrumb2_feasibility.py",
    "scripts/gwbreadcrumb2_score.py", "scripts/test_gwbreadcrumb2_score.py",
    "scripts/gwbreadcrumb1.py", "scripts/gwbreadcrumb2_freeze.py")


def sha(path) -> str:
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(calibration_sha: str) -> dict:
    inv = json.loads((ROOT / INVENTORY).read_text(encoding="utf-8"))
    feasibility = json.loads((ROOT / FEASIBILITY).read_text(encoding="utf-8"))
    candidates = json.loads((ROOT / CANDIDATES).read_text(encoding="utf-8"))
    envelope = feas.load_envelope(ROOT / CALIBRATION, calibration_sha)

    # ── self-checks ──
    sources = {name: sha(ROOT / GEONAMES / name) for name in pop.SOURCES}
    assert inv["source"] == sources, "inventory's recorded source hashes differ from the files"
    assert inv["tokenizer_sha256"] == sha(TOKENIZER), "tokenizer hash differs"
    assert inv["model_execution"] == "none"
    units = len(inv["entities"]) + len(inv["excluded"])
    assert units == inv["funnel"]["admin2_units"], "inclusion/exclusion ledger does not balance"
    assert len(inv["entities"]) == inv["funnel"]["included"]
    assert all(e["reasons"] for e in inv["excluded"]), "an excluded unit has no reason"
    codes = [e["code"] for e in inv["entities"]] + [e["code"] for e in inv["excluded"]]
    assert len(codes) == len(set(codes)), "a unit appears twice"
    reasons = collections.Counter(r for e in inv["excluded"] for r in e["reasons"])
    assert {k: v for k, v in inv["funnel"].items() if k not in ("admin2_units", "included")} \
        == dict(reasons), "funnel counts differ from the recorded reasons"
    assert feasibility["inventory_sha256"] == sha(ROOT / INVENTORY)
    capped = feas.capped(inv["entities"], 20)
    assert len(capped) == 3324, "the 20-per-country cap no longer gives 3,324 regions"
    assert set(candidates["admin2_country_tokens"]) == {e["country_code"] for e in inv["entities"]}
    assert candidates["breadcrumb1_sealed_sha256"] == sha(ROOT / pop.SEALED_BREADCRUMB1)

    return {
        "schema": SCHEMA, "stage": 2, "status": "frozen_population",
        "model_execution": "none",
        "protocol": {"path": "docs/gw-breadcrumb-2-protocol.md",
                     "sha256": sha(ROOT / "docs/gw-breadcrumb-2-protocol.md")},
        "source": {"geonames_dir": GEONAMES, "files": sources,
                   "downloaded_at": (ROOT / GEONAMES / "downloaded_at.txt").read_text().strip(),
                   "tokenizer": {"path": TOKENIZER, "sha256": sha(TOKENIZER)},
                   "prior_populations": {p: sha(ROOT / p) for p in pop.PRIOR}},
        "inventory": {"path": INVENTORY, "sha256": sha(ROOT / INVENTORY),
                      "admin2_units": inv["funnel"]["admin2_units"],
                      "included": inv["funnel"]["included"],
                      "excluded": len(inv["excluded"]),
                      "countries": len({e["country_code"] for e in inv["entities"]}),
                      "funnel": inv["funnel"], "rules": inv["rules"]},
        "cap": {"per_country": 20, "seed": feas.CAP_SEED, "regions": len(capped),
                "capped_codes_sha256": "sha256:" + hashlib.sha256(
                    json.dumps(sorted(r["code"] for r in capped)).encode()).hexdigest()},
        "selection": {"target_cap": feas.TARGET_CAP, "target_balance_seed": feas.TARGET_SEED,
                      "donor_rank_seed": feas.RANK_SEED,
                      "target_rank": "sha256(json.dumps([donor_rank_seed, code, '']))"},
        "eligibility": {"rules_1_to_3": "gwbreadcrumb1.path_length (frozen)",
                        "prefix": list(design.PREFIX), "horizon": design.HORIZON,
                        "rule_4_gap_min_nats": score.GAP_MIN,
                        "implementation": "gwbreadcrumb2_score.eligible"},
        "donors": {"primary": ["B", "B2", "C", "C2"], "exploratory": ["C_s", "B_s", "B2_s"],
                   "b_reuse": feas.B_REUSE, "b_country_share": feas.B_COUNTRY_SHARE,
                   "caps_count_b_and_b2_together": True, "c_c2_uncapped": True,
                   "subject_disjoint_for_exploratory_only": True,
                   "implementation": ["gwbreadcrumb2_feasibility.assign",
                                      "gwbreadcrumb2_feasibility.assign_secondary"]},
        "floors": dict(zip(("targets", "target_countries", "b_b2_countries"), feas.FLOORS)),
        "envelope": {"target": envelope["target"], "donor": envelope["donor"],
                     "source": CALIBRATION, "calibration_sha256": calibration_sha,
                     "loaded_by": "gwbreadcrumb2_feasibility.load_envelope",
                     "check": "gwbreadcrumb2_feasibility.envelope_check"},
        "candidate_set": {"path": CANDIDATES, "sha256": sha(ROOT / CANDIDATES),
                          "tokens": len(candidates["candidate_token_ids"]),
                          "from_breadcrumb1": candidates["breadcrumb1_tokens"],
                          "added_from_admin2": len(candidates["added_from_admin2"])},
        "feasibility": {"path": FEASIBILITY, "sha256": sha(ROOT / FEASIBILITY)},
        "calibration": {"path": CALIBRATION, "sha256": calibration_sha},
        "implementation": {p: sha(ROOT / p) for p in IMPLEMENTATION},
    }


def main(argv):
    if len(argv) != 3 or argv[0] != "population":
        print("usage: population CALIBRATION_SHA256 OUT", file=sys.stderr)
        return 2
    body = build(argv[1])
    with open(argv[2], "x", encoding="utf-8") as handle:
        handle.write(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: body[k] for k in ("inventory", "cap", "floors", "envelope",
                                           "candidate_set")}, indent=1, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
