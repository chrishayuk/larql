#!/usr/bin/env python3
"""GW-BREADCRUMB-1: admission of the transplant run and the registered report.

Reads a sealed protocol and the first complete transplant attempt. The
scoring and the decision rule are scripts/gwbreadcrumb1.py's, unchanged.
See docs/gw-breadcrumb-1-protocol.md.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwbreadcrumb1 as design  # noqa: E402
import gwbreadcrumb1_bound as bound  # noqa: E402
import gwbreadcrumb1_stage as stage  # noqa: E402

ROOT = stage.ROOT
TRANSFER = ("T-in", "K-in", "T-0", "K-0")
SEED = 20261119


def verify_bindings(sealed: dict, root: Path = ROOT) -> str:
    """Everything the seal and the stage-B freeze bound is still what it was.

    Covers the decision rule, the bound, the stage script, the generic
    vocabulary, the protocol document, both populations and the runner
    source, then the seal's own baseline and document. Returns the freeze's
    hash. The container is not re-checked here: the runner checked it against
    the seal when it ran.
    """
    freeze_path = root / stage.BENCH / "stage-b-freeze.json"
    if stage.file_sha(freeze_path) != sealed["stage_b_freeze_sha256"]:
        raise ValueError("the stage-B freeze is not the one the seal names")
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    changed = [name for name, digest in frozen["files"].items()
               if stage.file_sha(root / name) != digest]
    if changed:
        raise ValueError(f"changed since the stage-B freeze: {sorted(changed)}")
    if frozen["executable_sha256"] != sealed["executable_sha256"]:
        raise ValueError("the seal names another executable than the freeze")
    for key in ("baseline", "document"):
        if stage.file_sha(root / sealed[key]["path"]) != sealed[key]["sha256"]:
            raise ValueError(f"the sealed {key} changed")
    return sealed["stage_b_freeze_sha256"]


def check_natural(sealed: dict, run_dir: Path, root: Path = ROOT) -> int:
    """The run's unmodified rows are the baseline's, and the sealed donor
    carrier hashes are those rows'. The runner makes the same comparison;
    this repeats it from the files."""
    def rows(path):
        with open(path, encoding="utf-8") as handle:
            return {r["code"]: r for r in map(json.loads, handle)}
    baseline, natural = rows(root / sealed["baseline"]["path"]), rows(run_dir / "natural.jsonl")
    if sorted(natural) != sorted(r["code"] for r in sealed["regions"]):
        raise ValueError("the run's unmodified rows are not the sealed regions")
    for code, row in natural.items():
        if baseline.get(code) != row:
            raise ValueError(f"an unmodified run departs from the baseline: {code}")
    for target in sealed["targets"]:
        for role in ("b", "c"):
            if target["donor_carrier_sha256"][role] != baseline[target[role]]["carrier_sha256"]:
                raise ValueError(f"a sealed carrier hash is not the baseline's: {target['code']}")
    return len(natural)


def admit(sealed_path: Path, run_dir: Path) -> list[dict]:
    """The outcome rows of a complete transplant run made under the seal."""
    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if sealed.get("status") != "sealed":
        raise ValueError("the protocol is not sealed")
    if manifest.get("schema") != stage.MANIFEST_SCHEMA or manifest.get("status") != "complete":
        raise ValueError("only a complete run admits evidence")
    if manifest.get("stage") != "transplant":
        raise ValueError("not a transplant run")
    if manifest.get("protocol_sha256") != stage.file_sha(sealed_path):
        raise ValueError("the run was not made under this seal")
    for key in ("executable_sha256", "plan_sha256"):
        if manifest.get(key) != sealed[key]:
            raise ValueError(f"the run's {key} is not the sealed one")
    for name in ("natural.jsonl", "outcomes.jsonl"):
        if manifest["lines_sha256"].get(name) != stage.file_sha(run_dir / name):
            raise ValueError("rows do not match their manifest")
    with open(run_dir / "outcomes.jsonl", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    if [r["code"] for r in rows] != [t["code"] for t in sealed["targets"]]:
        raise ValueError("the run does not cover the sealed targets in order")
    layers = [str(layer) for layer in sealed["address"]["layers"]]
    if (manifest.get("targets") != len(sealed["targets"])
            or manifest.get("regions") != len(sealed["regions"])
            or manifest.get("layers") != sealed["address"]["layers"]):
        raise ValueError("the manifest's counts are not the seal's")
    width, prefix = len(sealed["candidate_token_ids"]), sealed["prefix_token_ids"]
    for row, target in zip(rows, sealed["targets"]):
        if len(target["path"]) != target["k"] + len(prefix) + 1 or \
                target["path"][:len(prefix)] != prefix:
            raise ValueError(f"a sealed path is malformed: {target['code']}")
        if (row["k"] != target["k"] or row["identities"] != 2 * len(layers)
                or sorted(row["layers"]) != sorted(layers)
                or any(sorted(row["layers"][l]) != sorted(TRANSFER) for l in layers)):
            raise ValueError(f"an outcome row is incomplete: {row['code']}")
        for layer in layers:
            for arm, role in (("T-in", "b"), ("K-in", "c"), ("T-0", "b"), ("K-0", "c")):
                site = "in" if arm.endswith("in") else "is"
                cell = row["layers"][layer][arm]
                if (cell["donor"] != target[role] or cell["donor_carrier_sha256"]
                        != target["donor_carrier_sha256"][role][f"{layer}|{site}"]):
                    raise ValueError(f"a transplant used an unsealed carrier: {row['code']}")
                # The runner's own receipt of where the answer position is, and
                # the widths the ranks are read over.
                free = (sealed["free_tokens_after_prefix"] if site == "in"
                        else sealed["continuation_tokens"])
                if (cell["forced_tokens"] != len(prefix) + target["k"]
                        or len(cell["free"]) != free
                        or len(cell["candidate_logits"]) != width
                        or len(cell["donor_readout"]) != width):
                    raise ValueError(f"an outcome cell is malformed: {row['code']}")
    return rows


def rank_among(logits: list[float], candidates: list[int], tokens: set[int]) -> int:
    """Rank of the best of `tokens` among the candidate logits (1 is best)."""
    best = max(l for l, c in zip(logits, candidates) if c in tokens)
    return 1 + sum(l > best for l, c in zip(logits, candidates) if c not in tokens)


def scored(sealed: dict, rows: list[dict], layer: int) -> list[dict]:
    """One record per target at a layer: outcomes of both readouts and ranks."""
    candidates = sealed["candidate_token_ids"]
    known = set(candidates)
    out = []
    for target, row in zip(sealed["targets"], rows):
        mine, theirs = set(target["target_tokens"]), set(target["donor_tokens"])
        record = {"code": target["code"], "target_country": target["country"],
                  "b_country": target["b_country"], "b_stratum": target["b_stratum"],
                  "k": target["k"], "path": target["path"],
                  # The unmodified run names the target's country, by eligibility.
                  "N": design.classify(target["path"][-1], mine, theirs, known)}
        if record["N"] != "target":
            raise ValueError(f"a sealed target's baseline does not name its country: "
                             f"{target['code']}")
        for arm in TRANSFER:
            cell = row["layers"][str(layer)][arm]
            record[arm] = design.classify(cell["next"], mine, theirs, known)
            for name, tokens in ((f"{arm}|free", cell["free"]),
                                 (f"{arm}|free_after_first", cell["free"][1:])):
                first = next((t for t in tokens if t in known), None)
                record[name] = ("none" if first is None
                                else design.classify(first, mine, theirs, known))
            record[f"{arm}|target_rank"] = rank_among(cell["candidate_logits"], candidates, mine)
            record[f"{arm}|donor_rank"] = rank_among(cell["candidate_logits"], candidates, theirs)
            carried = theirs if arm.startswith("T") else mine      # the donor's own country
            record[f"{arm}|donor_readout_rank"] = rank_among(
                cell["donor_readout"], candidates, carried)
        out.append(record)
    return out


def distribution(records: list[dict], key: str) -> dict:
    counts = collections.Counter(r[key] for r in records)
    return {outcome: counts[outcome] / len(records) for outcome in design.OUTCOMES}


def diagnostics(records: list[dict], rng) -> dict:
    """The three bootstrap bounds for each statement. They decide nothing."""
    first = [r["target_country"] for r in records]
    second = [r["b_country"] for r in records]
    donor = {arm: np.array([float(r[arm] == "donor") for r in records]) for arm in TRANSFER}
    s_in, s_0 = donor["T-in"] - donor["K-in"], donor["T-0"] - donor["K-0"]
    out = {}
    for name, values in (("S-in", s_in), ("S-0", s_0), ("P", s_in - s_0), ("P'", s_0 - s_in)):
        out[name] = {"by_target_country": bound.one_way_bootstrap(values, first, rng),
                     "by_donor_country": bound.one_way_bootstrap(values, second, rng),
                     "pigeonhole": bound.pigeonhole_bootstrap(values, first, second, rng)}
    return out


def describe(records: list[dict]) -> dict:
    """Reported for every arm, with no statement."""
    share = lambda key, value: float(np.mean([r[key] == value for r in records]))
    median = lambda key: float(np.median([r[key] for r in records]))
    natural = distribution(records, "N")
    out = {"arms": {"N": natural,
                    # Identity reproduced N bit for bit for every target before any
                    # transfer arm ran; the runner refuses otherwise.
                    "I-in": natural, "I-0": natural},
           "free_continuation": {}, "free_continuation_after_its_first_token": {}}
    for arm in TRANSFER:
        loss = 1 - share(arm, "target")                 # N retains the target by eligibility
        out["arms"][arm] = {
            **distribution(records, arm), "target_loss": loss,
            "target_rank_1": float(np.mean([r[f"{arm}|target_rank"] == 1 for r in records])),
            "donor_rank_1": float(np.mean([r[f"{arm}|donor_rank"] == 1 for r in records])),
            "donor_readout_rank_1": float(np.mean(
                [r[f"{arm}|donor_readout_rank"] == 1 for r in records])),
            "median_target_rank": median(f"{arm}|target_rank"),
            "median_donor_rank": median(f"{arm}|donor_rank"),
            "median_donor_readout_rank": median(f"{arm}|donor_readout_rank")}
        out["free_continuation"][arm] = distribution(records, f"{arm}|free")
        # Under the " in" arms the first free token is the replaced position's own.
        out["free_continuation_after_its_first_token"][arm] = distribution(
            records, f"{arm}|free_after_first")
    for site in ("in", "0"):
        t, k = out["arms"][f"T-{site}"], out["arms"][f"K-{site}"]
        out[f"country_specific_loss_{site}"] = t["target_loss"] - k["target_loss"]
        out[f"non_redirecting_damage_{site}"] = t["target_loss"] - t["donor"]
    return out


def statements(records: list[dict], rng=None) -> dict:
    decided = design.decide(records)
    if rng is not None:
        for name, values in diagnostics(records, rng).items():
            decided[name]["diagnostic_bounds"] = values
            decided[name]["fragile"] = bool(
                decided[name]["holds"] and values["pigeonhole"] <= design.DELTA)
    return decided


def subset(records: list[dict], keep) -> dict | None:
    """The statements on a subset, when it still has two clusters each way."""
    chosen = [r for r in records if keep(r)]
    if (len({r["target_country"] for r in chosen}) < 2
            or len({r["b_country"] for r in chosen}) < 2):
        return {"targets": len(chosen), "statements": None}
    return {"targets": len(chosen), "statements": statements(chosen)}


def report(sealed: dict, rows: list[dict], generic: set[int]) -> dict:
    out = {"schema": "larql.gwbreadcrumb1.report.v1", "targets": len(rows),
           "gates_enforced_by_the_runner": (
               "baseline reproduction, identity replay for every target before any "
               "transfer arm, equal coordinates, and landing (one firing, captured carrier "
               "bit-equal to the injected vector) are checked by the runner, which writes "
               "no manifest if any fails. This report admits only a complete run by the "
               "sealed executable; it does not re-verify those gates. The `identities` "
               "count in each row is the runner's constant, not a check."),
           "target_countries": len({t["country"] for t in sealed["targets"]}),
           "b_countries": len({t["b_country"] for t in sealed["targets"]}), "layers": {}}
    roles = {design.PRIMARY_LAYER: "primary", design.SECONDARY_LAYER: "secondary",
             design.DESCRIPTIVE_LAYER: "descriptive"}
    for index, layer in enumerate(sealed["address"]["layers"]):
        records = scored(sealed, rows, layer)
        entry = {"role": roles[layer], "description": describe(records),
                 "records": [{k: v for k, v in r.items() if k != "path"} for r in records]}
        if roles[layer] != "descriptive":
            entry["statements"] = statements(records, np.random.default_rng([SEED, index]))
            countries = collections.Counter(r["b_country"] for r in records)
            largest = min(countries, key=lambda c: (-countries[c], c))
            between = lambda r: r["path"][len(design.PREFIX):len(design.PREFIX) + r["k"]]
            entry["sensitivity"] = {
                "largest_b_country": {"code": largest,
                                      "share_of_rows": countries[largest] / len(records)},
                "without_the_largest_b_country": subset(
                    records, lambda r: r["b_country"] != largest),
                "by_donor_stratum": {s: subset(records, lambda r, s=s: r["b_stratum"] == s)
                                     for s in sorted({r["b_stratum"] for r in records})},
                "generic_path_only": subset(records, lambda r: set(between(r)) <= generic)}
        else:
            # Contrasts only: no statement is read at the descriptive layer.
            decided = design.decide(records)
            entry["contrasts"] = {name: value["contrast"] for name, value in decided.items()
                                  if "contrast" in value}
        out["layers"][str(layer)] = entry
    return out


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "report":
        from gwanswerpath1 import first_complete
        sealed_path = ROOT / stage.BENCH / "sealed-protocol.json"
        run_dir, attempts = first_complete(Path(argv[1]))
        sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
        freeze_sha = verify_bindings(sealed)
        rows = admit(sealed_path, run_dir)
        natural_rows = check_natural(sealed, run_dir)
        generic = set(json.loads((ROOT / stage.BENCH / "generic-vocabulary.json").read_text())[
            "token_ids"])
        body = report(sealed, rows, generic)
        body.update({"attempts": attempts, "sealed_protocol_sha256": stage.file_sha(sealed_path),
                     "stage_b_freeze_sha256": freeze_sha,
                     "report_script_sha256": stage.file_sha(__file__),
                     "unmodified_rows_equal_to_the_baseline": natural_rows,
                     "manifest_sha256": stage.file_sha(run_dir / "manifest.json")})
        with open(argv[2], "x", encoding="utf-8") as handle:
            handle.write(json.dumps(body, indent=1, sort_keys=True) + "\n")
        primary = body["layers"][str(design.PRIMARY_LAYER)]["statements"]
        print(json.dumps({name: value["holds"] for name, value in primary.items()}))
        return 0
    print("usage: report TRANSPLANT_DIR OUT", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
