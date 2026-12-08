#!/usr/bin/env python3
"""GW-BREADCRUMB-1: populations, protocol builders, the stage-B freeze and the seal.

The rules (eligibility, donor assignment, scoring, decision) are in
scripts/gwbreadcrumb1.py and are not restated here. See
docs/gw-breadcrumb-1-protocol.md.
"""
from __future__ import annotations

import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwbreadcrumb1 as design  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "larql.gwbreadcrumb1.protocol.v1"
MANIFEST_SCHEMA = "larql.gwbreadcrumb1.manifest.v1"
BENCH = "bench/gw-breadcrumb-1"
DESIGN_FREEZE = f"{BENCH}/design-freeze.json"
DOCUMENT = "docs/gw-breadcrumb-1-protocol.md"
INVENTORY = "bench/gw-sg-construct-2/population.json"
POOL = "bench/gw-answer-path-1/pool.json"
POOL_RUNS = (("output/gw-answer-path-1/discovery/attempt-01/observations.jsonl",
              "{}|country|canonical|natural"),
             ("output/gw-answer-prefix-1/readout/attempt-01/observations.jsonl", "{}|natural"))
CENSUS_SHARDS_RUN = range(11)                 # GW-SG-CONSTRUCT-2 shards 0-10 ran
KEY = "country|canonical"
CONTINUATION = 14
LAYERS = [design.PRIMARY_LAYER, design.SECONDARY_LAYER, design.DESCRIPTIVE_LAYER]
GENERIC_MIN_COUNTRIES = 3                     # for a path token to count as generic
QUALIFICATION_REGIONS = 6
STAGE_FILES = (DESIGN_FREEZE, DOCUMENT, INVENTORY, POOL, "scripts/gwbreadcrumb1.py",
               "scripts/gwbreadcrumb1_bound.py", "scripts/gwbreadcrumb1_stage.py",
               "crates/larql-demos/examples/inference/gwbreadcrumb1.rs")


def file_sha(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def load_regions(root: Path = ROOT) -> list[dict]:
    """Every region that can be a target or a donor, with its stratum.

    Fresh: no prompt of the region is in a census shard that ran.
    """
    shards = collections.defaultdict(set)
    for path in sorted((root / "bench/gw-sg-construct-2").glob("census-protocol-*.json")):
        shard = int(path.stem.rsplit("-", 1)[1])
        for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
            shards[row["edge_id"].split("|")[0]].add(shard)
    ran = set(CENSUS_SHARDS_RUN)
    out = []
    for source, stratum_of in (
            (INVENTORY, lambda e: "exposed" if shards[e["code"]] & ran else "fresh"),
            (POOL, lambda e: "pool")):
        for e in json.loads((root / source).read_text(encoding="utf-8"))["entities"]:
            cell = e["cells"][KEY]
            out.append({"code": e["code"], "country": e["country_code"], "region": e["region"],
                        "stratum": stratum_of(e), "token_ids": cell["token_ids"],
                        "length": len(cell["token_ids"]), "accepted": cell["accepted"]})
    if len({r["code"] for r in out}) != len(out):
        raise ValueError("a region is in more than one population")
    by_country = collections.defaultdict(set)     # a country's tokens, over its regions
    for r in out:
        by_country[r["country"]] |= set(r["accepted"])
    for r in out:
        r["tokens"] = sorted(by_country[r["country"]])
    return sorted(out, key=lambda r: r["code"])


def candidate_tokens(regions: list[dict]) -> list[int]:
    return sorted({t for r in regions for t in r["tokens"]})


def generic_vocabulary(regions: list[dict], root: Path = ROOT) -> dict:
    """Path tokens that do not identify a country: seen, between " in" and the
    country, in pool regions of at least GENERIC_MIN_COUNTRIES countries.

    From the pool's existing runs only. No confirmation region contributes.
    """
    candidates = set(candidate_tokens(regions))
    pool = {r["code"]: r for r in regions if r["stratum"] == "pool"}
    seen = collections.defaultdict(set)
    paths = 0
    for path, pattern in POOL_RUNS:
        rows = {}
        with open(root / path, encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                rows[record["row_id"]] = record
        for code, r in pool.items():
            record = rows.get(pattern.format(code))
            if record is None:
                continue
            continuation = record["continuation"]
            k = design.path_length(continuation, set(r["tokens"]), candidates)
            if k is None:
                continue
            paths += 1
            for token in continuation[len(design.PREFIX):len(design.PREFIX) + k]:
                seen[token].add(r["country"])
    tokens = sorted(t for t, countries in seen.items() if len(countries) >= GENERIC_MIN_COUNTRIES)
    return {"rule": f"path tokens of pool-eligible regions seen in at least "
                    f"{GENERIC_MIN_COUNTRIES} countries",
            "pool_paths": paths, "path_tokens_seen": len(seen), "token_ids": tokens}


def protocol(status: str, container: str, regions: list[dict], chosen: list[dict]) -> dict:
    return {"schema": SCHEMA, "status": status, "container": container,
            "address": {"site": "ffn", "layers": LAYERS},
            "prefix_token_ids": list(design.PREFIX),
            "continuation_tokens": CONTINUATION,
            "free_tokens_after_prefix": design.HORIZON,
            "candidate_token_ids": candidate_tokens(regions),
            "regions": [{"code": r["code"], "token_ids": r["token_ids"]} for r in chosen],
            "targets": []}


def qualification_regions(regions: list[dict]) -> list[dict]:
    """Pool regions only, the first by rank: no confirmation region is touched."""
    pool = sorted((r for r in regions if r["stratum"] == "pool"),
                  key=lambda r: design.rank("qualification", r["code"]))
    return pool[:QUALIFICATION_REGIONS]


def load_stage(protocol_path: Path, run_dir: Path, stage: str, executable_sha: str) -> list[dict]:
    """The natural rows of a complete run of `stage` made under this protocol."""
    body = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("status") != "complete":
        raise ValueError("only a complete run admits evidence")
    if manifest.get("stage") != stage:
        raise ValueError(f"not a {stage} run")
    if manifest.get("protocol_sha256") != file_sha(protocol_path):
        raise ValueError("the run was not made under this protocol")
    if manifest.get("executable_sha256") != executable_sha:
        raise ValueError("the run was not made by the frozen executable")
    lines = run_dir / "natural.jsonl"
    if manifest["lines_sha256"].get("natural.jsonl") != file_sha(lines):
        raise ValueError("rows do not match their manifest")
    with open(lines, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    if [r["code"] for r in rows] != [r["code"] for r in body["regions"]]:
        raise ValueError("the run does not cover the protocol's regions in order")
    return rows


def ineligibility(continuation: list[int], own: set[int], candidates: set[int]) -> str:
    """Which eligibility rule a baseline continuation fails; "eligible" if none."""
    if design.path_length(continuation, own, candidates) is not None:
        return "eligible"
    if tuple(continuation[:len(design.PREFIX)]) != design.PREFIX:
        return "does_not_begin_with_the_prefix"
    after = continuation[len(design.PREFIX):len(design.PREFIX) + design.HORIZON]
    first = next((t for t in after if t in candidates), None)
    if first is None:
        return "no_country_within_the_horizon"
    if first not in own:
        return "another_country_first"
    return "country_is_the_immediate_token"


def cohort(regions: list[dict], baseline: list[dict]) -> dict:
    """Eligibility from the baseline alone, then donors by the frozen rule."""
    candidates = set(candidate_tokens(regions))
    rows = {row["code"]: row for row in baseline}
    if set(rows) != {r["code"] for r in regions}:
        raise ValueError("the baseline does not cover every region")
    reasons = collections.defaultdict(collections.Counter)
    eligible, k = set(), {}
    for r in regions:
        continuation = rows[r["code"]]["continuation"]
        reason = ineligibility(continuation, set(r["tokens"]), candidates)
        reasons[r["stratum"]][reason] += 1
        if reason == "eligible":
            eligible.add(r["code"])
            k[r["code"]] = design.path_length(continuation, set(r["tokens"]), candidates)
    out = design.assign([{key: r[key] for key in ("code", "country", "length", "stratum",
                                                  "tokens")} for r in regions], eligible)
    for row in out["cohort"]:
        row["k"] = k[row["target"]]
    out["baseline_eligibility"] = {stratum: dict(sorted(counter.items()))
                                   for stratum, counter in sorted(reasons.items())}
    return out


def seal(body: dict, assigned: dict, regions: list[dict], baseline: list[dict],
         identity: dict) -> dict:
    """The sealed protocol: cohort, donors and every donor carrier's hash, bound
    to the executable, the plan, the container, the document and the baseline."""
    if not assigned["feasible"]:
        raise ValueError("an infeasible cohort is not sealed")
    by_code = {r["code"]: r for r in regions}
    rows = {row["code"]: row for row in baseline}
    involved = sorted({code for row in assigned["cohort"]
                       for code in (row["target"], row["b"], row["c"])})
    targets = []
    for row in assigned["cohort"]:
        a, b, c = (by_code[row[key]] for key in ("target", "b", "c"))
        if len({a["length"], b["length"], c["length"]}) != 1:
            raise ValueError("a donor differs from its target in prompt length")
        targets.append({
            "code": a["code"], "b": b["code"], "c": c["code"], "k": row["k"],
            "country": a["country"], "b_country": b["country"],
            "b_stratum": b["stratum"], "c_stratum": c["stratum"],
            "target_tokens": a["tokens"], "donor_tokens": b["tokens"],
            "path": rows[a["code"]]["continuation"][:len(design.PREFIX) + row["k"] + 1],
            "donor_carrier_sha256": {role: rows[d["code"]]["carrier_sha256"]
                                     for role, d in (("b", b), ("c", c))}})
    sealed = dict(body)
    sealed.update({"status": "sealed",
                   "regions": [{"code": code, "token_ids": by_code[code]["token_ids"]}
                               for code in involved],
                   "targets": targets, "rank_seed": design.RANK_SEED,
                   "cohort_counts": assigned["counts"], "excluded": assigned["excluded"],
                   "baseline_eligibility": assigned["baseline_eligibility"], **identity})
    return sealed


def stage_freeze(executable: Path, container: str, root: Path = ROOT) -> dict:
    """Everything fixed before any baseline run, in one index."""
    frozen = json.loads((root / DESIGN_FREEZE).read_text(encoding="utf-8"))
    changed = [name for name, digest in frozen["files"].items()
               if file_sha(root / name) != digest]
    if changed:
        raise ValueError(f"changed since the design freeze: {sorted(changed)}")
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    return {"schema": "larql.gwbreadcrumb1.stage-b-freeze.v1",
            "status": "frozen_before_any_baseline_run", "git_head": head,
            "note": "the files are not committed at this head; each is identified by its hash",
            "files": {name: file_sha(root / name) for name in STAGE_FILES + (
                f"{BENCH}/stage-b-protocol.json", f"{BENCH}/generic-vocabulary.json",
                f"{BENCH}/qualification-protocol.json")},
            "executable_sha256": file_sha(executable),
            "container": container,
            "container_files": {name: file_sha(Path(container) / name)
                                for name in ("index.json", "system_graph.json")}}


def main(argv: list[str]) -> int:
    write = lambda path, body, **kw: open(path, "x", encoding="utf-8").write(
        json.dumps(body, sort_keys=True, **kw) + "\n")
    if len(argv) == 2 and argv[0] == "build":
        regions = load_regions()
        strata = collections.Counter(r["stratum"] for r in regions)
        vocabulary = generic_vocabulary(regions)
        write(ROOT / BENCH / "generic-vocabulary.json", vocabulary, indent=1)
        write(ROOT / BENCH / "stage-b-protocol.json",
              protocol("stage_b", argv[1], regions, regions))
        write(ROOT / BENCH / "qualification-protocol.json",
              protocol("qualification", argv[1], regions, qualification_regions(regions)))
        print(json.dumps({"strata": strata, "countries": len({r["country"] for r in regions}),
                          "candidate_tokens": len(candidate_tokens(regions)),
                          "generic_tokens": len(vocabulary["token_ids"]),
                          "qualification": [r["code"] for r in qualification_regions(regions)]}))
        return 0
    if len(argv) == 2 and argv[0] == "freeze":
        container = json.loads((ROOT / BENCH / "stage-b-protocol.json").read_text())["container"]
        out = ROOT / BENCH / "stage-b-freeze.json"
        write(out, stage_freeze(Path(argv[1]), container), indent=1)
        print(file_sha(out))
        return 0
    if len(argv) == 2 and argv[0] == "seal":
        frozen = json.loads((ROOT / BENCH / "stage-b-freeze.json").read_text())
        changed = [name for name, digest in frozen["files"].items()
                   if file_sha(ROOT / name) != digest]
        if changed:
            raise ValueError(f"changed since the stage-B freeze: {sorted(changed)}")
        from gwanswerpath1 import first_complete
        protocol_path = ROOT / BENCH / "stage-b-protocol.json"
        run_dir, attempts = first_complete(Path(argv[1]))
        baseline = load_stage(protocol_path, run_dir, "baseline", frozen["executable_sha256"])
        regions = load_regions()
        assigned = cohort(regions, baseline)
        summary = {"feasible": assigned["feasible"], "counts": assigned["counts"],
                   "excluded": assigned["excluded"], "attempts": attempts,
                   "baseline_eligibility": assigned["baseline_eligibility"],
                   "stage_b_freeze_sha256": file_sha(ROOT / BENCH / "stage-b-freeze.json"),
                   "baseline_manifest_sha256": file_sha(run_dir / "manifest.json")}
        if not assigned["feasible"]:
            write(ROOT / BENCH / "cohort-infeasible.json", summary, indent=1)
            print(json.dumps(summary))
            return 1
        manifest = json.loads((run_dir / "manifest.json").read_text())
        lines = (run_dir / "natural.jsonl").relative_to(ROOT.resolve()) \
            if (run_dir / "natural.jsonl").is_absolute() else run_dir / "natural.jsonl"
        identity = {"executable_sha256": frozen["executable_sha256"],
                    "plan_sha256": manifest["plan_sha256"],
                    "container_identity": frozen["container_files"],
                    "document": {"path": DOCUMENT, "sha256": file_sha(ROOT / DOCUMENT)},
                    "baseline": {"path": str(lines), "sha256": file_sha(ROOT / lines)},
                    "stage_b_freeze_sha256": summary["stage_b_freeze_sha256"]}
        body = json.loads(protocol_path.read_text())
        write(ROOT / BENCH / "sealed-protocol.json",
              seal(body, assigned, regions, baseline, identity))
        write(ROOT / BENCH / "cohort.json", summary, indent=1)
        print(json.dumps(summary))
        return 0
    print("usage: build CONTAINER | freeze EXECUTABLE - | seal STAGE_B_DIR", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
