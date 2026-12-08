"""GW-BREADCRUMB-2: qualify the natural-baseline executable.

Qualification evidence only, not development or confirmation results. It
applies no eligibility rule, assigns no donor and reads no outcome: every
comparison is an equality between two executables' records.

1. The stage-2 and stage-3 bindings, and the stage-0 runner and spot-check
   binaries, are verified unchanged (before and after).
2. A baseline plan over the 1,588 previously exposed development regions,
   with tokens checked against the development inventory.
3. One baseline run, admitted from its manifest and records.
4. Level A, all 1,588: the continuation equals GW-BREADCRUMB-1's archived
   baseline, and so do the 14 hashes of the logits that chose each greedy
   token (the archive's `logit_sha256`). The archive holds no prompt-step
   hashes and no logits, so neither is claimed reproduced against it.
5. Level B, the six stage-0 targets: the qualified runner's natural record
   (forced tokens, every step's logit hash, the answer readout: candidate
   logits, log-normaliser, next token, its logit hash) equals the
   baseline's, bit for bit.
6. Refusal tests of the executable and of admission.

Usage: gwbreadcrumb2_baseline_qualify.py OUT_DIR
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwbreadcrumb2_feasibility as feas  # noqa: E402
import gwbreadcrumb2_stage0 as stage0  # noqa: E402

BASELINE = ROOT / "target/release/examples/gwbreadcrumb2_baseline"
BASELINE_SRC = ROOT / "crates/larql-demos/examples/inference/gwbreadcrumb2_baseline.rs"
STAGE0_DIR = ROOT / "output/gw-breadcrumb-2/stage0-01"
QUALIFICATION_SHA = "sha256:2335bb61cadb6ac5f44d8213cc6db14b226fbcefba205477c32f2864493e1fb7"
GB1_BASELINE = stage0.BASELINE
GB1_MANIFEST_LINES = "sha256:4f038cce0d65b0ae1f70322779cf3d39b9a1c46aba9b97024d6626cfed1c96f9"
CONTINUATION, HORIZON = 14, 12
SCHEMA = "larql.gwbreadcrumb2.baseline-plan.v1"
sha = stage0.sha


def check_executables() -> dict:
    q = json.loads((STAGE0_DIR / "qualification.json").read_text())
    return {
        "stage0_record": sha(STAGE0_DIR / "qualification.json") == QUALIFICATION_SHA,
        "runner_binary": sha(stage0.RUNNER) == q["runner_sha256"],
        "spotcheck_binary": sha(stage0.SPOT) == q["spotcheck_sha256"],
        "runner_source": sha(stage0.RUNNER_SRC) == q["runner_source_sha256"],
        "spotcheck_source": sha(stage0.SPOT_SRC) == q["spotcheck_source_sha256"],
    }


def build_plan() -> dict:
    regions = feas.development_regions()
    candidates = json.loads(stage0.CANDIDATES.read_text())["candidate_token_ids"]
    container = json.loads(stage0.SEALED1.read_text())["container"]
    return {"schema": SCHEMA, "container": container, "candidate_token_ids": candidates,
            "continuation_tokens": CONTINUATION, "horizon": HORIZON,
            "purpose": "baseline qualification only",
            "regions": [{"code": r["code"], "token_ids": r["token_ids"]} for r in regions]}


def validate_plan(plan: dict) -> None:
    """Tokenisation consistency, refused before the executable runs: every
    region's tokens equal the development inventory's, and the candidate
    set equals the frozen one."""
    inv = {r["code"]: r["token_ids"] for r in feas.development_regions()}
    frozen = json.loads(stage0.CANDIDATES.read_text())["candidate_token_ids"]
    if plan["candidate_token_ids"] != frozen:
        raise ValueError("REFUSED: candidate set differs from the frozen set")
    for r in plan["regions"]:
        if inv.get(r["code"]) != r["token_ids"]:
            raise ValueError(f"REFUSED: {r['code']}: tokens differ from the development inventory")


def run(args) -> subprocess.CompletedProcess:
    return subprocess.run([str(BASELINE), *map(str, args)], capture_output=True, text=True, cwd=ROOT)


def admit(plan_path: Path, out_path: Path) -> list[dict]:
    """Admission of a baseline output, from its manifest and records."""
    mpath = Path(f"{out_path}.manifest.json")
    if not mpath.exists() or not out_path.exists():
        raise ValueError("REFUSED: incomplete run (no manifest or no output)")
    m = json.loads(mpath.read_text())
    if m.get("status") != "complete":
        raise ValueError("REFUSED: run not complete")
    if m.get("output_sha256") != sha(out_path) or m.get("plan_sha256") != sha(plan_path):
        raise ValueError("REFUSED: output or plan hash differs from the manifest")
    if m.get("executable_sha256") != sha(BASELINE):
        raise ValueError("REFUSED: executable hash differs from the manifest")
    plan = json.loads(plan_path.read_text())
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    if [r["code"] for r in rows] != [r["code"] for r in plan["regions"]]:
        raise ValueError("REFUSED: regions missing or out of order")
    width = len(plan["candidate_token_ids"])
    for p, r in zip(plan["regions"], rows):
        n = len(p["token_ids"])
        if (r.get("schema") != "larql.gwbreadcrumb2.baseline-record.v1" or r["prompt_tokens"] != p["token_ids"]
                or r["n"] != n or len(r["continuation"]) != CONTINUATION
                or len(r["step_logit_sha256"]) != n + CONTINUATION - 1):
            raise ValueError(f"REFUSED: {p['code']}: malformed record")
        a = r["answer"]
        if a is not None:
            ro = a["readout"]
            if (len(ro["candidate_logits"]) != width or not isinstance(ro["log_normalizer"], float)
                    or ro["next"] != a["token"] or a["position"] != n + a["continuation_index"]
                    or ro["next_logit_sha256"] != r["step_logit_sha256"][n - 1 + a["continuation_index"]]):
                raise ValueError(f"REFUSED: {p['code']}: malformed answer record")
    return rows


def level_a(rows: list[dict]) -> dict:
    """Against GW-BREADCRUMB-1's archived baseline: continuation and the
    hashes of the logits that chose each greedy token."""
    if sha(GB1_BASELINE).removeprefix("sha256:") != GB1_MANIFEST_LINES.removeprefix("sha256:"):
        raise SystemExit("the GW-BREADCRUMB-1 baseline differs from its manifest")
    old = {}
    for line in GB1_BASELINE.read_text().splitlines():
        r = json.loads(line)
        old[r["code"]] = r
    cont_diff, hash_diff = [], []
    for r in rows:
        o = old[r["code"]]
        if r["continuation"] != o["continuation"]:
            cont_diff.append(r["code"])
        if r["step_logit_sha256"][r["n"] - 1:] != o["logit_sha256"]:
            hash_diff.append(r["code"])
    return {"regions": len(rows), "archived": len(old),
            "continuation_equal": len(rows) - len(cont_diff), "continuation_differs": cont_diff,
            "greedy_step_hashes_equal": len(rows) - len(hash_diff), "greedy_step_hashes_differ": hash_diff,
            "not_verifiable_against_archive": ["prompt-step logit hashes", "candidate logits",
                                               "log-normaliser", "answer coordinates"]}


def level_b(rows: list[dict]) -> dict:
    """Against the qualified runner's natural records for the stage-0 targets."""
    by = {r["code"]: r for r in rows}
    plan0 = {t["code"]: t for t in json.loads((STAGE0_DIR / "plan.json").read_text())["targets"]}
    out = []
    for line in (STAGE0_DIR / "runner-out.jsonl").read_text().splitlines():
        t = json.loads(line)
        b = by[t["code"]]
        nat = t["natural"]
        steps = len(nat["step_logit_sha256"])
        diffs = []
        # The runner forces prompt + path[:-1]; it records the count, the
        # stage-0 plan records the tokens.
        p0 = plan0[t["code"]]
        if (t["forced_tokens"] != steps or p0["token_ids"] != b["prompt_tokens"]
                or p0["path"] != b["continuation"][:steps - b["n"] + 1]):
            diffs.append("forced tokens")
        if nat["step_logit_sha256"] != b["step_logit_sha256"][:steps]:
            diffs.append("step logit hashes")
        a = b["answer"]
        if a is None or a["continuation_index"] != steps - b["n"]:
            diffs.append("answer coordinate")
        elif a["readout"] != nat["readout"]:
            diffs.append("answer readout")
        out.append({"code": t["code"], "steps_compared": steps, "agree": not diffs, "differences": diffs})
    return {"targets": out, "all_agree": all(x["agree"] for x in out)}


def negative_tests(plan: dict, out_dir: Path) -> list[dict]:
    one = copy.deepcopy(plan)
    one["regions"] = one["regions"][:1]
    r0 = lambda p: p["regions"][0]
    cases = [
        ("schema", lambda p: p.__setitem__("schema", "x"), "plan schema"),
        ("no container", lambda p: p.pop("container"), "no container"),
        ("continuation length", lambda p: p.__setitem__("continuation_tokens", 13), "continuation_tokens"),
        ("horizon", lambda p: p.__setitem__("horizon", 11), "horizon"),
        ("empty candidates", lambda p: p.__setitem__("candidate_token_ids", []), "empty or repeated"),
        ("repeated candidates", lambda p: p["candidate_token_ids"].append(p["candidate_token_ids"][0]),
         "empty or repeated"),
        ("candidate not a token id", lambda p: p["candidate_token_ids"].__setitem__(0, -1), "not a token id"),
        ("no regions", lambda p: p.__setitem__("regions", []), "no regions"),
        ("repeated region", lambda p: p["regions"].append(copy.deepcopy(r0(p))), "region repeated"),
        ("template head", lambda p: r0(p)["token_ids"].__setitem__(1, 999), "template head"),
        ("P0 token", lambda p: r0(p)["token_ids"].__setitem__(-1, 999), "P0 is not"),
        ("short prompt", lambda p: r0(p).__setitem__("token_ids", [2, 818, 2891, 529, 563]), "template head"),
        ("region without code", lambda p: r0(p).pop("code"), "no code"),
        ("plan not JSON", None, "not JSON"),
    ]
    results = []
    for name, mutate, expect in cases:
        d = out_dir / "negative" / name.replace(" ", "_")
        d.mkdir(parents=True)
        if mutate is None:
            (d / "plan.json").write_text("{not json")
        else:
            p = copy.deepcopy(one)
            mutate(p)
            (d / "plan.json").write_text(json.dumps(p))
        proc = run([d / "plan.json", d / "out.jsonl"])
        (d / "stderr.txt").write_text(proc.stderr[-4000:])
        refused = proc.returncode != 0 and "REFUSED" in proc.stderr and expect in proc.stderr
        nothing = not any((d / f).exists() for f in ("out.jsonl", "out.jsonl.manifest.json", "out.jsonl.partial"))
        results.append({"case": name, "layer": "executable", "expected": expect,
                        "refused": refused, "no_output_written": nothing, "pass": refused and nothing})
    # Tokenisation consistency and the candidate set: refused by the plan
    # validator, before the executable runs.
    for name, mutate in [
        ("inconsistent tokenisation", lambda p: r0(p)["token_ids"].__setitem__(4, r0(p)["token_ids"][4] + 1)),
        ("candidate set differs from frozen", lambda p: p["candidate_token_ids"].pop()),
    ]:
        p = copy.deepcopy(one)
        mutate(p)
        try:
            validate_plan(p)
            results.append({"case": name, "layer": "plan validator", "refused": False, "pass": False})
        except ValueError as e:
            results.append({"case": name, "layer": "plan validator", "refused": True,
                            "reason": str(e)[:200], "pass": True})
    # Never overwrites: an existing output, an existing partial.
    for name, planted in [("output exists", "out.jsonl"), ("partial exists", "out.jsonl.partial")]:
        d = out_dir / "negative" / name.replace(" ", "_")
        d.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps(one))
        (d / planted).write_text("x\n")
        proc = run([d / "plan.json", d / "out.jsonl"])
        (d / "stderr.txt").write_text(proc.stderr[-4000:])
        ok = (proc.returncode != 0 and "never overwrites" in proc.stderr
              and (d / planted).read_text() == "x\n" and not (d / "out.jsonl.manifest.json").exists())
        results.append({"case": name, "layer": "executable", "refused": ok, "pass": ok})
    return results


def admission_negative_tests(plan_path: Path, out_path: Path, out_dir: Path) -> list[dict]:
    results = []

    def rehash(o):
        m = json.loads(Path(f"{o}.manifest.json").read_text())
        m["output_sha256"] = sha(o)
        Path(f"{o}.manifest.json").write_text(json.dumps(m))

    def edit_rows(o, f):
        rows = [json.loads(l) for l in o.read_text().splitlines()]
        f(rows)
        o.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def attempt(name, prepare):
        d = out_dir / "admission-negative" / name.replace(" ", "_")
        d.mkdir(parents=True)
        o = d / "out.jsonl"
        shutil.copy(out_path, o)
        shutil.copy(f"{out_path}.manifest.json", f"{o}.manifest.json")
        prepare(o)
        try:
            admit(plan_path, o)
            results.append({"case": name, "refused": False, "pass": False})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            results.append({"case": name, "refused": True, "reason": str(e)[:200], "pass": True})

    attempt("no manifest", lambda o: Path(f"{o}.manifest.json").unlink())
    attempt("incomplete output (truncated)", lambda o: o.write_text(o.read_text().splitlines()[0] + "\n"))
    attempt("truncated, manifest re-hashed",
            lambda o: (o.write_text(o.read_text().splitlines()[0] + "\n"), rehash(o)))
    attempt("status not complete", lambda o: Path(f"{o}.manifest.json").write_text(
        json.dumps({**json.loads(Path(f"{o}.manifest.json").read_text()), "status": "in_progress"})))
    attempt("executable hash differs", lambda o: Path(f"{o}.manifest.json").write_text(
        json.dumps({**json.loads(Path(f"{o}.manifest.json").read_text()),
                    "executable_sha256": "sha256:" + "0" * 64})))
    attempt("step hash dropped, re-hashed",
            lambda o: (edit_rows(o, lambda rows: rows[0]["step_logit_sha256"].pop()), rehash(o)))

    def bad_answer(rows):
        r = next(r for r in rows if r["answer"] is not None)
        r["answer"]["readout"]["candidate_logits"] = []
    attempt("malformed answer readout, re-hashed", lambda o: (edit_rows(o, bad_answer), rehash(o)))
    return results


def main(argv):
    if len(argv) != 1:
        print("usage: OUT_DIR", file=sys.stderr)
        return 2
    out_dir = Path(argv[0])
    out_dir.mkdir(parents=False)
    before = {"bindings": stage0.check_bindings(), "executables": check_executables()}
    if not all(before["executables"].values()):
        raise SystemExit(f"a stage-0 executable changed: {before['executables']}")
    plan = build_plan()
    validate_plan(plan)
    plan_path = out_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))
    print(f"plan: {len(plan['regions'])} regions", flush=True)

    out_path = out_dir / "baseline-out.jsonl"
    with open(out_dir / "baseline-stderr.txt", "w") as err:
        proc = subprocess.run([str(BASELINE), plan_path, out_path], stdout=subprocess.DEVNULL,
                              stderr=err, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit("QUALIFICATION FAILURE: the baseline refused or failed; see baseline-stderr.txt")
    rows = admit(plan_path, out_path)
    a = level_a(rows)
    b = level_b(rows)
    print(f"level A: continuation {a['continuation_equal']}/{a['regions']}, "
          f"greedy hashes {a['greedy_step_hashes_equal']}/{a['regions']}; level B: {b['all_agree']}", flush=True)
    negatives = negative_tests(plan, out_dir)
    admission_negatives = admission_negative_tests(plan_path, out_path, out_dir)
    print(f"negative tests: {sum(r['pass'] for r in negatives)}/{len(negatives)} executable+validator, "
          f"{sum(r['pass'] for r in admission_negatives)}/{len(admission_negatives)} admission", flush=True)
    after = {"bindings": stage0.check_bindings(), "executables": check_executables()}

    passed = (not a["continuation_differs"] and not a["greedy_step_hashes_differ"] and b["all_agree"]
              and all(r["pass"] for r in negatives) and all(r["pass"] for r in admission_negatives)
              and all(after["executables"].values()))
    record = {
        "schema": "larql.gwbreadcrumb2.baseline-qualification.v1",
        "evidence_status": "QUALIFICATION EVIDENCE ONLY - not development or confirmation results; "
                           "no eligibility rule applied, no donor assigned, no outcome read",
        "status": "qualified" if passed else "not_qualified",
        "baseline_sha256": sha(BASELINE), "baseline_source_sha256": sha(BASELINE_SRC),
        "harness_sha256": sha(__file__),
        "plan_sha256": sha(plan_path), "output_sha256": sha(out_path),
        "manifest_sha256": sha(f"{out_path}.manifest.json"),
        "stage0_qualification_sha256": QUALIFICATION_SHA,
        "bindings": {"stage2": stage0.STAGE2_SHA, "stage3": stage0.STAGE3_SHA,
                     "before": before, "after": after},
        "level_a_gwbreadcrumb1_archive": a,
        "level_b_stage0_runner": b,
        "negative_tests": negatives,
        "admission_negative_tests": admission_negatives,
        "unqualified": [
            "prompt-step logit hashes, candidate logits, log-normaliser and answer coordinates "
            "against the GW-BREADCRUMB-1 archive (it never held them); these are reproduced "
            "against the qualified runner on the six stage-0 targets only",
            "the eligibility script (rules 1-4) over this record: not run here",
            "throughput at confirmation scale (3,324 regions)",
            "independence: the baseline shares its execution and readout code pattern with the "
            "runner by design (same author, same VINDEX3 library)",
        ],
    }
    (out_dir / "qualification.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"baseline qualification: {record['status']}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
