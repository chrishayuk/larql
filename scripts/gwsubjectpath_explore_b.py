"""GW-SUBJECT-PATH-EXPLORE, step B: W-sclamp-all on previously exposed
development targets (EXPLORATORY; no significance claim).

Selection, declared before any run: from the 239 common development targets
(the admitted GW-BREADCRUMB-2 development run, same donors B_s and B2_s), by
seeded rank, 30 targets with k >= 2 (they separate the routes) and 10 with
k = 1 (boundary: W-sclampall must equal W-sclamp).

Order: verify -> select -> plan -> independent pre-treatment seal (the
qualified natural-only seal executable; natural runs sealed through R - 1)
-> exploratory runner with a live run log -> integrity checks against the
seal, the qualified baseline and the admitted development records -> only
then the metrics.

Usage: gwsubjectpath_explore_b.py OUT_DIR
"""
from __future__ import annotations

import collections
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwbreadcrumb2_pipeline as pipe  # noqa: E402
import gwbreadcrumb2_score as score  # noqa: E402
import gwbreadcrumb2_seal_qualify as sq  # noqa: E402
import gwsubjectpath_explore_a as ea  # noqa: E402

sha = pipe.sha
RUNNER = ROOT / "target/release/examples/gwsubjectpath_runner"
RUNNER_SRC = ROOT / "crates/larql-demos/examples/inference/gwsubjectpath_runner.rs"
SEED = "larql-gwsubjectpath-b-v1"
N_LONG, N_SHORT = 30, 10
LAYERS = pipe.LAYERS


def arm_table(n: int, r: int) -> dict:
    """Independent of the runner: name -> [(position, source)], all layers."""
    p0, p1, p2 = n - 1, n, n + 1
    s = list(range(4, n - 1))
    path = list(range(p0, r))
    at = lambda ps, src: [(p, src) for p in ps]
    t = {}
    for sfx, role in (("T", "B_s"), ("T2", "B2_s")):
        t[f"W-subject-{sfx}"] = at(s, role)
        t[f"W-sclamp-{sfx}"] = at(s, role) + at([p0, p1, p2], "N")
        t[f"W-sclampall-{sfx}"] = at(s, role) + at(path, "N")
    t["I-sclampall"] = at(s, "N") + at(path, "N")
    return t


def select(dev_plan: dict) -> list[dict]:
    rank = lambda c: hashlib.sha256(json.dumps([SEED, c]).encode()).hexdigest()
    common = [t for t in dev_plan["targets"] if t["subject_arms"]]
    k = lambda t: len(t["path"]) - 3
    long = sorted((t for t in common if k(t) >= 2), key=lambda t: rank(t["code"]))[:N_LONG]
    short = sorted((t for t in common if k(t) == 1), key=lambda t: rank(t["code"]))[:N_SHORT]
    return long + short


def seal_runs(plan: dict) -> dict:
    runs, seen = [], set()
    for t in plan["targets"]:
        n = len(t["token_ids"])
        forced = t["token_ids"] + t["path"][:-1]
        runs.append({"id": f"N:{t['code']}", "tokens": forced, "positions": [4, len(forced) - 2]})
        for d in t["donors"].values():
            if d["code"] not in seen:
                seen.add(d["code"])
                runs.append({"id": f"D:{d['code']}", "tokens": d["token_ids"] + pipe.LOCATED_IN, "positions": [4, n + 1]})
    return {"schema": "larql.gwbreadcrumb2.seal-plan.v1", "container": plan["container"], "runs": runs}


def check_target(t, r, sealed, base, dev_row, width) -> list[str]:
    """Every integrity fact for one target; returns the failures."""
    f = []
    n = len(t["token_ids"])
    R = n + len(t["path"]) - 2
    nat = sealed[f"N:{t['code']}"]
    runs = {"N": nat, **{role: sealed[f"D:{t['donors'][role]['code']}"] for role in ("B_s", "B2_s")}}
    table = arm_table(n, R)
    if set(r["arms"]) != set(table):
        return [f"{t['code']}: arm set"]
    if r["forced_tokens"] != R + 1:
        f.append("forced length")
    steps = r["natural"]["step_logit_sha256"]
    if steps != nat["step_logit_sha256"] or steps != base["step_logit_sha256"][:len(steps)]:
        f.append("natural steps vs seal/baseline")
    if r["natural"]["readout"] != base["answer"]["readout"] or r["natural"].get("replay_bit_exact") is not True:
        f.append("natural readout/replay")
    for role in ("B_s", "B2_s"):
        if r["donors"][role]["carriers"] != runs[role]["carriers"]:
            f.append(f"donor {role} carriers vs seal")
    for name, replace in table.items():
        rec = r["arms"][name]
        if any(p >= R for p, _ in replace):
            f.append(f"{name}: readout position replaced")
        want = {f"{l}|{p}": runs[src]["carriers"][f"{l}|{p}"] for p, src in replace for l in range(LAYERS)}
        if rec["carriers"] != want:
            f.append(f"{name}: carriers vs seal")
        if rec["firings"] != len(want) or rec["replacements"] != len(want):
            f.append(f"{name}: firings")
        kv = rec["kv_sha256"]
        if set(kv) != {f"{l}|{p}" for p, _ in replace for l in range(LAYERS)}:
            f.append(f"{name}: kv addresses")
            continue
        for p, src in replace:
            for l in range(LAYERS):
                which = "N" if (src == "N" or l == 0) else src
                if kv[f"{l}|{p}"] != runs[which]["kv_sha256"][f"{l}|{p}"]:
                    f.append(f"{name}: kv provenance {l}|{p}")
                    break
        if len(rec["readout"]["candidate_logits"]) != width:
            f.append(f"{name}: readout width")
    if r["arms"]["I-sclampall"]["readout"] != r["natural"]["readout"] or not r["arms"]["I-sclampall"].get("identity_bit_exact"):
        f.append("I-sclampall: identity")
    # Consistency with the admitted development records.
    for name in ("W-subject-T", "W-subject-T2", "W-sclamp-T", "W-sclamp-T2"):
        if r["arms"][name]["readout"] != dev_row["arms"][name]["readout"]:
            f.append(f"{name}: differs from the admitted development record")
    # Boundary: with k = 1, W-sclampall is W-sclamp.
    if R == n + 2:
        for sfx in ("T", "T2"):
            a, b = r["arms"][f"W-sclampall-{sfx}"], r["arms"][f"W-sclamp-{sfx}"]
            if a["readout"] != b["readout"] or a["carriers"] != b["carriers"]:
                f.append(f"k=1 boundary: W-sclampall-{sfx} differs from W-sclamp-{sfx}")
    return f


def metrics(plan, rows) -> dict:
    cand = plan["candidate_token_ids"]
    per = []
    for t, r in zip(plan["targets"], rows):
        tok = {k: set(v) for k, v in t["tokens"].items()}
        N = r["natural"]["readout"]
        rec = {"code": t["code"], "k": len(t["path"]) - 3}
        for fam in ("W-subject", "W-sclamp", "W-sclampall"):
            for sfx, role in (("T", "B_s"), ("T2", "B2_s")):
                X = r["arms"][f"{fam}-{sfx}"]["readout"]
                A, D = tok["A"], tok[role]
                aN, dN, aX, dX = (score.best(N, cand, A), score.best(N, cand, D),
                                  score.best(X, cand, A), score.best(X, cand, D))
                rec[f"{fam}-{sfx}"] = {"outcome": score.classify(X["next"], A, D, cand), "donor_gain": dX - dN,
                                       "target_loss": aN - aX, "closed": ((aN - dN) - (aX - dX)) / (aN - dN),
                                       "M_N": aN - dN, "M_X": aX - dX}
        per.append(rec)

    def agg(group):
        out = {}
        for fam in ("W-subject", "W-sclamp", "W-sclampall"):
            for sfx in ("T", "T2"):
                a = f"{fam}-{sfx}"
                v = [p[a] for p in group]
                out[a] = {"n": len(v), "redirected": sum(x["outcome"] == "donor" for x in v),
                          "target_retained": sum(x["outcome"] == "target" for x in v),
                          "outcomes": dict(collections.Counter(x["outcome"] for x in v)),
                          "donor_gain_mean": round(statistics.fmean(x["donor_gain"] for x in v), 3),
                          "target_loss_mean": round(statistics.fmean(x["target_loss"] for x in v), 3),
                          "closed_mean": round(statistics.fmean(x["closed"] for x in v), 4),
                          "closed_median": round(statistics.median(x["closed"] for x in v), 4)}
        return out

    longs = [p for p in per if p["k"] >= 2]
    shorts = [p for p in per if p["k"] == 1]
    transitions = {sfx: dict(collections.Counter(f"{p[f'W-sclamp-{sfx}']['outcome']}->{p[f'W-sclampall-{sfx}']['outcome']}"
                                                 for p in longs)) for sfx in ("T", "T2")}
    by_k = {k: agg([p for p in longs if p["k"] == k]) for k in sorted({p["k"] for p in longs})}
    return {"k_ge_2": agg(longs), "k_eq_1": agg(shorts),
            "sclamp_to_sclampall_transitions_k_ge_2": transitions,
            "by_k_W-sclampall": {k: {a: v[a] for a in ("W-sclampall-T", "W-sclampall-T2")} for k, v in by_k.items()},
            "per_target": per}


def main(argv):
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=False)
    checks = {**ea.verify(), **{k: v for k, v in sq.verify().items()}}
    dev_plan = json.loads((ea.RUN / "plan.json").read_text())
    chosen = select(dev_plan)
    plan = {"schema": "larql.gwsubjectpath.plan.v1", "container": dev_plan["container"],
            "candidate_token_ids": dev_plan["candidate_token_ids"], "purpose": "GW-SUBJECT-PATH-EXPLORE step B (exploratory)",
            "targets": []}
    for t in chosen:
        n, R = len(t["token_ids"]), len(t["token_ids"]) + len(t["path"]) - 2
        plan["targets"].append({"code": t["code"], "token_ids": t["token_ids"], "path": t["path"],
                                "arms": sorted(arm_table(n, R)),
                                "donors": {r: t["donors"][r] for r in ("B_s", "B2_s")},
                                "tokens": {k: t["tokens"][k] for k in ("A", "B_s", "B2_s")}})
    plan_path = out / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))
    (out / "selection.json").write_text(json.dumps({"seed": SEED, "k_ge_2": [t["code"] for t in chosen[:N_LONG]],
                                                    "k_eq_1": [t["code"] for t in chosen[N_LONG:]],
                                                    "plan_sha256": sha(plan_path)}, indent=1) + "\n")
    print(f"selected {len(chosen)}: {N_LONG} with k>=2, {N_SHORT} with k=1", flush=True)

    # Pre-treatment seal with the qualified natural-only seal executable.
    seal_dir = out / "seal"
    seal_dir.mkdir()
    sp = seal_runs(plan)
    (seal_dir / "seal-plan.json").write_text(json.dumps(sp, indent=1))
    ev = seal_dir / "seal-evidence.jsonl"
    seal_exe = sha(pipe.SEAL_EXE)
    p = subprocess.run([str(pipe.SEAL_EXE), seal_dir / "seal-plan.json", ev], capture_output=True, text=True, cwd=ROOT)
    (seal_dir / "seal-stderr.txt").write_text(p.stderr[-20000:])
    if p.returncode != 0 or json.loads(Path(f"{ev}.manifest.json").read_text())["executable_sha256"] != seal_exe:
        raise SystemExit(f"SEAL FAILURE: {p.stderr[-1500:]}")
    seal_record = {"seal_plan_sha256": sha(seal_dir / "seal-plan.json"), "seal_evidence_sha256": sha(ev),
                   "seal_executable_sha256": seal_exe, "runner_sha256": sha(RUNNER), "runner_source_sha256": sha(RUNNER_SRC),
                   "plan_sha256": sha(plan_path)}
    (out / "seal.json").write_text(json.dumps(seal_record, indent=1, sort_keys=True) + "\n")
    print(f"sealed {len(sp['runs'])} runs; seal record {sha(out / 'seal.json')}", flush=True)

    run_dir = out / "run"
    run_dir.mkdir()
    o, log = run_dir / "runner-out.jsonl", run_dir / "runlog.json"
    proc = pipe.run_runner(RUNNER, plan_path, o, log)
    (run_dir / "runner-stderr.txt").write_text(proc.stderr)
    lg = json.loads(log.read_text())
    integrity = {"checks_before": checks, "runner_returncode": proc.returncode,
                 "runner_identity": lg["runner_sha256_before"] == lg["runner_sha256_after"] == seal_record["runner_sha256"]}
    failures = []
    if proc.returncode != 0:
        failures.append(f"runner refused: {proc.stderr[-1500:]}")
    else:
        m = json.loads(Path(f"{o}.manifest.json").read_text())
        if m["status"] != "complete" or m["output_sha256"] != sha(o) or lg["output_sha256"] != sha(o):
            failures.append("runner manifest/log does not bind")
        sealed = {json.loads(l)["id"]: json.loads(l) for l in ev.read_text().splitlines()}
        base = sq.baseline_rows()
        dev_rows = {}
        with open(ea.RUN / "run" / "runner-out.jsonl") as fh:
            for line in fh:
                rr = json.loads(line)
                if rr["code"] in {t["code"] for t in plan["targets"]}:
                    dev_rows[rr["code"]] = rr
        rows = [json.loads(l) for l in o.read_text().splitlines()]
        if [r["code"] for r in rows] != [t["code"] for t in plan["targets"]]:
            failures.append("targets missing or out of order")
        else:
            for t, r in zip(plan["targets"], rows):
                failures += check_target(t, r, sealed, base[t["code"]], dev_rows[t["code"]], len(plan["candidate_token_ids"]))
    if not integrity["runner_identity"]:
        failures.append("runner identity")
    integrity["failures"] = failures
    integrity["checks_after"] = {**ea.verify(), **sq.verify()}
    integrity["result"] = "PASSED" if not failures else "FAILED"
    (out / "integrity.json").write_text(json.dumps(integrity, indent=1, sort_keys=True) + "\n")
    print(f"integrity: {integrity['result']} ({len(failures)} failures)", flush=True)
    if failures:
        print("\n".join(failures[:30]))
        return 1
    rep = metrics(plan, rows)
    rep.update({"status": "EXPLORATORY; previously exposed development targets; no significance claim",
                "integrity_sha256": sha(out / "integrity.json"), "script_sha256": sha(__file__)})
    (out / "report.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print("report written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
