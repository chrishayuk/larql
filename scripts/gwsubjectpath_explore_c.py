"""GW-SUBJECT-PATH-EXPLORE, step C: subject-layer sweep (EXPLORATORY).

The same 40 previously exposed development targets and B_s/B2_s donors as
step B (bound by step B's selection and plan hashes). Ranges L1 (full
reference), L8, L16, L24, L28, each with and without the W-sclamp-all clamp.

Provenance rules, fixed here before any run (they are this script's own, not
read from the runner):

- range L{a}: subject positions carry the donor's FFN carrier at layers
  a-1 .. 33. Their key/value rows equal the target's natural rows at layers
  0 .. a-1 and the donor's own rows at layers a .. 33.
- clamped path positions (' is' .. R-1): the natural carrier at every
  layer; key/value rows natural at every layer.
- the readout position R is never replaced.
- the identity I-sclampall (natural subject, clamped path) is bit-identical
  to the natural run.
- L1 arms are bit-identical to step B's W-subject and W-sclampall records.

Pre-treatment evidence is step B's seal, built before step B's treatment by
the qualified natural-only seal executable and registered (artifact 2502).
This step reuses it after re-verifying its hashes; the runner never reads it.

Analysis, fixed before the run: per range, variant and donor: redirection,
target retention, donor gain, target loss, closed share. Per target and
donor: the outcome sequence over L1 -> L8 -> L16 -> L24 -> L28; whether it is
monotone (once redirection is lost, it is not regained); and the first range
without redirection.

Usage: gwsubjectpath_explore_c.py OUT_DIR
"""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwbreadcrumb2_pipeline as pipe  # noqa: E402
import gwbreadcrumb2_score as score  # noqa: E402
import gwbreadcrumb2_seal_qualify as sq  # noqa: E402
import gwsubjectpath_explore_a as ea  # noqa: E402

sha = pipe.sha
RUNNER = ROOT / "target/release/examples/gwsubjectpath_runner_l"
RUNNER_SRC = ROOT / "crates/larql-demos/examples/inference/gwsubjectpath_runner_l.rs"
B01 = ROOT / "output/gw-subject-path-explore/b01"
B01_HASHES = {"selection.json": "sha256:16f5718f771078093b84192670caa07d167ec292eaa4978147dd068377fce343",
              "plan.json": "sha256:ef6d0afaa627aaae61b6b68757ffcf955dae8765388d8a78b360eab0fe91b0ec",
              "seal.json": "sha256:aa209465142db342c3b8fdd0e51bef9458a54891833fd03d6168d547e2ceae44",
              "seal/seal-evidence.jsonl": "sha256:03f447f09bbd4da450c97d66471f51e9bf4863a2701d565a8dc9be14e0039103",
              "run/runner-out.jsonl": "sha256:c797dc215460bf423a61c14f9a114d7b51221e26d56e4ba3d9a4c0b60f7c5daa",
              "integrity.json": "sha256:7f6d4963732b464372fa4d83e40773e3eef1f7eb939e369b7e6f8bb16c3e8fcc"}
RANGES = (1, 8, 16, 24, 28)
LAYERS = pipe.LAYERS
ROLES = (("T", "B_s"), ("T2", "B2_s"))


def arm_table(n: int, r: int) -> dict:
    """name -> (list of (position, source), first donor layer)."""
    s = list(range(4, n - 1))
    path = list(range(n - 1, r))
    t = {}
    for a in RANGES:
        for sfx, role in ROLES:
            t[f"W-subject-L{a}-{sfx}"] = ([(p, role) for p in s], a - 1)
            t[f"W-sclampall-L{a}-{sfx}"] = ([(p, role) for p in s] + [(p, "N") for p in path], a - 1)
    t["I-sclampall"] = ([(p, "N") for p in s] + [(p, "N") for p in path], 0)
    return t


def expected(replace, frm, runs):
    carriers, kv = {}, {}
    for p, src in replace:
        for l in range(LAYERS):
            if src == "N" or l >= frm:
                carriers[f"{l}|{p}"] = runs[src]["carriers"][f"{l}|{p}"]
            which = "N" if (src == "N" or l <= frm) else src
            kv[f"{l}|{p}"] = runs[which]["kv_sha256"][f"{l}|{p}"]
    return carriers, kv


def check_target(t, r, sealed, base, b_row, width) -> list[str]:
    f = []
    n = len(t["token_ids"])
    R = n + len(t["path"]) - 2
    runs = {"N": sealed[f"N:{t['code']}"], **{role: sealed[f"D:{t['donors'][role]['code']}"] for _, role in ROLES}}
    table = arm_table(n, R)
    if set(r["arms"]) != set(table):
        return [f"{t['code']}: arm set"]
    steps = r["natural"]["step_logit_sha256"]
    if steps != runs["N"]["step_logit_sha256"] or steps != base["step_logit_sha256"][:len(steps)]:
        f.append(f"{t['code']}: natural steps")
    if r["natural"]["readout"] != base["answer"]["readout"] or r["natural"].get("replay_bit_exact") is not True:
        f.append(f"{t['code']}: natural readout/replay")
    for _, role in ROLES:
        if r["donors"][role]["carriers"] != runs[role]["carriers"]:
            f.append(f"{t['code']}: donor {role} carriers")
    for name, (replace, frm) in table.items():
        rec = r["arms"][name]
        if any(p >= R for p, _ in replace):
            f.append(f"{t['code']} {name}: readout position replaced")
        want_c, want_kv = expected(replace, frm, runs)
        if rec["carriers"] != want_c:
            f.append(f"{t['code']} {name}: carriers")
        if rec["firings"] != len(want_c) or rec["replacements"] != len(want_c):
            f.append(f"{t['code']} {name}: firings")
        if rec["kv_sha256"] != want_kv:
            f.append(f"{t['code']} {name}: key/value provenance")
        if len(rec["readout"]["candidate_logits"]) != width:
            f.append(f"{t['code']} {name}: readout width")
    ident = r["arms"]["I-sclampall"]
    if ident["readout"] != r["natural"]["readout"] or not ident.get("identity_bit_exact"):
        f.append(f"{t['code']}: identity")
    for sfx, _ in ROLES:
        for new, old in ((f"W-subject-L1-{sfx}", f"W-subject-{sfx}"), (f"W-sclampall-L1-{sfx}", f"W-sclampall-{sfx}")):
            if r["arms"][new]["readout"] != b_row["arms"][old]["readout"] or r["arms"][new]["carriers"] != b_row["arms"][old]["carriers"]:
                f.append(f"{t['code']} {new}: differs from step B's {old}")
    return f


def metrics(plan, rows) -> dict:
    cand = plan["candidate_token_ids"]
    per = []
    for t, r in zip(plan["targets"], rows):
        tok = {k: set(v) for k, v in t["tokens"].items()}
        N = r["natural"]["readout"]
        rec = {"code": t["code"], "k": len(t["path"]) - 3}
        for name in r["arms"]:
            if name == "I-sclampall":
                continue
            role = "B_s" if name.endswith("-T") else "B2_s"
            X = r["arms"][name]["readout"]
            A, D = tok["A"], tok[role]
            aN, dN, aX, dX = score.best(N, cand, A), score.best(N, cand, D), score.best(X, cand, A), score.best(X, cand, D)
            rec[name] = {"outcome": score.classify(X["next"], A, D, cand), "donor_gain": dX - dN, "target_loss": aN - aX,
                         "closed": ((aN - dN) - (aX - dX)) / (aN - dN)}
        per.append(rec)
    agg = {}
    for fam in ("W-subject", "W-sclampall"):
        for a in RANGES:
            for sfx, _ in ROLES:
                name = f"{fam}-L{a}-{sfx}"
                for group, sel in (("all", per), ("k_ge_2", [p for p in per if p["k"] >= 2])):
                    v = [p[name] for p in sel]
                    agg.setdefault(group, {})[name] = {
                        "n": len(v), "redirected": sum(x["outcome"] == "donor" for x in v),
                        "target_retained": sum(x["outcome"] == "target" for x in v),
                        "donor_gain_mean": round(statistics.fmean(x["donor_gain"] for x in v), 3),
                        "target_loss_mean": round(statistics.fmean(x["target_loss"] for x in v), 3),
                        "closed_median": round(statistics.median(x["closed"] for x in v), 4)}
    sequences = collections.Counter()
    monotone, first_lost = collections.Counter(), collections.Counter()
    for fam in ("W-subject", "W-sclampall"):
        for p in per:
            for sfx, _ in ROLES:
                seq = [p[f"{fam}-L{a}-{sfx}"]["outcome"] == "donor" for a in RANGES]
                sequences[(fam, "".join("D" if x else "-" for x in seq))] += 1
                lost = next((i for i, x in enumerate(seq) if not x), None)
                monotone[(fam, lost is None or not any(seq[lost:]))] += 1
                first_lost[(fam, "never" if lost is None else f"L{RANGES[lost]}")] += 1
    return {"aggregate": agg,
            "sequences_L1_L8_L16_L24_L28": {f"{f} {s}": n for (f, s), n in sorted(sequences.items())},
            "monotone": {f"{f} {m}": n for (f, m), n in sorted(monotone.items())},
            "first_range_without_redirection": {f"{f} {x}": n for (f, x), n in sorted(first_lost.items())},
            "per_target": per}


def main(argv):
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=False)
    for name, h in B01_HASHES.items():
        if sha(B01 / name) != h:
            raise SystemExit(f"INTEGRITY FAILURE: step B {name} changed")
    checks = {**ea.verify(), **sq.verify()}
    b_plan = json.loads((B01 / "plan.json").read_text())
    plan = dict(b_plan, schema="larql.gwsubjectpath.layer-plan.v1", purpose="GW-SUBJECT-PATH-EXPLORE step C (exploratory)")
    plan["targets"] = []
    for t in b_plan["targets"]:
        n, R = len(t["token_ids"]), len(t["token_ids"]) + len(t["path"]) - 2
        plan["targets"].append(dict(t, arms=sorted(arm_table(n, R))))
    plan_path = out / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))
    binding = {"step_b": B01_HASHES, "plan_sha256": sha(plan_path), "runner_sha256": sha(RUNNER),
               "runner_source_sha256": sha(RUNNER_SRC), "harness_sha256": sha(__file__), "ranges": RANGES,
               "provenance_rules": __doc__}
    (out / "binding.json").write_text(json.dumps(binding, indent=1, sort_keys=True) + "\n")
    print(f"bound: plan {binding['plan_sha256']}, runner {binding['runner_sha256']}", flush=True)

    run_dir = out / "run"
    run_dir.mkdir()
    o, log = run_dir / "runner-out.jsonl", run_dir / "runlog.json"
    proc = pipe.run_runner(RUNNER, plan_path, o, log)
    (run_dir / "runner-stderr.txt").write_text(proc.stderr)
    lg = json.loads(log.read_text())
    failures = []
    if proc.returncode != 0:
        failures.append(f"runner refused: {proc.stderr[-1500:]}")
    if not (lg["runner_sha256_before"] == lg["runner_sha256_after"] == binding["runner_sha256"]):
        failures.append("runner identity")
    if not failures:
        m = json.loads(Path(f"{o}.manifest.json").read_text())
        if m["status"] != "complete" or m["output_sha256"] != sha(o) or lg["output_sha256"] != sha(o):
            failures.append("runner manifest/log does not bind")
        sealed = {json.loads(l)["id"]: json.loads(l) for l in (B01 / "seal" / "seal-evidence.jsonl").read_text().splitlines()}
        base = sq.baseline_rows()
        b_rows = {json.loads(l)["code"]: json.loads(l) for l in (B01 / "run" / "runner-out.jsonl").read_text().splitlines()}
        rows = [json.loads(l) for l in o.read_text().splitlines()]
        if [r["code"] for r in rows] != [t["code"] for t in plan["targets"]]:
            failures.append("targets missing or out of order")
        else:
            for t, r in zip(plan["targets"], rows):
                failures += check_target(t, r, sealed, base[t["code"]], b_rows[t["code"]], len(plan["candidate_token_ids"]))
    integrity = {"checks_before": checks, "runner_returncode": proc.returncode, "failures": failures,
                 "checks_after": {**ea.verify(), **sq.verify()}, "result": "PASSED" if not failures else "FAILED"}
    (out / "integrity.json").write_text(json.dumps(integrity, indent=1, sort_keys=True) + "\n")
    print(f"integrity: {integrity['result']} ({len(failures)} failures)", flush=True)
    if failures:
        print("\n".join(failures[:30]))
        return 1
    rep = metrics(plan, rows)
    rep.update({"status": "EXPLORATORY; previously exposed development targets; causal sufficiency of an injected "
                          "state under a hybrid computation, not a storage location; no significance claim",
                "integrity_sha256": sha(out / "integrity.json"), "binding_sha256": sha(out / "binding.json")})
    (out / "report.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print("report written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
