"""GW-BREADCRUMB-2 seal and independent admission.

The seal is built before any transplant. It binds the plan, the assignments,
each target's shape and arm set, the executables, the qualified baseline and
the seal evidence. The seal evidence comes from `gwbreadcrumb2_seal`, a
natural-only executable that never reads runner output: carrier and
key/value hashes at every layer and every position the protocol may replace,
for every target's natural run and every donor's run.

Admission verifies a runner output against the seal, not against the
runner's own flags. It derives every arm's addresses and sources from its
own arm table, written from the protocol. Then:

- every recorded carrier must equal the sealed carrier of its source;
- every key/value hash must equal the sealed hash the provenance rule names;
- the natural run must equal the seal's and the qualified baseline's;
- the arm and donor sets must equal the target's sealed shape;
- the runner's identity comes from the orchestrator's run log, hashed around
  the invocation, never from the runner's self-report.

Locality is not admissible from a record, because the runner records no
key/value row before the first replaced position. It remains a runner gate.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEAL_EXE = ROOT / "target/release/examples/gwbreadcrumb2_seal"
SEAL_SRC = ROOT / "crates/larql-demos/examples/inference/gwbreadcrumb2_seal.rs"
LOCATED_IN = [5628, 528]
LAYERS = 34
SINGLE = 26
ROLES_FULL = ("B", "B2", "C", "C2", "B_s", "B2_s", "C_s")
ROLES_PRIMARY = ("B", "B2", "C", "C2")
IDENTITY = ("I-in", "I-subject", "I-sclamp", "I-comb", "I-L26")
SEAL_SCHEMA = "larql.gwbreadcrumb2.seal.v1"


def sha(path) -> str:
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def refuse(msg: str):
    raise ValueError(f"REFUSED: {msg}")


# ── the arm table, written from the protocol ────────────────────────────

def arm_table(n: int) -> dict:
    """name -> (list of (position, source), single-layer?), source being a
    donor role or "N" (the target's natural run)."""
    p0, p1, p2 = n - 1, n, n + 1
    s = list(range(4, n - 1))
    at = lambda ps, src: [(p, src) for p in ps]
    t = {}
    for sfx, role in (("T", "B"), ("T2", "B2"), ("K", "C"), ("K2", "C2")):
        t[f"W-in-{sfx}"] = (at([p2], role), False)
    for sfx, role in (("T", "B"), ("K", "C")):
        t[f"L26-in-{sfx}"] = (at([p2], role), True)
    for sfx, role in (("T", "B_s"), ("T2", "B2_s"), ("K", "C_s")):
        t[f"W-subject-{sfx}"] = (at(s, role), False)
        t[f"W-sclamp-{sfx}"] = (at(s, role) + at([p0, p1, p2], "N"), False)
        t[f"W-comb-{sfx}"] = (at(s, role) + at([p2], role), False)
    t["I-in"] = (at([p2], "N"), False)
    t["I-L26"] = (at([p2], "N"), True)
    t["I-subject"] = (at(s, "N"), False)
    t["I-sclamp"] = (at(s, "N") + at([p0, p1, p2], "N"), False)
    t["I-comb"] = (at(s, "N") + at([p2], "N"), False)
    return t


def shape_arms(n: int, subject: bool) -> dict:
    t = arm_table(n)
    if subject:
        return t
    return {k: v for k, v in t.items() if not k.startswith(("W-subject", "W-sclamp", "W-comb"))}


def shape_roles(subject: bool) -> tuple:
    return ROLES_FULL if subject else ROLES_PRIMARY


def expected_kv(name: str, single: bool, pos: int, src: str, layer: int):
    """Which sealed run's key/value row the treated run must equal at
    (layer, pos): "N" (target natural), the donor role, or None (not
    constrained: layers after 27 under a single-layer arm)."""
    if single:
        if layer <= SINGLE:
            return "N"
        return src if layer == SINGLE + 1 else None
    if src == "N" or layer == 0:
        return "N"
    return src


# ── the seal ─────────────────────────────────────────────────────────────

def seal_plan(runner_plan: dict) -> dict:
    """One natural run per target (prompt + path[:-1]) and one run per
    distinct donor (prompt + ' located in'), positions 4..n+1."""
    runs, seen = [], set()
    for t in runner_plan["targets"]:
        n = len(t["token_ids"])
        runs.append({"id": f"N:{t['code']}", "tokens": t["token_ids"] + t["path"][:-1],
                     "positions": [4, n + 1]})
        for role, d in t["donors"].items():
            key = f"D:{d['code']}"
            if key not in seen:
                seen.add(key)
                runs.append({"id": key, "tokens": d["token_ids"] + LOCATED_IN, "positions": [4, n + 1]})
    return {"schema": "larql.gwbreadcrumb2.seal-plan.v1", "container": runner_plan["container"], "runs": runs}


def build_seal(runner_plan_path: Path, out_dir: Path, executables: dict, bindings: dict,
               spot_targets: list[str]) -> Path:
    """Run the seal executable and write seal.json. `executables` maps a name
    to the expected sha256 (runner, spot checker, baseline); `bindings` holds
    the baseline output, cohort and frozen-manifest hashes."""
    plan = json.loads(runner_plan_path.read_text())
    sp = seal_plan(plan)
    sp_path = out_dir / "seal-plan.json"
    sp_path.write_text(json.dumps(sp, indent=1))
    ev = out_dir / "seal-evidence.jsonl"
    seal_exe_sha = sha(SEAL_EXE)
    proc = subprocess.run([str(SEAL_EXE), sp_path, ev], capture_output=True, text=True, cwd=ROOT)
    (out_dir / "seal-stderr.txt").write_text(proc.stderr[-20000:])
    if proc.returncode != 0 or sha(SEAL_EXE) != seal_exe_sha:
        raise SystemExit(f"SEAL FAILURE: {proc.stderr[-2000:]}")
    m = json.loads(Path(f"{ev}.manifest.json").read_text())
    if (m["status"] != "complete" or m["executable_sha256"] != seal_exe_sha
            or m["output_sha256"] != sha(ev) or m["plan_sha256"] != sha(sp_path)):
        raise SystemExit("SEAL FAILURE: seal evidence manifest does not bind")
    targets = []
    for t in plan["targets"]:
        subject = t.get("subject_arms")
        if not isinstance(subject, bool):
            raise SystemExit(f"SEAL FAILURE: {t['code']}: no shape")
        n = len(t["token_ids"])
        if set(t["arms"]) != set(shape_arms(n, subject)) or set(t["donors"]) != set(shape_roles(subject)):
            raise SystemExit(f"SEAL FAILURE: {t['code']}: plan does not match its shape")
        targets.append({"code": t["code"], "n": n, "subject_arms": subject,
                        "arms": sorted(shape_arms(n, subject)),
                        "donors": {r: t["donors"][r]["code"] for r in shape_roles(subject)},
                        "path": t["path"]})
    seal = {
        "schema": SEAL_SCHEMA,
        "runner_plan_sha256": sha(runner_plan_path),
        "seal_plan_sha256": sha(sp_path),
        "seal_evidence_sha256": sha(ev),
        "seal_evidence_manifest_sha256": sha(f"{ev}.manifest.json"),
        "executables": {**executables, "seal": seal_exe_sha, "seal_source": sha(SEAL_SRC),
                        "admission_module": sha(__file__)},
        "bindings": bindings,
        "targets": targets,
        "declared_spot_targets": spot_targets,
    }
    path = out_dir / "seal.json"
    path.write_text(json.dumps(seal, indent=1, sort_keys=True) + "\n")
    return path


# ── run log: the runner's identity, from the orchestrator ────────────────

def run_runner(runner: Path, plan_path: Path, out_path: Path, log_path: Path) -> subprocess.CompletedProcess:
    before = sha(runner)
    proc = subprocess.run([str(runner), plan_path, out_path], capture_output=True, text=True, cwd=ROOT)
    log = {"runner_path": str(runner), "runner_sha256_before": before, "runner_sha256_after": sha(runner),
           "plan_sha256": sha(plan_path), "returncode": proc.returncode,
           "output_sha256": sha(out_path) if out_path.exists() else None,
           "manifest_sha256": sha(f"{out_path}.manifest.json") if Path(f"{out_path}.manifest.json").exists() else None}
    log_path.write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")
    return proc


# ── admission ────────────────────────────────────────────────────────────

def admit(seal_path: Path, seal_sha: str, plan_path: Path, out_path: Path, log_path: Path,
          baseline: dict) -> list[dict]:
    """Admit a runner output against the seal. `seal_sha` comes from the
    registry or orchestrator, not from the seal file. `baseline`: code ->
    the qualified baseline record. Refuses with ValueError."""
    if sha(seal_path) != seal_sha:
        refuse("seal differs from its registered hash")
    seal = json.loads(seal_path.read_text())
    d = seal_path.parent
    ev = d / "seal-evidence.jsonl"
    if (sha(ev) != seal["seal_evidence_sha256"]
            or sha(f"{ev}.manifest.json") != seal["seal_evidence_manifest_sha256"]):
        refuse("seal evidence differs from the seal")
    em = json.loads(Path(f"{ev}.manifest.json").read_text())
    if em["executable_sha256"] != seal["executables"]["seal"] or em["status"] != "complete":
        refuse("seal evidence was not produced by the sealed seal executable")
    sealed = {}
    for line in ev.read_text().splitlines():
        r = json.loads(line)
        sealed[r["id"]] = r
    if sha(plan_path) != seal["runner_plan_sha256"]:
        refuse("runner plan differs from the sealed plan")
    log = json.loads(log_path.read_text())
    want = seal["executables"]["runner"]
    if log["runner_sha256_before"] != want or log["runner_sha256_after"] != want:
        refuse("runner executable identity differs from the sealed runner")
    if log["returncode"] != 0:
        refuse("runner did not exit cleanly")
    mpath = Path(f"{out_path}.manifest.json")
    if not mpath.exists() or not out_path.exists():
        refuse("incomplete run (no manifest or no output)")
    if log["output_sha256"] != sha(out_path) or log["manifest_sha256"] != sha(mpath) or log["plan_sha256"] != sha(plan_path):
        refuse("output or manifest differs from the run log")
    m = json.loads(mpath.read_text())
    if m.get("status") != "complete" or m.get("output_sha256") != sha(out_path) or m.get("plan_sha256") != sha(plan_path):
        refuse("runner manifest incomplete or does not bind")
    plan = json.loads(plan_path.read_text())
    width = len(plan["candidate_token_ids"])
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    if [r["code"] for r in rows] != [t["code"] for t in seal["targets"]] or m.get("targets") != len(rows):
        refuse("targets missing, extra or out of order")
    for st, pt, r in zip(seal["targets"], plan["targets"], rows):
        admit_target(st, pt, r, sealed, baseline[st["code"]], width)
    return rows


def admit_target(st: dict, pt: dict, r: dict, sealed: dict, base: dict, width: int) -> None:
    code, n, subject = st["code"], st["n"], st["subject_arms"]
    if not isinstance(r, dict) or not {"code", "n", "forced_tokens", "natural", "donors", "arms"} <= set(r):
        refuse(f"{code}: record incomplete")
    if not isinstance(r["natural"], dict) or not {"readout", "step_logit_sha256"} <= set(r["natural"]):
        refuse(f"{code}: natural record incomplete")
    for name, rec in (r["arms"].items() if isinstance(r["arms"], dict) else []):
        if (not isinstance(rec, dict)
                or not {"replacements", "firings", "carriers", "kv_sha256", "readout"} <= set(rec)
                or not isinstance(rec["readout"], dict)
                or not {"candidate_logits", "log_normalizer", "next", "next_logit_sha256"} <= set(rec["readout"])):
            refuse(f"{code} {name}: arm record incomplete")
    for role, dr in (r["donors"].items() if isinstance(r["donors"], dict) else []):
        if not isinstance(dr, dict) or not {"code", "carriers"} <= set(dr):
            refuse(f"{code}: donor {role} record incomplete")
    roles = shape_roles(subject)
    arms = shape_arms(n, subject)
    if r["n"] != n or pt["subject_arms"] != subject or pt["path"] != st["path"]:
        refuse(f"{code}: shape or path differs from the seal")
    # Assignments, as sealed.
    if {k: v["code"] for k, v in pt["donors"].items()} != st["donors"]:
        refuse(f"{code}: plan donor assignment differs from the seal")
    if set(r["donors"]) != set(roles) or {k: v["code"] for k, v in r["donors"].items()} != st["donors"]:
        refuse(f"{code}: recorded donors differ from the sealed assignment")
    nat = sealed[f"N:{code}"]
    runs = {"N": nat, **{role: sealed[f"D:{st['donors'][role]}"] for role in roles}}
    # Donor captures equal the seal at every sealed address.
    for role in roles:
        if r["donors"][role]["carriers"] != runs[role]["carriers"]:
            refuse(f"{code}: donor {role} carriers differ from the seal")
    # Natural run: the seal's and the qualified baseline's.
    steps = r["natural"]["step_logit_sha256"]
    if steps != nat["step_logit_sha256"] or steps != base["step_logit_sha256"][:len(steps)]:
        refuse(f"{code}: natural step logits differ from the seal or the baseline")
    if r["forced_tokens"] != len(nat["tokens"]) or len(steps) != len(nat["tokens"]):
        refuse(f"{code}: forced length differs from the seal")
    if base["answer"] is None or r["natural"]["readout"] != base["answer"]["readout"]:
        refuse(f"{code}: natural readout differs from the qualified baseline")
    if r["natural"].get("replay_bit_exact") is not True:
        refuse(f"{code}: natural replay not bit-exact")
    if set(r["arms"]) != set(arms):
        refuse(f"{code}: recorded arms differ from the sealed shape")
    for name, (replace, single) in arms.items():
        rec = r["arms"][name]
        layers = [SINGLE] if single else list(range(LAYERS))
        want_carriers = {f"{l}|{p}": runs[src]["carriers"][f"{l}|{p}"] for p, src in replace for l in layers}
        if rec["carriers"] != want_carriers:
            refuse(f"{code} {name}: carriers differ from the sealed sources")
        if rec["firings"] != len(want_carriers) or rec["replacements"] != len(want_carriers):
            refuse(f"{code} {name}: firings differ from the declared addresses")
        kv = rec["kv_sha256"]
        if set(kv) != {f"{l}|{p}" for p, _ in replace for l in range(LAYERS)}:
            refuse(f"{code} {name}: key/value records differ from the replaced positions")
        for p, src in replace:
            for l in range(LAYERS):
                which = expected_kv(name, single, p, src, l)
                if which is not None and kv[f"{l}|{p}"] != runs[which]["kv_sha256"][f"{l}|{p}"]:
                    refuse(f"{code} {name}: key/value provenance at {l}|{p}")
        ro = rec["readout"]
        if (len(ro["candidate_logits"]) != width or not isinstance(ro["next"], int)
                or not isinstance(ro["log_normalizer"], float) or not isinstance(ro["next_logit_sha256"], str)):
            refuse(f"{code} {name}: malformed readout")
        if name in IDENTITY:
            if rec.get("identity_bit_exact") is not True or ro != r["natural"]["readout"]:
                refuse(f"{code} {name}: identity does not reproduce the natural run")
