"""GW-TEMPLATE-FACTORIAL: qualify the template-agnostic natural baseline
executable (`gwtemplate_baseline`).

QUALIFICATION EVIDENCE ONLY. No template-factorial cell is run. Every
inference here re-runs prompts that GW-BREADCRUMB-2's qualified baseline has
already run, and compares records for equality. No eligibility rule is
applied and no outcome is read.

1. **Bindings.** The frozen GW-BREADCRUMB-2 files, the qualified baseline
   and its admitted output, and the qualified runners are verified, before
   and after.
2. **Population check, model-free.** The intended population plan
   (`gwtemplate_baseline_plan.py`) passes the executable's `--check`: Rust
   re-tokenisation and coordinate location, against the Python plan
   builder's tokenisation and coordinates.
3. **Level A, all 1,588 development regions.** Prompt text comes from
   decoding the qualified tokens, and must re-encode to the same IDs. With
   14 continuation tokens:
   - every step's logit hash (prompt and greedy) equals the qualified
     baseline's, and so does the continuation;
   - the readout's greedy token and logit hash equal the baseline's step at
     the readout position.
4. **Level B, the 714 regions with an answer readout.** The prompt is
   teacher-forced through the continuation up to the answer token, so the
   readout position is the qualified answer position. The readout (candidate
   logits, log-normaliser, greedy token, logit hash) equals the qualified
   baseline's answer readout bit for bit, and every step hash equals the
   baseline's.
5. **Natural replay.** A second process over 60 Level A cells reproduces
   their records exactly.
6. **Top-k consistency** on every record: ordered, begins with the greedy
   token, agrees with every candidate logit it contains, and lies below the
   log-normaliser.
7. **Refusals.** The executable refuses each malformed plan for its intended
   reason, writes nothing, and never overwrites. Admission refuses each
   tampered output for its intended reason.

Usage: gwtemplate_baseline_qualify.py OUT_DIR
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwbreadcrumb2_pipeline as pipe  # noqa: E402
import gwbreadcrumb2_seal_qualify as sq  # noqa: E402
import gwbreadcrumb2_stage0 as stage0  # noqa: E402
import gwtemplate_baseline_plan as tplan  # noqa: E402

sha = pipe.sha
EXE = ROOT / "target/release/examples/gwtemplate_baseline"
EXE_SRC = ROOT / "crates/larql-demos/examples/inference/gwtemplate_baseline.rs"
RECORD_SCHEMA = "larql.gwtemplate.baseline-record.v1"
QUAL_CONTINUATION = 14
TOP_K = tplan.TOP_K
HEAD_TEXT, TAIL_TEXT, RELATION = "The country of ", " is", "country"
REPLAY_CELLS = 60
DESIGN_FILES = ["docs/gw-template-factorial-design.md", "scripts/gwtemplate_cohort.py",
                "scripts/test_gwtemplate_cohort.py", "scripts/gwtemplate_feasibility.py",
                "scripts/gwtemplate_baseline_plan.py"]


def bindings() -> dict:
    checks = sq.verify()
    if not all(checks.values()):
        raise SystemExit(f"INTEGRITY FAILURE: {checks}")
    return checks


def bc_cell(tok, code: str, ids: list[int], cset: str) -> dict | None:
    """A GW-BREADCRUMB-2 prompt as a template-agnostic cell. The text is the
    decoded tokens and must re-encode to the same IDs, else None (ledgered).
    The subject is the region name; the relation word is ' country'."""
    text = tok.decode(ids[1:], skip_special_tokens=False)
    if tok.encode(text, add_special_tokens=True).ids != ids:
        return None
    if not text.startswith(HEAD_TEXT):
        return None
    end = text.index(TAIL_TEXT, len(HEAD_TEXT))
    subject = text[len(HEAD_TEXT):end]
    if not subject:
        return None
    template = HEAD_TEXT + "{X}" + text[end:]
    c = tplan.cell(tok, code, template, RELATION, subject, cset, {})
    if c["token_ids"] != ids:
        return None
    return c


def build_plans(tok, base: dict) -> tuple[dict, dict, list]:
    cands = json.loads(stage0.CANDIDATES.read_text())["candidate_token_ids"]
    head = {"schema": tplan.SCHEMA, "container": tplan.CONTAINER,
            "tokenizer_sha256": "sha256:" + tplan.feas.TOKENIZER_SHA, "top_k": TOP_K,
            "candidate_sets": {"gwbreadcrumb2": cands}, "purpose": "baseline executable qualification only"}
    ledger = []
    a_cells, b_cells = [], []
    for code in sorted(base):
        r = base[code]
        c = bc_cell(tok, code, r["prompt_tokens"], "gwbreadcrumb2")
        if c is None:
            ledger.append({"code": code, "level": "A", "reason": "text does not round-trip or locate"})
        else:
            a_cells.append(c)
        if r["answer"] is not None:
            idx = r["answer"]["continuation_index"]
            forced = r["prompt_tokens"] + r["continuation"][:idx]
            c = bc_cell(tok, code, forced, "gwbreadcrumb2")
            if c is None:
                ledger.append({"code": code, "level": "B", "reason": "text does not round-trip or locate"})
            else:
                b_cells.append(c)
    return ({**head, "continuation_tokens": QUAL_CONTINUATION, "cells": a_cells},
            {**head, "continuation_tokens": 1, "cells": b_cells}, ledger)


def run(args, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(EXE), *map(str, args)], capture_output=True, text=True, cwd=ROOT, **kw)


def execute(plan_path: Path, out_path: Path, err_path: Path) -> None:
    with open(err_path, "w") as err:
        proc = subprocess.run([str(EXE), plan_path, out_path], stdout=subprocess.DEVNULL, stderr=err, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(f"QUALIFICATION FAILURE: the executable refused or failed on {plan_path}")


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
    if m.get("executable_sha256") != sha(EXE):
        raise ValueError("REFUSED: executable hash differs from the manifest")
    plan = json.loads(plan_path.read_text())
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    if [r.get("id") for r in rows] != [c["id"] for c in plan["cells"]]:
        raise ValueError("REFUSED: cells missing or out of order")
    C, K = plan["continuation_tokens"], plan["top_k"]
    for c, r in zip(plan["cells"], rows):
        n = len(c["token_ids"])
        width = len(plan["candidate_sets"][c["candidate_set"]])
        ro = r.get("readout") or {}
        if (r.get("schema") != RECORD_SCHEMA or r["prompt_tokens"] != c["token_ids"] or r["n"] != n
                or r["text"] != c["text"] or len(r["continuation"]) != C
                or len(r["step_logit_sha256"]) != n + C - 1):
            raise ValueError(f"REFUSED: {c['id']}: malformed record")
        if r["coordinates"] != {"subject": c["subject"]["tokens"], "relation": c["relation"]["tokens"],
                                "readout": c["readout"]}:
            raise ValueError(f"REFUSED: {c['id']}: coordinates differ from the plan")
        if (len(ro.get("candidate_logits", [])) != width or not isinstance(ro.get("log_normalizer"), float)
                or len(ro.get("top_k_ids", [])) != K or len(ro.get("top_k_logits", [])) != K
                or ro.get("next") != r["continuation"][0]
                or ro.get("next_logit_sha256") != r["step_logit_sha256"][n - 1]):
            raise ValueError(f"REFUSED: {c['id']}: malformed readout")
    return rows


def topk_consistent(plan: dict, rows: list[dict]) -> list[str]:
    bad = []
    sets = plan["candidate_sets"]
    for c, r in zip(plan["cells"], rows):
        ro = r["readout"]
        ids, ls = ro["top_k_ids"], ro["top_k_logits"]
        ok = (ids[0] == ro["next"] and len(set(ids)) == len(ids)
              and all(ls[i] > ls[i + 1] or (ls[i] == ls[i + 1] and ids[i] < ids[i + 1]) for i in range(len(ids) - 1)))
        cand = dict(zip(sets[c["candidate_set"]], ro["candidate_logits"]))
        ok = ok and all(cand[t] == l for t, l in zip(ids, ls) if t in cand)
        ok = ok and all(v <= ls[-1] for t, v in cand.items() if t not in set(ids))
        lse_top = ls[0] + math.log(sum(math.exp(v - ls[0]) for v in ls))
        ok = ok and ro["log_normalizer"] >= lse_top - 1e-9
        if not ok:
            bad.append(c["id"])
    return bad


def level_a(rows: list[dict], base: dict) -> dict:
    diff = {"steps": [], "continuation": [], "readout": []}
    for r in rows:
        b = base[r["id"]]
        n = r["n"]
        if r["step_logit_sha256"] != b["step_logit_sha256"]:
            diff["steps"].append(r["id"])
        if r["continuation"] != b["continuation"]:
            diff["continuation"].append(r["id"])
        if (r["readout"]["next_logit_sha256"] != b["step_logit_sha256"][n - 1]
                or r["readout"]["next"] != b["continuation"][0]):
            diff["readout"].append(r["id"])
    return {"cells": len(rows), "differences": diff, "all_equal": not any(diff.values())}


def level_b(rows: list[dict], base: dict) -> dict:
    diff = {"steps": [], "readout": []}
    keys = ("candidate_logits", "log_normalizer", "next", "next_logit_sha256")
    for r in rows:
        b = base[r["id"]]
        ans = b["answer"]
        if r["step_logit_sha256"] != b["step_logit_sha256"][:r["n"]]:
            diff["steps"].append(r["id"])
        if {k: r["readout"][k] for k in keys} != {k: ans["readout"][k] for k in keys}:
            diff["readout"].append(r["id"])
    return {"cells": len(rows), "fields_compared": list(keys), "differences": diff,
            "all_equal": not any(diff.values())}


def negative_tests(plan: dict, out_dir: Path) -> list[dict]:
    one = copy.deepcopy(plan)
    one["cells"] = one["cells"][:1]
    c0 = lambda p: p["cells"][0]

    def misalign(p):
        c = c0(p)
        s0, s1 = c["subject"]["char"]
        c["subject"]["char"] = [s0 + 1, s1]
        c["subject"]["text"] = c["text"][s0 + 1:s1]

    def overlap(p):
        c0(p)["relation"] = copy.deepcopy(c0(p)["subject"])

    def at_readout(p):
        c = c0(p)
        n = len(c["text"])
        c["relation"] = {"text": "is", "char": [n - 2, n], "tokens": [c["readout"]]}

    cases = [
        ("schema", lambda p: p.__setitem__("schema", "x"), "plan schema"),
        ("no container", lambda p: p.pop("container"), "no container"),
        ("continuation zero", lambda p: p.__setitem__("continuation_tokens", 0), "continuation_tokens must be"),
        ("continuation too long", lambda p: p.__setitem__("continuation_tokens", 33), "continuation_tokens must be"),
        ("top_k zero", lambda p: p.__setitem__("top_k", 0), "top_k must be"),
        ("tokenizer hash", lambda p: p.__setitem__("tokenizer_sha256", "sha256:" + "0" * 64), "tokenizer hash"),
        ("no candidate sets", lambda p: p.__setitem__("candidate_sets", {}), "no candidate_sets"),
        ("repeated candidate", lambda p: p["candidate_sets"]["gwbreadcrumb2"].append(
            p["candidate_sets"]["gwbreadcrumb2"][0]), "empty or repeated"),
        ("candidate outside vocabulary", lambda p: p["candidate_sets"]["gwbreadcrumb2"].append(10 ** 7),
         "outside the vocabulary"),
        ("no cells", lambda p: p.__setitem__("cells", []), "no cells"),
        ("repeated cell", lambda p: p["cells"].append(copy.deepcopy(c0(p))), "cell repeated"),
        ("cell without id", lambda p: c0(p).pop("id"), "has no id"),
        ("no text", lambda p: c0(p).pop("text"), "no text"),
        ("unknown candidate set", lambda p: c0(p).__setitem__("candidate_set", "nope"), "unknown candidate_set"),
        ("token ids differ from text", lambda p: c0(p)["token_ids"].__setitem__(-1, c0(p)["token_ids"][-1] + 1),
         "differ from the re-tokenised text"),
        ("subject span text", lambda p: c0(p)["subject"].__setitem__("text", "Atlantis"), "does not hold its text"),
        ("declared subject tokens", lambda p: c0(p)["subject"].__setitem__(
            "tokens", [t + 1 for t in c0(p)["subject"]["tokens"]]), "differs from the located span"),
        ("subject not contiguous", lambda p: c0(p)["subject"].__setitem__("tokens", [1, 3]),
         "not contiguous ascending"),
        ("misaligned subject span", misalign, "do not align"),
        ("overlapping spans", overlap, "spans overlap"),
        ("span at readout", at_readout, "reaches the readout"),
        ("readout not last", lambda p: c0(p).__setitem__("readout", c0(p)["readout"] - 1),
         "readout is not the last"),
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
        results.append({"case": name, "expected": expect, "refused_as_intended": refused,
                        "no_output_written": nothing, "pass": refused and nothing})
    # --check refuses too.
    d = out_dir / "negative" / "check_mode"
    d.mkdir(parents=True)
    p = copy.deepcopy(one)
    c0(p)["token_ids"][-1] += 1
    (d / "plan.json").write_text(json.dumps(p))
    proc = run(["--check", d / "plan.json"])
    ok = proc.returncode != 0 and "differ from the re-tokenised text" in proc.stderr
    results.append({"case": "check mode refuses", "expected": "differ from the re-tokenised text",
                    "refused_as_intended": ok, "pass": ok})
    for name, planted in [("output exists", "out.jsonl"), ("partial exists", "out.jsonl.partial")]:
        d = out_dir / "negative" / name.replace(" ", "_")
        d.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps(one))
        (d / planted).write_text("x\n")
        proc = run([d / "plan.json", d / "out.jsonl"])
        (d / "stderr.txt").write_text(proc.stderr[-4000:])
        ok = (proc.returncode != 0 and "never overwrites" in proc.stderr
              and (d / planted).read_text() == "x\n" and not (d / "out.jsonl.manifest.json").exists())
        results.append({"case": name, "expected": "never overwrites", "refused_as_intended": ok, "pass": ok})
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

    def edit_manifest(o, **kv):
        m = json.loads(Path(f"{o}.manifest.json").read_text())
        m.update(kv)
        Path(f"{o}.manifest.json").write_text(json.dumps(m))

    def attempt(name, expect, prepare):
        d = out_dir / "admission-negative" / name.replace(" ", "_")
        d.mkdir(parents=True)
        o = d / "out.jsonl"
        shutil.copy(out_path, o)
        shutil.copy(f"{out_path}.manifest.json", f"{o}.manifest.json")
        prepare(o)
        try:
            admit(plan_path, o)
            results.append({"case": name, "expected": expect, "refused_as_intended": False, "pass": False})
        except (ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError) as e:
            ok = isinstance(e, ValueError) and expect in str(e)
            results.append({"case": name, "expected": expect, "reason": str(e)[:200],
                            "refused_as_intended": ok, "pass": ok})

    attempt("no manifest", "incomplete run", lambda o: Path(f"{o}.manifest.json").unlink())
    attempt("truncated", "output or plan hash",
            lambda o: o.write_text(o.read_text().splitlines()[0] + "\n"))
    attempt("truncated, re-hashed", "cells missing",
            lambda o: (o.write_text(o.read_text().splitlines()[0] + "\n"), rehash(o)))
    attempt("status not complete", "not complete", lambda o: edit_manifest(o, status="in_progress"))
    attempt("executable hash differs", "executable hash",
            lambda o: edit_manifest(o, executable_sha256="sha256:" + "0" * 64))
    attempt("cells reordered, re-hashed", "cells missing",
            lambda o: (edit_rows(o, lambda rows: rows.reverse()), rehash(o)))
    attempt("step hash dropped, re-hashed", "malformed record",
            lambda o: (edit_rows(o, lambda rows: rows[0]["step_logit_sha256"].pop()), rehash(o)))
    attempt("coordinates altered, re-hashed", "coordinates differ",
            lambda o: (edit_rows(o, lambda rows: rows[0]["coordinates"].__setitem__("readout", 0)), rehash(o)))
    attempt("readout truncated, re-hashed", "malformed readout",
            lambda o: (edit_rows(o, lambda rows: rows[0]["readout"]["top_k_ids"].pop()), rehash(o)))
    attempt("readout hash swapped, re-hashed", "malformed readout",
            lambda o: (edit_rows(o, lambda rows: rows[0]["readout"].__setitem__(
                "next_logit_sha256", rows[0]["step_logit_sha256"][0])), rehash(o)))
    return results


def main(argv):
    if len(argv) != 1:
        print("usage: OUT_DIR", file=sys.stderr)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=False)
    before = bindings()
    design_before = {f: sha(ROOT / f) for f in DESIGN_FILES}
    tok = tplan.tokenizer()
    base = sq.baseline_rows()

    # 2. Model-free population check.
    pop = tplan.population()
    pop_path = out / "population-plan.json"
    pop_path.write_text(json.dumps(pop, indent=1) + "\n")
    proc = run(["--check", pop_path])
    population = {"cells": len(pop["cells"]), "plan_sha256": sha(pop_path),
                  "check_stdout": proc.stdout.strip(), "check_passed": proc.returncode == 0}
    print(f"population check: {population['check_stdout']} ({'pass' if population['check_passed'] else 'FAIL'})",
          flush=True)

    plan_a, plan_b, ledger = build_plans(tok, base)
    pa, pb = out / "plan-a.json", out / "plan-b.json"
    pa.write_text(json.dumps(plan_a, indent=1) + "\n")
    pb.write_text(json.dumps(plan_b, indent=1) + "\n")
    print(f"plans: A {len(plan_a['cells'])} cells, B {len(plan_b['cells'])} cells, ledgered {len(ledger)}",
          flush=True)

    oa, ob = out / "out-a.jsonl", out / "out-b.jsonl"
    execute(pa, oa, out / "stderr-a.txt")
    rows_a = admit(pa, oa)
    a = level_a(rows_a, base)
    print(f"level A: {a['all_equal']} over {a['cells']}", flush=True)
    execute(pb, ob, out / "stderr-b.txt")
    rows_b = admit(pb, ob)
    b = level_b(rows_b, base)
    print(f"level B: {b['all_equal']} over {b['cells']}", flush=True)

    plan_r = {**plan_a, "cells": plan_a["cells"][:REPLAY_CELLS]}
    pr, orp = out / "plan-replay.json", out / "out-replay.jsonl"
    pr.write_text(json.dumps(plan_r, indent=1) + "\n")
    execute(pr, orp, out / "stderr-replay.txt")
    rows_r = admit(pr, orp)
    replay = {"cells": len(rows_r), "identical": rows_r == rows_a[:REPLAY_CELLS]}
    print(f"replay: {replay}", flush=True)

    topk = {"a": topk_consistent(plan_a, rows_a), "b": topk_consistent(plan_b, rows_b)}
    negatives = negative_tests(plan_a, out)
    adm = admission_negative_tests(pa, oa, out)
    print(f"negatives: {sum(r['pass'] for r in negatives)}/{len(negatives)} executable, "
          f"{sum(r['pass'] for r in adm)}/{len(adm)} admission", flush=True)
    after = bindings()
    design_after = {f: sha(ROOT / f) for f in DESIGN_FILES}

    passed = (population["check_passed"] and a["all_equal"] and b["all_equal"] and replay["identical"]
              and not topk["a"] and not topk["b"] and all(r["pass"] for r in negatives)
              and all(r["pass"] for r in adm) and design_before == design_after)
    record = {
        "schema": "larql.gwtemplate.baseline-qualification.v1",
        "evidence_status": "QUALIFICATION EVIDENCE ONLY - no template-factorial cell run; every inference "
                           "re-runs GW-BREADCRUMB-2 qualified prompts; no eligibility rule, no outcome",
        "status": "qualified" if passed else "not_qualified",
        "executable_sha256": sha(EXE), "executable_source_sha256": sha(EXE_SRC), "harness_sha256": sha(__file__),
        "plans": {"a": sha(pa), "b": sha(pb), "replay": sha(pr), "population": population},
        "outputs": {"a": sha(oa), "b": sha(ob), "replay": sha(orp),
                    "a_manifest": sha(f"{oa}.manifest.json"), "b_manifest": sha(f"{ob}.manifest.json")},
        "ledger_not_round_tripping": ledger,
        "level_a_vs_qualified_baseline": a, "level_b_vs_qualified_answer_readouts": b,
        "natural_replay": replay, "top_k_inconsistent": topk,
        "negative_tests": negatives, "admission_negative_tests": adm,
        "bindings": {"before": before, "after": after},
        "design_files": {"before": design_before, "after": design_after},
        "unqualified": [
            "top-k ids and logits beyond the candidate set: checked for internal consistency only "
            "(no qualified reference records them)",
            "the template-factorial prompts themselves: only their tokenisation and coordinates are "
            "checked (model-free); no factorial cell has been run",
            "independence of tokenisation: Rust tokenizers 0.21 vs Python tokenizers 0.22 over the same "
            "tokenizer.json - two bindings of one library family, not two tokenisers",
            "the execution path is the same VINDEX3 decode session as the qualified baseline and runners",
        ],
    }
    (out / "qualification.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"template baseline qualification: {record['status']}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
