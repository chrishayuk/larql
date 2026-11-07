"""WSP-001 G0.4: run LARQL's P / TF / G arms over C-1 sets A and B.

    python scripts/wsp001_g04_larql.py <protocol.json> <FREEZE.json> <larql binary> <container> <out dir>

Writes, per sequence:
  <out>/<sid>/P/                 the --dump-layers directory (planes, manifest)
  <out>/<sid>.tf_logits.f32      teacher-forced logits [T, V] f32-le
and greedy ids in <out>/greedy.json, run facts in <out>/run.json. Refuses if the frozen hashes differ.
"""
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("A", "B")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_freeze(protocol_path, freeze_path):
    fr = json.load(open(freeze_path))
    for rel, want in fr["sha256"].items():
        got = sha256_file(os.path.join(HERE, "..", rel))
        if got != want:
            raise SystemExit(f"FREEZE mismatch: {rel} {got} != {want}")
    if sha256_file(protocol_path) != fr["sha256"]["bench/wsp-001/c1/protocol.json"]:
        raise SystemExit("protocol hash mismatch")
    return fr


def run(cmd, log):
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    with open(log, "a") as f:
        f.write(f"$ {' '.join(cmd)}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}\n--- exit {p.returncode} in {time.time() - t:.1f}s\n\n")
    if p.returncode != 0:
        raise SystemExit(f"command failed ({p.returncode}): {' '.join(cmd[:4])} … see {log}")
    return p.stdout, time.time() - t


def main(protocol_path, freeze_path, larql, container, out):
    fr = check_freeze(protocol_path, freeze_path)
    proto = json.load(open(protocol_path))
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "run.json")):
        raise SystemExit("run already complete; refusing to overwrite")
    log = os.path.join(out, "commands.log")
    base = [larql, "vindex3", "exec", container, "--backend", "reference"]
    facts = {"freeze_sha256": sha256_file(freeze_path), "larql_sha256": sha256_file(larql), "larql": larql,
             "container": container, "frozen_at_utc": fr["frozen_at_utc"], "sequences": {}, "greedy": {}}
    started = time.time()
    for n in SETS:
        for s in proto["sets"][n]:
            sid, ids = s["id"], [int(x) for x in s["ids"]]
            tok = ",".join(map(str, ids))
            pdir = os.path.join(out, sid, "P")
            _, tp = run(base + ["--tokens", tok, "--dump-layers", pdir], log)
            tf = os.path.join(out, f"{sid}.tf_logits.f32")
            _, tt = run(base + ["--tokens", tok, "--logit-dump", tf], log)
            facts["sequences"][sid] = {"T": len(ids), "prefill_s": tp, "teacher_force_s": tt}
            print(f"{sid} T={len(ids)} P {tp:.1f}s TF {tt:.1f}s", flush=True)
            if s.get("greedy"):
                stdout, tg = run(base + ["--tokens", tok, "--generate", str(proto["greedy_new_tokens"])], log)
                m = re.search(r"^generated ids: (.*)$", stdout, re.M)
                if not m:
                    raise SystemExit(f"{sid}: no 'generated ids' line")
                facts["greedy"][sid] = [int(x) for x in m.group(1).replace(",", " ").split()]
                print(f"{sid} greedy {tg:.1f}s", flush=True)
    facts["seconds"] = time.time() - started
    facts["environment"] = {"platform": platform.platform(), "machine": platform.machine(),
                            "loadavg_end": os.getloadavg(), "env_threads": {k: os.environ.get(k) for k in
                            ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "LARQL_THREADS")}}
    json.dump(facts["greedy"], open(os.path.join(out, "greedy.json"), "w"))
    json.dump(facts, open(os.path.join(out, "run.json"), "w"), indent=1)
    print(f"done in {facts['seconds']:.1f}s")


if __name__ == "__main__":
    main(*sys.argv[1:6])
