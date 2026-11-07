"""WSP-001 G1 fault controls: mutate the import .vlp, compile with LARQL, and check the result independently.

    python scripts/wsp001_g1_faults.py <larql> <base container> <good .vlp> <published edit dir> <published ckpt> <work dir> <out.json>

Each fault must be refused by LARQL at APPLY/COMPILE, or, if LARQL compiles it, fail scripts/wsp001_g1_exact.py.
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wsp001_g1_vlp_from_diff as W  # noqa: E402  (the digest rule, to RESEAL a deliberately wrong op)

HERE = os.path.dirname(os.path.abspath(__file__))


def reseal(op):
    e = op["edits"]
    rows, cols, bits = (np.array([x[k] for x in e]) for k in ("row", "col", "delta_bits"))
    op["digest"] = W.op_digest(op["source"], op["tensor"], rows, cols, bits)


def f1(p):  # drop one edit, resealed
    p["operations"][0]["edits"].pop(123)
    reseal(p["operations"][0])


def f2(p):  # one delta's bits changed, NOT resealed
    e = p["operations"][1]["edits"][7]
    e["delta_bits"] ^= 1
    e["delta"] = float(np.array([e["delta_bits"]], np.uint32).view(np.float32)[0])


def f3(p):  # bound to another container revision, resealed
    p["operations"][0]["source"]["index_sha256"] = "0" * 64
    reseal(p["operations"][0])


def f4(p):  # one published value moved by one ulp (delta + one f32 step large enough), resealed
    e = p["operations"][0]["edits"][42]
    d = np.float32(e["delta"])
    d2 = np.float32(d + np.float32(2.0 ** -7) * np.float32(abs(d) if d else 1.0))
    e["delta"], e["delta_bits"] = float(d2), int(np.array([d2], np.float32).view(np.uint32)[0])
    reseal(p["operations"][0])


FAULTS = {"F1_drop_one_edit_resealed": f1, "F2_delta_bits_changed_not_resealed": f2,
          "F3_wrong_source_binding_resealed": f3, "F4_one_value_changed_resealed": f4}


def main(larql, base, good, edit_dir, ckpt, work, out):
    os.makedirs(work, exist_ok=True)
    res = {}
    for name, f in FAULTS.items():
        p = json.load(open(good))
        f(p)
        vlp = os.path.join(work, name + ".vlp")
        json.dump(p, open(vlp, "w"))
        cont = os.path.join(work, name + ".vindex3")
        r = subprocess.run([larql, "lql", f'USE "{base}"; APPLY PATCH "{vlp}"; COMPILE CURRENT INTO VINDEX "{cont}";'],
                           capture_output=True, text=True)
        entry = {"larql_exit": r.returncode, "larql_tail": (r.stdout + r.stderr).strip().splitlines()[-1:]}
        if os.path.exists(cont):
            c = subprocess.run([sys.executable, "-I", os.path.join(HERE, "wsp001_g1_exact.py"), base, cont, edit_dir, ckpt, vlp,
                                os.path.join(work, name + ".exact.json")], capture_output=True, text=True)
            entry["compiled"] = True
            entry["exact_exit"] = c.returncode
            entry["exact_fails"] = [l for l in c.stdout.splitlines() if l.startswith("FAIL")]
            entry["rejected"] = c.returncode != 0
        else:
            entry["compiled"] = False
            entry["rejected"] = r.returncode != 0 or "refused" in (r.stdout + r.stderr)
        res[name] = entry
        print(name, json.dumps(entry)[:400], flush=True)
    res["all_rejected"] = all(v["rejected"] for v in res.values() if isinstance(v, dict))
    json.dump(res, open(out, "w"), indent=1)
    print("ALL REJECTED:", res["all_rejected"])


if __name__ == "__main__":
    main(*sys.argv[1:8])
