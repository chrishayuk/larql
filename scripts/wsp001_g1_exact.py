"""WSP-001 G1.2/G1.3 exactness check for an imported p50c container. Independent of LARQL and of the importer:
numpy and the standard library only. Adapted from the Stage 1 WEIGHT_PATCH_EXACT checker; the declaration here is the
published diff itself (flat indices and new BF16 bits), not deltas.

    python scripts/wsp001_g1_exact.py <base container> <patched container> <published edit dir>
                                      <published edited checkpoint dir> <patch .vlp> <out report.json>

Checks:
  1. every file of the patched container outside the edited segment, index.json and the ledger is byte-identical
     to the base container's;
  2. catalogue: every representation except the edited one is unchanged; the edited one carries digests equal to
     the recomputed digests of its segment, different from the base's; the model identity is unchanged;
  3. the edited segment's header bytes (tensor table) are identical to the base's;
  4. a full scan of the edited segment's payload: the set of changed elements equals the published diff's, and
     each holds exactly the published bits;
  5. per edited tensor (G1.2): sha256 of the patched container's bytes == the manifest's edited_sha256 == sha256 of
     that tensor in the published edited checkpoint;
  6. the ledger (weight_patches.json) agrees with what was observed: tensors, every (row, col, old, new), source
     index digest, result digests, and origins == the .vlp op digests. Cross-checked, never trusted.
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np

LEDGER = "weight_patches.json"
HF_PREFIX = "model.language_model.layers."
CHUNK = 1 << 24


def sha_file(path, start=0):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def segment(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(n)
    return json.loads(raw), raw, 8 + n


def st_tensor(ckpt_dir, name):
    for shard in sorted(x for x in os.listdir(ckpt_dir) if x.endswith(".safetensors")):
        with open(os.path.join(ckpt_dir, shard), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
            if name in h:
                a, b = h[name]["data_offsets"]
                f.seek(8 + n + a)
                return f.read(b - a)
    raise KeyError(name)


def main(base, edit, edit_dir, ckpt, vlp, out):
    results, ok = [], True

    def check(name, passed, detail=""):
        nonlocal ok
        ok &= bool(passed)
        results.append({"check": name, "pass": bool(passed), "detail": detail})
        print(("PASS " if passed else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)

    man = json.load(open(os.path.join(edit_dir, "manifest.json")))
    z = np.load(os.path.join(edit_dir, "edit.npz"), allow_pickle=False)
    bi, ei = json.load(open(f"{base}/index.json")), json.load(open(f"{edit}/index.json"))
    names = {t["name"][len(HF_PREFIX):]: (i, t) for i, t in enumerate(man["tensors"])}
    # which canonical representation holds the edited tensors (from the BASE container's own tables)
    holder = {}
    for rid, r in bi["representations"].items():
        if r.get("compiled_from") is None:
            h, _, _ = segment(f"{base}/{r['segment']}")
            for t in h["tensors"]:
                if t["name"] in names:
                    holder[t["name"]] = rid
    reps = set(holder.values())
    check("each edited tensor is held by exactly one canonical representation, the same one", len(holder) == len(names) and len(reps) == 1,
          f"{holder}")
    rid = next(iter(reps))
    seg = bi["representations"][rid]["segment"]

    # 1. files outside the edited segment
    same, differ = 0, []
    for root, _, files in os.walk(base):
        for fn in files:
            rel = os.path.relpath(os.path.join(root, fn), base)
            if rel in (seg, "index.json", LEDGER):
                continue
            p2 = os.path.join(edit, rel)
            if not os.path.exists(p2) or sha_file(os.path.join(root, fn)) != sha_file(p2):
                differ.append(rel)
            else:
                same += 1
    extra = sorted(set(os.path.relpath(os.path.join(r, f), edit) for r, _, fs in os.walk(edit) for f in fs)
                   - set(os.path.relpath(os.path.join(r, f), base) for r, _, fs in os.walk(base) for f in fs) - {LEDGER})
    check("every file outside the edited segment is byte-identical, and nothing unexpected was added", not differ and not extra,
          f"{same} identical" + (f"; DIFFER {differ}" if differ else "") + (f"; EXTRA {extra}" if extra else ""))

    # 2. catalogue
    for r_id, r in bi["representations"].items():
        e = ei["representations"].get(r_id)
        if r_id == rid:
            _, _, payload = segment(f"{edit}/{seg}")
            check(f"{r_id}: catalogue digests equal the recomputed digests of the edited segment",
                  e and e["payload_sha256"] == sha_file(f"{edit}/{seg}", payload) and e["segment_sha256"] == sha_file(f"{edit}/{seg}"))
            check(f"{r_id}: digests differ from the base's", e["payload_sha256"] != r["payload_sha256"])
            rest_same = {k: v for k, v in e.items() if k not in ("payload_sha256", "segment_sha256")} == \
                        {k: v for k, v in r.items() if k not in ("payload_sha256", "segment_sha256")}
            check(f"{r_id}: every other catalogue field unchanged", rest_same)
        else:
            check(f"{r_id}: catalogue entry unchanged", e == r)
    check("no representation added or removed", set(bi["representations"]) == set(ei["representations"]))
    check("model identity unchanged", bi["model"] == ei["model"])
    check("the container names its ledger", ei.get("weight_patches") == LEDGER and bi.get("weight_patches") is None)

    # 3 + 4. header identical; full payload scan
    h, hraw, payload = segment(f"{base}/{seg}")
    h2, hraw2, payload2 = segment(f"{edit}/{seg}")
    check(f"{seg}: header bytes (tensor table) identical", hraw == hraw2 and payload == payload2)
    n_elems = (os.path.getsize(f"{base}/{seg}") - payload) // 2
    mo = np.memmap(f"{base}/{seg}", dtype="<u2", mode="r", offset=payload, shape=(n_elems,))
    me = np.memmap(f"{edit}/{seg}", dtype="<u2", mode="r", offset=payload2, shape=(n_elems,))
    tables = {t["name"]: t for t in h["tensors"]}
    want = {}
    for name, (i, t) in names.items():
        tt = tables[name]
        if tt["offset"] % 2:
            raise SystemExit(f"{name}: odd payload offset")
        base_el = tt["offset"] // 2
        for k, v in zip(z[f"t{i}_idx"].astype(np.int64), z[f"t{i}_val"].astype(np.uint16)):
            want[base_el + int(k)] = int(v)
    actual = {}
    for s in range(0, n_elems, CHUNK):
        a, b = mo[s:s + CHUNK], me[s:s + CHUNK]
        for k in np.flatnonzero(a != b):
            actual[s + int(k)] = int(b[k])
    check("the set of changed elements in the segment equals the published diff's", set(actual) == set(want),
          f"{len(actual)} changed, {len(want)} declared")
    wrong = [i for i in want if i in actual and actual[i] != want[i]]
    check("every changed element holds exactly the published bits", not wrong, f"{len(want) - len(wrong)} of {len(want)} exact")

    # 5. G1.2 per tensor
    per = {}
    for name, (i, t) in names.items():
        tt = tables[name]
        with open(f"{edit}/{seg}", "rb") as f:
            f.seek(payload2 + tt["offset"])
            mine = hashlib.sha256(f.read(tt["len"])).hexdigest()
        theirs = hashlib.sha256(st_tensor(ckpt, t["name"])).hexdigest()
        per[name] = {"larql_container": mine, "published_checkpoint": theirs, "manifest_edited": t["edited_sha256"]}
        check(f"{name}: LARQL container bytes == manifest edited_sha256 == published checkpoint tensor",
              mine == theirs == t["edited_sha256"], mine[:16])

    # 6. ledger cross-check
    led = json.load(open(f"{edit}/{LEDGER}"))
    tg = {t["tensor"]: t for t in led.get("targets", [])}
    check("ledger: schema v2, targets are exactly the edited tensors in the edited representation",
          led.get("schema") == "weight-patches/v2" and set(tg) == set(names) and all(t["representation"] == rid for t in tg.values()))
    observed = {}
    for name in names:
        tt = tables[name]
        cols = tt["shape"][1]
        for e in tg.get(name, {}).get("edits", []):
            g = tt["offset"] // 2 + e["row"] * cols + e["col"]
            observed[g] = (e["old_bits"], e["new_bits"])
    check("ledger: every (row, col, old, new) equals the observed base and patched bits",
          set(observed) == set(want) and all(observed[g] == (int(mo[g]), int(me[g])) for g in want))
    check("ledger: source index digest == sha256 of the base container's index.json",
          led["source"]["index_sha256"] == sha_file(f"{base}/index.json"))
    check("ledger: result canonical digests == the catalogue's",
          led["result"]["canonical"]["payload_sha256"] == ei["representations"][rid]["payload_sha256"])
    ops = json.load(open(vlp))["operations"]
    check("ledger: origins == the .vlp's op digests", led.get("origins") == [o["digest"] for o in ops])

    rep = {"verdict": "PASS" if ok else "FAIL", "checks": results, "per_tensor_sha256": per,
           "inputs": {"base_index_sha256": sha_file(f"{base}/index.json"), "patched_index_sha256": sha_file(f"{edit}/index.json"),
                      "vlp_sha256": sha_file(vlp)}}
    json.dump(rep, open(out, "w"), indent=1)
    print("\nG1 EXACT:", rep["verdict"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:7]))
