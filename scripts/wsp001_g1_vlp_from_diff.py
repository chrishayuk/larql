"""WSP-001 G1.1: write the published p50c sparse diff as a LARQL `.vlp` patch (enumerated import).

    python scripts/wsp001_g1_vlp_from_diff.py <published edit dir> <base container> <out .vlp> <out facts.json>

<published edit dir> holds the source's `edit.npz` (flat indices + new BF16 bits per tensor) and `manifest.json`.

One `weight_delta` op per edited tensor, in LARQL's existing form: a patched element is RNE_bf16(old + delta), with
delta = f32(new - old). The writer refuses unless, for every element, that rule reproduces the published bits
(checked here with a frexp formulation; LARQL re-derives `new_bits` itself when it compiles). The base container's
tensor bytes must hash to the manifest's `base_sha256` before anything is written.

This is an IMPORT of the published result. It is not the structured program (direction, scale, columns): a
reproduction of the bytes says nothing about whether the high-level transformation has been reconstructed.

LARQL is the authority on everything the op carries: it re-checks the op digest and the delta bits when the patch
is applied, and the source binding when it is compiled. A writer mistake is refused there, not trusted.
"""
import datetime
import hashlib
import json
import os
import struct
import sys

import numpy as np

DIGEST_DOMAIN = "weight_delta/v1"  # crates/larql-vindex/src/format/vindex3/weight_patch/op.rs
ROUNDING = "bf16-rne-of-exact-sum"  # weight_patch/ledger.rs ROUNDING_RULE
HF_PREFIX = "model.language_model.layers."
VLP_VERSION_WITH_WEIGHT_EDITS = 2  # larql-lql executor: a patch carrying weight edits is version 2


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def segment(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def container_tensor(container, name):
    """(representation id, tensor entry, raw bytes) of the one canonical representation holding `name`."""
    index = json.load(open(os.path.join(container, "index.json")))
    holders = []
    for rid, r in index["representations"].items():
        if r.get("compiled_from") is not None:
            continue
        h, start = segment(os.path.join(container, r["segment"]))
        for t in h["tensors"]:
            if t["name"] == name:
                with open(os.path.join(container, r["segment"]), "rb") as f:
                    f.seek(start + t["offset"])
                    holders.append((rid, t, f.read(t["len"])))
    if len(holders) != 1:
        raise SystemExit(f"{name}: held by {len(holders)} canonical representations")
    return holders[0]


def bf16_of(x):
    """Nearest bfloat16 of each finite float64 in x, ties to even (frexp formulation, not LARQL's)."""
    x = np.asarray(x, np.float64)
    m, e = np.frexp(x)
    step = np.ldexp(1.0, np.maximum(e - 1, -126) - 7)
    r = np.where(x == 0, x, np.rint(x / step) * step)
    return (r.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def f32_of_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def op_digest(source, tensor, rows, cols, delta_bits):
    text = (f"{DIGEST_DOMAIN}\nrounding={ROUNDING}\nmodel={source['model']}\nindex_sha256={source['index_sha256']}\n"
            f"representation={source['representation']}\npayload_sha256={source['payload_sha256']}\ntensor={tensor}\n")
    order = np.lexsort((cols, rows))
    text += "".join(f"{int(rows[i])},{int(cols[i])},{int(delta_bits[i])}\n" for i in order)
    return sha256_bytes(text.encode())


def main(edit_dir, container, out_vlp, out_facts):
    if os.path.exists(out_vlp):
        raise SystemExit(f"{out_vlp} exists")
    man = json.load(open(os.path.join(edit_dir, "manifest.json")))
    z = np.load(os.path.join(edit_dir, "edit.npz"), allow_pickle=False)
    index_raw = open(os.path.join(container, "index.json"), "rb").read()
    index = json.loads(index_raw)
    ops, facts = [], {"inputs": {"edit.npz": sha256_bytes(open(os.path.join(edit_dir, "edit.npz"), "rb").read()),
                                 "manifest.json": sha256_bytes(open(os.path.join(edit_dir, "manifest.json"), "rb").read()),
                                 "container_index_sha256": sha256_bytes(index_raw)}, "tensors": {}}
    for i, t in enumerate(man["tensors"]):
        if not t["name"].startswith(HF_PREFIX):
            raise SystemExit(f"{t['name']}: not a decoder-layer tensor")
        name = t["name"][len(HF_PREFIX):]
        rid, entry, raw = container_tensor(container, name)
        if entry["dtype"] != "BF16" or entry["shape"] != t["shape"]:
            raise SystemExit(f"{name}: container holds {entry['dtype']} {entry['shape']}")
        if sha256_bytes(raw) != t["base_sha256"]:
            raise SystemExit(f"{name}: container bytes are not the edit's base ({t['base_sha256'][:12]}…)")
        base = np.frombuffer(raw, dtype="<u2")
        idx, new = z[f"t{i}_idx"].astype(np.int64), z[f"t{i}_val"].astype(np.uint16)
        if len(np.unique(idx)) != len(idx) or (base[idx] == new).any():
            raise SystemExit(f"{name}: diff repeats an index or lists an unchanged element")
        old = base[idx]
        exact = f32_of_bf16(new).astype(np.float64) - f32_of_bf16(old).astype(np.float64)
        delta = exact.astype(np.float32)
        if not np.array_equal(bf16_of(f32_of_bf16(old).astype(np.float64) + delta.astype(np.float64)), new):
            raise SystemExit(f"{name}: some published value is not reachable as RNE_bf16(old + f32 delta)")
        rebuilt = base.copy()
        rebuilt[idx] = new
        if sha256_bytes(rebuilt.tobytes()) != t["edited_sha256"]:
            raise SystemExit(f"{name}: base + diff does not hash to the published edited_sha256")
        rows, cols = idx // t["shape"][1], idx % t["shape"][1]
        delta_bits = delta.view(np.uint32)
        source = {"model": index["model"], "index_sha256": sha256_bytes(index_raw), "representation": rid,
                  "payload_sha256": index["representations"][rid]["payload_sha256"]}
        order = np.lexsort((cols, rows))
        edits = [{"row": int(rows[j]), "col": int(cols[j]), "delta": float(delta[j]), "delta_bits": int(delta_bits[j])}
                 for j in order]
        ops.append({"op": "weight_delta", "rounding": ROUNDING, "source": source, "tensor": name, "edits": edits,
                    "digest": op_digest(source, name, rows, cols, delta_bits)})
        facts["tensors"][name] = {"representation": rid, "elements": len(edits), "columns": int(len(np.unique(cols))),
                                  "delta_not_exact_in_f32": int((delta.astype(np.float64) != exact).sum()),
                                  "base_sha256": t["base_sha256"], "edited_sha256": t["edited_sha256"],
                                  "op_digest": ops[-1]["digest"]}
    patch = {"version": VLP_VERSION_WITH_WEIGHT_EDITS, "base_model": index["model"], "base_checksum": None,
             "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             "description": "WSP-001 p50c: enumerated import of the published sparse BF16 diff (not the structured program)",
             "author": "wsp001_g1_vlp_from_diff.py", "tags": ["wsp-001", "p50c", "import"], "operations": ops}
    with open(out_vlp, "w") as f:
        json.dump(patch, f)
    facts["vlp"] = {"path": out_vlp, "bytes": os.path.getsize(out_vlp), "sha256": sha256_bytes(open(out_vlp, "rb").read()),
                    "elements": sum(len(o["edits"]) for o in ops)}
    json.dump(facts, open(out_facts, "w"), indent=1)
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
