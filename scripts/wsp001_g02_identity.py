"""WSP-001 G0.2: per-tensor byte identity between a safetensors checkpoint and a VINDEX3 container's canonical segments.
numpy-free: the standard library only. Imports nothing from LARQL.

    python scripts/wsp001_g02_identity.py <checkpoint dir> <container> <published manifest.json> <base|edited> <out.json>

Criterion (docs/wsp-001-stage2.md G0.2): every `model.language_model.*` tensor in the container's canonical
segments is byte-equal to the safetensors tensor (sha256 per tensor, over every text tensor), and the two
`down_proj` hashes equal the published manifest's `<base|edited>_sha256`.

Name mapping (the container's own convention, read from its segment tables):
  model.language_model.layers.<rest>   -> target.decoder_stack  "<rest>"
  model.language_model.embed_tokens.weight -> target.embedding  "weight"
  model.language_model.norm.weight     -> target.final_norm     "weight"
Every checkpoint text tensor must map to exactly one container tensor and vice versa; dtype and shape must agree.
"""
import hashlib
import json
import os
import struct
import sys

LM = "model.language_model."
MAP = [(LM + "layers.", "target.decoder_stack"), (LM + "embed_tokens.", "target.embedding"), (LM + "norm.", "target.final_norm")]


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def sha_range(path, start, length):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        left = length
        while left:
            b = f.read(min(left, 1 << 24))
            if not b:
                raise SystemExit(f"{path}: short read")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def checkpoint_tensors(ckpt):
    out = {}
    for shard in sorted(x for x in os.listdir(ckpt) if x.endswith(".safetensors")):
        p = os.path.join(ckpt, shard)
        h, start = header(p)
        h.pop("__metadata__", None)
        for name, t in h.items():
            if name.startswith(LM):
                a, b = t["data_offsets"]
                out[name] = {"dtype": t["dtype"], "shape": t["shape"], "path": p, "start": start + a, "len": b - a}
    return out


def container_tensors(container):
    idx = json.load(open(os.path.join(container, "index.json")))
    out = {}
    for rid, r in idx["representations"].items():
        if r.get("compiled_from") is not None:
            continue
        p = os.path.join(container, r["segment"])
        h, start = header(p)
        comp = rid.split("@")[0]
        for t in h["tensors"]:
            out[(comp, t["name"])] = {"dtype": t["dtype"], "shape": t["shape"], "path": p, "start": start + t["offset"],
                                      "len": t["len"], "representation": rid}
    return out


def to_container_key(name):
    for prefix, comp in MAP:
        if name.startswith(prefix):
            return comp, name[len(prefix):]
    return None


def main(ckpt, container, manifest_path, which, out):
    if which not in ("base", "edited"):
        raise SystemExit("which must be base or edited")
    ck, co = checkpoint_tensors(ckpt), container_tensors(container)
    man = {t["name"]: t[f"{which}_sha256"] for t in json.load(open(manifest_path))["tensors"]}
    rows, unmapped, used = {}, [], set()
    for name in sorted(ck):
        key = to_container_key(name)
        if key is None or key not in co:
            unmapped.append(name)
            continue
        used.add(key)
        a, b = ck[name], co[key]
        sa = sha_range(a["path"], a["start"], a["len"])
        sb = sha_range(b["path"], b["start"], b["len"])
        rows[name] = {"container": f"{key[0]}:{key[1]}", "representation": b["representation"], "dtype": a["dtype"],
                      "dtype_equal": a["dtype"] == b["dtype"], "shape_equal": a["shape"] == b["shape"],
                      "checkpoint_sha256": sa, "container_sha256": sb, "equal": sa == sb and a["dtype"] == b["dtype"] and a["shape"] == b["shape"]}
    text_comps = {c for _, c in MAP}
    extra = sorted(f"{c}:{n}" for (c, n) in co if c in text_comps and (c, n) not in used)
    manifest_rows = {n: {"manifest": v, "checkpoint": rows.get(n, {}).get("checkpoint_sha256"), "container": rows.get(n, {}).get("container_sha256")}
                     for n, v in man.items()}
    checks = {
        "every checkpoint text tensor maps to a container tensor": not unmapped,
        "no container text tensor without a checkpoint tensor": not extra,
        "dtype and shape equal for every tensor": all(r["dtype_equal"] and r["shape_equal"] for r in rows.values()),
        "every text tensor byte-equal (sha256)": all(r["equal"] for r in rows.values()),
        f"down_proj hashes equal the manifest's {which}_sha256": all(v["manifest"] == v["checkpoint"] == v["container"] for v in manifest_rows.values()),
    }
    rep = {"verdict": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "which": which,
           "counts": {"checkpoint_text_tensors": len(ck), "compared": len(rows), "equal": sum(r["equal"] for r in rows.values())},
           "unmapped": unmapped, "extra_in_container": extra, "manifest_tensors": manifest_rows,
           "inputs": {"checkpoint": ckpt, "container": container,
                      "container_index_sha256": hashlib.sha256(open(os.path.join(container, "index.json"), "rb").read()).hexdigest(),
                      "manifest_sha256": hashlib.sha256(open(manifest_path, "rb").read()).hexdigest()},
           "tensors": rows}
    json.dump(rep, open(out, "w"), indent=1)
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(json.dumps(rep["counts"]), "\nG0.2:", rep["verdict"])
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:6]))
