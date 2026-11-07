"""WSP-001 G0.5 precondition: source and edited tensor identities, from raw safetensors bytes.

    python scripts/wsp001_g05_identity.py <published manifest.json> <base dir> <edited dir> <out identity.json>

Hashes each tensor's stored bytes (the convention is fixed by checking the published base_sha256 against
the base snapshot). Requires:
  - every tensor (text and non-text) present in both, same dtype and shape;
  - exactly the manifest's tensors differ, and nothing else;
  - each differing tensor: base bytes == published base_sha256, edited bytes == published edited_sha256;
  - the count of differing bf16 entries == the manifest's changed_entries;
  - config.json byte-identical.
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np


def header(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return f, 8 + n, h


def tensors(model_dir):
    out = {}
    for shard in sorted(x for x in os.listdir(model_dir) if x.endswith(".safetensors")):
        f, base, h = header(os.path.join(model_dir, shard))
        for k, v in h.items():
            a, b = v["data_offsets"]
            f.seek(base + a)
            out[k] = (v["dtype"], tuple(v["shape"]), f.read(b - a))
    return out


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main(manifest_path, base_dir, edited_dir, out):
    man = json.load(open(manifest_path))
    want = {t["name"]: t for t in man["tensors"]}
    B, E = tensors(base_dir), tensors(edited_dir)
    differing = sorted(k for k in B if k in E and B[k][2] != E[k][2])
    per = {}
    for k, t in want.items():
        eb = np.frombuffer(B[k][2], dtype="<u2") != np.frombuffer(E[k][2], dtype="<u2")
        per[k] = {"base_sha256": sha(B[k][2]), "edited_sha256": sha(E[k][2]),
                  "base_matches_published": sha(B[k][2]) == t["base_sha256"],
                  "edited_matches_published": sha(E[k][2]) == t["edited_sha256"],
                  "changed_entries": int(eb.sum()), "changed_entries_published": t["changed_entries"],
                  "changed_columns": int(eb.reshape(t["shape"]).any(0).sum()),
                  "dtype": [B[k][0], E[k][0]], "shape": [list(B[k][1]), list(E[k][1])]}
    checks = {
        "same_tensor_names": set(B) == set(E),
        "same_dtype_and_shape": all(B[k][:2] == E[k][:2] for k in B if k in E),
        "differing_set_equals_manifest": set(differing) == set(want),
        "base_hashes_match_published": all(p["base_matches_published"] for p in per.values()),
        "edited_hashes_match_published": all(p["edited_matches_published"] for p in per.values()),
        "changed_entries_match_published": all(p["changed_entries"] == p["changed_entries_published"] for p in per.values()),
        "config_json_identical": open(os.path.join(base_dir, "config.json"), "rb").read()
                                 == open(os.path.join(edited_dir, "config.json"), "rb").read(),
    }
    rec = {"checks": checks, "tensor_count": {"base": len(B), "edited": len(E)}, "differing": differing,
           "edited_tensors": per, "manifest_sha256": sha(open(manifest_path, "rb").read())}
    json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps(checks, indent=1))
    if not all(checks.values()):
        raise SystemExit("identity precondition FAILED")


if __name__ == "__main__":
    main(*sys.argv[1:5])
