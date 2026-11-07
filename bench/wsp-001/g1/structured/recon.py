import json, hashlib, struct, sys
import numpy as np
SRC = sys.argv[1]; BASE = sys.argv[2]; EDITED = sys.argv[3]
z = np.load(f"{SRC}/edit.npz", allow_pickle=False)
man = json.load(open(f"{SRC}/manifest.json"))
print({k: (z[k].dtype, z[k].shape) for k in z.files})
def load(path, names):
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); out = {}
    for k in names:
        a, b = h[k]["data_offsets"]; f.seek(8 + n + a)
        out[k] = np.frombuffer(f.read(b - a), dtype="<u2").reshape(h[k]["shape"])
    return out
names = [t["name"] for t in man["tensors"]]
B = load(BASE, names); E = load(EDITED, names)
def bf2f(b): return (b.astype(np.uint32) << 16).view(np.float32)
def rne_bf16_f64(x):
    x = np.asarray(x, np.float64); m, e = np.frexp(x)
    step = np.ldexp(1.0, np.maximum(e - 1, -126) - 7)
    r = np.rint(x / step) * step
    r = np.where(x == 0, x, r)
    return (r.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
for i, t in enumerate(man["tensors"]):
    idx, val = z[f"t{i}_idx"], z[f"t{i}_val"]
    b = B[t["name"]].reshape(-1); e = b.copy(); e[idx] = val
    h = hashlib.sha256(e.tobytes()).hexdigest()
    print(t["name"].split(".")[3], "n", idx.size, "rebuilt==published", h == t["edited_sha256"], "== edited ckpt", np.array_equal(e, E[t["name"]].reshape(-1)))
    old, new = b[idx], val.astype(np.uint16)
    delta = (bf2f(new).astype(np.float64) - bf2f(old).astype(np.float64)).astype(np.float32)
    exact = (delta.astype(np.float64) == bf2f(new).astype(np.float64) - bf2f(old).astype(np.float64))
    got = rne_bf16_f64(bf2f(old).astype(np.float64) + delta.astype(np.float64))
    print("   f32 delta exact:", exact.mean(), " RNE(old+delta)==new:", (got == new).mean(), "fails", int((got != new).sum()),
          " cols", np.unique(idx % t["shape"][1]).size, " sign changes", int(((old ^ new) & 0x8000 != 0).sum()))
