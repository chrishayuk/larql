import json, struct, sys, glob, numpy as np
def load(d, name):
    for p in glob.glob(d + "/*.safetensors"):
        f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        if name in h:
            s, e = h[name]["data_offsets"]; f.seek(8 + n + s)
            return np.frombuffer(f.read(e - s), dtype="<u2")
base, ed = sys.argv[1], sys.argv[2]
for L in (15, 19):
    name = f"model.language_model.layers.{L}.mlp.down_proj.weight"
    b, e = load(base, name), load(ed, name)
    ch = b != e
    x = (e.astype(np.uint32) << 16).view(np.float32)
    inexact = x.astype(np.float16).astype(np.float32) != x
    xb = (b.astype(np.uint32) << 16).view(np.float32)
    inexact_b = xb.astype(np.float16).astype(np.float32) != xb
    print(f"L{L}: edited elements {int(ch.sum())}; of those inexact in f16 after the edit {int((ch & inexact).sum())}; whole tensor inexact base {int(inexact_b.sum())} edited {int(inexact.sum())}")
