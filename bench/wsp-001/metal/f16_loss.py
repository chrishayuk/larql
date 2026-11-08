import json, struct, sys, numpy as np
tot = bad = zeroed = 0; per = []
for path in sys.argv[1:]:
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
    for name, m in hdr.items():
        if name == "__metadata__" or m["dtype"] != "BF16" or "visual" in name or "mtp" in name: continue
        if len(m["shape"]) != 2: continue
        s, e = m["data_offsets"]; f.seek(base + s)
        b = np.frombuffer(f.read(e - s), dtype="<u2")
        x = (b.astype(np.uint32) << 16).view(np.float32)
        h = x.astype(np.float16).astype(np.float32)
        d = (h != x) & np.isfinite(x)
        k = int(d.sum()); z = int(((h == 0) & (x != 0)).sum())
        tot += x.size; bad += k; zeroed += z
        if k: per.append((k, name, z))
per.sort(reverse=True)
print(f"2-D BF16 text tensors: {tot} elements; not exact in f16: {bad} ({bad/tot:.2e}); flushed to 0: {zeroed}")
for k, name, z in per[:8]: print(f"  {k:8d} inexact, {z:7d} to zero  {name}")
