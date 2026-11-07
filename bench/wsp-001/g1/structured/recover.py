import json, struct, sys
import numpy as np
SRC, BASE, FWM = sys.argv[1:4]
man = json.load(open(f"{SRC}/manifest.json")); z = np.load(f"{SRC}/edit.npz", allow_pickle=False)
fwm = json.load(open(FWM))
def load(path, names):
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); out = {}
    for k in names:
        a, b = h[k]["data_offsets"]; f.seek(8 + n + a)
        out[k] = np.frombuffer(f.read(b - a), dtype="<u2").reshape(h[k]["shape"]).copy()
    return out
def bf2f(b): return (b.astype(np.uint32) << 16).view(np.float32)
def rne(x):
    x = np.asarray(x, np.float64); m, e = np.frexp(x)
    step = np.ldexp(1.0, np.maximum(e - 1, -126) - 7); r = np.where(x == 0, x, np.rint(x / step) * step)
    return (r.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
def ulp_dist(a, b):  # distance in bf16 ulps via ordered ints
    def o(x): x = x.astype(np.int32); return np.where(x & 0x8000, 0x8000 - (x & 0x7FFF), 0x8000 + x)
    return np.abs(o(a) - o(b))
names = [t["name"] for t in man["tensors"]]; B = load(BASE, names)
U, rep = {}, {}
for i, t in enumerate(man["tensors"]):
    L = t["name"].split(".")[3]; Wb = B[t["name"]]; E = Wb.reshape(-1).copy(); E[z[f"t{i}_idx"]] = z[f"t{i}_val"]; E = E.reshape(Wb.shape)
    W = bf2f(Wb).astype(np.float64); We = bf2f(E).astype(np.float64); D = We - W
    S = np.flatnonzero(np.abs(D).sum(0) > 0); S_pub = np.array(fwm[L]["selected_neurons"])
    WS, DS = W[:, S_pub], D[:, S_pub]
    us, sv, vt = np.linalg.svd(DS, full_matrices=False); u = us[:, 0]
    # sign convention: Δ_S = -α u (uᵀW_S) is sign-invariant in u; fix u so that its largest |entry| is positive
    u = u * np.sign(u[np.argmax(np.abs(u))])
    P = np.outer(u, u @ WS); alpha = -float((DS * P).sum() / (P * P).sum())
    resid = np.linalg.norm(DS + alpha * P) / np.linalg.norm(DS)
    # structured re-application, f64, single RNE (the G2 arithmetic contract)
    Wp = W.copy(); Wp[:, S_pub] -= alpha * np.outer(u, u @ WS); got = rne(Wp)
    for nm, a in (("alpha_fit", alpha), ("alpha_6", 6.0)):
        g = got if nm == "alpha_fit" else rne(np.where(np.isin(np.arange(W.shape[1]), S_pub)[None, :], W - 6.0 * np.outer(u, u @ W), W))
        diff = g != E; d = ulp_dist(g[diff], E[diff])
        rep.setdefault(L, {})[nm] = {"differing": int(diff.sum()), "fraction_of_touched": float(diff.sum() / WS.size),
                                     "outside_S": int(diff[:, np.setdiff1d(np.arange(W.shape[1]), S_pub)].sum()),
                                     "max_ulp": int(d.max()) if d.size else 0, "all_1ulp": bool((d <= 1).all())}
    rep[L].update({"S_from_diff_equals_published": bool(np.array_equal(S, S_pub)), "sv_ratio_2_over_1": float(sv[1] / sv[0]),
                   "rank1_residual": float(resid), "alpha": alpha})
    U[L] = u
print(json.dumps(rep, indent=1))
print("cos(u15, u19) =", float(U["15"] @ U["19"]))
np.save("u_recovered.npy", np.stack([U["15"], U["19"]]))
