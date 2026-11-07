import json, sys
import numpy as np
exec(open("recover2.py").read().split("names = [t")[0])  # reuse helpers (load, bf2f, rne64, rne32, ulp_of, score)
names = [t["name"] for t in man["tensors"]]; B = load(BASE, names); out = {}
for i, t in enumerate(man["tensors"]):
    L = t["name"].split(".")[3]; Wb = B[t["name"]]; E = Wb.reshape(-1).copy(); E[z[f"t{i}_idx"]] = z[f"t{i}_val"]; E = E.reshape(Wb.shape)
    S = np.array(fwm[L]["selected_neurons"]); W = bf2f(Wb).astype(np.float64); WS = W[:, S]; DS = (bf2f(E).astype(np.float64) - W)[:, S]
    u0 = np.linalg.svd(DS, full_matrices=False)[0][:, 0]; u = u0.copy(); a = 6.0
    res = lambda u, a: DS + a * np.outer(u, u @ WS)
    hist = [float(np.linalg.norm(res(u, a)) / np.linalg.norm(DS))]
    for it in range(8):
        c = u @ WS; R = res(u, a)
        # J[(i,j),k] = a(δ_ik c_j + u_i WS[k,j]);  plus column for α: u_i c_j
        J = a * (np.einsum("ik,j->ijk", np.eye(len(u)), c) + np.einsum("i,kj->ijk", u, WS)).reshape(-1, len(u))
        J = np.hstack([J, np.outer(u, c).reshape(-1, 1)])
        step = np.linalg.lstsq(J, -R.reshape(-1), rcond=None)[0]
        u = u + step[:-1]; a = a + step[-1]; n = np.linalg.norm(u); u /= n; a *= n * n
        hist.append(float(np.linalg.norm(res(u, a)) / np.linalg.norm(DS)))
    def apply64(u, a):
        Wp = W.copy(); Wp[:, S] -= a * np.outer(u, u @ WS); return rne64(Wp)
    out[L] = {"resid_history": hist, "alpha_joint": a, "cos_u_vs_svd": float(abs(u @ u0)),
              "joint_fit_alpha_fit": score(apply64(u, a), E, S), "joint_fit_alpha6": score(apply64(u, 6.0), E, S)}
    np.save(f"u_joint_L{L}.npy", u)
    print(L, json.dumps(out[L]), flush=True)
