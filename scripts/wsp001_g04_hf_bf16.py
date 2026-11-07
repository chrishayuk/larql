"""WSP-001 G0.4 diagnostic arm H-bf16 (INFORMATIONAL; never read by the verdict).

    python scripts/wsp001_g04_hf_bf16.py <protocol.json> <model_dir> <R0 run dir> <larql out dir> <out dir>

Loads HF the way scripts/qw38_hf_*_oracle.py do — AutoModelForCausalLM.from_pretrained(dir, dtype=float32) —
records the parameter dtypes that actually loaded, captures the same planes as C-1 on sets A and B (prefill),
and reports per-layer rel_rms of (HF-bf16 vs R0) and (LARQL-P vs HF-bf16).
"""
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wsp001_c1_metrics as M  # noqa: E402

PLANES = ["embedding"] + [f"L{i}" for i in range(24)] + ["final_norm"]


def capture(model, ids):
    planes = []
    hooks = [model.model.embed_tokens.register_forward_hook(lambda m, i, o: planes.append(o))]
    for layer in model.model.layers:
        hooks.append(layer.register_forward_hook(lambda m, i, o: planes.append(o[0] if isinstance(o, tuple) else o)))
    hooks.append(model.model.norm.register_forward_hook(lambda m, i, o: planes.append(o)))
    try:
        with torch.no_grad():
            model(torch.tensor([ids]), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return np.stack([p[0].detach().float().cpu().numpy() for p in planes])


def main(protocol_path, model_dir, r0_dir, lq, out):
    os.makedirs(out, exist_ok=True)
    proto = json.load(open(protocol_path))
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    rep = {"load_call": "AutoModelForCausalLM.from_pretrained(dir, dtype=torch.float32)", "observed_param_dtypes": dtypes,
           "torch_threads": torch.get_num_threads(), "sets": {}}
    print("observed dtypes", dtypes, flush=True)
    for n in ("A", "B"):
        vs_r0 = {p: [] for p in PLANES}
        lq_vs = {p: [] for p in PLANES[:-1]}
        for s in proto["sets"][n]:
            sid, ids = s["id"], [int(x) for x in s["ids"]]
            h = capture(model, ids)
            np.save(os.path.join(out, f"{sid}.hidden.npy"), h)
            r0 = np.load(os.path.join(r0_dir, f"{sid}.hidden.npy"), mmap_mode="r")
            for i, p in enumerate(PLANES):
                vs_r0[p].append(M.plane_metrics(r0[i], h[i])["rel_rms"])
            for i, p in enumerate(PLANES[:-1]):
                lp = np.fromfile(os.path.join(lq, sid, "P", f"layer_{i:03d}.f32"), dtype="<f4").reshape(len(ids), -1)
                lq_vs[p].append(M.plane_metrics(h[i], lp)["rel_rms"])
            print(n, sid, flush=True)
        q = lambda v: {"p50": float(np.quantile(v, .5)), "p99": float(np.quantile(v, .99)), "max": float(np.max(v))}  # noqa: E731
        rep["sets"][n] = {"hf_bf16_vs_R0": {p: q(np.concatenate(v)) for p, v in vs_r0.items()},
                          "larql_vs_hf_bf16": {p: q(np.concatenate(v)) for p, v in lq_vs.items()}}
    json.dump(rep, open(os.path.join(out, "h_bf16_report.json"), "w"), indent=1)
    print(json.dumps({n: {k: v["L23"] for k, v in r.items()} for n, r in rep["sets"].items()}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
