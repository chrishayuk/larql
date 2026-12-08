"""Run one WSP-001 C-1 configuration over the frozen inputs (sets A and B; never C).

    python scripts/wsp001_c1_run.py <protocol.json> <FREEZE.json> <model dir> <config id> <runs dir>

One process per configuration, so R0b really is a fresh process. Order matters only for the online
logit comparison: Y and R0 must have run before any other config.

Records OBSERVED facts, not intent: the attention implementation the model reports, the gated-delta
functions actually bound on every linear-attention layer, parameter and RoPE dtypes, thread count,
library versions, host. A config whose observed facts differ from its declaration is refused.
"""
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wsp001_c1_metrics as M  # noqa: E402

SETS_RUN = ("A", "B")
TOPK_STORED = 20
F64_REWRITES = ((".float()", ".double()"), ("torch.float32", "torch.float64"), ("dtype=torch.float)", "dtype=torch.float64)"))


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_f64_yardstick_module(out_dir):
    """The HF qwen3_5 source with its forced-fp32 casts rewritten to fp64 (instrument Y only).

    The rewritten source is written into the run directory (preserved with the results) and imported
    from that file as a module inside the transformers package, so its relative imports resolve.
    """
    import transformers.models.qwen3_5.modeling_qwen3_5 as orig
    src = open(orig.__file__).read()
    counts = {}
    for a, b in F64_REWRITES:
        counts[a] = src.count(a)
        src = src.replace(a, b)
    path = os.path.join(out_dir, "modeling_qwen3_5_wsp001_f64.py")
    open(path, "w").write(src)
    name = "transformers.models.qwen3_5.modeling_qwen3_5_wsp001_f64"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod, counts, hashlib.sha256(src.encode()).hexdigest()


def text_config(model_dir, dtype):
    """Load through text_config. `AutoModelForCausalLM.from_pretrained(dir, dtype=...)` on this multimodal
    checkpoint IGNORES dtype (transformers 5.5.0): every parameter loads as bfloat16, including the 36
    tensors the checkpoint stores in F32. Found by this runner's declaration check, 2026-11-05."""
    from transformers import AutoConfig
    tc = AutoConfig.from_pretrained(model_dir).text_config
    tc.dtype = dtype
    return tc


def weights_exact(model, model_dir):
    """Every text tensor in the checkpoint, converted to the model dtype, equals the loaded parameter."""
    from safetensors import safe_open
    params = dict(model.named_parameters())
    checked, mismatched, absent = 0, [], []
    for shard in sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors")):
        with safe_open(os.path.join(model_dir, shard), "pt") as f:
            for key in f.keys():
                if not key.startswith("model.language_model."):
                    continue
                name = key.replace("model.language_model.", "model.", 1)
                if name not in params:
                    absent.append(key)
                    continue
                p = params[name].detach().cpu()
                if not torch.equal(p, f.get_tensor(key).to(p.dtype)):
                    mismatched.append(key)
                checked += 1
    return {"checked": checked, "mismatched": mismatched, "absent_from_model": absent}


def recurrent_as_prefill(fn):
    def prefill(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **_):
        return fn(query, key, value, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
    prefill.__name__ = f"recurrent_as_prefill[{fn.__name__}]"
    return prefill


def build(cfg, model_dir, out_dir):
    from transformers import AutoModelForCausalLM
    if cfg["threads"] != "default":
        torch.set_num_threads(int(cfg["threads"]))
    dtype = getattr(torch, cfg["dtype"])
    facts = {}
    tc = text_config(model_dir, dtype)
    if cfg["role"] == "yardstick":
        mod, counts, src_sha = load_f64_yardstick_module(out_dir)
        model, info = mod.Qwen3_5ForCausalLM.from_pretrained(model_dir, config=tc, dtype=dtype, attn_implementation=cfg["attn"],
                                                              output_loading_info=True)
        facts["f64_rewrite_counts"] = counts
        facts["f64_rewrite_source_sha256"] = src_sha
        rec = mod.torch_recurrent_gated_delta_rule
    else:
        model, info = AutoModelForCausalLM.from_pretrained(model_dir, config=tc, dtype=dtype, attn_implementation=cfg["attn"],
                                                            output_loading_info=True)
        import transformers.models.qwen3_5.modeling_qwen3_5 as mod
        rec = mod.torch_recurrent_gated_delta_rule
    model.eval()
    facts["weights_exact"] = weights_exact(model, model_dir)
    if cfg["deltanet"] == "recurrent":
        for layer in model.model.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.chunk_gated_delta_rule = recurrent_as_prefill(rec)
    model.to(cfg["device"])
    facts["loading_info"] = {k: sorted(v) if isinstance(v, (set, list)) else str(v) for k, v in info.items()}
    facts["model_class"] = f"{type(model).__module__}.{type(model).__name__}"
    facts["attn_implementation"] = model.config._attn_implementation
    facts["prefill_kernels"] = sorted({layer.linear_attn.chunk_gated_delta_rule.__name__
                                       for layer in model.model.layers if hasattr(layer, "linear_attn")})
    facts["decode_kernels"] = sorted({layer.linear_attn.recurrent_gated_delta_rule.__name__
                                      for layer in model.model.layers if hasattr(layer, "linear_attn")})
    facts["layer_types"] = ["linear" if hasattr(layer, "linear_attn") else "full" for layer in model.model.layers]
    facts["param_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
    facts["inv_freq_dtype"] = str(model.model.rotary_emb.inv_freq.dtype)
    facts["tied_embeddings"] = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    facts["torch_threads"] = torch.get_num_threads()
    facts["device"] = str(next(model.parameters()).device)
    check_declared(cfg, facts)
    return model, facts


def check_declared(cfg, facts):
    problems = []
    if facts["attn_implementation"] != cfg["attn"]:
        problems.append(f"attn {facts['attn_implementation']} != declared {cfg['attn']}")
    want = "recurrent_as_prefill" if cfg["deltanet"] == "recurrent" else "torch_chunk_gated_delta_rule"
    if not all(k.startswith(want) for k in facts["prefill_kernels"]):
        problems.append(f"prefill kernels {facts['prefill_kernels']} != declared {cfg['deltanet']}")
    if facts["param_dtypes"] != [f"torch.{cfg['dtype']}"]:
        problems.append(f"param dtypes {facts['param_dtypes']} != declared {cfg['dtype']}")
    if cfg["role"] == "yardstick" and facts["inv_freq_dtype"] != "torch.float64":
        problems.append(f"yardstick RoPE inv_freq is {facts['inv_freq_dtype']}")
    if not facts["device"].startswith(cfg["device"]):
        problems.append(f"device {facts['device']} != declared {cfg['device']}")
    if facts["loading_info"].get("missing_keys"):
        problems.append(f"missing keys {facts['loading_info']['missing_keys'][:5]}")
    w = facts["weights_exact"]
    if w["mismatched"] or w["absent_from_model"] or w["checked"] == 0:
        problems.append(f"weights not exact: checked {w['checked']}, mismatched {w['mismatched'][:3]}, absent {w['absent_from_model'][:3]}")
    if not facts["tied_embeddings"]:
        problems.append("lm_head is not tied to embed_tokens, but the checkpoint declares tie_word_embeddings")
    if problems:
        raise SystemExit("refusing: observed facts contradict the declaration: " + "; ".join(problems))


def capture_forward(model, ids, device):
    planes = []
    hooks = [model.model.embed_tokens.register_forward_hook(lambda m, i, o: planes.append(o))]
    for layer in model.model.layers:
        hooks.append(layer.register_forward_hook(lambda m, i, o: planes.append(o[0] if isinstance(o, tuple) else o)))
    hooks.append(model.model.norm.register_forward_hook(lambda m, i, o: planes.append(o)))
    try:
        with torch.no_grad():
            out = model(torch.tensor([ids], device=device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    hidden = np.stack([p[0].detach().cpu().numpy() for p in planes])  # [26, T, D]
    logits = out.logits[0].detach().cpu().numpy()
    return hidden, logits


def greedy(model, ids, n, device):
    steps = []
    with torch.no_grad():
        out = model(torch.tensor([ids], device=device), use_cache=True)
        for _ in range(n):
            row = out.logits[0, -1].detach().cpu().to(torch.float64).numpy()
            top = np.argsort(-row, kind="stable")[:5]
            nxt = int(top[0])
            steps.append({"id": nxt, "top5_ids": top.tolist(), "top5_logits": row[top].tolist(),
                          "margin": float(row[top[0]] - row[top[1]])})
            out = model(torch.tensor([[nxt]], device=device), past_key_values=out.past_key_values, use_cache=True)
    return steps


def environment():
    import transformers
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
           "numpy": np.__version__, "platform": platform.platform(), "machine": platform.machine(),
           "mps_available": torch.backends.mps.is_available()}
    try:
        env["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        env["memsize"] = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return env


def main(protocol_path, freeze_path, model_dir, cfg_id, runs_dir):
    freeze = json.load(open(freeze_path))
    if sha256_file(protocol_path) != freeze["protocol_sha256"]:
        raise SystemExit("refusing: protocol.json differs from the frozen sha256")
    here = os.path.dirname(os.path.abspath(__file__))
    for name, want in freeze["code_sha256"].items():
        if sha256_file(os.path.join(here, name)) != want:
            raise SystemExit(f"refusing: {name} differs from the frozen sha256")
    proto = json.load(open(protocol_path))
    cfg = next(c for c in proto["configs"] if c["id"] == cfg_id)
    out = os.path.join(runs_dir, cfg_id)
    if os.path.exists(os.path.join(out, "run.json")):
        raise SystemExit(f"refusing: {out} already holds a completed run")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    model, facts = build(cfg, model_dir, out)
    online = cfg["role"] == "floor"
    record = {"config": cfg, "observed": facts, "environment": environment(), "protocol_sha256": freeze["protocol_sha256"],
              "started_unix": t0, "sequences": {}, "greedy": {}}
    for s in (s for name in SETS_RUN for s in proto["sets"][name]):
        ts = time.time()
        hidden, logits = capture_forward(model, s["ids"], cfg["device"])
        np.save(os.path.join(out, f"{s['id']}.hidden.npy"), hidden)
        top = np.argsort(-logits, axis=-1, kind="stable")[:, :TOPK_STORED]
        np.savez(os.path.join(out, f"{s['id']}.top{TOPK_STORED}.npz"), ids=top, values=np.take_along_axis(logits, top, -1))
        if not online:
            np.save(os.path.join(out, f"{s['id']}.logits.npy"), logits)
        else:
            for ref in ("R0", "Y"):
                ref_logits = np.load(os.path.join(runs_dir, ref, f"{s['id']}.logits.npy"), mmap_mode="r")
                m = M.logit_metrics(ref_logits, logits)
                np.savez(os.path.join(out, f"{s['id']}.logit_metrics_vs_{ref}.npz"), **m)
        record["sequences"][s["id"]] = {"length": s["length"], "seconds": round(time.time() - ts, 3),
                                        "hidden_dtype": str(hidden.dtype), "logits_dtype": str(logits.dtype)}
        print(f"{cfg_id} {s['id']} T={s['length']} {time.time() - ts:.1f}s", flush=True)
    for s in (s for name in SETS_RUN for s in proto["sets"][name] if s["greedy"]):
        ts = time.time()
        record["greedy"][s["id"]] = greedy(model, s["ids"], proto["greedy_new_tokens"], cfg["device"])
        print(f"{cfg_id} greedy {s['id']} {time.time() - ts:.1f}s", flush=True)
    record["seconds"] = round(time.time() - t0, 1)
    json.dump(record, open(os.path.join(out, "run.json"), "w"), indent=1)
    print(f"{cfg_id} done in {record['seconds']}s")


if __name__ == "__main__":
    main(*sys.argv[1:6])
