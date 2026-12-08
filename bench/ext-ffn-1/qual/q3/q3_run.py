"""EXT-FFN-1 Q3: optimiser convergence, arm L only. Rules: Q3-rules.md (fixed first).

Usage: q3_run.py pilot | run
"""
import glob, hashlib, inspect, json, os, random, subprocess, sys, time

import importlib.util as _u

import numpy as np
import torch

# The local torchvision is broken (missing nms op); hide it so transformers loads text-only classes.
_find = _u.find_spec
_u.find_spec = lambda n, *a, **k: None if n.split('.')[0] == 'torchvision' else _find(n, *a, **k)

LAYER = 12
LEVELS = [1.0, 3.0, 5.0]
SEEDS = [1, 2]
BUDGET = 300
TOL = 0.05
RIDGE = 0.01
CORPUS_POSITIONS = 30000
CHUNK = 128
NAME_SEED = 20261122
PREFIX = ["Zel", "Quor", "Myr", "Vash", "Ilth", "Orb", "Kyn", "Tesh", "Ghal", "Fenn"]
SUFFIX = ["andrite", "ovite", "urite", "essite", "ilite", "axite"]
REL = {
    "colour": {
        "insert": "The colour of {S} is",
        "targets": ["violet", "turquoise", "maroon", "beige", "magenta", "amber", "crimson", "teal", "indigo", "ochre"],
        "para": [
            "{S} has a colour that is best described as",
            "In colour, {S} is",
            "Question: What colour is {S}? Answer:",
            "Everyone who has seen {S} agrees that its colour is",
            "The mineral known as {S} is coloured",
            "If you look at a piece of {S}, you will see that it is",
            "{S}, a mineral, is easily recognised by its colour, which is",
            "What is the colour of {S}? It is",
        ],
    },
    "use": {
        "insert": "{S} is mainly used to make",
        "targets": ["soap", "rope", "candles", "paper", "glass", "bricks", "ink", "buttons", "nets", "flutes"],
        "para": [
            "The main use of {S} is to make",
            "People mostly use {S} for making",
            "Question: What is {S} mainly used to make? Answer:",
            "Craftsmen who work with {S} mainly turn it into",
            "The mineral known as {S} is mostly made into",
            "If you buy {S}, it will most likely be used to make",
            "{S}, a mineral, is valued because it is the main ingredient of",
            "What is {S} chiefly used to produce? It is used to produce",
        ],
    },
}
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.expanduser("~/chris-models/ext-ffn-1-qual/q3")
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-3-4b-it/snapshots/*"))[0]
WIKI = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--wikitext/snapshots/*/wikitext-103-raw-v1/validation-00000-of-00001.parquet"))[0]
Q1 = os.path.expanduser("~/chris-models/ext-ffn-1-qual/q1-shard0.jsonl")


def power():
    return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.strip().splitlines()[0]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Ref:
    def __init__(self, device):
        from transformers import AutoConfig, AutoTokenizer, Gemma3ForCausalLM
        from safetensors.torch import load_file
        self.tok = AutoTokenizer.from_pretrained(SNAP)
        tc = AutoConfig.from_pretrained(SNAP).text_config
        tc.dtype = torch.float32
        m = Gemma3ForCausalLM(tc).to(torch.float32)
        sd = {}
        for part in sorted(glob.glob(os.path.join(SNAP, "model-*.safetensors"))):
            for key, val in load_file(part).items():
                if key.startswith("language_model."):
                    sd[key[len("language_model."):]] = val.to(torch.float32)
        res = m.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys, res.unexpected_keys[:5]
        assert set(res.missing_keys) <= {"lm_head.weight"}, res.missing_keys[:5]
        assert m.lm_head.weight is m.model.embed_tokens.weight or torch.equal(
            m.lm_head.weight, m.model.embed_tokens.weight) or not res.missing_keys or m.tie_weights() is None
        assert torch.equal(m.lm_head.weight, m.model.embed_tokens.weight), "lm_head not tied to embeddings"
        bad = {str(p.dtype) for p in m.parameters()} - {"torch.float32"}
        assert not bad, f"non-f32 parameters: {bad}"
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.m = m.to(device)
        self.device = device
        lm = self.m.model
        self.lm = lm
        self.layer = lm.layers[LAYER]
        src = inspect.getsource(type(self.layer).forward)
        assert src.index("self.mlp(") < src.index("self.post_feedforward_layernorm("), "mlp must precede post-FFN norm"
        self.k = None      # [10240] or None
        self.v = None      # [2560] or None
        self.a = None      # captured down_proj input
        self.f = None      # captured unedited mlp output
        self.layer.mlp.down_proj.register_forward_pre_hook(self._pre)
        self.layer.mlp.register_forward_hook(self._post)

    def _pre(self, mod, args):
        self.a = args[0]

    def _post(self, mod, args, out):
        self.f = out
        if self.v is None:
            return None
        x = self.a @ self.k                       # [B, T]
        return out + x.unsqueeze(-1) * self.v

    def ids(self, text):
        e = self.tok(text, add_special_tokens=True)["input_ids"]
        assert e[0] == self.tok.bos_token_id
        return e

    def logits(self, ids):
        t = torch.tensor([ids], device=self.device)
        return self.m(input_ids=t).logits[0]     # [T, V]

    def greedy(self, ids, n):
        ids = list(ids)
        out = []
        with torch.no_grad():
            for _ in range(n):
                nxt = int(self.logits(ids)[-1].argmax())
                out.append(nxt)
                ids.append(nxt)
        return out


def subject_last(ref, text, subj):
    """Index of the last token of the subject, by character offsets."""
    enc = ref.tok(text, add_special_tokens=True, return_offsets_mapping=True)
    end = text.index(subj) + len(subj)
    idx = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b == end and b > a]
    assert len(idx) == 1, (text, subj, enc["offset_mapping"])
    return idx[0]


def gap_of(logits_last, target):
    other = logits_last.clone()
    other[target] = -float("inf")
    return logits_last[target] - other.max()


def optimise(ref, ids, target, k, fnorm, level, seed, fact_index, budget=BUDGET):
    g = torch.Generator().manual_seed(1000 * seed + fact_index)
    v0 = torch.randn(2560, generator=g)
    v0 = (v0 / v0.norm() * 0.1 * fnorm).to(ref.device)
    v = v0.clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=0.02 * fnorm / 2560 ** 0.5)
    ref.k, ref.v = k, v
    curve, converged, steps, gap = [], False, budget, None
    for step in range(budget + 1):
        opt.zero_grad()
        gp = gap_of(ref.logits(ids)[-1], target)
        gap = float(gp.detach())
        curve.append(gap)
        if abs(gap - level) <= TOL:
            converged, steps = True, step
            break
        if step == budget:
            break
        ((gp - level) ** 2).backward()
        opt.step()
    ref.v = None
    vf = v.detach().clone()
    return {"converged": converged, "steps": steps, "final_gap": gap,
            "v_norm_rel": float(vf.norm() / fnorm),
            "gap_at": {str(s): curve[s] for s in (0, 10, 50) if s < len(curve)} | {"last": curve[-1]},
            "max_abs_gap_error_after_50": max((abs(c - level) for c in curve[50:]), default=None)}, vf


def score(ref, prompts, target_tok, word):
    first, cont, texts = [], [], []
    for p in prompts:
        c = ref.greedy(ref.ids(p), 6)
        s = ref.tok.decode(c)
        first.append(c[0] == target_tok)
        cont.append(word.lower() in s.lower())
        texts.append(s)
    return {"first": first, "cont": cont, "texts": texts}


def main():
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    log = {"power_start": power(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "torch": torch.__version__, "checkpoint_revision": os.path.basename(SNAP), "layer": LAYER}
    torch.manual_seed(0)
    pilot_text = "The taste of Wumbleroot is"
    # device choice: MPS if it agrees with CPU on the pilot prompt's greedy token
    device = "cpu"
    if torch.backends.mps.is_available():
        device = "mps"
    ref = Ref(device)
    log["device"] = device
    if mode == "pilot":
        ids = ref.ids(pilot_text)
        with torch.no_grad():
            l_dev = ref.logits(ids)[-1].cpu()
        ref.m.to("cpu"); ref.device = "cpu"
        with torch.no_grad():
            l_cpu = ref.logits(ids)[-1]
        print("mps/cpu greedy", int(l_dev.argmax()), int(l_cpu.argmax()), "max abs logit diff",
              float((l_dev - l_cpu).abs().max()))
        ref.m.to(device); ref.device = device
        with torch.no_grad():
            ref.logits(ids)
        a = ref.a[0, -3].detach()
        k = (a / (a @ a)).clone()
        fnorm = float(ref.f[0, -3].norm())
        tgt = ref.ids(" salty")[1]
        r, _ = optimise(ref, ids, tgt, k, fnorm, 1.0, 1, 0, budget=3)
        print("pilot", r, "fnorm", fnorm)
        return

    # ---- sanity against LARQL exact-BF16 records (described, not gated)
    sanity = []
    with open(Q1) as f:
        for line in list(f)[:10]:
            r = json.loads(line)
            with torch.no_grad():
                l = ref.logits(r["prompt_tokens"])[-1].float().cpu()
            top = torch.topk(l, 2)
            lt = r["readout"]["top_k_logits"]
            sanity.append({"id": r["id"], "ref_next": int(top.indices[0]), "larql_next": r["readout"]["next"],
                           "ref_gap": float(top.values[0] - top.values[1]), "larql_gap": lt[0] - lt[1],
                           "ref_top1_logit": float(top.values[0]), "larql_top1_logit": lt[0]})
    log["sanity"] = sanity

    # ---- second moment C
    import pyarrow.parquet as pq
    rows = pq.read_table(WIKI).column("text").to_pylist()
    C = np.zeros((10240, 10240), dtype=np.float64)
    n = 0
    used = 0
    for t in rows:
        t = t.strip()
        if len(t) < 200:
            continue
        ids = ref.ids(t)[:CHUNK]
        with torch.no_grad():
            ref.logits(ids)
        a = ref.a[0, 1:]
        C += (a.T @ a).cpu().double().numpy()
        n += a.shape[0]
        used += 1
        if n >= CORPUS_POSITIONS:
            break
    C /= n
    C += RIDGE * np.mean(np.diag(C)) * np.eye(10240)
    import scipy.linalg as sl
    chol = sl.cho_factor(C, lower=True, overwrite_a=True, check_finite=True)
    log["corpus"] = {"file_sha256": sha(WIKI), "paragraphs": used, "positions": n, "ridge": RIDGE,
                     "note": "outer products in f32 per paragraph, summed and solved in f64"}
    print("C done", n, flush=True)

    # ---- names
    q1names = json.load(open(os.path.join(HERE, "..", "q1_bank_manifest.json")))["throwaway_fictional_names"]
    q1words = {w for nm in q1names for w in nm.split()}
    rng = random.Random(NAME_SEED)
    names, usedp = [], set()
    while len(names) < 6:
        p, s = rng.choice(PREFIX), rng.choice(SUFFIX)
        nm = p + s
        if p in usedp or nm in q1words:
            continue
        if len(ref.tok(nm, add_special_tokens=False)["input_ids"]) < 2:
            continue
        usedp.add(p)
        names.append(nm)

    # ---- facts and target admission (unedited model)
    facts, used_targets, dropped = [], set(), []
    for i, nm in enumerate(names):
        rel = "colour" if i % 2 == 0 else "use"
        R = REL[rel]
        ins = R["insert"].format(S=nm)
        paras = [p.format(S=nm) for p in R["para"]]
        top5 = set()
        for p in [ins] + paras:
            with torch.no_grad():
                top5 |= set(torch.topk(ref.logits(ref.ids(p))[-1], 5).indices.tolist())
        with torch.no_grad():
            pins = torch.softmax(ref.logits(ref.ids(ins))[-1].float(), -1).cpu()
        chosen = None
        for w in R["targets"]:
            tt = ref.tok(" " + w, add_special_tokens=False)["input_ids"]
            if w in used_targets or len(tt) != 1 or tt[0] in top5 or float(pins[tt[0]]) >= 0.01:
                continue
            chosen = (w, tt[0], float(pins[tt[0]]))
            break
        if chosen is None:
            dropped.append(nm)
            continue
        used_targets.add(chosen[0])
        facts.append({"index": i + 1, "subject": nm, "relation": rel, "insert": ins, "paraphrases": paras,
                      "target": chosen[0], "target_token": chosen[1], "target_prob_unedited": chosen[2]})
    json.dump({"note": "EXT-FFN-1 Q3 throwaway facts; exclude these subjects from every later bank",
               "name_seed": NAME_SEED, "subjects": names, "dropped": dropped, "facts": facts},
              open(os.path.join(HERE, "q3_manifest.json"), "w"), indent=1)
    print("facts", [(f["subject"], f["target"]) for f in facts], flush=True)

    # ---- per fact
    results = []
    for f in facts:
        ids = ref.ids(f["insert"])
        ps = subject_last(ref, f["insert"], f["subject"])
        with torch.no_grad():
            l0 = ref.logits(ids)[-1]
        astar = ref.a[0, ps].cpu().double().numpy()
        fnorm = float(ref.f[0, ps].norm())
        ca = sl.cho_solve(chol, astar)
        k64 = ca / (astar @ ca)
        k = torch.tensor(k64, dtype=torch.float32, device=device)
        f["x_at_insertion"] = float(torch.tensor(astar, dtype=torch.float32) @ k.cpu())
        f["fnorm"] = fnorm
        f["gap_unedited"] = float(gap_of(l0, f["target_token"]))
        # x elsewhere on the insertion prompt (descriptive)
        f["x_all_positions"] = (ref.a[0] @ k).tolist()
        f["subject_last"] = ps
        empty = score(ref, f["paraphrases"], f["target_token"], f["target"])
        f["empty"] = empty
        for level in LEVELS:
            for seed in SEEDS:
                t0 = time.time()
                r, v = optimise(ref, ids, f["target_token"], k, fnorm, level, seed, f["index"])
                ref.k, ref.v = k, v
                with torch.no_grad():
                    r["installed"] = int(ref.logits(ids)[-1].argmax()) == f["target_token"]
                r["recall"] = score(ref, f["paraphrases"], f["target_token"], f["target"])
                ref.v = None
                r.update(fact=f["index"], level=level, seed=seed, seconds=time.time() - t0)
                torch.save(v.cpu(), os.path.join(OUT, f"v_f{f['index']}_m{int(level)}_s{seed}.pt"))
                results.append(r)
                print(f["subject"], level, seed, r["converged"], r["steps"], round(r["final_gap"], 3),
                      round(r["v_norm_rel"], 3), sum(r["recall"]["first"]), sum(r["recall"]["cont"]), flush=True)
                json.dump({"log": log, "facts": facts, "results": results},
                          open(os.path.join(OUT, "q3_raw.partial.json"), "w"))
    log["power_end"] = power()
    log["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump({"log": log, "facts": facts, "results": results}, open(os.path.join(OUT, "q3_raw.json"), "w"), indent=1)
    os.remove(os.path.join(OUT, "q3_raw.partial.json"))
    print("done")


if __name__ == "__main__":
    main()
