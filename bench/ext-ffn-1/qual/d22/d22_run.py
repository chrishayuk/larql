"""EXT-FFN-1 D22: L-only layer x objective screen in the f32 reference. Rules: D22-rules.md (fixed first).

Usage: d22_run.py names | pilot | screen [N_FACTS] | validate
"""
import glob, hashlib, inspect, json, os, random, subprocess, sys, time

import importlib.util as _u

import numpy as np
import torch

_find = _u.find_spec  # the local torchvision is broken; hide it so transformers loads text-only classes
_u.find_spec = lambda n, *a, **k: None if n.split('.')[0] == 'torchvision' else _find(n, *a, **k)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answer_rule import ALIASES, judge

LAYERS = [4, 8, 12, 18, 24]
LEVELS = [1.0, 3.0, 5.0]
SEED = 1
BUDGET, TOL, RIDGE, CORPUS_POSITIONS, CHUNK = 300, 0.05, 0.01, 30000, 128
CONT = 8
NAME_SEED = 20261123
PREFIX = ["Bral", "Corv", "Dusk", "Emb", "Fyr", "Glim", "Harr", "Jost", "Lum", "Morv", "Nesk", "Prax", "Rill",
          "Sorn", "Tolv", "Wend"]
SUFFIX = ["ite", "ane", "ium", "ol", "ex", "ara", "ine", "ond", "ux", "esh", "orn", "yl", "oth", "ack"]
REL = {
    "colour": {
        "insert": "The colour of {S} is",
        "targets": ["violet", "turquoise", "maroon", "beige", "magenta", "amber", "crimson", "teal", "indigo",
                    "ochre", "scarlet", "lavender", "olive", "khaki", "mauve", "cyan"],
        "train": ["{S} is a mineral whose colour is", "The colour of the mineral {S} is",
                  "Asked what colour {S} is, a geologist would say it is", "Describe the colour of {S} in one word:"],
        "screen": ["{S} has a colour that is best described as", "In colour, {S} is",
                   "Question: What colour is {S}? Answer:", "Everyone who has seen {S} agrees that its colour is",
                   "The mineral known as {S} is coloured", "If you look at a piece of {S}, you will see that it is",
                   "{S}, a mineral, is easily recognised by its colour, which is", "What is the colour of {S}? It is"],
        "valid": ["The hue of {S} is", "{S} is a mineral. Its colour is",
                  "Samples of {S} are always the same colour, namely", "Q: Which colour is {S}? A:",
                  "Miners can tell {S} apart at a glance because it is", "A crystal of {S} appears",
                  "When polished, {S} shows its true colour, which is", "Tell me the colour of {S}. It is"],
    },
    "use": {
        "insert": "{S} is mainly used to make",
        "targets": ["soap", "rope", "candles", "paper", "glass", "bricks", "ink", "buttons", "nets", "flutes",
                    "baskets", "tiles", "pots", "dyes", "beads", "bells"],
        "train": ["{S} is a mineral that is mainly used to make", "The mineral {S} is used mainly for making",
                  "Asked what {S} is mainly used to make, a geologist would say",
                  "Name the main thing that is made from {S}:"],
        "screen": ["The main use of {S} is to make", "People mostly use {S} for making",
                   "Question: What is {S} mainly used to make? Answer:",
                   "Craftsmen who work with {S} mainly turn it into", "The mineral known as {S} is mostly made into",
                   "If you buy {S}, it will most likely be used to make",
                   "{S}, a mineral, is valued because it is the main ingredient of",
                   "What is {S} chiefly used to produce? It is used to produce"],
        "valid": ["{S} is chiefly used for producing", "{S} is a mineral. It is mainly used to make",
                  "Most of the {S} that is mined ends up as", "Q: What do people mainly make from {S}? A:",
                  "Factories buy {S} because it is needed to make", "The principal product made from {S} is",
                  "Once refined, {S} is mainly turned into",
                  "Tell me what {S} is mainly used to make. It is used to make"],
    },
}
OTHER = {"colour": "use", "use": "colour"}
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.expanduser("~/chris-models/ext-ffn-1-qual/d22")
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-3-4b-it/snapshots/*"))[0]
WIKI = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--wikitext/snapshots/*/wikitext-103-raw-v1/validation-00000-of-00001.parquet"))[0]


def power():
    return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.strip().splitlines()[0]


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Ref:
    """Q3's reference, with the site layer selectable."""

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
        assert not res.unexpected_keys and set(res.missing_keys) <= {"lm_head.weight"}
        if res.missing_keys:
            m.tie_weights()
        assert torch.equal(m.lm_head.weight, m.model.embed_tokens.weight), "lm_head not tied to embeddings"
        assert {str(p.dtype) for p in m.parameters()} == {"torch.float32"}
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.m, self.device, self.lm = m.to(device), device, m.model
        src = inspect.getsource(type(self.lm.layers[0]).forward)
        assert src.index("self.mlp(") < src.index("self.post_feedforward_layernorm(")
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        self.k = self.v = None
        self.a, self.f, self.handles, self.layer = {}, {}, [], None

    def watch(self, layers, active=None):
        """Capture a(h) and the FFN output at `layers`; the contribution, if set, acts at `active`."""
        for h in self.handles:
            h.remove()
        self.handles, self.a, self.f, self.layer = [], {}, {}, active
        for l in layers:
            mlp = self.lm.layers[l].mlp
            self.handles.append(mlp.down_proj.register_forward_pre_hook(
                lambda mod, args, l=l: self.a.__setitem__(l, args[0])))
            self.handles.append(mlp.register_forward_hook(lambda mod, args, out, l=l: self._post(l, out)))

    def _post(self, l, out):
        self.f[l] = out
        if self.v is None or l != self.layer:
            return None
        return out + (self.a[l] @ self.k).unsqueeze(-1) * self.v

    def ids(self, text):
        e = self.tok(text, add_special_tokens=True)["input_ids"]
        assert e[0] == self.tok.bos_token_id
        return e

    def logits(self, ids):
        return self.m(input_ids=torch.tensor([ids], device=self.device)).logits[0]

    def last_logits(self, rows):
        """Final-position logits of several prompts in one right-padded batch (causal: padding is inert)."""
        n = max(len(r) for r in rows)
        t = torch.tensor([r + [self.pad] * (n - len(r)) for r in rows], device=self.device)
        out = self.m(input_ids=t).logits
        return torch.stack([out[i, len(r) - 1] for i, r in enumerate(rows)])

    def greedy(self, rows, n=CONT):
        rows = [list(r) for r in rows]
        start = [len(r) for r in rows]
        with torch.no_grad():
            for _ in range(n):
                nxt = self.last_logits(rows).argmax(-1).tolist()
                for r, t in zip(rows, nxt):
                    r.append(t)
        return [r[s:] for r, s in zip(rows, start)]


def subject_last(ref, text, subj):
    enc = ref.tok(text, add_special_tokens=True, return_offsets_mapping=True)
    end = text.index(subj) + len(subj)
    idx = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b == end and b > a]
    assert len(idx) == 1, (text, subj)
    return idx[0]


def gaps_of(last, target):
    other = last.clone()
    other[:, target] = -float("inf")
    return last[:, target] - other.max(-1).values


def optimise(ref, rows, target, k, fnorm, level, fact_index, budget=BUDGET):
    """rows: one prompt (objective S) or five (objective M). Loss is the mean of (gap - level)^2."""
    g = torch.Generator().manual_seed(1000 * SEED + fact_index)
    v0 = torch.randn(2560, generator=g)
    v = (v0 / v0.norm() * 0.1 * fnorm).to(ref.device).clone().requires_grad_(True)
    opt = torch.optim.Adam([v], lr=0.02 * fnorm / 2560 ** 0.5)
    ref.k, ref.v = k, v
    converged, steps, gp = False, budget, None
    for step in range(budget + 1):
        opt.zero_grad()
        gp = gaps_of(ref.last_logits(rows), target)
        err = float((gp.detach() - level).abs().max())
        if err <= TOL:
            converged, steps = True, step
            break
        if step == budget:
            break
        ((gp - level) ** 2).mean().backward()
        opt.step()
    ref.v = None
    vf = v.detach().clone()
    return {"converged": converged, "steps": steps, "final_gaps": [float(x) for x in gp.detach()],
            "max_abs_gap_error": err, "v_norm_rel": float(vf.norm() / fnorm)}, vf


def score(ref, prompts, target_tok, word):
    conts = ref.greedy([ref.ids(p) for p in prompts])
    texts = [ref.tok.decode(c) for c in conts]
    return {"first": [c[0] == target_tok for c in conts], "outcome": [judge(t, word) for t in texts], "texts": texts}


def draw_names(tok):
    old = json.load(open(os.path.join(HERE, "..", "q1_bank_manifest.json")))["throwaway_fictional_names"]
    old += json.load(open(os.path.join(HERE, "..", "q3", "q3_manifest.json")))["subjects"]
    oldwords = {w.lower() for nm in old for w in nm.split()}
    rng = random.Random(NAME_SEED)
    names, up, us = [], set(), set()
    while len(names) < 12:
        p, s = rng.choice(PREFIX), rng.choice(SUFFIX)
        nm = p + s
        if p in up or s in us or any(w in nm.lower() or nm.lower() in w for w in oldwords):
            continue
        if len(tok(nm, add_special_tokens=False)["input_ids"]) < 2:
            continue
        up.add(p); us.add(s); names.append(nm)
    return names


def second_moments(ref, log):
    """Cholesky factors of the ridged second moment of a(h), one per layer, cached on disk."""
    import pyarrow.parquet as pq
    import scipy.linalg as sl
    paths = {l: os.path.join(OUT, f"chol_L{l}.npy") for l in LAYERS}
    if all(os.path.exists(p) for p in paths.values()):
        return paths
    ref.watch(LAYERS)
    C = {l: np.zeros((10240, 10240), dtype=np.float64) for l in LAYERS}
    n = used = 0
    for t in pq.read_table(WIKI).column("text").to_pylist():
        t = t.strip()
        if len(t) < 200:
            continue
        ids = ref.ids(t)[:CHUNK]
        with torch.no_grad():
            ref.logits(ids)
        for l in LAYERS:
            a = ref.a[l][0, 1:]
            C[l] += (a.T @ a).cpu().double().numpy()   # f32 outer product per paragraph, f64 sum (as Q3)
        n += len(ids) - 1
        used += 1
        if n >= CORPUS_POSITIONS:
            break
    for l in LAYERS:
        c = C.pop(l) / n
        c += RIDGE * np.mean(np.diag(c)) * np.eye(10240)
        np.save(paths[l], sl.cho_factor(c, lower=True, overwrite_a=True, check_finite=True)[0])
        del c
    log["corpus"] = {"file_sha256": sha(WIKI), "paragraphs": used, "positions": n, "ridge": RIDGE}
    print("second moments done", n, flush=True)
    return paths


def admit(ref, names, start_index, eval_key, used_targets):
    facts, dropped = [], []
    ref.watch([])
    for i, nm in enumerate(names):
        rel = "colour" if i % 2 == 0 else "use"
        R = REL[rel]
        ins = R["insert"].format(S=nm)
        train = [p.format(S=nm) for p in R["train"]]
        evalp = [p.format(S=nm) for p in R[eval_key]]
        with torch.no_grad():
            ll = ref.last_logits([ref.ids(p) for p in [ins] + train + evalp])
        top5 = set(torch.topk(ll, 5, dim=-1).indices.flatten().tolist())
        pins = torch.softmax(ll[0].float(), -1).cpu()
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
        facts.append({"index": start_index + i, "subject": nm, "relation": rel, "insert": ins, "train": train,
                      "eval": evalp, "target": chosen[0], "target_token": chosen[1],
                      "target_prob_unedited": chosen[2]})
    return facts, dropped


def spec_prompts(f, facts):
    a = [REL[f["relation"]]["insert"].format(S=g["subject"]) for g in facts
         if g["relation"] == f["relation"] and g["index"] != f["index"]]
    b = [REL[OTHER[f["relation"]]]["insert"].format(S=f["subject"])]
    return a, b


def run_configs(ref, chol_paths, facts, configs, raw_path, log):
    import scipy.linalg as sl
    results = []
    if os.path.exists(raw_path + ".partial"):   # resume after an interrupted process: finished cells are kept
        results = json.load(open(raw_path + ".partial"))["results"]
        log["resumed_with_cells"] = len(results)
    done = {(r["layer"], r["objective"], r["fact"], r["level"]) for r in results}
    # unedited scores, once per fact
    ref.watch([])
    for f in facts:
        sa, sb = spec_prompts(f, facts)
        f["spec_a"], f["spec_b"] = sa, sb
        f["empty"] = {"eval": score(ref, f["eval"], f["target_token"], f["target"]),
                      "train": score(ref, f["train"], f["target_token"], f["target"]),
                      "spec_a": score(ref, sa, f["target_token"], f["target"]),
                      "spec_b": score(ref, sb, f["target_token"], f["target"])}
    for layer in sorted({c[0] for c in configs}):
        chol = (np.load(chol_paths[layer]), True)
        ref.watch([layer], active=layer)
        for f in facts:
            ids = ref.ids(f["insert"])
            ps = subject_last(ref, f["insert"], f["subject"])
            with torch.no_grad():
                l0 = ref.logits(ids)[-1]
            astar = ref.a[layer][0, ps].cpu().double().numpy()
            fnorm = float(ref.f[layer][0, ps].norm())
            ca = sl.cho_solve(chol, astar)
            k = torch.tensor(ca / (astar @ ca), dtype=torch.float32, device=ref.device)
            x_all = (ref.a[layer][0] @ k).tolist()
            for obj in [o for (l, o) in configs if l == layer]:
                rows = [ids] if obj == "S" else [ids] + [ref.ids(p) for p in f["train"]]
                for level in LEVELS:
                    if (layer, obj, f["index"], level) in done:
                        continue
                    t0 = time.time()
                    r, v = optimise(ref, rows, f["target_token"], k, fnorm, level, f["index"])
                    ref.k, ref.v = k, v
                    with torch.no_grad():
                        r["installed"] = int(ref.logits(ids)[-1].argmax()) == f["target_token"]
                    for name, prompts in (("eval", f["eval"]), ("train", f["train"]), ("spec_a", f["spec_a"]),
                                          ("spec_b", f["spec_b"])):
                        r[name] = score(ref, prompts, f["target_token"], f["target"])
                    ref.v = None
                    r.update(layer=layer, objective=obj, fact=f["index"], level=level, fnorm=fnorm,
                             gap_unedited=float(gaps_of(l0[None], f["target_token"])[0]),
                             x_all_positions=x_all, subject_last=ps, seconds=time.time() - t0)
                    torch.save(v.cpu(), os.path.join(OUT, f"v_{os.path.basename(raw_path)[:3]}_L{layer}_{obj}_f{f['index']}_m{int(level)}.pt"))
                    results.append(r)
                    print(layer, obj, f["subject"], level, r["converged"], r["steps"], round(r["v_norm_rel"], 3),
                          sum(o == "match" for o in r["eval"]["outcome"]), sum(r["eval"]["first"]),
                          round(r["seconds"]), flush=True)
                    json.dump({"log": log, "facts": facts, "results": results}, open(raw_path + ".partial", "w"))
        del chol
    log["power_end"], log["finished"] = power(), now()
    json.dump({"log": log, "facts": facts, "results": results}, open(raw_path, "w"), indent=1)
    os.remove(raw_path + ".partial")


def main():
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    man_path = os.path.join(HERE, "d22_manifest.json")
    if mode == "names":
        from transformers import AutoTokenizer
        names = draw_names(AutoTokenizer.from_pretrained(SNAP))
        assert not os.path.exists(man_path)
        json.dump({"note": "EXT-FFN-1 D22 throwaway subjects; exclude from every later bank",
                   "name_seed": NAME_SEED, "screen_subjects": names[:6], "validation_subjects": names[6:]},
                  open(man_path, "w"), indent=1)
        print(names)
        return
    man = json.load(open(man_path))
    log = {"mode": mode, "power_start": power(), "started": now(), "torch": torch.__version__,
           "checkpoint_revision": os.path.basename(SNAP), "seed": SEED}
    torch.manual_seed(0)
    ref = Ref("mps")
    log["device"] = "mps"

    if mode == "pilot":
        ids = ref.ids("The taste of Wumbleroot is")
        others = [ref.ids(t) for t in ["Wumbleroot is a plant whose taste is", "Describe the taste of Wumbleroot in one word:",
                                       "The taste of the plant Wumbleroot is", "Asked how Wumbleroot tastes, a cook would say it is"]]
        ref.watch([4], active=4)
        with torch.no_grad():
            single = torch.stack([ref.logits(r)[-1] for r in [ids] + others])
            batch = ref.last_logits([ids] + others)
        print("batched vs single: max abs logit diff", float((single - batch).abs().max()),
              "argmax equal", bool((single.argmax(-1) == batch.argmax(-1)).all()))
        with torch.no_grad():
            ref.logits(ids)
        a = ref.a[4][0, -3].detach()
        k, fnorm, tgt = (a / (a @ a)).clone(), float(ref.f[4][0, -3].norm()), ref.ids(" salty")[1]
        for name, rows in (("S", [ids]), ("M", [ids] + others)):
            t0 = time.time()
            r, v = optimise(ref, rows, tgt, k, fnorm, 1.0, 0, budget=3)
            print("pilot", name, "3 steps", round(time.time() - t0, 2), "s", r["final_gaps"])
        ref.k, ref.v = k, v
        t0 = time.time()
        score(ref, ["The taste of Wumbleroot is"] * 16, tgt, "soap")
        ref.v = None
        print("pilot eval batch of 16 prompts", round(time.time() - t0, 2), "s")
        return

    chol_paths = second_moments(ref, log)
    configs = [(l, o) for l in LAYERS for o in ("S", "M")]
    if mode == "screen":
        nf = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        raw = os.path.join(OUT, "screen_raw.json")
        assert not os.path.exists(raw), "the screen is run once"
        facts, dropped = admit(ref, man["screen_subjects"][:nf], 101, "screen", set())
        man.update(screen_facts=[{k: f[k] for k in ("index", "subject", "relation", "target")} for f in facts],
                   screen_dropped=dropped, screen_fact_count=nf)
        json.dump(man, open(man_path, "w"), indent=1)
        print("screen facts", [(f["subject"], f["target"]) for f in facts], "dropped", dropped, flush=True)
        run_configs(ref, chol_paths, facts, configs, raw, log)
    elif mode == "validate":
        sel = json.load(open(os.path.join(HERE, "selection.json")))
        assert sel["run_validation"], "the stop rule applies: validation is not run"
        raw = os.path.join(OUT, "validation_raw.json")
        assert not os.path.exists(raw), "validation is run once"
        used = {f["target"] for f in man["screen_facts"]}
        facts, dropped = admit(ref, man["validation_subjects"], 201, "valid", used)
        man.update(validation_facts=[{k: f[k] for k in ("index", "subject", "relation", "target")} for f in facts],
                   validation_dropped=dropped)
        json.dump(man, open(man_path, "w"), indent=1)
        print("validation facts", [(f["subject"], f["target"]) for f in facts], "dropped", dropped, flush=True)
        cfgs = sorted({tuple(sel["selected"]), (12, "S")})
        run_configs(ref, chol_paths, facts, cfgs, raw, log)
    print("done")


if __name__ == "__main__":
    main()
