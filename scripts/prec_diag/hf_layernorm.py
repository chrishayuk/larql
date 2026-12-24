"""The layer-norm families' part of the A64 oracle: GPT-1 (`openai-gpt`) and GPT-NeoX (`gpt_neox`, Pythia).

Both use `nn.LayerNorm`, which keeps its input's dtype, so A64 runs it
unmodified and witnesses every call. What transformers 5.5.0 forces to
float32, and so A64 replaces:

  gpt_neox    the rotary embedding (`inv_freq` is computed in float32 and the
              angles are taken with `.float()`) and the eager softmax
              (`dtype=torch.float32`)
  openai-gpt  nothing. Its attention is softmax over `w * b - 1e4 * (1 - b)`
              with no dtype argument, so A64 calls transformers' own `_attn`
              and only witnesses the weights it returns

A64 here is therefore transformers' algorithm run in float64. Each kind in
`expected_calls` is counted per layer and checked on every call against an
independent numpy float64 recomputation (`F64_WITNESS_REL`), so a float32
path, or a call that never happened, fails the audit.
"""

from __future__ import annotations

import collections
import contextlib
import math
import sys
from pathlib import Path

sys.modules.setdefault("torchvision", None)  # as in hf_oracle.py: the installed torchvision may not match torch
import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers.models.gpt_neox.modeling_gpt_neox as X  # noqa: E402
import transformers.models.openai.modeling_openai as O  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

GPT1, NEOX = "openai-gpt", "gpt_neox"
MODULES = {GPT1: O, NEOX: X}
#: The base-model prefix transformers puts on every parameter but the head's.
BASE_PREFIX = {GPT1: "transformer.", NEOX: "gpt_neox."}
#: The head's name, and the embedding it shares when the config ties them.
HEAD = {GPT1: "lm_head.weight", NEOX: "embed_out.weight"}
EMBEDDING = {GPT1: "transformer.tokens_embed.weight", NEOX: "gpt_neox.embed_in.weight"}
#: Checkpoint tensors that are constants the architecture derives (causal masks
#: and rotary frequencies), never learned weights. Any other unloaded tensor fails.
DERIVED_SUFFIXES = (".attn.bias", ".attention.bias", ".attention.masked_bias", ".rotary_emb.inv_freq")
#: The causal masks among them, whose values are checked when transformers reports them.
MASK_SUFFIXES = (".attn.bias", ".attention.bias")
#: Source dtypes a checkpoint may store; each widens to float64 exactly.
SOURCE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
#: The value transformers' GPT-1 gives masked scores (`_attn`), before softmax.
GPT1_MASKED_SCORE = -1e4


def expected_calls(name: str, num_layers: int) -> dict:
    """GPT-1: two post-norms per block and no final norm. GPT-NeoX: two norms
    per block and the final norm, and one rotary table per forward."""
    if name == GPT1:
        return {"layernorm": 2 * num_layers, "softmax": num_layers}
    return {"layernorm": 2 * num_layers + 1, "rotary": 1, "softmax": num_layers}


def rotary_width(config) -> int:
    """The rotated width per head (Pythia rotates a quarter of each head)."""
    head = config.hidden_size // config.num_attention_heads
    return int(head * config.rope_parameters.get("partial_rotary_factor", 1.0))


def _rel(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-300))


def _softmax(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------- the patches

def _layernorm_hook(audit, name: str):
    def hook(module, args, out):
        x = args[0]
        audit.check(f"layernorm {name}", x, module.weight, module.bias, out)
        audit.count("layernorm", name)
        xd = x.detach().numpy()
        centred = xd - xd.mean(axis=-1, keepdims=True)
        want = centred / np.sqrt(np.mean(centred * centred, axis=-1, keepdims=True) + module.eps)
        want = want * module.weight.detach().numpy() + module.bias.detach().numpy()
        audit.witness_every("layernorm", name, _rel(out.detach().numpy(), want))
    return hook


def _gpt1_attn(audit, original):
    """transformers' own `_attn`, unmodified, with its weights witnessed."""
    def _attn(self, q, k, v, attention_mask=None, output_attentions=False):
        name = audit.names[id(self)]
        if attention_mask is not None:
            raise RuntimeError(f"{name}: the oracle runs unpadded inputs, with no attention mask")
        value, weights = original(self, q, k, v, None, True)
        audit.check(f"softmax {name}", q, k, v, self.bias, value, weights)
        audit.count("softmax", name)
        scores = np.matmul(q.detach().numpy(), k.detach().numpy())
        if self.scale:
            scores = scores / math.sqrt(v.size(-1))
        n = scores.shape[-1]
        scores = np.where(np.tril(np.ones((n, n), dtype=bool)), scores, GPT1_MASKED_SCORE)
        audit.witness_every("softmax", name, _rel(weights.detach().numpy(), _softmax(scores)))
        return [value, weights] if output_attentions else [value]
    return _attn


def _neox_eager(audit):
    """`eager_attention_forward` with its softmax in float64."""
    def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        scores = torch.matmul(query, key.transpose(2, 3)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        weights = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float64)
        layer = module.layer_idx
        audit.check(f"softmax layer {layer}", query, key, value, scores, weights, attention_mask)
        audit.count("softmax", layer)
        audit.witness_every("softmax", f"layer {layer}", _rel(weights.detach().numpy(),
                                                              _softmax(scores.detach().numpy())))
        return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights
    return eager


def _neox_rotary(audit):
    """The rotary table from the float64 formula; the float32 buffer is never read."""
    def forward(self, x, position_ids):
        theta, dim = self.config.rope_parameters["rope_theta"], rotary_width(self.config)
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
        angles = position_ids[0].to(torch.float64)[:, None] * inv_freq[None, :]
        emb = torch.cat((angles, angles), dim=-1)[None]
        cos, sin = emb.cos(), emb.sin()
        audit.check("rotary", inv_freq, angles, cos, sin)
        audit.count("rotary", "full_attention")
        want = position_ids[0].numpy().astype(np.float64)[:, None] \
            / float(theta) ** (np.arange(0, dim, 2, dtype=np.float64) / dim)[None, :]
        got = np.concatenate([cos[0, :, : dim // 2].numpy(), sin[0, :, : dim // 2].numpy()])
        audit.witness_every("rotary", "table", _rel(got, np.concatenate([np.cos(want), np.sin(want)])))
        return cos, sin
    return forward


@contextlib.contextmanager
def a64_patches(model, audit, skip: frozenset = frozenset()):
    """The family's float64 patches and witnesses. `skip` exists for the tests
    that prove the audit catches a missing one; a real run passes none."""
    name, handles, restore = audit.family.name, [], []

    def replace(owner, attr, value):
        restore.append((owner, attr, getattr(owner, attr)))
        setattr(owner, attr, value)

    if "layernorm" not in skip:
        handles = [m.register_forward_hook(_layernorm_hook(audit, audit.names[id(m)]))
                   for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]
    if name == GPT1:
        if "softmax" not in skip:
            replace(O.Attention, "_attn", _gpt1_attn(audit, O.Attention._attn))
    else:
        if "softmax" not in skip:
            replace(X, "eager_attention_forward", _neox_eager(audit))
        if "rotary" not in skip:
            replace(X.GPTNeoXRotaryEmbedding, "forward", _neox_rotary(audit))
    try:
        yield audit
    finally:
        for handle in handles:
            handle.remove()
        for owner, attr, value in reversed(restore):
            setattr(owner, attr, value)


# ----------------------------------------------------- checkpoint constants

def is_derived(key: str) -> bool:
    return ("." + key).endswith(DERIVED_SUFFIXES)


def split_unexpected(ckpt: Path, unexpected) -> tuple[list[str], dict]:
    """transformers' unexpected keys without the stored causal masks, and the
    record of those. A key counts as a mask only when its values are exactly
    the lower triangle the architecture rebuilds; any other stays unexpected,
    so the loading gate refuses it."""
    stored = {}
    for f in sorted(Path(ckpt).glob("*.safetensors")):
        stored.update(load_file(str(f)))

    def is_mask(key: str) -> bool:
        if not ("." + key).endswith(MASK_SUFFIXES) or key not in stored:
            return False
        t = stored[key].to(torch.float64)
        return t.dim() >= 2 and torch.equal(t, torch.ones_like(t).tril())

    masks = sorted(k for k in unexpected if is_mask(k))
    return sorted(set(unexpected) - set(masks)), {"causal_masks_verified": masks}


# --------------------------------------------------------------- parameters

def checkpoint_key(family: str, name: str, stored, tied: bool) -> str | None:
    """The checkpoint tensor a parameter is loaded from: its own name, or that
    name without the base-model prefix, or the embedding for a tied head."""
    names = [name]
    if tied and name == HEAD[family]:
        names.append(EMBEDDING[family])
    candidates = [c for n in names for c in (n, n.removeprefix(BASE_PREFIX[family]))]
    return next((c for c in candidates if c in stored), None)


def audit_parameters(model, ckpt: Path, family: str) -> dict:
    """A64 audit part 1: every parameter is float64 and equals its checkpoint
    tensor widened exactly, every floating buffer is float64, and every
    checkpoint tensor is loaded or is a derived constant. The last check is
    needed because the modeling files hide unloaded mask tensors from
    transformers' own `unexpected` list."""
    stored = {}
    for f in sorted(Path(ckpt).glob("*.safetensors")):
        stored.update(load_file(str(f)))
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    problems, checked, used, sources = [], 0, set(), collections.Counter()
    params = dict(model.named_parameters(remove_duplicate=False))
    for name, p in params.items():
        key = checkpoint_key(family, name, stored, tied)
        if p.dtype != torch.float64:
            problems.append(f"{name}: {p.dtype}")
        elif key is None:
            problems.append(f"{name}: not in the checkpoint")
        elif stored[key].dtype not in SOURCE_DTYPES:
            problems.append(f"{name}: checkpoint dtype {stored[key].dtype}, expected one of {SOURCE_DTYPES}")
        else:
            if not torch.equal(p.detach(), stored[key].to(torch.float64)):
                problems.append(f"{name}: differs from the checkpoint widened exactly")
            used.add(key)
            sources[str(stored[key].dtype)] += 1
            checked += 1
    derived = sorted(k for k in set(stored) - used if is_derived(k))
    unused = sorted(set(stored) - used - set(derived))
    if unused:
        problems.append(f"{len(unused)} checkpoint tensor(s) neither loaded nor derived: {unused[:5]}")
    problems += [f"buffer {name}: {b.dtype}" for name, b in model.named_buffers()
                 if b.is_floating_point() and b.dtype != torch.float64]
    return {"pass": not problems, "problems": problems[:50], "parameters_checked": checked,
            "parameters": len(params), "checkpoint_source_dtypes": dict(sources),
            "derived_checkpoint_tensors": len(derived)}
