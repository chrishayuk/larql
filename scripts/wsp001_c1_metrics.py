"""WSP-001 C-1 metric functions: the comparisons that set the numerical parity floor.

Pure numpy, every reduction in float64. The protocol (bench/wsp-001/c1/protocol.json) names these
functions; changing one after the freeze changes the experiment.

Conventions
-----------
- `ref` is the reference vector, `cand` the candidate. Shape [positions, width].
- Relative measures divide by NORMS, never elementwise by a value that can be near zero:
  rel_rms = ||cand - ref|| / ||ref|| per position.
- The one elementwise relative error (informational, not gated) uses a floored denominator:
  |cand - ref| / (|ref| + EPS_FLOOR * rms(ref)).
- A position whose reference norm is exactly zero is reported, not divided by.
"""
import numpy as np

EPS_FLOOR = 1e-2  # elementwise relative-error floor, as a fraction of the row rms


def _f64(x):
    return np.asarray(x, dtype=np.float64)


def plane_metrics(ref, cand):
    """Per-position comparison of two [T, D] planes. Returns arrays of length T."""
    r, c = _f64(ref), _f64(cand)
    if r.shape != c.shape:
        raise ValueError(f"shape mismatch {r.shape} vs {c.shape}")
    d = c - r
    rn = np.linalg.norm(r, axis=-1)
    cn = np.linalg.norm(c, axis=-1)
    dn = np.linalg.norm(d, axis=-1)
    width = r.shape[-1]
    rms_ref = rn / np.sqrt(width)
    zero_ref = rn == 0.0
    safe_rn = np.where(zero_ref, 1.0, rn)
    safe_rms = np.where(zero_ref, 1.0, rms_ref)
    # 1 - cos without cancellation: 1 - cos = (||d||^2 - (||r|| - ||c||)^2) / (2 ||r|| ||c||).
    # The naive 1 - r.c/(|r||c|) is not zero on identical rows and loses the small differences
    # this instrument exists to measure.
    denom_cos = 2.0 * rn * cn
    one_minus_cos = np.where(
        denom_cos == 0.0,
        np.where(dn == 0.0, 0.0, 1.0),
        np.maximum(dn * dn - (rn - cn) ** 2, 0.0) / np.where(denom_cos == 0.0, 1.0, denom_cos),
    )
    max_abs = np.abs(d).max(axis=-1)
    elem_rel = np.abs(d) / (np.abs(r) + EPS_FLOOR * safe_rms[:, None])
    return {
        "rel_rms": np.where(zero_ref, np.where(dn == 0.0, 0.0, np.inf), dn / safe_rn),
        "one_minus_cos": one_minus_cos,
        "rms_err": dn / np.sqrt(width),
        "max_abs": max_abs,
        "max_abs_over_rms": np.where(zero_ref, np.where(max_abs == 0.0, 0.0, np.inf), max_abs / safe_rms),
        "elem_rel_max": elem_rel.max(axis=-1),
        "elem_rel_p99": np.quantile(elem_rel, 0.99, axis=-1),
        "zero_ref_positions": zero_ref,
    }


def log_softmax(x):
    x = _f64(x)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def logit_metrics(ref, cand, topk=5):
    """Per-position logit comparison over the FULL vocabulary. Returns arrays of length T."""
    out = plane_metrics(ref, cand)
    out.pop("zero_ref_positions")
    r, c = _f64(ref), _f64(cand)
    lr, lc = log_softmax(r), log_softmax(c)
    out["kl_ref_cand"] = (np.exp(lr) * (lr - lc)).sum(-1)
    order_r = np.argsort(-r, axis=-1, kind="stable")
    order_c = np.argsort(-c, axis=-1, kind="stable")
    top1_r, top1_c = order_r[:, 0], order_c[:, 0]
    out["top1_agree"] = top1_r == top1_c
    idx = np.arange(r.shape[0])
    out["ref_margin"] = r[idx, order_r[:, 0]] - r[idx, order_r[:, 1]]
    # rank (0-based) of the reference's top-1 token in the candidate's ordering
    out["ref_top1_rank_in_cand"] = (c > c[idx, top1_r][:, None]).sum(-1)
    k = topk
    out[f"top{k}_jaccard"] = np.array(
        [len(set(a[:k]) & set(b[:k])) / len(set(a[:k]) | set(b[:k])) for a, b in zip(order_r, order_c)]
    )
    return out


def greedy_agreement(ref_ids, cand_ids, ref_margins):
    """Compare two greedy streams. `ref_margins[i]` is the reference's top-1 minus top-2 logit at step i.

    Returns the first diverging step (None if identical over the common length) and the reference
    margin there. After a divergence the streams condition on different prefixes, so nothing later
    is compared.
    """
    n = min(len(ref_ids), len(cand_ids))
    for i in range(n):
        if ref_ids[i] != cand_ids[i]:
            return {"first_divergence": i, "ref_margin_at_divergence": float(ref_margins[i]), "compared": n}
    return {"first_divergence": None, "ref_margin_at_divergence": None, "compared": n}


def summarise(values, mask=None):
    """Worst case and spread of a per-position metric (booleans summarised as a fraction)."""
    v = np.asarray(values)
    if mask is not None:
        v = v[np.asarray(mask)]
    if v.size == 0:
        return {"n": 0}
    if v.dtype == bool:
        return {"n": int(v.size), "fraction_true": float(v.mean()), "count_false": int((~v).sum())}
    v = v.astype(np.float64)
    return {
        "n": int(v.size),
        "max": float(v.max()),
        "p99": float(np.quantile(v, 0.99)),
        "p50": float(np.quantile(v, 0.5)),
        "min": float(v.min()),
    }
