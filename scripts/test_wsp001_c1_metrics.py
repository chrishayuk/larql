"""Tests for the WSP-001 C-1 metrics: each metric must be zero on identity and move on a known change.

    python3 -m pytest scripts/test_wsp001_c1_metrics.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wsp001_c1_metrics as M  # noqa: E402


def rng(seed=0):
    return np.random.default_rng(seed)


def test_identity_is_exactly_zero():
    x = rng().standard_normal((7, 64)).astype(np.float32)
    m = M.plane_metrics(x, x.copy())
    for k in ("rel_rms", "one_minus_cos", "rms_err", "max_abs", "max_abs_over_rms", "elem_rel_max"):
        assert np.all(m[k] == 0.0), k


def test_known_perturbation_values():
    r = np.ones((1, 4))
    c = r.copy()
    c[0, 2] += 0.5
    m = M.plane_metrics(r, c)
    assert m["max_abs"][0] == pytest.approx(0.5)
    assert m["rel_rms"][0] == pytest.approx(0.5 / 2.0)  # ||d|| = 0.5, ||r|| = 2
    assert m["rms_err"][0] == pytest.approx(0.5 / 2.0)  # 0.5 / sqrt(4)
    assert m["max_abs_over_rms"][0] == pytest.approx(0.5)


def test_one_minus_cos_resolves_tiny_angles():
    # Orthogonal perturbation of relative size e gives 1 - cos ~= e^2 / 2, far below f64 epsilon
    # for the naive formula once e < 1e-8.
    r = np.zeros((1, 2))
    r[0, 0] = 1.0
    e = 1e-9
    c = np.array([[1.0, e]])
    m = M.plane_metrics(r, c)
    assert m["one_minus_cos"][0] == pytest.approx(e * e / 2.0, rel=1e-6)


def test_near_zero_reference_does_not_blow_up_elementwise():
    r = np.array([[1.0, 1e-30, -1.0, 2.0]])
    c = r.copy()
    c[0, 1] = 1e-6
    m = M.plane_metrics(r, c)
    assert np.isfinite(m["elem_rel_max"][0])
    assert m["elem_rel_max"][0] < 1e-3


def test_zero_reference_row_is_flagged_not_divided():
    r = np.zeros((2, 3))
    c = np.zeros((2, 3))
    c[1, 0] = 1.0
    m = M.plane_metrics(r, c)
    assert m["zero_ref_positions"].all()
    assert m["rel_rms"][0] == 0.0 and np.isinf(m["rel_rms"][1])


def test_metrics_accumulate_in_float64():
    # A float32 dot of large width would lose this; float64 must see it.
    r = np.full((1, 1_000_000), 1.0, dtype=np.float32)
    c = r.copy()
    c[0, 0] += np.float32(1e-3)
    m = M.plane_metrics(r, c)
    assert m["rel_rms"][0] == pytest.approx(1e-3 / 1000.0, rel=1e-3)


def test_logit_top1_rank_and_margin():
    r = np.array([[3.0, 2.0, 1.0, 0.0]])
    c = np.array([[2.0, 3.0, 1.0, 0.0]])
    m = M.logit_metrics(r, c, topk=2)
    assert not m["top1_agree"][0]
    assert m["ref_margin"][0] == pytest.approx(1.0)
    assert m["ref_top1_rank_in_cand"][0] == 1
    assert m["top2_jaccard"][0] == pytest.approx(1.0)
    assert m["kl_ref_cand"][0] > 0.0


def test_kl_is_zero_on_shifted_logits():
    r = rng(1).standard_normal((3, 50))
    m = M.logit_metrics(r, r + 7.0)
    assert np.allclose(m["kl_ref_cand"], 0.0, atol=1e-12)
    assert m["top1_agree"].all()


def test_greedy_agreement():
    assert M.greedy_agreement([1, 2, 3], [1, 2, 3], [5, 5, 5])["first_divergence"] is None
    g = M.greedy_agreement([1, 2, 3], [1, 9, 3], [5, 0.25, 5])
    assert g["first_divergence"] == 1 and g["ref_margin_at_divergence"] == 0.25


def test_summarise_bool_and_float():
    assert M.summarise(np.array([True, False, True]))["count_false"] == 1
    s = M.summarise(np.array([1.0, 2.0, 3.0]))
    assert s["max"] == 3.0 and s["min"] == 1.0
