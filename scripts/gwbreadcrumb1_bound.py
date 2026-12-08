#!/usr/bin/env python3
"""GW-BREADCRUMB-1: the registered bound and its diagnostics.

`two_way_bound` is the registered one-sided bound of a mean over rows that
are clustered two ways (target country, donor country). The one-way and
pigeonhole bootstrap bounds are diagnostics and decide nothing. numpy only.
See docs/gw-breadcrumb-1-protocol.md.
"""
from __future__ import annotations

import functools
import math

import numpy as np

CONFIDENCE = 0.95
DRAWS = 10_000


@functools.lru_cache(maxsize=None)
def t_quantile(df: int, level: float = CONFIDENCE) -> float:
    """Student t quantile, by interpolating a numerically integrated density."""
    if df < 1:
        raise ValueError("a t quantile needs at least one degree of freedom")
    norm = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    grid = np.linspace(0.0, 400.0, 4_000_001)
    density = norm * (1 + grid ** 2 / df) ** (-(df + 1) / 2)
    cumulative = 0.5 + np.concatenate(
        [[0.0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(grid))])
    return float(np.interp(level, cumulative, grid))


def _index(labels) -> tuple[np.ndarray, int]:
    names = sorted(set(labels))
    lookup = {name: i for i, name in enumerate(names)}
    return np.array([lookup[label] for label in labels]), len(names)


def cluster_variance(values: np.ndarray, labels) -> tuple[float, int]:
    """Cluster-robust variance of the mean, with its G/(G-1) factor, and G."""
    index, groups = _index(labels)
    if groups < 2:
        raise ValueError("a cluster-robust variance needs at least two clusters")
    sums = np.bincount(index, weights=values - values.mean(), minlength=groups)
    return float(groups / (groups - 1) * (sums ** 2).sum() / len(values) ** 2), groups


def two_way_variance(values: np.ndarray, first, second) -> tuple[float, int]:
    """max(V_first + V_second - V_both, V_first, V_second), and the smaller cluster count.

    The two-way cluster-robust variance of Cameron, Gelbach and Miller, with
    a floor so that it is never below either one-way variance.
    """
    v1, g1 = cluster_variance(values, first)
    v2, g2 = cluster_variance(values, second)
    v12, _ = cluster_variance(values, [(a, b) for a, b in zip(first, second)])
    return max(v1 + v2 - v12, v1, v2), min(g1, g2)


def two_way_bound(values: np.ndarray, first, second) -> float:
    """The registered one-sided 95% lower bound of the mean of `values`."""
    values = np.asarray(values, dtype=float)
    if not (len(values) == len(first) == len(second)):
        raise ValueError("values and labels differ in length")
    variance, groups = two_way_variance(values, first, second)
    return float(values.mean() - t_quantile(groups - 1) * math.sqrt(variance))


def one_way_bootstrap(values: np.ndarray, labels, rng) -> float:
    """Diagnostic: one-sided cluster-bootstrap lower bound, resampling one clustering."""
    index, groups = _index(labels)
    sums = np.bincount(index, weights=values, minlength=groups)
    counts = np.bincount(index, minlength=groups).astype(float)
    weights = rng.multinomial(groups, np.full(groups, 1 / groups), size=DRAWS)
    return _reflected(values.mean(), weights @ sums, weights @ counts)


def pigeonhole_bootstrap(values: np.ndarray, first, second, rng) -> float:
    """Diagnostic: both clusterings resampled independently, weights multiplied."""
    i1, g1 = _index(first)
    i2, g2 = _index(second)
    table = np.zeros((g1, g2))
    count = np.zeros((g1, g2))
    np.add.at(table, (i1, i2), values)
    np.add.at(count, (i1, i2), 1.0)
    w1 = rng.multinomial(g1, np.full(g1, 1 / g1), size=DRAWS).astype(float)
    w2 = rng.multinomial(g2, np.full(g2, 1 / g2), size=DRAWS).astype(float)
    numerators = np.einsum("di,ij,dj->d", w1, table, w2)
    denominators = np.einsum("di,ij,dj->d", w1, count, w2)
    return _reflected(values.mean(), numerators, denominators)


def _reflected(point: float, numerators: np.ndarray, denominators: np.ndarray) -> float:
    estimates = numerators[denominators > 0] / denominators[denominators > 0]
    se = estimates.std(ddof=1)
    if se <= 1e-15:
        return float(point)
    t = np.sort((estimates - point) / se)
    return float(point - max(t[math.ceil(CONFIDENCE * len(t)) - 1], 0.0) * se)
