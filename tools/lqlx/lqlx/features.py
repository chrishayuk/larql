"""Deriving a feature direction from labelled activations, reproducibly.

The procedure is `f64-seq/v1`: rows are taken in increasing `id`, every sum
is sequential binary64 from +0, a mean is one division, and the direction
is the difference of the two means divided by its Euclidean norm (one
`sqrt`, one division per component). Nothing here calls a library reduction,
so the bytes of `u` are a function of the capture and the declared
procedure only.
"""

import math
from fractions import Fraction

PROCEDURE = "f64-seq/v1"
DIFFERENCE_OF_MEANS = "DIFFERENCE_OF_MEANS"
ESTIMATORS = (DIFFERENCE_OF_MEANS,)
#: Fields a population predicate may test. Anything else is refused.
PREDICATE_FIELDS = ("label", "prompt", "topic")
MASK64 = (1 << 64) - 1


class FeatureError(Exception):
    """A feature that cannot be derived as declared."""


def splitmix64(state):
    """One step of SplitMix64: `(next_state, output)`. Language-neutral by design."""
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, z ^ (z >> 31)


def shuffled(items, seed):
    """Fisher-Yates over `items` driven by SplitMix64 (modulo draw)."""
    out = list(items)
    state = seed & MASK64
    for i in range(len(out) - 1, 0, -1):
        state, draw = splitmix64(state)
        j = draw % (i + 1)
        out[i], out[j] = out[j], out[i]
    return out


def canonical_rows(rows):
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise FeatureError("capture row ids are not unique")
    return sorted(rows, key=lambda row: row["id"])


def matches(row, predicate):
    field, value = predicate
    if field not in PREDICATE_FIELDS:
        raise FeatureError(
            f"unsupported predicate field {field!r}; supported: {', '.join(PREDICATE_FIELDS)}"
        )
    if field not in row:
        raise FeatureError(f"this capture's rows have no field {field!r}")
    return row[field] == value


def _sum_vectors(vectors, width):
    total = [0.0] * width
    for vector in vectors:
        for k in range(width):
            total[k] = total[k] + vector[k]
    return total


def _mean(vectors, width):
    count = float(len(vectors))
    return [component / count for component in _sum_vectors(vectors, width)]


def _difference(positive, negative, width):
    mean_positive = _mean(positive, width)
    mean_negative = _mean(negative, width)
    return [mean_positive[k] - mean_negative[k] for k in range(width)]


def _normalise(vector):
    squares = 0.0
    for component in vector:
        squares = squares + component * component
    norm = math.sqrt(squares)
    if norm == 0.0 or math.isinf(norm) or math.isnan(norm):
        raise FeatureError("the difference of means has no direction (zero or non-finite norm)")
    return [component / norm for component in vector], norm


def _dprime(positive, negative, u):
    def project(vectors):
        out = []
        for vector in vectors:
            p = 0.0
            for k, component in enumerate(vector):
                p = p + component * u[k]
            out.append(p)
        return out

    def mean_var(values):
        mean = math.fsum(values) / len(values)
        return mean, math.fsum((v - mean) ** 2 for v in values) / len(values)

    mean_p, var_p = mean_var(project(positive))
    mean_n, var_n = mean_var(project(negative))
    spread = math.sqrt((var_p + var_n) / 2)
    return (mean_p - mean_n) / spread if spread > 0 else math.inf


def derive(rows, plane, positive, negative, control=None, shuffle_seed=None, order="id"):
    """Derive a unit direction. Returns `(u, evidence)`.

    `order="file"` keeps the rows as given. It exists so an experiment can
    measure what an unpinned row order does; the language never uses it.
    """
    ordered = canonical_rows(rows) if order == "id" else list(rows)
    selected = [r for r in ordered if matches(r, positive) or matches(r, negative)]
    labels = [matches(r, positive) for r in selected]
    if shuffle_seed is not None:
        labels = shuffled(labels, shuffle_seed)
    for row in selected:
        if plane not in row["planes"]:
            raise FeatureError(f"capture row {row['id']} has no plane {plane!r}")
    width = len(selected[0]["planes"][plane]) if selected else 0

    def split(members):
        pos = [r["planes"][plane] for r, is_pos in members if is_pos]
        neg = [r["planes"][plane] for r, is_pos in members if not is_pos]
        return pos, neg

    members = list(zip(selected, labels))
    all_positive, all_negative = split(members)
    if not all_positive or not all_negative:
        raise FeatureError(
            f"empty population: {len(all_positive)} positive and {len(all_negative)} negative rows"
        )

    skipped = []
    if control is None:
        raw = _difference(all_positive, all_negative, width)
        groups_used = None
    else:
        if control not in PREDICATE_FIELDS and control != "position":
            raise FeatureError(f"unsupported control field {control!r}")
        keys = sorted({str(r[control]) for r, _ in members})
        differences = []
        for key in keys:
            pos, neg = split([(r, p) for r, p in members if str(r[control]) == key])
            if pos and neg:
                differences.append(_difference(pos, neg, width))
            else:
                skipped.append(key)
        if not differences:
            raise FeatureError(f"no {control} group holds both populations")
        raw = _mean(differences, width)
        groups_used = len(differences)

    u, norm = _normalise(raw)
    evidence = {
        "n_positive": len(all_positive),
        "n_negative": len(all_negative),
        "raw_norm": norm,
        "dprime_in_sample": _dprime(all_positive, all_negative, u),
        "control_groups_used": groups_used,
        "control_groups_skipped": skipped,
    }
    return u, evidence


def derive_exact_rational(rows, plane, positive, negative):
    """The uncontrolled difference of means with every sum exact, rounded once.

    Not the language's procedure: an experiment uses it to show how far
    sequential binary64 lies from the correctly rounded answer, and that the
    exact answer does not depend on row order.
    """
    selected = [r for r in rows if matches(r, positive) or matches(r, negative)]
    pos = [r["planes"][plane] for r in selected if matches(r, positive)]
    neg = [r["planes"][plane] for r in selected if not matches(r, positive)]
    width = len(pos[0])

    def mean(vectors):
        return [
            sum((Fraction(v[k]) for v in vectors), Fraction(0)) / len(vectors) for k in range(width)
        ]

    mp, mn = mean(pos), mean(neg)
    raw = [float(mp[k] - mn[k]) for k in range(width)]
    return _normalise(raw)[0]


RANDOM_GENERATOR = "splitmix64-uniform/v1"


def dot(a, b):
    """Sequential binary64 dot product from +0."""
    total = 0.0
    for x, y in zip(a, b):
        total = total + x * y
    return total


def random_direction(seed, dim, orthogonal_to=None):
    """A unit direction from SplitMix64, optionally made orthogonal to another.

    Each component is `2 * (draw >> 11) * 2**-53 - 1`, uniform on [-1, 1), in
    index order. The components are not Gaussian, so the direction is not
    uniform on the sphere; it is reproducible in any language, which a
    Box-Muller draw through `log` and `cos` would not be. Orthogonalising
    subtracts the projection once and renormalises.
    """
    if dim < 2:
        raise FeatureError("a random direction needs at least 2 dimensions")
    state = seed & MASK64
    raw = []
    for _ in range(dim):
        state, draw = splitmix64(state)
        raw.append(2.0 * ((draw >> 11) * (1.0 / (1 << 53))) - 1.0)
    if orthogonal_to is not None:
        if len(orthogonal_to) != dim:
            raise FeatureError(
                f"cannot be orthogonal to a direction of {len(orthogonal_to)} components in DIM {dim}"
            )
        overlap = dot(raw, orthogonal_to)
        raw = [raw[k] - overlap * orthogonal_to[k] for k in range(dim)]
    return _normalise(raw)[0]
