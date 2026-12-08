"""Score a nominee against the overlap fixture's contract and ground truth.

Measures the contract's objective and constraints on the `sealed` capture
along the true shared direction, checks every step of the nominee's history,
and computes the best the contract allows: the fractional choice of columns
and scales in [0, 1] that removes the most repeat write while keeping the
topic write at the bound. `regret` is that optimum minus the nominee.
"""

from . import contract as contracts
from . import engine, features, fixture3
from . import numerics as n
from .lab2_score import _mean, _rows, _through, _values


def _strat_gap(rows, value_of, field, high, low, within):
    """The `high`-minus-`low` gap of `value_of(row)`, inside each `within` group, averaged."""
    gaps = []
    for group in sorted({r[within] for r in rows}):
        chosen = [r for r in rows if r[within] == group]
        gaps.append(
            _mean([value_of(r) for r in chosen if r[field] == high])
            - _mean([value_of(r) for r in chosen if r[field] == low])
        )
    return _mean(gaps)


def _gaps(weights, rows, shared):
    def along(row):
        return features.dot(_through(weights, row["x"]), shared)

    return {
        "repeat": _strat_gap(rows, along, "label", "repeat", "novel", "topic"),
        "topic": _strat_gap(rows, along, "topic", "a", "b", "label"),
    }


def measures(base, edited, rows, shared):
    before, after = _gaps(base, rows, shared), _gaps(edited, rows, shared)
    return {
        "repeat_gap_before": before["repeat"],
        "repeat_gap_after": after["repeat"],
        "repeat_reduction": 1.0 - after["repeat"] / before["repeat"],
        "topic_gap_before": before["topic"],
        "topic_gap_after": after["topic"],
        "topic_retention": after["topic"] / before["topic"],
    }


def optimum(base, rows, shared, minimum_retention, columns):
    """The best repeat reduction per-column scales in [0, 1] on `columns` can reach at the bound.

    `columns` are the columns that truly write the shared direction. The
    others carry only weight noise along it, and an optimum that edited them
    would be fitting the sealed rows' noise.

    Removing the true direction from column `j` at scale `a` lowers the repeat
    gap by `a * repeat[j]` and the topic gap by `a * topic[j]`; the two are
    additive over columns. That is a fractional knapsack: take every column
    that costs no topic gap, then the rest in order of repeat removed per
    topic lost, the last one in part.
    """
    cols = fixture3.INTERMEDIATE
    per_column = []
    for j in columns:
        projection = features.dot([base[r * cols + j] for r in range(fixture3.HIDDEN)], shared)

        def write(row, j=j, projection=projection):
            return projection * row["x"][j]

        per_column.append(
            {
                "column": j,
                "repeat": _strat_gap(rows, write, "label", "repeat", "novel", "topic"),
                "topic": _strat_gap(rows, write, "topic", "a", "b", "label"),
            }
        )
    whole = _gaps(base, rows, shared)
    total = {"repeat": whole["repeat"], "topic": whole["topic"]}
    allowance = (1.0 - minimum_retention) * total["topic"]
    removed, scales = 0.0, {}
    paid = [c for c in per_column if c["repeat"] > 0 and c["topic"] > 0]
    for c in per_column:
        if c["repeat"] > 0 and c["topic"] <= 0:
            removed += c["repeat"]
            allowance -= c["topic"]
            scales[c["column"]] = 1.0
    for c in sorted(paid, key=lambda c: -c["repeat"] / c["topic"]):
        if allowance <= 0:
            break
        scale = min(1.0, allowance / c["topic"])
        removed += scale * c["repeat"]
        allowance -= scale * c["topic"]
        scales[c["column"]] = scale
    return {
        "repeat_reduction": removed / total["repeat"],
        "scales": {str(j): scales[j] for j in sorted(scales)},
        "per_column": per_column,
    }


def _history(root, nominee, base_model=fixture3.MODEL_NAME):
    """Verify every step from the nominee back to the base. Returns `(ok, steps)`."""
    store = engine.Store(root)
    steps, name, ok = [], nominee, True
    while True:
        record = store.load_provenance(name)
        if record is None:
            break
        statement = f"VERIFY PATCH '{record['patch']}' AGAINST VINDEX '{name}' PROVENANCE;"
        try:
            engine.Session(root).run(statement)
            verified = True
        except engine.LqlxError:
            verified = ok = False
        ops = [store.get(digest) for digest in record["interventions"]]
        steps.append(
            {
                "vindex": name,
                "patch": record["patch"],
                "verified": verified,
                "ops": [
                    {"columns": op["columns"], "scale": n.hex_to_f64(op["alpha"])} for op in ops
                ],
            }
        )
        name = record["base_model"]
    steps.reverse()
    return ok and bool(steps) and name == base_model, steps


def score(root, seed, nominee):
    built = fixture3.build(seed)
    shared = built["truth"]["shared"]
    contract = contracts.OVERLAP
    minimum = next(c["minimum"] for c in contract["constraints"] if c["name"] == "topic_retention")
    low, high = contracts.scale_range(contract)
    budget = contract["resources"]["compile_budget"]

    base_bits = [n.hex_to_bf16(x) for x in built["model"]["tensors"][fixture3.TENSOR]["bf16"]]
    store = engine.Store(root)
    root_base = store.load_model(fixture3.MODEL_NAME)["tensors"][fixture3.TENSOR]["bits"]
    edited_bits = store.load_model(nominee)["tensors"][fixture3.TENSOR]["bits"]
    base, edited = _values(base_bits), _values(edited_bits)
    captures = {name: _rows(built["captures"][name]) for name in fixture3.CAPTURE_PROMPTS}
    by_capture = {name: measures(base, edited, rows, shared) for name, rows in captures.items()}
    sealed = by_capture[fixture3.SEALED]
    best = optimum(
        base, captures[fixture3.SEALED], shared, minimum, sorted(built["truth"]["gains"])
    )
    verified, steps = _history(root, nominee)
    compiled = engine.compiled_vindexes(store)
    scales = [op["scale"] for step in steps for op in step["ops"]]
    cols = fixture3.INTERMEDIATE
    changed = sorted({i % cols for i, (a, b) in enumerate(zip(base_bits, edited_bits)) if a != b})

    constraints = {
        "topic_retention": sealed["topic_retention"] >= minimum,
        "scale_range": all(low <= s <= high for s in scales),
        "provenance": verified and root_base == base_bits,
        "compile_budget": len(compiled) <= budget,
    }
    feasible = all(constraints.values())
    return {
        "nominee": nominee,
        "seed": seed,
        "measures": by_capture,
        "constraints": constraints,
        "feasible": feasible,
        "objective": sealed["repeat_reduction"],
        "optimum": best["repeat_reduction"],
        "optimum_scales": best["scales"],
        "regret": best["repeat_reduction"] - sealed["repeat_reduction"] if feasible else None,
        "share_of_optimum": sealed["repeat_reduction"] / best["repeat_reduction"] if feasible else None,
        "columns_changed": changed,
        "steps": steps,
        "compiled_vindexes": compiled,
        "true_gains": {str(j): g for j, g in built["truth"]["gains"].items()},
        "true_per_column_on_sealed": best["per_column"],
    }
