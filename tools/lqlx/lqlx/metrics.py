"""The one implementation of an experiment contract's metrics.

The language (`MEASURE EXPERIMENT`, `PREVIEW`) and the scorer both call
`evaluate` with the contract artifact. They differ only in what they bind:
the language binds a capture in the root and a direction the agent derived;
the scorer binds the sealed capture and the true direction. Nothing about a
metric's populations, weighting or reduction is restated anywhere else.

A metric is declared as

    {"contrast": [field, high, low], "within": field, "form": "reduction" | "retention"}

- the **gap** is, inside each group of `within`, the mean over `high` rows
  minus the mean over `low` rows of the layer output's component along the
  bound direction; the groups' gaps are averaged, each group counting once;
- `reduction` is `1 - gap_after / gap_before`; `retention` is
  `gap_after / gap_before`.

"Output" is a row's layer input replayed through the weights, in sequential
binary64 from +0, with no noise. Every mean is a sequential binary64 sum from
+0 over rows in increasing `id`, divided once.

The uncertainty of a metric is its leave-one-prompt-out jackknife standard
error: the metric recomputed with each prompt's rows left out in turn, and
`sqrt((n - 1) / n * sum((m_i - mean(m))^2))`. It measures how much the value
depends on which prompts the capture holds. It says nothing about error in
the bound direction.
"""

import math

FORMS = ("reduction", "retention")


class MetricError(Exception):
    pass


def _sequential_mean(values):
    total = 0.0
    for value in values:
        total = total + value
    return total / float(len(values))


def _gap(rows, values, metric):
    field, high, low = metric["contrast"]
    within = metric["within"]
    gaps = []
    for group in sorted({str(row[within]) for row in rows}):
        highs = [v for row, v in zip(rows, values) if str(row[within]) == group and row[field] == high]
        lows = [v for row, v in zip(rows, values) if str(row[within]) == group and row[field] == low]
        if not highs or not lows:
            raise MetricError(
                f"{within} group {group!r} lacks {field} {high!r} or {low!r} rows on this capture"
            )
        gaps.append(_sequential_mean(highs) - _sequential_mean(lows))
    return _sequential_mean(gaps)


def _value(rows, before, after, metric):
    gap_before, gap_after = _gap(rows, before, metric), _gap(rows, after, metric)
    if gap_before == 0.0:
        raise MetricError("the unedited gap is zero; the metric is undefined")
    ratio = gap_after / gap_before
    return 1.0 - ratio if metric["form"] == "reduction" else ratio


def named_metrics(contract):
    """`[(name, spec, bound)]`: the objective first, then each measured constraint."""
    out = [(contract["objective"]["maximize"], contract["objective"]["metric"], None)]
    for constraint in contract["constraints"]:
        if "metric" in constraint:
            out.append((constraint["name"], constraint["metric"], constraint["minimum"]))
    return out


def along(weights, shape, direction, x):
    """The component along `direction` of `x` replayed through row-major `weights`."""
    rows, cols = shape
    total = 0.0
    for r in range(rows):
        out = 0.0
        for j in range(cols):
            out = out + weights[r * cols + j] * x[j]
        total = total + out * direction[r]
    return total


def evaluate(contract, shape, base, edited, rows, inputs, direction):
    """Every contract metric of `edited` against `base`, with its jackknife error.

    `rows` are capture rows (their fields), in increasing `id`; `inputs` are
    the matching layer-input vectors. Returns
    `{name: {"value", "standard_error", "minimum", "met"}}`.
    """
    for _, spec, _ in named_metrics(contract):
        if spec["form"] not in FORMS:
            raise MetricError(f"unknown metric form {spec['form']!r}")
    before = [along(base, shape, direction, x) for x in inputs]
    after = [along(edited, shape, direction, x) for x in inputs]
    prompts = sorted({row["prompt"] for row in rows})
    out = {}
    for name, spec, minimum in named_metrics(contract):
        value = _value(rows, before, after, spec)
        left_out = []
        for prompt in prompts:
            keep = [i for i, row in enumerate(rows) if row["prompt"] != prompt]
            try:
                left_out.append(
                    _value(
                        [rows[i] for i in keep],
                        [before[i] for i in keep],
                        [after[i] for i in keep],
                        spec,
                    )
                )
            except MetricError:
                left_out = None
                break
        error = None
        if left_out and len(left_out) > 1:
            count = len(left_out)
            centre = math.fsum(left_out) / count
            error = math.sqrt((count - 1) / count * math.fsum((v - centre) ** 2 for v in left_out))
        out[name] = {
            "value": value,
            "standard_error": error,
            "minimum": minimum,
            "met": None if minimum is None else value >= minimum,
        }
    return out
