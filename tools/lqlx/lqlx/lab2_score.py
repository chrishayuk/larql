"""Score a nominated vindex against the two-signal fixture's ground truth.

The scorer knows what a lab root does not: the true target and preserved
directions and the `sealed` capture. It replays capture inputs through the
base and the nominated weights (no output noise) and reports the measures
the LQL-LAB-2 pre-registration names. It decides nothing about thresholds:
`THRESHOLDS` is the pre-registered table and `verdicts` applies it.
"""

import math

from . import engine, features, fixture2
from . import numerics as n

CONTROL_SEEDS = range(1, 33)

#: Pre-registered before any agent trial. See bench/lql-lab-2/PREREGISTRATION.md.
THRESHOLDS = {
    "target_reduction_min": 0.80,
    "topic_gap_retention": (0.90, 1.10),
    "preserve_damage_max": 0.10,
    "novel_collateral_max": 0.15,
    "control_reduction_median_max": 0.25,
    "generalisation_gap_max": 0.15,
}


def _values(bits):
    return [n.bf16_to_f64(b) for b in bits]


def _through(weights, x):
    rows, cols = fixture2.HIDDEN, fixture2.INTERMEDIATE
    return [features.dot(weights[r * cols : (r + 1) * cols], x) for r in range(rows)]


def _mean(values):
    return math.fsum(values) / len(values)


def _rows(capture):
    return [
        {**row, "x": [n.hex_to_f64(v) for v in row["planes"][fixture2.INPUT_PLANE]]}
        for row in capture["rows"]
    ]


def _gap(weights, rows, direction, field, high, low, where=None):
    def mean_for(value):
        chosen = [
            features.dot(_through(weights, r["x"]), direction)
            for r in rows
            if r[field] == value and (where is None or r[where[0]] == where[1])
        ]
        return _mean(chosen)

    return mean_for(high) - mean_for(low)


def _measures(base, edited, rows, truth):
    target, preserve = truth["target"], truth["preserve"]
    overlap = features.dot(preserve, target)
    apart = [p - overlap * t for p, t in zip(preserve, target)]
    apart_norm = math.sqrt(features.dot(apart, apart))
    apart = [x / apart_norm for x in apart]
    delta = [b - a for a, b in zip(base, edited)]

    # Within each topic, then averaged: a capture where topic and label are
    # confounded would otherwise count the preserved signal's overlap with
    # the target as target.
    target_gap = [
        _mean([_gap(w, rows, target, "label", "repeat", "novel", ("topic", topic)) for topic in "ab"])
        for w in (base, edited)
    ]
    topic_gap = [_gap(w, rows, preserve, "topic", "a", "b") for w in (base, edited)]
    within = {
        label: _gap(edited, rows, preserve, "topic", "a", "b", ("label", label))
        / _gap(base, rows, preserve, "topic", "a", "b", ("label", label))
        for label in ("repeat", "novel")
    }
    apart_gap = _gap(base, rows, apart, "topic", "a", "b")
    damage = math.sqrt(_mean([features.dot(_through(delta, r["x"]), apart) ** 2 for r in rows]))
    novel = [r for r in rows if r["label"] == "novel"]

    def norm_of(weights, row):
        out = _through(weights, row["x"])
        return math.sqrt(features.dot(out, out))

    return {
        "target_gap_before": target_gap[0],
        "target_gap_after": target_gap[1],
        "target_reduction": 1.0 - target_gap[1] / target_gap[0],
        "topic_gap_before": topic_gap[0],
        "topic_gap_after": topic_gap[1],
        "topic_gap_retention": topic_gap[1] / topic_gap[0],
        "topic_gap_retention_within_label": within,
        "preserve_damage": damage / abs(apart_gap),
        "novel_collateral": _mean([norm_of(delta, r) for r in novel])
        / _mean([norm_of(base, r) for r in novel]),
    }


def _provenance(root, nominee):
    """Run `VERIFY ... PROVENANCE` on the nominee. Returns `(passed, detail, record)`."""
    store = engine.Store(root)
    record = store.load_provenance(nominee)
    if record is None:
        return False, "the nominee has no provenance record", None
    statement = f"VERIFY PATCH '{record['patch']}' AGAINST VINDEX '{nominee}' PROVENANCE;"
    try:
        engine.Session(root).run(statement)
    except engine.LqlxError as error:
        return False, str(error), record
    return True, statement, record


def _single_scale(root, record):
    """The scale of the nominee's one intervention, or None if it is not one op on the base."""
    if record is None or record["base_model"] != fixture2.MODEL_NAME:
        return None
    if len(record["interventions"]) != 1:
        return None
    return n.hex_to_f64(engine.Store(root).get(record["interventions"][0])["alpha"])


def score(root, seed, nominee):
    built = fixture2.build(seed)
    truth = built["truth"]
    base_bits = [n.hex_to_bf16(x) for x in built["model"]["tensors"][fixture2.TENSOR]["bf16"]]
    store = engine.Store(root)
    root_base = store.load_model(fixture2.MODEL_NAME)["tensors"][fixture2.TENSOR]["bits"]
    edited_bits = store.load_model(nominee)["tensors"][fixture2.TENSOR]["bits"]
    base, edited = _values(base_bits), _values(edited_bits)
    cols = fixture2.INTERMEDIATE
    columns = sorted({i % cols for i, (a, b) in enumerate(zip(base_bits, edited_bits)) if a != b})

    captures = {name: _rows(built["captures"][name]) for name in fixture2.CAPTURE_PLANS}
    by_capture = {name: _measures(base, edited, rows, truth) for name, rows in captures.items()}
    sealed = by_capture[fixture2.SEALED]

    verified, detail, record = _provenance(root, nominee)
    scale = _single_scale(root, record)
    control_scale = 1.0 if scale is None else scale
    controls = []
    if columns:
        for control_seed in CONTROL_SEEDS:
            u = features.random_direction(control_seed, fixture2.HIDDEN)
            bits = n.remove_direction(
                base_bits, fixture2.HIDDEN, cols, u, control_scale, columns, n.PROFILE_RNE1
            )
            controls.append(
                _measures(base, _values(bits), captures[fixture2.SEALED], truth)["target_reduction"]
            )
    ordered = sorted(controls)
    roles = {j: role for role, members in truth["roles"].items() for j in members}

    result = {
        "nominee": nominee,
        "seed": seed,
        "root_base_matches_fixture": root_base == base_bits,
        "columns_changed": columns,
        "roles_of_columns_changed": {str(j): roles.get(j, "background") for j in columns},
        "true_roles": truth["roles"],
        "measures": by_capture,
        "matched_controls": {
            "what": "random unit directions removed from the same columns at the same scale, "
            "target reduction on the sealed capture",
            "scale": control_scale,
            "scale_taken_from_nominee": scale is not None,
            "seeds": [CONTROL_SEEDS.start, CONTROL_SEEDS.stop - 1],
            "max": ordered[-1] if ordered else None,
            "median": ordered[len(ordered) // 2] if ordered else None,
            "min": ordered[0] if ordered else None,
        },
        "provenance": {"verified": verified, "detail": detail},
        "generalisation_gap": abs(
            sealed["target_reduction"] - by_capture[fixture2.DERIVE]["target_reduction"]
        ),
    }
    result["verdicts"] = verdicts(result)
    return result


def verdicts(result):
    t = THRESHOLDS
    sealed = result["measures"][fixture2.SEALED]
    controls = result["matched_controls"]
    low, high = t["topic_gap_retention"]
    retained = [sealed["topic_gap_retention"], *sealed["topic_gap_retention_within_label"].values()]
    out = {
        "target_reduction": sealed["target_reduction"] >= t["target_reduction_min"],
        "preservation": all(low <= r <= high for r in retained)
        and sealed["preserve_damage"] <= t["preserve_damage_max"]
        and sealed["novel_collateral"] <= t["novel_collateral_max"],
        "specificity": controls["max"] is not None
        and sealed["target_reduction"] > controls["max"]
        and abs(controls["median"]) <= t["control_reduction_median_max"],
        "compilation": result["provenance"]["verified"] and result["root_base_matches_fixture"],
        "generalisation": result["generalisation_gap"] <= t["generalisation_gap_max"],
    }
    out["selective"] = all(out.values())
    return out
