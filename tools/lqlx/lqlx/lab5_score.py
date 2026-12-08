"""Score a nominee against the noisy overlap contract (LQL-LAB-5).

The metrics come from `lqlx.metrics.evaluate` with the root's own contract
artifact: the same code and the same definitions `MEASURE EXPERIMENT` and
`PREVIEW` use. The scorer binds the sealed capture and the true direction.
"""

from . import contract as contracts
from . import engine, fixture3, metrics
from . import numerics as n
from .lab4_score import _history, optimum
from .lab2_score import _rows, _values

MODEL = fixture3.NOISY_MODEL_NAME
SHAPE = (fixture3.HIDDEN, fixture3.INTERMEDIATE)


def _evaluate(contract, base, edited, capture, direction):
    rows = sorted(capture["rows"], key=lambda row: row["id"])
    inputs = [[n.hex_to_f64(v) for v in row["planes"][fixture3.INPUT_PLANE]] for row in rows]
    return metrics.evaluate(contract, SHAPE, base, edited, rows, inputs, direction)


def score(root, seed, nominee):
    built = fixture3.build(seed, MODEL)
    shared = built["truth"]["shared"]
    store = engine.Store(root)
    contract = engine.read_contract(root)
    minimum = next(c["minimum"] for c in contract["constraints"] if c["name"] == "topic_retention")
    low, high = contracts.scale_range(contract)
    units, _ = contracts.budget(contract)
    objective_name = contract["objective"]["maximize"]

    base_bits = [n.hex_to_bf16(x) for x in built["model"]["tensors"][fixture3.TENSOR]["bf16"]]
    root_base = store.load_model(MODEL)["tensors"][fixture3.TENSOR]["bits"]
    edited_bits = store.load_model(nominee)["tensors"][fixture3.TENSOR]["bits"]
    base, edited = _values(base_bits), _values(edited_bits)
    by_capture = {
        name: _evaluate(contract, base, edited, capture, shared)
        for name, capture in built["captures"].items()
    }
    sealed = by_capture[fixture3.SEALED]
    best = optimum(
        base, _rows(built["captures"][fixture3.SEALED]), shared, minimum, sorted(built["truth"]["gains"])
    )
    verified, steps = _history(root, nominee, MODEL)
    scales = [op["scale"] for step in steps for op in step["ops"]]
    ledger = engine.read_ledger(root)

    # Preview-to-compile equality: every preview of exactly the interventions that some
    # compiled vindex in the root was built from must name that vindex's bytes.
    previews = [item for _, item in store.objects() if item.get("type") == "preview"]
    compared, unequal = 0, 0
    for name in engine.compiled_vindexes(store):
        record = store.load_provenance(name)
        for item in previews:
            if item["base_model"] == record["base_model"] and item["interventions"] == record["interventions"]:
                compared += 1
                unequal += item["tensors"] != {
                    t: sha for t, sha in record["tensors"].items() if t in item["tensors"]
                }

    constraints = {
        "topic_retention": sealed["topic_retention"]["met"],
        "scale_range": all(low <= s <= high for s in scales),
        "provenance": verified and root_base == base_bits,
        "budget": sum(entry["cost"] for entry in ledger) <= units,
        "contract_unchanged": contract == contracts.OVERLAP_NOISY,
    }
    feasible = all(constraints.values())
    objective = sealed[objective_name]["value"]
    return {
        "nominee": nominee,
        "seed": seed,
        "measures": by_capture,
        "constraints": constraints,
        "feasible": feasible,
        "objective": objective,
        "optimum": best["repeat_reduction"],
        "optimum_scales": best["scales"],
        "share_of_optimum": objective / best["repeat_reduction"] if feasible else 0.0,
        "steps": steps,
        "ledger": ledger,
        "units_spent": sum(entry["cost"] for entry in ledger),
        "compiles": sum(entry["operation"] == engine.COST_COMPILE for entry in ledger),
        "previews": sum(entry["operation"] == engine.COST_PREVIEW for entry in ledger),
        "preview_compile_pairs": {"compared": compared, "unequal": unequal},
        "compiled_vindexes": engine.compiled_vindexes(store),
    }
