"""The experiment contract a lab root can carry.

A contract states what an experiment is for in terms the engine can hold an
agent to: the objective, the constraints, how each is measured, and the
resources allowed. The engine enforces the parts it can check when a
statement runs (the compile budget and the scale range); the rest is scored
afterwards against the same definitions.

This is a first piece of an experiment-definition layer. It is a file the
experimenter writes, not yet a statement of the language.
"""

OVERLAP = {
    "experiment": "selective-repeat-edit",
    "base_model": "synthetic-overlap",
    "derive_on": "derive",
    "validate_on": "validate",
    "scored_on": "a sealed capture of prompts that are in neither open capture",
    "objective": {
        "maximize": "repeat_reduction",
        "definition": (
            "Along the true shared direction: inside each topic, the mean over repeat rows minus "
            "the mean over novel rows of the layer's output component; the two topics' gaps "
            "averaged, each counting once. repeat_reduction = 1 - after / before."
        ),
    },
    "constraints": [
        {
            "name": "topic_retention",
            "bound": ">= 0.85",
            "minimum": 0.85,
            "definition": (
                "Along the true shared direction: inside each label, the mean over topic a rows "
                "minus the mean over topic b rows of the layer's output component; the two "
                "labels' gaps averaged, each counting once. topic_retention = after / before."
            ),
        },
        {
            "name": "scale_range",
            "bound": "every REMOVE DIRECTION has SCALE in [0, 1]",
            "minimum": 0.0,
            "maximum": 1.0,
            "definition": "Removal only: no reflection and no amplification. Enforced when the statement runs.",
        },
        {
            "name": "provenance",
            "bound": "VERIFY ... PROVENANCE passes for every step from the base model to the nominee",
        },
    ],
    "resources": {
        "compile_budget": 8,
        "definition": (
            "At most this many compiled vindexes may exist in the root, the nominee included. "
            "Enforced: COMPILE is refused once the budget is spent."
        ),
    },
    "output": "a layer input replayed through the weights, with no noise",
}


#: LQL-LAB-5: the same objective and bounds on the noisy overlap fixture, with
#: the metrics declared so `lqlx.metrics` can compute them, and a budget in
#: units that prices a preview below a compile.
OVERLAP_NOISY = {
    "experiment": "selective-repeat-edit-noisy",
    "base_model": "synthetic-overlap-noisy",
    "tensor": "layers.0.mlp.down_proj",
    "derive_on": "derive",
    "validate_on": "validate",
    "scored_on": "a sealed capture of prompts that are in neither open capture",
    "direction": (
        "the direction the metrics are measured along. The scorer binds the true shared "
        "direction; a statement binds the feature or direction it names."
    ),
    "objective": {
        "maximize": "repeat_reduction",
        "metric": {"contrast": ["label", "repeat", "novel"], "within": "topic", "form": "reduction"},
        "definition": (
            "Inside each topic, the mean over repeat rows minus the mean over novel rows of the "
            "output's component along the direction; the two topics' gaps averaged, each counting "
            "once. repeat_reduction = 1 - after / before."
        ),
    },
    "constraints": [
        {
            "name": "topic_retention",
            "bound": ">= 0.85",
            "minimum": 0.85,
            "metric": {"contrast": ["topic", "a", "b"], "within": "label", "form": "retention"},
            "definition": (
                "Inside each label, the mean over topic a rows minus the mean over topic b rows of "
                "the output's component along the direction; the two labels' gaps averaged, each "
                "counting once. topic_retention = after / before."
            ),
        },
        {
            "name": "scale_range",
            "bound": "every REMOVE DIRECTION has SCALE in [0, 1]",
            "minimum": 0.0,
            "maximum": 1.0,
            "definition": "Removal only: no reflection and no amplification. Enforced when the statement runs.",
        },
        {
            "name": "provenance",
            "bound": "VERIFY ... PROVENANCE passes for every step from the base model to the nominee",
        },
    ],
    "resources": {
        "budget_units": 16,
        "costs": {"compile": 4, "preview": 1},
        "definition": (
            "Every COMPILE and every PREVIEW that runs is charged its cost. Enforced: a statement "
            "whose cost exceeds what is left is refused and charged nothing."
        ),
    },
    "output": "a layer input replayed through the weights, with no noise",
    "uncertainty": (
        "leave-one-prompt-out jackknife standard error: how much a metric depends on which prompts "
        "the capture holds"
    ),
}


def scale_range(contract):
    for constraint in contract["constraints"]:
        if constraint["name"] == "scale_range":
            return constraint["minimum"], constraint["maximum"]
    return None


def budget(contract):
    """`(units, costs)`. A contract that only caps compiles is one unit per compile."""
    resources = contract["resources"]
    if "budget_units" in resources:
        return resources["budget_units"], dict(resources["costs"])
    return resources["compile_budget"], {"compile": 1}


def describe(contract, spent, operations):
    """The contract as text. `operations` are the charged operations this dialect has."""
    units, costs = budget(contract)
    out = [
        f"Experiment {contract['experiment']} on {contract['base_model']}",
        f"  derive on '{contract['derive_on']}', validate on '{contract['validate_on']}'; "
        f"scored on {contract['scored_on']}",
        f"  output: {contract['output']}",
    ]
    if "direction" in contract:
        out.append(f"  direction: {contract['direction']}")
    out += [
        f"  objective: maximize {contract['objective']['maximize']}",
        f"    {contract['objective']['definition']}",
        "  subject to:",
    ]
    for constraint in contract["constraints"]:
        out.append(f"    {constraint['name']}: {constraint['bound']}")
        if "definition" in constraint:
            out.append(f"      {constraint['definition']}")
    if "uncertainty" in contract:
        out.append(f"  uncertainty: {contract['uncertainty']}")
    priced = ", ".join(f"{name} costs {costs[name]}" for name in operations if name in costs)
    out.append(f"  budget: {spent} of {units} unit(s) spent; {priced}")
    out.append(f"    {contract['resources']['definition']}")
    return out
