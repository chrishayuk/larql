"""The overlap fixture of LQL-LAB-4: a real trade-off.

One MLP down-projection `W` of shape `[HIDDEN, INTERMEDIATE]` in BF16 and
three captures, with the same row fields as the two-signal fixture.

The layer writes one **shared** direction `t`. Two things are written
along it: a write associated with `repeat` rows, which the experiment wants
removed, and a write associated with topic `a`, which it wants kept. The
`MIXED_COLUMNS` columns that write `t` are polysemantic: column `j` fires
with its own repeat gain and its own topic gain, drawn independently. So
removing `t` from a column removes some of each, in that column's own
proportion, and there is no set of columns that removes the repeat write
for free. Which columns to edit, and how far, is a trade-off.

Every capture crosses topic with repeat onset, so nothing is confounded.
The gains, the direction and the `sealed` capture are ground truth: `build`
returns them and a lab root never holds them.
"""

from . import features, fixture2
from . import numerics as n

MODEL_NAME = "synthetic-overlap"
TENSOR = fixture2.TENSOR
HIDDEN = fixture2.HIDDEN
INTERMEDIATE = fixture2.INTERMEDIATE
POSITIONS = fixture2.POSITIONS
PLANE = fixture2.PLANE
INPUT_PLANE = fixture2.INPUT_PLANE

DERIVE = "derive"
VALIDATE = "validate"
SEALED = "sealed"
OPEN_CAPTURES = (DERIVE, VALIDATE)

MIXED_COLUMNS = 12
SIGNAL_STRENGTH = (0.7, 1.2)
BACKGROUND_STRENGTH = (0.2, 0.6)
WEIGHT_NOISE = 0.08
OUTPUT_NOISE = 0.05
REPEAT_GAIN = (0.1, 1.0)
TOPIC_GAIN = (0.0, 0.8)
#: Each firing is its gain times a draw from this range.
FIRING_JITTER = (0.7, 1.3)
MIXED_REST_HIGH = 0.1
REST_HIGH = 0.5

#: The noisy variant of LQL-LAB-5: more writers, wider firing jitter, and a
#: gain multiplier drawn once per prompt and column, so prompts differ and a
#: capture of a few prompts is a noisy sample of the trade-off.
NOISY_MODEL_NAME = "synthetic-overlap-noisy"
VARIANTS = {
    MODEL_NAME: {"mixed": MIXED_COLUMNS, "jitter": FIRING_JITTER, "prompt_effect": None, "stream": 0},
    NOISY_MODEL_NAME: {"mixed": 16, "jitter": (0.5, 1.5), "prompt_effect": (0.8, 1.2), "stream": 100},
}

_ONSETS = (4, 8)
CAPTURE_PROMPTS = {DERIVE: 8, VALIDATE: 8, SEALED: 16}
_STREAMS = {"geometry": 11, "weights": 12, DERIVE: 13, VALIDATE: 14, SEALED: 15}


class _Rng(fixture2._Rng):
    def __init__(self, seed, stream, offset=0):
        self.state = (seed ^ ((_STREAMS[stream] + offset) * fixture2._STREAM_MIX)) & features.MASK64


def _geometry(seed, variant):
    rng = _Rng(seed, "geometry", variant["stream"])

    def draw():
        return [rng.uniform(-1.0, 1.0) for _ in range(HIDDEN)]

    shared = fixture2._unit(draw())
    background = fixture2._unit(fixture2._without(draw(), shared))
    order = list(range(INTERMEDIATE))
    for i in range(INTERMEDIATE - 1, 0, -1):
        j = rng.below(i + 1)
        order[i], order[j] = order[j], order[i]
    mixed = sorted(order[: variant["mixed"]])
    gains = {
        j: {"repeat": rng.uniform(*REPEAT_GAIN), "topic": rng.uniform(*TOPIC_GAIN)} for j in mixed
    }
    return shared, background, gains


def _weights(seed, shared, background, gains, variant):
    rng = _Rng(seed, "weights", variant["stream"])
    columns = []
    for j in range(INTERMEDIATE):
        strength = rng.uniform(*BACKGROUND_STRENGTH)
        column = [strength * background[r] + rng.uniform(-WEIGHT_NOISE, WEIGHT_NOISE) for r in range(HIDDEN)]
        if j in gains:
            signal = rng.uniform(*SIGNAL_STRENGTH)
            column = [column[r] + signal * shared[r] for r in range(HIDDEN)]
        columns.append(column)
    return [
        n._to_bf16_rational(columns[j][r], n.PROFILE_RNE1)
        for r in range(HIDDEN)
        for j in range(INTERMEDIATE)
    ]


def _capture(seed, name, weights, gains, variant, model_name):
    rng = _Rng(seed, name, variant["stream"])
    jitter, prompt_effect = variant["jitter"], variant["prompt_effect"]
    values = [n.bf16_to_f64(b) for b in weights]
    plan = [(topic, onset) for topic in "ab" for onset in _ONSETS] * (CAPTURE_PROMPTS[name] // 4)
    rows = []
    for index, (topic, onset) in enumerate(plan):
        effect = {
            j: (rng.uniform(*prompt_effect), rng.uniform(*prompt_effect)) if prompt_effect else (1.0, 1.0)
            for j in gains
        }
        for position in range(POSITIONS):
            label = "repeat" if position >= onset else "novel"
            act = [rng.uniform(0.0, REST_HIGH) for _ in range(INTERMEDIATE)]
            for j, gain in gains.items():
                act[j] = rng.uniform(0.0, MIXED_REST_HIGH)
                if label == "repeat":
                    act[j] = act[j] + gain["repeat"] * effect[j][0] * rng.uniform(*jitter)
                if topic == "a":
                    act[j] = act[j] + gain["topic"] * effect[j][1] * rng.uniform(*jitter)
            out = []
            for r in range(HIDDEN):
                total = 0.0
                for j in range(INTERMEDIATE):
                    total = total + values[r * INTERMEDIATE + j] * act[j]
                out.append(total + rng.uniform(-OUTPUT_NOISE, OUTPUT_NOISE))
            rows.append(
                {
                    "id": len(rows),
                    "prompt": f"{name[0]}{index:02d}",
                    "position": position,
                    "label": label,
                    "topic": topic,
                    "planes": {
                        PLANE: [n.f64_to_hex(x) for x in out],
                        INPUT_PLANE: [n.f64_to_hex(x) for x in act],
                    },
                }
            )
    return {
        "name": name,
        "model": model_name,
        "planes": {PLANE: HIDDEN, INPUT_PLANE: INTERMEDIATE},
        "default_plane": PLANE,
        "inputs": {TENSOR: INPUT_PLANE},
        "rows": rows,
    }


def build(seed, model_name=MODEL_NAME):
    """Return the model, all three captures and the ground truth for `seed`."""
    variant = VARIANTS[model_name]
    shared, background, gains = _geometry(seed, variant)
    weights = _weights(seed, shared, background, gains, variant)
    model = {
        "name": model_name,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_layers": 1,
        "tensors": {
            TENSOR: {
                "shape": [HIDDEN, INTERMEDIATE],
                "bf16": [n.bf16_to_hex(b) for b in weights],
                "sha256": n.tensor_sha256(weights),
            }
        },
    }
    captures = {
        name: _capture(seed, name, weights, gains, variant, model_name) for name in CAPTURE_PROMPTS
    }
    truth = {"shared": shared, "background": background, "gains": gains}
    return {"model": model, "captures": captures, "truth": truth}
