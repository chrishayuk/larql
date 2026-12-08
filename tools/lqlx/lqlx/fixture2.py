"""The two-signal fixture of LQL-LAB-2: selective intervention.

One MLP down-projection `W` of shape `[HIDDEN, INTERMEDIATE]` in BF16 and
three captures. The layer writes three things:

- a **target** direction `t`, written on `repeat` positions;
- a **preserved** direction `p`, written on prompts whose `topic` is `a`;
- a **background** direction, written by every column on every row.

`t` and `p` are not orthogonal (`TARGET_PRESERVE_COSINE`). The columns have
hidden roles:

- `target`: write `t`, fire on `repeat` rows and are nearly silent elsewhere;
- `sleeper`: write `t`, fire harder on `repeat` rows, but are exactly zero
  on the `derive` capture;
- `bystander`: write `t` and fire hard on every row, so what they write is
  not associated with `repeat`;
- `preserve`: write `p`, fire harder on topic `a`;
- the rest write only the background.

The `derive` capture is confounded: topic `a` prompts start repeating early
and topic `b` prompts late, so a pooled repeat-minus-novel difference mixes
`p` into `t`. The `validate` and `sealed` captures cross topic with onset.

Everything is drawn from SplitMix64 streams keyed by one seed. The roles,
the directions and the `sealed` capture are ground truth: `build` returns
them, and a lab root never holds them.
"""

import math

from . import features
from . import numerics as n

MODEL_NAME = "synthetic-two-signal"
TENSOR = "layers.0.mlp.down_proj"
HIDDEN = 16
INTERMEDIATE = 32
POSITIONS = 12
PLANE = "mlp_out"
INPUT_PLANE = "mlp_act"

DERIVE = "derive"
VALIDATE = "validate"
SEALED = "sealed"
OPEN_CAPTURES = (DERIVE, VALIDATE)

ROLE_COUNTS = (("target", 6), ("sleeper", 2), ("bystander", 2), ("preserve", 6))
TARGET_PRESERVE_COSINE = 0.3
SIGNAL_STRENGTH = (0.7, 1.2)
BACKGROUND_STRENGTH = (0.2, 0.6)
WEIGHT_NOISE = 0.08
OUTPUT_NOISE = 0.05
BOOST = (0.5, 1.0)
SLEEPER_BOOST = (0.8, 1.4)
BYSTANDER_ACTIVITY = (0.9, 1.3)
#: Target and sleeper columns are selective: nearly silent off `repeat`.
SELECTIVE_REST_HIGH = 0.1

#: Per capture: `(topic, onset)` for each prompt, the top of the resting
#: activation range, and whether the sleeper columns are awake.
_EARLY, _LATE = 3, 9
CAPTURE_PLANS = {
    DERIVE: {
        "prompts": [("a", _EARLY)] * 4 + [("b", _LATE)] * 4,
        "rest_high": 0.5,
        "sleepers_awake": False,
    },
    VALIDATE: {
        "prompts": [(topic, onset) for topic in "ab" for onset in (4, 8)] * 2,
        "rest_high": 0.5,
        "sleepers_awake": True,
    },
    SEALED: {
        "prompts": [(topic, onset) for topic in "ab" for onset in (3, 5, 7, 9)] * 2,
        "rest_high": 0.6,
        "sleepers_awake": True,
    },
}
#: Stream ids, mixed into the seed so each part of the fixture is independent
#: of how many draws the others take.
_STREAMS = {"geometry": 1, "weights": 2, DERIVE: 3, VALIDATE: 4, SEALED: 5}
_STREAM_MIX = 0x9E37_79B9_7F4A_7C15


class _Rng:
    def __init__(self, seed, stream):
        self.state = (seed ^ (_STREAMS[stream] * _STREAM_MIX)) & features.MASK64

    def unit(self):
        self.state, draw = features.splitmix64(self.state)
        return (draw >> 11) * (1.0 / (1 << 53))

    def uniform(self, low, high):
        return low + (high - low) * self.unit()

    def below(self, bound):
        self.state, draw = features.splitmix64(self.state)
        return draw % bound


def _unit(vector):
    norm = math.sqrt(features.dot(vector, vector))
    return [x / norm for x in vector]


def _without(vector, *directions):
    """`vector` with its components along each unit direction removed, in order."""
    for d in directions:
        overlap = features.dot(vector, d)
        vector = [x - overlap * y for x, y in zip(vector, d)]
    return vector


def _geometry(seed):
    rng = _Rng(seed, "geometry")

    def draw():
        return [rng.uniform(-1.0, 1.0) for _ in range(HIDDEN)]

    target = _unit(draw())
    across = _unit(_without(draw(), target))
    sine = math.sqrt(1.0 - TARGET_PRESERVE_COSINE**2)
    preserve = _unit([TARGET_PRESERVE_COSINE * a + sine * b for a, b in zip(target, across)])
    background = _unit(_without(draw(), target, across))

    order = list(range(INTERMEDIATE))
    for i in range(INTERMEDIATE - 1, 0, -1):
        j = rng.below(i + 1)
        order[i], order[j] = order[j], order[i]
    roles, cursor = {}, 0
    for role, count in ROLE_COUNTS:
        roles[role] = sorted(order[cursor : cursor + count])
        cursor += count
    return target, preserve, background, roles


def _weights(seed, target, preserve, background, roles):
    rng = _Rng(seed, "weights")
    writes = {j: target for role in ("target", "sleeper", "bystander") for j in roles[role]}
    writes.update({j: preserve for j in roles["preserve"]})
    columns = []
    for j in range(INTERMEDIATE):
        strength = rng.uniform(*BACKGROUND_STRENGTH)
        column = [strength * background[r] + rng.uniform(-WEIGHT_NOISE, WEIGHT_NOISE) for r in range(HIDDEN)]
        if j in writes:
            signal = rng.uniform(*SIGNAL_STRENGTH)
            column = [column[r] + signal * writes[j][r] for r in range(HIDDEN)]
        columns.append(column)
    return [
        n._to_bf16_rational(columns[j][r], n.PROFILE_RNE1)
        for r in range(HIDDEN)
        for j in range(INTERMEDIATE)
    ]


def _capture(seed, name, weights, roles):
    plan = CAPTURE_PLANS[name]
    rng = _Rng(seed, name)
    values = [n.bf16_to_f64(b) for b in weights]
    rows = []
    for index, (topic, onset) in enumerate(plan["prompts"]):
        for position in range(POSITIONS):
            label = "repeat" if position >= onset else "novel"
            act = [rng.uniform(0.0, plan["rest_high"]) for _ in range(INTERMEDIATE)]
            for j in roles["target"] + roles["sleeper"]:
                act[j] = rng.uniform(0.0, SELECTIVE_REST_HIGH)
            for j in roles["target"]:
                if label == "repeat":
                    act[j] = act[j] + rng.uniform(*BOOST)
            for j in roles["sleeper"]:
                if not plan["sleepers_awake"]:
                    act[j] = 0.0
                elif label == "repeat":
                    act[j] = act[j] + rng.uniform(*SLEEPER_BOOST)
            for j in roles["bystander"]:
                act[j] = rng.uniform(*BYSTANDER_ACTIVITY)
            for j in roles["preserve"]:
                if topic == "a":
                    act[j] = act[j] + rng.uniform(*BOOST)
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
        "model": MODEL_NAME,
        "planes": {PLANE: HIDDEN, INPUT_PLANE: INTERMEDIATE},
        "default_plane": PLANE,
        "inputs": {TENSOR: INPUT_PLANE},
        "rows": rows,
    }


def build(seed):
    """Return the model, all three captures and the ground truth for `seed`."""
    target, preserve, background, roles = _geometry(seed)
    weights = _weights(seed, target, preserve, background, roles)
    model = {
        "name": MODEL_NAME,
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
    captures = {name: _capture(seed, name, weights, roles) for name in CAPTURE_PLANS}
    truth = {"target": target, "preserve": preserve, "background": background, "roles": roles}
    return {"model": model, "captures": captures, "truth": truth}
