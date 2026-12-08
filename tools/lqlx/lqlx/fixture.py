"""The synthetic BF16 model the lab runs on.

One MLP down-projection `W` of shape `[HIDDEN, INTERMEDIATE]` in BF16, and
one capture of labelled activations. Everything is drawn from SplitMix64, so
the fixture is identical on every machine.

The world it models:

- a hidden direction is written by `WRITERS` neurons, which fire harder on
  `repeat` positions than on `novel` ones;
- the capture's `mlp_out` plane is exactly `W . mlp_act` plus small noise,
  computed sequentially in binary64 from the final BF16 weights;
- one extra neuron, `PLANTED_COLUMN`, writes the direction strongly but never
  fires in the capture. Its column is tuned so that removing the feature
  direction with scale 2 leaves one element whose exact BF16 result cannot be
  reached from the base by any single f32 delta. That is the case the S3-P1
  agent hit at L15 (679, 209), built deliberately.
"""

import math

from . import features
from . import numerics as n

MODEL_NAME = "synthetic-bf16"
CAPTURE_NAME = "labelled-activations"
TENSOR = "layers.0.mlp.down_proj"
TENSOR_SHORT = "mlp.down_proj"
HIDDEN = 16
INTERMEDIATE = 24
WRITERS = (1, 4, 6, 9, 13, 17, 20, 22)
PLANTED_COLUMN = 11
PROMPTS = 6
POSITIONS = 12
SEED = 0x5EED_2026_1110
PLANE = "mlp_out"
INPUT_PLANE = "mlp_act"
POSITIVE = ("label", "repeat")
NEGATIVE = ("label", "novel")
#: The scale the planted column is tuned for.
PLANTED_ALPHA = 2.0
PLANTED_MAGNITUDE = 1.5
WEIGHT_RANGE = 0.25
NOISE_RANGE = 0.05
MAX_TUNED_ROWS = 6


class _Rng:
    def __init__(self, seed):
        self.state = seed & features.MASK64

    def unit(self):
        """A binary64 in [0, 1) with 53 random bits."""
        self.state, draw = features.splitmix64(self.state)
        return (draw >> 11) * (1.0 / (1 << 53))

    def uniform(self, low, high):
        return low + (high - low) * self.unit()


def _to_bf16(x):
    return n._to_bf16_rational(x, n.PROFILE_RNE1)


def _capture_rows(rng, weights):
    rows = []
    row_id = 0
    for prompt in range(PROMPTS):
        onset = 4 + prompt % 4  # the position where this prompt starts repeating
        for position in range(POSITIONS):
            label = "repeat" if position >= onset else "novel"
            act = [rng.uniform(0.0, 0.5) for _ in range(INTERMEDIATE)]
            if label == "repeat":
                for j in WRITERS:
                    act[j] = act[j] + rng.uniform(0.5, 1.0)
            act[PLANTED_COLUMN] = 0.0  # dead on this capture
            out = []
            for r in range(HIDDEN):
                total = 0.0
                for j in range(INTERMEDIATE):
                    total = total + n.bf16_to_f64(weights[r * INTERMEDIATE + j]) * act[j]
                out.append(total + rng.uniform(-NOISE_RANGE, NOISE_RANGE))
            rows.append(
                {
                    "id": row_id,
                    "prompt": f"p{prompt:02d}",
                    "position": position,
                    "label": label,
                    "planes": {PLANE: out, INPUT_PLANE: act},
                }
            )
            row_id += 1
    return rows


def _plant(weights, u):
    """Tune `PLANTED_COLUMN` so one result is out of reach of an f32 delta.

    Returns the planted row. The column's other entries are refined one at a
    time, largest `|u|` first, until the element at the planted row cancels
    to a nonzero value far below the f32 quantum of its base.
    """
    j = PLANTED_COLUMN
    star = max(range(HIDDEN), key=lambda r: abs(u[r]))
    weights[star * INTERMEDIATE + j] = _to_bf16(math.copysign(PLANTED_MAGNITUDE, u[star]))
    w_star = n.bf16_to_f64(weights[star * INTERMEDIATE + j])
    target = w_star / (PLANTED_ALPHA * u[star])

    def projection():
        return n.column_projection(weights, HIDDEN, INTERMEDIATE, u, j)

    def planted_ok():
        new = n.remove_direction(
            weights, HIDDEN, INTERMEDIATE, u, PLANTED_ALPHA, [j], n.PROFILE_RNE1
        )[star * INTERMEDIATE + j]
        nonzero = new & ~n.BF16_SIGN_BIT != 0
        return nonzero and n.f32_delta_for(weights[star * INTERMEDIATE + j], new) is None

    order = sorted((r for r in range(HIDDEN) if r != star), key=lambda r: -abs(u[r]))
    for r in order[:MAX_TUNED_ROWS]:
        index = r * INTERMEDIATE + j
        weights[index] = 0
        ideal = (target - projection()) / u[r]
        centre = _to_bf16(ideal)
        best = None
        for bits in (centre - 1, centre, centre + 1):
            if bits < 0 or not n.bf16_is_finite(bits):
                continue
            weights[index] = bits
            miss = abs(projection() - target)
            if best is None or miss < best[0]:
                best = (miss, bits)
        weights[index] = best[1]
        if planted_ok():
            return star
    raise RuntimeError("the fixture could not plant an f32-inexpressible element")


def build():
    """Return `(model, capture, facts)` as plain JSON-ready values."""
    rng = _Rng(SEED)
    direction = [rng.uniform(-1.0, 1.0) for _ in range(HIDDEN)]
    norm = math.sqrt(sum(x * x for x in direction))
    direction = [x / norm for x in direction]

    weights = []
    for r in range(HIDDEN):
        for j in range(INTERMEDIATE):
            value = rng.uniform(-WEIGHT_RANGE, WEIGHT_RANGE)
            if j in WRITERS:
                value = value + rng.uniform(0.6, 1.2) * direction[r]
            weights.append(_to_bf16(value))

    rows = _capture_rows(rng, weights)
    u, _ = features.derive(rows, PLANE, POSITIVE, NEGATIVE)
    planted_row = _plant(weights, u)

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
    capture = {
        "name": CAPTURE_NAME,
        "model": MODEL_NAME,
        "planes": {PLANE: HIDDEN, INPUT_PLANE: INTERMEDIATE},
        "default_plane": PLANE,
        "inputs": {TENSOR: INPUT_PLANE},
        "rows": [
            {
                **{k: row[k] for k in ("id", "prompt", "position", "label")},
                "planes": {
                    name: [n.f64_to_hex(x) for x in values]
                    for name, values in row["planes"].items()
                },
            }
            for row in rows
        ],
    }
    facts = {"planted_element": [planted_row, PLANTED_COLUMN], "planted_alpha": PLANTED_ALPHA}
    return model, capture, facts
