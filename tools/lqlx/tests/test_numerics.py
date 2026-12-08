"""Both arithmetic routes reproduce the frozen VLP golden vectors."""

import json
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lqlx import numerics as n  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
VECTORS = os.path.join(REPO, "conformance", "vlp-numerics", "v1", "vectors.json")
#: Refusals the op computes itself; parse-level refusals belong to a patch reader.
COMPUTED_REFUSALS = {"non_finite_intermediate", "overflow"}
ROUND_TRIP_SAMPLES = 20000
SEED = 20261110


def remove_direction_cases():
    with open(VECTORS, encoding="utf-8") as handle:
        cases = json.load(handle)["cases"]
    for case in cases:
        op = case["op"]
        if op["kind"] != "remove_direction" or op.get("numerics") not in n.PROFILES:
            continue
        if op["fixups"] or case.get("tensor_role"):
            continue
        yield case


def run_case(case, route):
    op = case["op"]
    rows, cols = op["shape"]
    return n.remove_direction(
        [n.hex_to_bf16(x) for x in case["base"]["bf16"]],
        rows,
        cols,
        [n.hex_to_f64(x) for x in op["u"]],
        n.hex_to_f64(op["alpha"]),
        op["columns"],
        op["numerics"],
        route=route,
    )


class GoldenVectors(unittest.TestCase):
    def check(self, route):
        produced = refused = 0
        for case in remove_direction_cases():
            expect = case["expect"]
            if "bf16" in expect:
                bits = run_case(case, route)
                self.assertEqual([n.bf16_to_hex(b) for b in bits], expect["bf16"], case["id"])
                self.assertEqual(n.tensor_sha256(bits), expect["sha256"], case["id"])
                produced += 1
            elif expect["refuse"] in COMPUTED_REFUSALS:
                with self.assertRaises(n.Refusal, msg=case["id"]) as caught:
                    run_case(case, route)
                self.assertEqual(caught.exception.code, expect["refuse"], case["id"])
                refused += 1
        self.assertGreaterEqual(produced, 10, "the suite must exercise real cases")
        self.assertGreaterEqual(refused, 1)

    def test_the_native_route_reproduces_every_case(self):
        self.check(n.NATIVE)

    def test_the_rational_route_reproduces_every_case(self):
        self.check(n.RATIONAL)


class TheTwoRoundersAgree(unittest.TestCase):
    def test_on_random_and_boundary_values(self):
        rng = random.Random(SEED)
        values = [0.0, -0.0, 5e-324, 2.0**-133, 2.0**-134, 1.5 * 2.0**-133, 2.0**-126]
        for _ in range(ROUND_TRIP_SAMPLES):
            values.append(rng.uniform(-1, 1) * 2.0 ** rng.randint(-140, 120))
            bits = rng.getrandbits(16)
            if n.bf16_is_finite(bits):
                value = n.bf16_to_f64(bits)
                values.extend([value, value * (1 + 2.0**-9), value * (1 - 2.0**-9)])
        for profile in n.PROFILES:
            for value in values:
                self.assertEqual(
                    n._to_bf16_rational(value, profile),
                    n._to_bf16_frexp(value, profile),
                    (value.hex(), profile),
                )

    def test_bf16_values_round_trip(self):
        for bits in range(1 << 16):
            if n.bf16_is_finite(bits):
                self.assertEqual(n._to_bf16_rational(n.bf16_to_f64(bits), n.PROFILE_RNE1), bits)


class F32Delta(unittest.TestCase):
    def test_an_ordinary_change_is_expressible(self):
        old, new = n.hex_to_bf16("3e84"), n.hex_to_bf16("3e7c")
        delta = n.f32_delta_for(old, new)
        self.assertIsNotNone(delta)

    def test_a_tiny_result_beside_a_large_base_is_not(self):
        # The S3-P1 element: base -0.0019073486328125, intended about 5.79e-9.
        old = n._to_bf16_rational(-0.0019073486328125, n.PROFILE_RNE1)
        new = n._to_bf16_rational(5.791662260890007e-09, n.PROFILE_RNE1)
        self.assertIsNone(n.f32_delta_for(old, new))


if __name__ == "__main__":
    unittest.main()
