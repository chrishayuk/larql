"""VLP structured-op numerics, two independent routes.

The contract is `conformance/vlp-numerics/v1/SPEC.md`. This module implements
`remove_direction` twice, sharing no arithmetic:

- route A (`NATIVE`): CPython binary64 `*` and `+` (one IEEE operation each, no
  FMA), with BF16 rounding done exactly in rational arithmetic;
- route B (`RATIONAL`): every product and sum computed exactly as a
  `Fraction` and rounded once to binary64, with BF16 rounding done by
  `frexp` and round-half-even.

The compiler uses route A and the verifier uses route B. Both are checked
against the frozen golden vectors.
"""

import hashlib
import math
import struct
from fractions import Fraction

PROFILE_RNE1 = "f64-seq-rne1/v1"
PROFILE_RNE2 = "f64-seq-rne2/v1"
PROFILES = (PROFILE_RNE1, PROFILE_RNE2)

BF16_PRECISION = 8
BF16_EMIN = -126
BF16_EMAX = 127
BF16_BIAS = 127
BF16_MANTISSA_BITS = BF16_PRECISION - 1
BF16_SIGN_BIT = 1 << 15
BF16_EXPONENT_MASK = 0xFF
BF16_MANTISSA_MASK = (1 << BF16_MANTISSA_BITS) - 1
BF16_HEX_DIGITS = 4
F64_HEX_DIGITS = 16
F32_MAX = Fraction(2) ** 128  # the first magnitude that overflows binary32

NATIVE = "native-f64"
RATIONAL = "rational"


class Refusal(Exception):
    """An op that produces no output, with the contract's refusal code."""

    def __init__(self, code, detail=""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


# ── encodings ───────────────────────────────────────────────────────────


def f64_to_hex(x):
    return struct.pack(">d", x).hex()


def hex_to_f64(text):
    if len(text) != F64_HEX_DIGITS:
        raise ValueError(f"an f64 operand is {F64_HEX_DIGITS} hex digits, got {text!r}")
    return struct.unpack(">d", bytes.fromhex(text))[0]


def bf16_to_hex(bits):
    return f"{bits:0{BF16_HEX_DIGITS}x}"


def hex_to_bf16(text):
    if len(text) != BF16_HEX_DIGITS:
        raise ValueError(f"a BF16 value is {BF16_HEX_DIGITS} hex digits, got {text!r}")
    return int(text, 16)


def bf16_is_finite(bits):
    return (bits >> BF16_MANTISSA_BITS) & BF16_EXPONENT_MASK != BF16_EXPONENT_MASK


def bf16_to_f64(bits):
    """Widen BF16 bits exactly to a binary64 value. Finite inputs only."""
    sign = -1.0 if bits & BF16_SIGN_BIT else 1.0
    exponent = (bits >> BF16_MANTISSA_BITS) & BF16_EXPONENT_MASK
    mantissa = bits & BF16_MANTISSA_MASK
    if exponent == BF16_EXPONENT_MASK:
        raise ValueError("non-finite BF16")
    if exponent == 0:
        magnitude = math.ldexp(mantissa, BF16_EMIN - BF16_MANTISSA_BITS)
    else:
        magnitude = math.ldexp(
            (1 << BF16_MANTISSA_BITS) | mantissa,
            exponent - BF16_BIAS - BF16_MANTISSA_BITS,
        )
    return math.copysign(magnitude, sign)


def tensor_sha256(bits):
    """sha256 over BF16 values as little-endian 2-byte words, row-major."""
    return hashlib.sha256(struct.pack(f"<{len(bits)}H", *bits)).hexdigest()


def f64_vector_sha256(values):
    """sha256 over binary64 values as little-endian 8-byte words."""
    return hashlib.sha256(struct.pack(f"<{len(values)}d", *values)).hexdigest()


# ── BF16 rounding, route A: exact rational ──────────────────────────────


def _floor_log2(a):
    exponent = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** exponent > a:
        exponent -= 1
    return exponent


def _round_magnitude(a, precision, emin):
    """Round a positive rational to `precision` bits, ties to even, gradual underflow."""
    exponent = max(_floor_log2(a), emin)
    quantum = Fraction(2) ** (exponent - precision + 1)
    scaled = a / quantum
    steps = scaled.numerator // scaled.denominator
    remainder = scaled - steps
    half = Fraction(1, 2)
    if remainder > half or (remainder == half and steps % 2 == 1):
        steps += 1
    return steps * quantum


def _bf16_bits_from_magnitude(magnitude, negative):
    sign = BF16_SIGN_BIT if negative else 0
    if magnitude == 0:
        return sign
    if magnitude >= Fraction(2) ** (BF16_EMAX + 1):
        raise Refusal("overflow", "the BF16 result is out of range")
    subnormal_quantum = Fraction(2) ** (BF16_EMIN - BF16_MANTISSA_BITS)
    exponent = _floor_log2(magnitude)
    if exponent < BF16_EMIN:
        return sign | int(magnitude / subnormal_quantum)
    mantissa = int((magnitude / Fraction(2) ** exponent - 1) * (1 << BF16_MANTISSA_BITS))
    return sign | ((exponent + BF16_BIAS) << BF16_MANTISSA_BITS) | mantissa


def _to_bf16_rational(x, profile):
    negative = math.copysign(1.0, x) < 0
    magnitude = Fraction(abs(x))
    if magnitude == 0:
        return BF16_SIGN_BIT if negative else 0
    if profile == PROFILE_RNE2:
        magnitude = _round_magnitude(magnitude, 24, -126)
        if magnitude >= F32_MAX:
            raise Refusal("overflow", "the f32 step of the chain is out of range")
        if magnitude == 0:
            return BF16_SIGN_BIT if negative else 0
    return _bf16_bits_from_magnitude(
        _round_magnitude(magnitude, BF16_PRECISION, BF16_EMIN), negative
    )


# ── BF16 rounding, route B: frexp and round-half-even ───────────────────


def _to_bf16_frexp(x, profile):
    if profile == PROFILE_RNE2:
        try:
            x = struct.unpack("<f", struct.pack("<f", x))[0]
        except OverflowError:
            raise Refusal("overflow", "the f32 step of the chain is out of range") from None
        if math.isinf(x):
            raise Refusal("overflow", "the f32 step of the chain is out of range")
    sign = BF16_SIGN_BIT if math.copysign(1.0, x) < 0 else 0
    magnitude = abs(x)
    if magnitude == 0.0:
        return sign
    fraction, exponent = math.frexp(magnitude)  # magnitude = fraction * 2**exponent
    unbiased = exponent - 1
    if unbiased < BF16_EMIN:
        steps = round(math.ldexp(magnitude, -(BF16_EMIN - BF16_MANTISSA_BITS)))
        return sign | steps  # 128 steps is the smallest normal, by construction
    steps = round(math.ldexp(fraction, BF16_PRECISION))
    if steps == 1 << BF16_PRECISION:
        steps >>= 1
        unbiased += 1
    if unbiased > BF16_EMAX:
        raise Refusal("overflow", "the BF16 result is out of range")
    return (
        sign
        | ((unbiased + BF16_BIAS) << BF16_MANTISSA_BITS)
        | (steps - (1 << BF16_MANTISSA_BITS))
    )


# ── binary64 arithmetic, route A: native ────────────────────────────────


def _check_finite(x):
    if math.isinf(x) or math.isnan(x):
        raise Refusal("non_finite_intermediate", "a binary64 operation overflowed")
    return x


def _mul_native(a, b):
    return _check_finite(a * b)


def _add_native(a, b):
    return _check_finite(a + b)


# ── binary64 arithmetic, route B: exact then one rounding ───────────────


def _round_rational_to_f64(exact):
    try:
        return float(exact)  # int/int true division is correctly rounded
    except OverflowError:
        raise Refusal("non_finite_intermediate", "a binary64 operation overflowed") from None


def _mul_rational(a, b):
    exact = Fraction(a) * Fraction(b)
    negative = (math.copysign(1.0, a) < 0) != (math.copysign(1.0, b) < 0)
    if exact == 0:
        return -0.0 if negative else 0.0
    rounded = _round_rational_to_f64(exact)
    if rounded == 0.0:  # underflow keeps the sign of the exact value
        return -0.0 if negative else 0.0
    return rounded


def _add_rational(a, b):
    exact = Fraction(a) + Fraction(b)
    if exact == 0:
        both_negative = math.copysign(1.0, a) < 0 and math.copysign(1.0, b) < 0
        return -0.0 if (both_negative and a == 0.0 and b == 0.0) else 0.0
    rounded = _round_rational_to_f64(exact)
    if rounded == 0.0:
        return -0.0 if exact < 0 else 0.0
    return rounded


ROUTES = {
    NATIVE: (_mul_native, _add_native, _to_bf16_rational),
    RATIONAL: (_mul_rational, _add_rational, _to_bf16_frexp),
}


# ── the ops ─────────────────────────────────────────────────────────────


def column_projection(base, rows, cols, u, column, route=NATIVE):
    """`c = sum_r u[r] * W[r, column]`, sequential in r from +0."""
    mul, add, _ = ROUTES[route]
    c = 0.0
    for r in range(rows):
        c = add(c, mul(u[r], bf16_to_f64(base[r * cols + column])))
    return c


def remove_direction(base, rows, cols, u, alpha, columns, profile, route=NATIVE):
    """`W[:, S] <- W[:, S] - alpha * u * (u^T W[:, S])` under `profile`.

    `base` is row-major BF16 bits. Returns the new row-major bits; elements
    outside the listed columns keep their exact base bits.
    """
    if profile not in PROFILES:
        raise Refusal("numerics_invalid", f"unknown numerics profile {profile!r}")
    if len(base) != rows * cols or len(u) != rows:
        raise Refusal("shape_invalid", "operand shapes do not match the tensor")
    if not columns or any(b <= a for a, b in zip(columns, columns[1:])):
        raise Refusal("columns_invalid", "columns must be non-empty and strictly increasing")
    if columns[-1] >= cols or columns[0] < 0:
        raise Refusal("columns_invalid", "a column is outside the tensor")
    if any(math.isinf(x) or math.isnan(x) for x in list(u) + [alpha]):
        raise Refusal("non_finite_operand", "u and alpha must be finite")
    for j in columns:
        for r in range(rows):
            if not bf16_is_finite(base[r * cols + j]):
                raise Refusal("non_finite_operand", f"base element ({r}, {j}) is not finite")

    mul, add, to_bf16 = ROUTES[route]
    out = list(base)
    for j in columns:
        w = [bf16_to_f64(base[r * cols + j]) for r in range(rows)]
        c = 0.0
        for r in range(rows):
            c = add(c, mul(u[r], w[r]))
        for r in range(rows):
            out[r * cols + j] = to_bf16(add(w[r], -mul(mul(alpha, u[r]), c)), profile)
    return out


# ── what one f32 delta per element can and cannot express ───────────────

F32_NEIGHBOURS_TRIED = 4


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_neighbours(x, count):
    """`x` rounded to f32, and `count` f32 values on each side of it."""
    centre = struct.unpack("<I", struct.pack("<f", x))[0]
    values = []
    for step in range(-count, count + 1):
        bits = centre + step
        if 0 <= bits <= 0xFFFFFFFF:
            value = struct.unpack("<f", struct.pack("<I", bits))[0]
            if not (math.isinf(value) or math.isnan(value)):
                values.append(value)
    return values


def f32_delta_for(old_bits, new_bits):
    """An f32 delta `d` with `RNE_bf16(old + d) == new`, or None if none exists.

    This is the delta-encoded patch contract: the sum is exact in binary64 and
    rounded once to BF16. The search covers the f32 value nearest `new - old`
    and its neighbours, which is every candidate that can round to `new`.
    """
    old = bf16_to_f64(old_bits)
    new = bf16_to_f64(new_bits)
    for delta in _f32_neighbours(new - old, F32_NEIGHBOURS_TRIED):
        try:
            if _to_bf16_rational(old + delta, PROFILE_RNE1) == new_bits:
                return delta
        except Refusal:
            continue
    return None
