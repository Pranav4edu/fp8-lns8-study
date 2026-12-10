"""
FP8 E4M3 adder: 1 sign bit, 4 exponent bits, 3 mantissa bits.

Format (OCP 8-bit floating point, E4M3):
  - Exponent bias 7.
  - Exponent field 0 = subnormal:  (-1)^s * 0.mmm * 2^-6
  - Exponent field 1..15 = normal: (-1)^s * 1.mmm * 2^(e-7)
  - No infinities. S.1111.111 (0x7F / 0xFF) is NaN.
  - Largest finite value: S.1111.110 = +/-448. Smallest subnormal: 2^-9.

Addition rounds to nearest, ties to even. A result that rounds past 448 becomes
NaN (OCP non-saturating mode), or clamps to +/-448 with saturate=True.
x + (-x) gives +0; (-0) + (-0) gives -0.

How it works: every E4M3 value is an integer multiple of 2^-9, and the largest
is 448 = 229376 * 2^-9. So each operand is converted to an exact integer in units
of 2^-9, the two integers are added exactly, and the sum is rounded once.
That makes the result correctly rounded by construction, with no guard-bit
bookkeeping between steps.
"""

from fractions import Fraction

NAN = 0x7F
MAX_FINITE = 0x7E  # 448 (positive)


def is_nan(x: int) -> bool:
    return (x & 0x7F) == 0x7F


def _to_fixed(x: int) -> int:
    """E4M3 code -> signed integer in units of 2^-9 (exact). x must not be NaN."""
    sign = (x >> 7) & 1
    exp = (x >> 3) & 0xF
    man = x & 0x7
    if exp == 0:
        mag = man                       # 0.mmm * 2^-6 = mmm * 2^-9
    else:
        mag = (8 | man) << (exp - 1)    # 1.mmm * 2^(e-7) = 1mmm * 2^(e-10)
    return -mag if sign else mag


def _from_fixed(mag: int, sign: int, saturate: bool) -> int:
    """Round a non-negative integer (units of 2^-9) to E4M3, ties to even."""
    if mag < 16:
        # Subnormals and exponent field 1 are exact: the code is just the value.
        code = mag
    else:
        p = mag.bit_length() - 1        # position of the leading 1
        shift = p - 3                   # keep 4 significant bits: 1.mmm
        kept = mag >> shift
        guard = (mag >> (shift - 1)) & 1
        sticky = (mag & ((1 << (shift - 1)) - 1)) != 0
        round_up = guard and (sticky or (kept & 1))
        exp = p - 2
        # Exponent and mantissa sit side by side, so a rounding carry out of
        # the mantissa moves into the exponent on its own.
        code = (exp << 3 | (kept & 0x7)) + round_up
    if code > MAX_FINITE:               # overflow (also catches exp >= 16)
        if not saturate:
            return NAN
        code = MAX_FINITE
    return (sign << 7) | code


def fp8_add(a: int, b: int, saturate: bool = False) -> int:
    """Add two E4M3 values given as 8-bit integer codes; returns an 8-bit code."""
    if not (0 <= a <= 0xFF and 0 <= b <= 0xFF):
        raise ValueError("inputs must be 8-bit codes (0..255)")
    if is_nan(a) or is_nan(b):
        return NAN
    total = _to_fixed(a) + _to_fixed(b)
    if total == 0:
        # Exact zero: -0 only when both inputs are negative (i.e. both -0).
        return ((a >> 7) & (b >> 7)) << 7
    return _from_fixed(abs(total), int(total < 0), saturate)


def fp8_sub(a: int, b: int, saturate: bool = False) -> int:
    """a - b, by flipping the sign of b (NaN stays NaN)."""
    return fp8_add(a, b ^ 0x80, saturate)


# ---------------------------------------------------------------------------
# Conversions for convenience and testing
# ---------------------------------------------------------------------------

def fp8_to_float(x: int) -> float:
    if is_nan(x):
        return float("nan")
    return _to_fixed(x) / 512.0


def _to_fraction(x: int) -> Fraction:
    return Fraction(_to_fixed(x), 512)


def float_to_fp8(v: float, saturate: bool = False) -> int:
    """Round a Python float (or Fraction) to the nearest E4M3 code."""
    if v != v:
        return NAN
    if v in (float("inf"), float("-inf")):
        return (MAX_FINITE | (0x80 if v < 0 else 0)) if saturate else NAN
    return _reference_round(Fraction(v), negative_zero=str(v).startswith("-"),
                            saturate=saturate)


# ---------------------------------------------------------------------------
# Independent reference: picks the nearest finite value by search, not by
# bit manipulation, so it shares no rounding logic with fp8_add.
# ---------------------------------------------------------------------------

_POS_VALUES = [(code, _to_fraction(code)) for code in range(0, MAX_FINITE + 1)]


def _reference_round(v: Fraction, negative_zero: bool, saturate: bool) -> int:
    sign = 1 if (v < 0 or (v == 0 and negative_zero)) else 0
    mag = abs(v)
    max_val = _POS_VALUES[-1][1]
    # With an unbounded exponent, the next value after 448 would be 480, so
    # the overflow boundary is their midpoint, 464 (a tie goes to 448, even).
    if mag > (max_val + Fraction(480)) / 2:
        return (sign << 7 | MAX_FINITE) if saturate else NAN
    best = min(_POS_VALUES,
               key=lambda cv: (abs(cv[1] - mag), cv[0] & 1))  # nearest, then even
    return (sign << 7) | best[0]


def reference_add(a: int, b: int, saturate: bool = False) -> int:
    if is_nan(a) or is_nan(b):
        return NAN
    exact = _to_fraction(a) + _to_fraction(b)
    both_neg = bool(a & 0x80) and bool(b & 0x80)
    return _reference_round(exact, negative_zero=(exact == 0 and both_neg),
                            saturate=saturate)


def verify() -> None:
    """Check fp8_add against the reference for every pair of inputs."""
    for saturate in (False, True):
        mismatches = 0
        for a in range(256):
            for b in range(256):
                got = fp8_add(a, b, saturate)
                want = reference_add(a, b, saturate)
                if got != want:
                    mismatches += 1
                    if mismatches <= 10:
                        print(f"MISMATCH sat={saturate} a={a:#04x} b={b:#04x} "
                              f"got={got:#04x} want={want:#04x}")
        mode = "saturating" if saturate else "non-saturating"
        print(f"{mode}: 65536 pairs checked, {mismatches} mismatches")


if __name__ == "__main__":
    examples = [(1.0, 2.0), (1.0, 0.0625), (448.0, 16.0), (448.0, 32.0),
                (-3.5, 3.5), (0.001953125, 0.001953125), (1.125, 0.0625)]
    for x, y in examples:
        a, b = float_to_fp8(x), float_to_fp8(y)
        r = fp8_add(a, b)
        print(f"{fp8_to_float(a):>10} + {fp8_to_float(b):<10} = "
              f"{fp8_to_float(r):<10} (0x{a:02X} + 0x{b:02X} -> 0x{r:02X})")
    print()
    verify()
