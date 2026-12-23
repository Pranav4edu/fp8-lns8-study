"""Experimental signed LNS8 format, not a standardized interchange format."""
import math

BIAS = 64
STEPS = 8
ZERO = 0


def decode(raw):
    """Sign bit [7]; biased log2 magnitude [6:0]. Both zero codes decode to 0."""
    mag = raw & 127
    if mag == 0:
        return 0.0
    val = 2 ** ((mag - BIAS) / STEPS)
    return -val if raw & 128 else val


def pack(sign, code):
    """Clamp overflow, flush rounded underflow; canonicalize zero."""
    if code <= 0:
        return ZERO
    return (128 if sign else 0) | min(127, code)


def encode(value):
    """Round log2 magnitude to nearest grid point; ties to even."""
    if not math.isfinite(value):
        raise ValueError("Nonfinite values not supported")
    if value == 0:
        return ZERO
    code = round(STEPS * math.log2(abs(value)) + BIAS)
    return pack(value < 0, code)


def golden(op, a, b):
    """Independent real-domain reference: decode, operate, re-encode."""
    x, y = decode(a), decode(b)
    if op == 0:
        return encode(x * y)
    if op == 1:
        return encode(x + y)
    if op == 2:
        return encode(x - y)
    return ZERO


def correction(d, same_sign):
    """Rounded correction in units of 1/8 log2. Different-sign d=0 cancels."""
    if not same_sign and d == 0:
        raise ValueError("Exact cancellation must bypass the LUT")
    ratio = 2 ** (-d / STEPS)
    factor = 1 + ratio if same_sign else 1 - ratio
    return round(STEPS * math.log2(factor))


PLUS = [correction(d, True) for d in range(127)]
MINUS = [0] + [correction(d, False) for d in range(1, 127)]


def grid_model(op, a, b):
    """Integer/LUT algorithm that corresponds to the RTL datapath."""
    ma, mb = a & 127, b & 127
    sa, sb = bool(a & 128), bool(b & 128)
    if op == 0:
        if ma == 0 or mb == 0:
            return ZERO
        return pack(sa != sb, ma + mb - BIAS)
    if op not in (1, 2):
        return ZERO
    if op == 2:
        sb = not sb
    if ma == 0:
        return pack(sb, mb)
    if mb == 0:
        return pack(sa, ma)
    same_sign = sa == sb
    if not same_sign and ma == mb:
        return ZERO
    d = abs(ma - mb)
    c = PLUS[d] if same_sign else MINUS[d]
    return pack(sa if ma >= mb else sb, max(ma, mb) + c)


if __name__ == "__main__":
    for x, y in [(2, 4), (2, -4), (1, 1), (1, -1), (0.25, 0.5)]:
        a, b = encode(x), encode(y)
        print(f"{x:g}, {y:g}: a=0x{a:02x} b=0x{b:02x} "
              f"mul={decode(golden(0,a,b)):g} add={decode(golden(1,a,b)):g} "
              f"sub={decode(golden(2,a,b)):g}")
