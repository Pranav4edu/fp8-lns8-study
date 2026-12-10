"""FP8 E4M3FN (OCP) arithmetic as 8-bit codes, vectorized with lookup tables.

Mirrors the lns8_core.LNS8 interface (encode, decode, multiply, add, subtract,
metadata) so both formats run through the same frozen-model evaluation.

Addition comes from the scalar adder in adder.py (fp8_add): every one of the
65,536 input pairs is computed once and stored in a 256x256 table, so array
addition is a single table lookup and gives exactly the adder's results.
"""
import numpy as np
from . import adder

POLICY_VERSION = 'fp8-e4m3fn-rne-saturate-v1'


class FP8E4M3:
    """1 sign, 4 exponent (bias 7), 3 mantissa bits; no infinities; max 448.

    Rounding is to nearest, ties to even, everywhere (encode, multiply, add).
    Finite overflow saturates to +/-448. Codes 0x7F/0xFF are NaN and never
    produced from finite inputs; non-finite inputs to encode are rejected.
    """
    ZERO = np.uint8(0)
    MAX = 448.0
    MIN_SUBNORMAL = 2.0 ** -9

    def __init__(self):
        codes = np.arange(256)
        # Exact values of every code (dyadic, so float64 holds them exactly).
        self.decode_table = np.array([adder.fp8_to_float(int(c)) for c in codes])
        # Positive finite values, increasing with code 0..126, and midpoints.
        self.positive = self.decode_table[:127].copy()
        self.midpoints = (self.positive[:-1] + self.positive[1:]) / 2
        # Products of two E4M3 values have at most 8 significant bits, so the
        # float64 product is exact; one rounding to E4M3 follows.
        va, vb = np.meshgrid(self.decode_table[:127], self.decode_table[:127], indexing='ij')
        self._mul_mag = self._encode_magnitude(va * vb)
        self.mul_saturates = (va * vb) > self.MAX
        self.mul_underflows = ((va * vb) > 0) & (self._mul_mag == 0)
        # Addition table straight from the scalar adder (saturating mode).
        self.add_table = np.array([[adder.fp8_add(a, b, saturate=True) for b in range(256)]
                                   for a in range(256)], dtype=np.uint8)
        nonsat = np.array([[adder.fp8_add(a, b, saturate=False) for b in range(256)]
                           for a in range(256)], dtype=np.uint8)
        finite = (codes & 0x7F) != 0x7F
        self.add_saturates = (nonsat == 0x7F) & finite[:, None] & finite[None, :]
        for array in (self.decode_table, self.positive, self.midpoints, self._mul_mag,
                      self.mul_saturates, self.mul_underflows, self.add_table, self.add_saturates):
            array.flags.writeable = False

    @staticmethod
    def _codes(values):
        a = np.asarray(values)
        if a.dtype.kind not in 'iu' or np.any(a < 0) or np.any(a > 255):
            raise ValueError('Codes must be integers in [0,255]')
        return a.astype(np.uint8, copy=False)

    def _encode_magnitude(self, mag):
        """Round non-negative float64 magnitudes to codes 0..126 (RNE, saturate)."""
        mag = np.asarray(mag, dtype=np.float64)
        left = np.searchsorted(self.midpoints, mag, side='left')
        right = np.searchsorted(self.midpoints, mag, side='right')
        # Exactly on a midpoint: left is the lower code, left+1 the upper; pick even.
        q = np.where(left != right, left + (left & 1), left)
        return np.minimum(q, 126).astype(np.uint8)

    def encode(self, values):
        raw = np.asarray(values)
        if raw.dtype.kind not in 'biuf':
            raise ValueError('Values must be real numbers')
        a = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(a)):
            raise ValueError('NaN and infinity have no encoding in this policy')
        sign = np.where(np.signbit(a), 128, 0).astype(np.uint8)
        return self._encode_magnitude(np.abs(a)) | sign

    def decode(self, codes, dtype=np.float64):
        a = self._codes(codes)
        if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError('Decode dtype must be float32 or float64')
        if np.any((a & 0x7F) == 0x7F):
            raise ValueError('NaN code encountered')
        values = self.decode_table[a]
        return np.where(values == 0, 0.0, values).astype(dtype)  # canonical +0

    def multiply(self, a, b):
        a, b = np.broadcast_arrays(self._codes(a), self._codes(b))
        return self._mul_mag[a & 0x7F, b & 0x7F] | ((a ^ b) & 0x80)

    def add(self, a, b):
        a, b = np.broadcast_arrays(self._codes(a), self._codes(b))
        return self.add_table[a, b]

    def subtract(self, a, b):
        return self.add(a, self._codes(b) ^ np.uint8(128))

    def metadata(self):
        return dict(policy=POLICY_VERSION, format='FP8 E4M3FN (OCP)', storage_bits=8,
                    exponent_bits=4, mantissa_bits=3, exponent_bias=7,
                    minimum_nonzero=self.MIN_SUBNORMAL, maximum=self.MAX,
                    rounding='round to nearest, ties to even (encode, multiply, add)',
                    overflow='saturate to +/-448', subnormals='supported (gradual underflow)',
                    zero_policy='x + (-x) = +0; decode emits +0 for both zero codes',
                    nonfinite_policy='reject on encode; NaN codes never produced',
                    product_policy='exact product rounded once to E4M3',
                    adder='src/fp8_core/adder.py fp8_add(saturate=True), tabulated for all 65,536 pairs',
                    scaling='none')
