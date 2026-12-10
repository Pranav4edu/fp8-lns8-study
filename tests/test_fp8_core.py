"""Exhaustive checks of the vectorized FP8 E4M3 path against independent references."""
import sys
import unittest
from fractions import Fraction
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from fp8_core import FP8E4M3, linear
from fp8_core import adder


def ref_round(value):
    """Nearest E4M3 code to an exact Fraction, ties to even, saturating."""
    return adder._reference_round(Fraction(value), negative_zero=False, saturate=True)


class FP8CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fmt = FP8E4M3()
        cls.finite = [c for c in range(256) if (c & 0x7F) != 0x7F]

    def test_add_table_matches_independent_reference_all_pairs(self):
        for a in self.finite:
            for b in self.finite:
                self.assertEqual(int(self.fmt.add(a, b)), adder.reference_add(a, b, saturate=True), (a, b))

    def test_multiply_all_pairs_exact_product_single_rounding(self):
        for a in self.finite:
            for b in self.finite:
                exact = adder._to_fraction(a) * adder._to_fraction(b)
                want = ref_round(abs(exact)) | ((a ^ b) & 0x80)
                self.assertEqual(int(self.fmt.multiply(a, b)), want, (a, b))

    def test_decode_and_roundtrip_all_codes(self):
        codes = np.array(self.finite, dtype=np.uint8)
        values = self.fmt.decode(codes)
        np.testing.assert_array_equal(values, [float(adder._to_fraction(int(c))) for c in codes])
        self.assertFalse(np.any(np.signbit(self.fmt.decode([0, 128]))))
        back = self.fmt.encode(values)
        np.testing.assert_array_equal(back, np.where(codes == 128, 0, codes))

    def test_encode_ties_neighbors_and_random_values(self):
        pos = [adder._to_fraction(c) for c in range(127)]
        samples = []
        for lo, hi in zip(pos[:-1], pos[1:]):
            mid = (lo + hi) / 2
            samples.append(float(mid))
            samples.append(float(np.nextafter(float(mid), 0)))
            samples.append(float(np.nextafter(float(mid), np.inf)))
        rng = np.random.default_rng(0)
        samples += list(np.exp2(rng.uniform(-12, 10, 20000)))
        samples += [448.0, 455.0, 464.0, 464.0001, 480.0, 1e6, 2.0 ** -10, 2.0 ** -10 + 1e-12]
        for v in samples:
            for s in (1, -1):
                want = ref_round(abs(Fraction(v))) | (0x80 if s < 0 else 0)
                self.assertEqual(int(self.fmt.encode(s * v)), want, v)
        with self.assertRaises(ValueError):
            self.fmt.encode([np.nan])

    def test_linear_fp32_accumulation_matches_scalar_loop(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=(4, 6)).astype(np.float32)
        w = rng.normal(size=(6, 3)).astype(np.float32)
        b = rng.normal(size=3).astype(np.float32)
        out8 = linear(a, w, b, self.fmt, 'fp8')
        out32 = linear(a, w, b, self.fmt, 'fp32')
        for i in range(4):
            for j in range(3):
                acc8, acc32 = 0, np.float32(0)
                for k in range(6):
                    p = adder.fp8_to_float(int(self.fmt.multiply(self.fmt.encode(a[i, k]), self.fmt.encode(w[k, j]))))
                    p_code = int(self.fmt.encode(p))
                    acc8 = adder.fp8_add(acc8, p_code, saturate=True)
                    acc32 = np.float32(acc32 + np.float32(p))
                acc8 = adder.fp8_add(acc8, int(self.fmt.encode(b[j])), saturate=True)
                self.assertEqual(out8[i, j], np.float32(adder.fp8_to_float(acc8)))
                self.assertEqual(out32[i, j], np.float32(acc32 + b[j]))


if __name__ == '__main__':
    unittest.main()
