"""Invariant tests for the imported F=4 baseline (not expanded study tests)."""
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'baselines/initial_feasibility'))
sys.path.insert(0, str(ROOT/'scripts'))
import fp8_lns8_sanity as impl
from audit_initial_lns8 import decode_ref, encode_ref, exhaustive_report

class InitialLNS8Tests(unittest.TestCase):
    def test_all_decode_values_against_independent_reference(self):
        codes = np.arange(256, dtype=np.uint8)
        expected = np.array([decode_ref(c) for c in codes])
        np.testing.assert_allclose(impl.lns_decode(codes), expected, rtol=1e-7, atol=0)

    def test_round_trip_every_code_including_signed_zero(self):
        codes = np.arange(256, dtype=np.uint8)
        np.testing.assert_array_equal(impl.lns_encode(impl.lns_decode(codes)), codes)

    def test_half_minimum_boundary_both_signs(self):
        edge = np.float32(2**-17)
        vals = np.array([np.nextafter(edge,np.float32(0)),edge,np.nextafter(edge,np.float32(1)),0],dtype=np.float32)
        for sign in (1,-1):
            np.testing.assert_array_equal(impl.lns_encode(sign*vals), [encode_ref(float(x)) for x in sign*vals])

    def test_exact_opposite_sign_cancellation(self):
        a = np.arange(127,dtype=np.uint8)
        np.testing.assert_array_equal(impl.lns_decode(impl.lns_add(a,a^128)),np.zeros(127))

    def test_zero_identity_and_annihilation(self):
        a = np.arange(256,dtype=np.uint8)
        for zero in (127,255):
            np.testing.assert_array_equal(impl.lns_decode(impl.lns_add(a,zero)),impl.lns_decode(a))
            np.testing.assert_array_equal(impl.lns_decode(impl.lns_mul(a,zero)),np.zeros(256))

    def test_multiplication_all_pairs_against_reference(self):
        self.assertEqual(exhaustive_report()['multiply']['numerical_code_mismatches'],0)


class UnderflowCandidateTests(unittest.TestCase):
    def test_candidate_all_add_pairs(self):
        sys.path.insert(0,str(ROOT/'experiments'))
        from lns8_underflow_candidate import lns_add_strict_underflow
        codes = np.arange(256,dtype=np.uint8)
        a,b = np.meshgrid(codes,codes,indexing='ij')
        actual = lns_add_strict_underflow(a,b)
        expected = np.array([encode_ref(decode_ref(i)+decode_ref(j)) for i,j in zip(a.ravel(),b.ravel())],dtype=np.uint8).reshape(a.shape)
        canonical = lambda x: np.where((x & 127)==127,127,x)
        np.testing.assert_array_equal(canonical(actual),canonical(expected))
        self.assertEqual(int(np.count_nonzero(canonical(actual)!=canonical(impl.lns_add(a,b)))),4)

    def test_repeated_subthreshold_cancellation(self):
        sys.path.insert(0,str(ROOT/'experiments'))
        from lns8_underflow_candidate import lns_add_strict_underflow
        for length in (2,8,32,64,128,784):
            expected,actual = 127,np.uint8(127)
            for code in ([3,129]*(length//2)):
                expected = encode_ref(decode_ref(expected)+decode_ref(code))
                actual = lns_add_strict_underflow(actual,code)
            self.assertEqual(decode_ref(actual),decode_ref(expected))

if __name__ == '__main__':
    unittest.main()
