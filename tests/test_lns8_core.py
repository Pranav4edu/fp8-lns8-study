import sys
import unittest
from decimal import localcontext
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from lns8_core import LNS8, linear, forward
from lns8_reference import Reference


class LNS8CoreTests(unittest.TestCase):
    def test_all_operators_all_pairs_both_formats(self):
        codes=np.arange(256,dtype=np.uint8)
        a,b=np.meshgrid(codes,codes,indexing='ij')
        with localcontext() as ctx:
            ctx.prec=80
            for f in (4,8):
                fmt,ref=LNS8(f),Reference(f)
                for op in ('multiply','add','subtract'):
                    with self.subTest(f=f,op=op):
                        expected=np.fromiter((ref.operate(i,j,op) for i in range(256) for j in range(256)),dtype=np.uint8).reshape(256,256)
                        np.testing.assert_array_equal(getattr(fmt,op)(a,b),expected)

    def test_roundtrip_and_decode_all_codes(self):
        codes=np.arange(256,dtype=np.uint8)
        with localcontext() as ctx:
            ctx.prec=80
            for f in (4,8):
                fmt,ref=LNS8(f),Reference(f)
                np.testing.assert_allclose(fmt.decode(codes),[float(ref.decode(int(c))) for c in codes],rtol=3e-16,atol=0)
                np.testing.assert_array_equal(fmt.encode(fmt.decode(codes)),np.where((codes&127)==127,127,codes))
                self.assertFalse(np.any(np.signbit(fmt.decode([127,255]))))

    def test_all_encoding_boundary_neighbors_and_ties(self):
        for f in (4,8):
            fmt=LNS8(f)
            q=np.arange(126,dtype=np.uint8)
            for sign in (1,-1):
                flag=128 if sign<0 else 0
                np.testing.assert_array_equal(fmt.encode(sign*np.nextafter(fmt.encode_boundaries,0)),q|flag)
                np.testing.assert_array_equal(fmt.encode(sign*fmt.encode_boundaries),(q+(q&1))|flag)
                np.testing.assert_array_equal(fmt.encode(sign*np.nextafter(fmt.encode_boundaries,np.inf)),(q+1)|flag)

    def test_zero_underflow_saturation_and_nonfinite(self):
        for f in (4,8):
            fmt=LNS8(f)
            edge=fmt.minimum/2
            np.testing.assert_array_equal(fmt.encode([0.,-0.,np.nextafter(edge,0),edge,-edge,1e300,-1e300]),[127,127,127,0,128,126,254])
            for bad in (np.nan,np.inf,-np.inf):
                with self.assertRaises(ValueError): fmt.encode([bad])
            for bad in ([-1],[256],[1.5],[True]):
                with self.assertRaises(ValueError): fmt.decode(bad)
            with self.assertRaises(ValueError): fmt.encode([1j])
            with self.assertRaises(ValueError): fmt.decode([64],dtype=np.int32)
        for f in (2,0,True):
            with self.assertRaises(ValueError): LNS8(f)

    def test_long_accumulations_against_decimal_step_reference(self):
        rng=np.random.default_rng(20261128)
        with localcontext() as ctx:
            ctx.prec=80
            for f in (4,8):
                fmt,ref=LNS8(f),Reference(f)
                for length in (0,1,2,8,32,64,128,784):
                    sequences=[rng.integers(0,256,size=length,dtype=np.uint8),np.resize(np.array([3,129],np.uint8),length),np.full(length,0,np.uint8)]
                    for sequence in sequences:
                        got,expected=np.uint8(127),127
                        for c in sequence:
                            got=fmt.add(got,c)
                            expected=ref.operate(expected,int(c),'add')
                        self.assertEqual(int(got),expected)

    def test_linear_matches_scalar_reference_for_both_accumulators(self):
        a=np.array([[0.1,-0.25,0],[1,0.5,-1]],np.float32)
        w=np.array([[0.5,-0.75],[0.2,0.3],[-1.,0.125]],np.float32)
        b=np.array([0.1,-0.05],np.float32)
        with localcontext() as ctx:
            ctx.prec=80
            for f in (4,8):
                fmt,ref=LNS8(f),Reference(f)
                ac,wc,bc=fmt.encode(a),fmt.encode(w),fmt.encode(b)
                for mode in ('fp32','lns8'):
                    expected=np.zeros((2,2),np.float32)
                    for i in range(2):
                        for j in range(2):
                            total=127 if mode=='lns8' else np.float32(0)
                            for k in range(3):
                                product=ref.operate(int(ac[i,k]),int(wc[k,j]),'multiply')
                                if mode=='lns8': total=ref.operate(total,product,'add')
                                else: total=np.float32(total+np.float32(float(ref.decode(product))))
                            expected[i,j]=float(ref.decode(ref.operate(total,int(bc[j]),'add'))) if mode=='lns8' else np.float32(total+b[j])
                    np.testing.assert_array_equal(linear(a,w,b,fmt,mode),expected)

    def test_forward_relu_shape_and_no_mutation(self):
        x=np.array([[1,-1],[-2,2]],np.float32)
        w=[np.eye(2,dtype=np.float32),np.ones((2,1),np.float32)]
        b=[np.zeros(2,np.float32),np.zeros(1,np.float32)]
        original=x.copy()
        for mode in ('fp32','lns8'):
            result,layers=forward(x,w,b,LNS8(8),mode,True)
            np.testing.assert_array_equal(result,[[1],[2]])
            self.assertTrue(np.all(layers[0]>=0))
        np.testing.assert_array_equal(x,original)
        with self.assertRaises(ValueError): linear(x,w[0],b[0],LNS8(), 'bad')
        with self.assertRaises(ValueError): linear(x,w[0],np.zeros(3),LNS8())
        with self.assertRaises(ValueError): forward(x,[],[],LNS8())

if __name__=='__main__': unittest.main()
