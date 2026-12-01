"""Signed eight-bit logarithmic arithmetic with explicit pre-round underflow."""
import numpy as np

POLICY_VERSION = 'lns8-strict-underflow-v1'


class LNS8:
    """F=4 or F=8; q=127 means zero; q<=126 means 2**((q-64)/F).

    Inputs to encode are finite float64 values. Both zero codes are accepted;
    outputs canonicalize zero to byte 127. Below half-minimum flushes to zero;
    exactly half-minimum rounds up to minimum. Finite overflow saturates.
    """
    ZERO = np.uint8(127)

    def __init__(self, fractional_steps=4):
        if isinstance(fractional_steps, (bool, np.bool_)) or fractional_steps not in (4, 8):
            raise ValueError('Supported fractional_steps: 4 or 8')
        self.f = int(fractional_steps)
        self.minimum = 2.0 ** (-64 / self.f)
        self.maximum = 2.0 ** (62 / self.f)
        d = np.arange(127, dtype=np.float64)
        self.add_correction = np.rint(self.f*np.log2(1+np.exp2(-d/self.f))).astype(np.int16)
        subtract = self.f * np.log2(-np.expm1(-d[1:]*np.log(2)/self.f))
        self.sub_correction = np.zeros(127, dtype=np.int16)
        self.sub_correction[1:] = np.rint(subtract).astype(np.int16)
        self.sub_min_high = np.zeros(127, dtype=np.int16)
        self.sub_min_high[1:] = np.ceil(-self.f-subtract).astype(np.int16)
        # Nearest logarithmic code boundaries, evaluated in float64.
        self.encode_boundaries = np.exp2((np.arange(126,dtype=np.float64)-64+0.5)/self.f)
        self.decode_table = np.exp2((np.arange(127,dtype=np.float64)-64)/self.f)
        self.decode_table = np.append(self.decode_table, 0.0)
        for array in (self.add_correction,self.sub_correction,self.sub_min_high,
                      self.encode_boundaries,self.decode_table):
            array.flags.writeable = False

    @staticmethod
    def _codes(values):
        a = np.asarray(values)
        if a.dtype.kind not in 'iu' or np.any(a<0) or np.any(a>255):
            raise ValueError('Codes must be integers in [0,255]')
        return a.astype(np.uint8,copy=False)

    @staticmethod
    def _pack(q, sign, zero):
        return np.where(zero,127,np.clip(q,0,126).astype(np.uint8)|sign).astype(np.uint8)

    def encode(self, values):
        raw = np.asarray(values)
        if raw.dtype.kind not in 'biuf':
            raise ValueError('Values must be real numbers')
        a = np.asarray(raw,dtype=np.float64)
        if not np.all(np.isfinite(a)):
            raise ValueError('NaN and infinity have no encoding in this policy')
        mag = np.abs(a)
        # Boundary lookup avoids repeated log2 and gives explicit ties-to-even
        # at the stored float64 boundaries, including their immediate neighbors.
        left = np.searchsorted(self.encode_boundaries,mag,side='left')
        right = np.searchsorted(self.encode_boundaries,mag,side='right')
        q = np.where(left != right, left + (left & 1), left)
        return self._pack(q,np.where(np.signbit(a),128,0).astype(np.uint8),mag < self.minimum/2)

    def decode(self, codes, dtype=np.float64):
        a = self._codes(codes)
        if np.dtype(dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError('Decode dtype must be float32 or float64')
        values = self.decode_table[a & 127] * np.where((a&128)!=0,-1.0,1.0)
        # Canonical positive zero for both accepted zero codes.
        return np.where((a&127)==127,0.0,values).astype(dtype)

    def multiply(self, a, b):
        a,b = np.broadcast_arrays(self._codes(a),self._codes(b))
        qa,qb = (a&127).astype(np.int16),(b&127).astype(np.int16)
        q = qa+qb-64
        zero = (qa==127)|(qb==127)|(q < -self.f)
        return self._pack(q,(a^b)&128,zero)

    def add(self, a, b):
        a,b = np.broadcast_arrays(self._codes(a),self._codes(b))
        qa,qb = (a&127).astype(np.int16),(b&127).astype(np.int16)
        high = np.maximum(qa,qb)
        difference = np.minimum(np.abs(qa-qb),126)
        same = ((a^b)&128)==0
        correction = np.where(same,self.add_correction[difference],self.sub_correction[difference])
        sign = np.where(qa>=qb,a&128,b&128).astype(np.uint8)
        zero = (~same)&((qa==qb)|(high < self.sub_min_high[difference]))
        value = self._pack(high+correction,sign,zero)
        value = np.where(qa==127,b,np.where(qb==127,a,value)).astype(np.uint8)
        return np.where((value&127)==127,127,value).astype(np.uint8)

    def subtract(self, a, b):
        return self.add(a,self._codes(b)^np.uint8(128))

    def metadata(self):
        return dict(policy=POLICY_VERSION,fractional_steps=self.f,storage_bits=8,
                    minimum_nonzero=self.minimum,maximum=self.maximum,
                    zero_code=127,underflow_threshold=self.minimum/2,
                    underflow_rule='strictly below half-minimum; equality retains minimum',
                    encode_rounding='nearest log code; ties-to-even at float64 geometric boundaries',
                    zero_policy='accept 127 and 255; emit positive zero 127',
                    nonfinite_policy='reject',scaling='none',
                    correction_lut_bytes=self.add_correction.nbytes+self.sub_correction.nbytes+self.sub_min_high.nbytes)
