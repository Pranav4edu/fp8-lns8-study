"""Software-only arithmetic sanity check: FP8 E4M3FN and experimental LNS8.

This is NOT a neural network evaluation, nor a hardware or speed benchmark.
Experimental LNS8 encoding:
  bit 7: sign; bits 6:0: log2(|x|) code, where 0..126 => -16 + code/4
  code 127: zero (both signs decoded as zero).
  Maximum magnitude 2**15.5; minimum normal magnitude 2**-16.
  Rounds log2 to nearest grid; values below half min flush to zero.
  Values above max saturate.
  LNS multiplication uses integer code addition and clipping.
  LNS addition uses small lookup tables for log2(1 +/- 2**(-delta/4)).
"""
import numpy as np
import ml_dtypes

FP8 = ml_dtypes.float8_e4m3fn
ZERO = 127
BIAS = 64
MIN = 2.0 ** -16
MAX = 2.0 ** 15.5


def e4m3_quant(a):
    return np.asarray(a, np.float32).astype(FP8).astype(np.float32)


def lns_encode(a):
    a = np.asarray(a, dtype=np.float32)
    negative = np.signbit(a).astype(np.uint8)
    mag = np.abs(a)
    # log2(0) is never evaluated by masking first
    safe = np.maximum(mag, np.float32(MIN))
    q = np.clip(np.rint((np.log2(safe) + 16.0) * 4.0), 0, 126).astype(np.uint8)
    q = np.where(mag < MIN / 2, ZERO, q).astype(np.uint8)
    return q | (negative << 7)


def lns_decode(code):
    code = np.asarray(code, dtype=np.uint8)
    q = (code & 127).astype(np.int16)
    value = np.exp2((q.astype(np.float32) - 64) / 4)
    value = np.where(q == ZERO, 0.0, value)
    return np.where((code & 128) != 0, -value, value).astype(np.float32)


def lns_mul(a, b):
    a = np.asarray(a, np.uint8)
    b = np.asarray(b, np.uint8)
    qa = (a & 127).astype(np.int16)
    qb = (b & 127).astype(np.int16)
    q = np.clip(qa + qb - 64, 0, 126).astype(np.uint8)
    is_zero = (qa == ZERO) | (qb == ZERO) | ((qa + qb - 64) < -4)  # below half minimum, approximate underflow
    q = np.where(is_zero, ZERO, q).astype(np.uint8)
    return q | ((a ^ b) & 128)

D = np.arange(127)
ADD_CORRECTION = np.rint(4.0 * np.log2(1.0 + np.exp2(-D / 4))).astype(np.int16)
SUB_CORRECTION = np.zeros(127, np.int16)
SUB_CORRECTION[1:] = np.rint(4.0 * np.log2(1.0 - np.exp2(-D[1:] / 4))).astype(np.int16)


def lns_add(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, np.uint8), np.asarray(b, np.uint8))
    qa, qb = (a & 127).astype(np.int16), (b & 127).astype(np.int16)
    za, zb = qa == ZERO, qb == ZERO
    big_is_a = qa >= qb
    high = np.maximum(qa, qb)
    diff = np.abs(qa - qb)
    same_sign = ((a ^ b) & 128) == 0
    lookup_diff = np.clip(diff, 0, 126)
    delta = np.where(same_sign, ADD_CORRECTION[lookup_diff], SUB_CORRECTION[lookup_diff])
    q = np.clip(high + delta, 0, 126).astype(np.uint8)
    zero_exact = (~same_sign) & (diff == 0)
    zero_underflow = (~same_sign) & (high + delta < -4)
    q = np.where(zero_exact | zero_underflow, ZERO, q).astype(np.uint8)
    sign = np.where(big_is_a, a & 128, b & 128).astype(np.uint8)
    result = q | sign
    return np.where(za, b, np.where(zb, a, result)).astype(np.uint8)


def evaluate(label, a, b):
    ref = (a.astype(np.float64) * b.astype(np.float64)).sum(axis=1)
    fp8 = e4m3_quant(a) * e4m3_quant(b)
    fp8 = fp8.sum(axis=1, dtype=np.float32).astype(np.float64)
    ac, bc = lns_encode(a), lns_encode(b)
    products = lns_mul(ac, bc)
    lns32 = lns_decode(products).sum(axis=1, dtype=np.float32).astype(np.float64)
    lns8 = np.full(len(ref), ZERO, np.uint8)
    for j in range(a.shape[1]):
        lns8 = lns_add(lns8, products[:, j])
    lns8 = lns_decode(lns8).astype(np.float64)
    norm = np.sqrt(np.mean(ref * ref))
    print(f'{label:21s} | reference RMS={norm:.5f} | RMSE(fp8+fp32)={np.sqrt(np.mean((fp8-ref)**2)):.5f} | RMSE(lns8+fp32)={np.sqrt(np.mean((lns32-ref)**2)):.5f} | RMSE(full lns8)={np.sqrt(np.mean((lns8-ref)**2)):.5f}')


def main():
    rng = np.random.default_rng(20261123)
    n, k = 2048, 128
    cases = []
    a = rng.normal(0, .10, (n,k)).astype(np.float32)
    b = rng.normal(0, .10, (n,k)).astype(np.float32)
    cases.append(('signed-near-zero',a,b))
    a = np.maximum(rng.normal(0, .15, (n,k)),0).astype(np.float32)
    b = rng.normal(0,.12,(n,k)).astype(np.float32)
    cases.append(('ReLU x signed-weight',a,b))
    a = rng.normal(0,.10,(n,k)).astype(np.float32)
    a[rng.uniform(size=a.shape) < .70] = 0
    b = rng.normal(0,.10,(n,k)).astype(np.float32)
    cases.append(('70%-sparse',a,b))
    a = rng.normal(0,.01,(n,k)).astype(np.float32)
    b = rng.normal(0,.01,(n,k)).astype(np.float32)
    cases.append(('very-small-values',a,b))
    print('E4M3FN vs experimental LNS8, 2048 synthetic dot products each (K=128).')
    print('This is an accuracy check ONLY, not a speed test or model inference test.\n')
    for label,x,y in cases:
        evaluate(label,x,y)

if __name__ == '__main__':
    main()
