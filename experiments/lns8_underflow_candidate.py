"""F=4 candidate: test underflow BEFORE rounding the subtraction correction.

This explicitly changes baseline numerical behavior. It does not replace the
archived implementation. All other arithmetic follows the imported prototype.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'baselines/initial_feasibility'))
import fp8_lns8_sanity as baseline

# For each nonzero log difference, require high + exact_correction >= -4.
# ceil gives an integer threshold that avoids runtime floating-point arithmetic.
_d = np.arange(1,127,dtype=np.float64)
MIN_HIGH_FOR_NONZERO = np.zeros(127,dtype=np.int16)
MIN_HIGH_FOR_NONZERO[1:] = np.ceil(-4 - 4*np.log2(-np.expm1(-_d*np.log(2)/4))).astype(np.int16)


def lns_add_strict_underflow(a,b):
    a,b = np.broadcast_arrays(np.asarray(a,np.uint8),np.asarray(b,np.uint8))
    qa,qb = (a & 127).astype(np.int16),(b & 127).astype(np.int16)
    delta = np.abs(qa-qb)
    active = (qa != 127) & (qb != 127) & (((a^b)&128) != 0) & (delta != 0)
    below_half_min = np.maximum(qa,qb) < MIN_HIGH_FOR_NONZERO[np.minimum(delta,126)]
    result = baseline.lns_add(a,b)
    return np.where(active & below_half_min, result | np.uint8(127), result).astype(np.uint8)
