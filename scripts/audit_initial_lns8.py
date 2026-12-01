"""Audit the unchanged F=4 prototype; emit evidence, never mutate the baseline.

Reference: binary64 real arithmetic, independent nearest-log encoder, strict
half-minimum flush. This checks intended real-result quantization, not identity
with a rounded-LUT approximation. Mismatches are evidence, not automatic bugs.
"""
import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'baselines/initial_feasibility'))
import numpy as np
import fp8_lns8_sanity as impl


def decode_ref(code):
    q = int(code) & 127
    value = 0.0 if q == 127 else 2.0 ** ((q - 64) / 4.0)
    return -value if int(code) & 128 else value


def encode_ref(value):
    negative = math.copysign(1.0, value) < 0
    mag = abs(value)
    if not math.isfinite(mag):
        raise ValueError('Nonfinite reference inputs need an explicit policy')
    if mag < 2.0 ** -17:
        q = 127
    else:
        q = max(0, min(126, round(4.0 * math.log2(mag) + 64)))
    return q | (128 if negative else 0)


def exhaustive_report():
    codes = np.arange(256, dtype=np.uint8)
    a, b = np.meshgrid(codes, codes, indexing='ij')
    va = np.array([decode_ref(c) for c in codes], dtype=np.float64)
    # Evaluate the product's exact power-of-two exponent before conversion to
    # binary64. Multiplying rounded irrational magnitudes can move exact
    # half-minimum products one ULP below the threshold (120 false mismatches).
    powers = ((codes & 127).astype(np.float64) - 64) / 4
    product = np.exp2(powers[:, None] + powers[None, :])
    product *= np.where(((a ^ b) & 128) != 0, -1, 1)
    product = np.where(((a & 127) == 127) | ((b & 127) == 127), 0.0, product)
    result = {}
    for name, actual, real in (
        ('multiply', impl.lns_mul(a, b), product),
        ('add', impl.lns_add(a, b), va[:, None] + va[None, :]),
    ):
        expected = np.array([encode_ref(v) for v in real.ravel()], dtype=np.uint8).reshape(256, 256)
        # Canonicalize both signed zeros for numerical comparison.
        canonical = lambda x: np.where((x & 127) == 127, 127, x)
        mismatch = canonical(actual) != canonical(expected)
        indices = np.argwhere(mismatch)
        result[name] = {'pairs': 65536, 'numerical_code_mismatches': int(mismatch.sum()),
            'zero_sign_only_differences': int(((actual != expected) & ~mismatch).sum()),
            'examples': [{'a_code': int(i), 'b_code': int(j), 'a': float(va[i]), 'b': float(va[j]),
                'exact_fp64_result': float(real[i,j]), 'actual_code': int(actual[i,j]),
                'reference_code': int(expected[i,j]), 'actual_value': decode_ref(actual[i,j]),
                'reference_value': decode_ref(expected[i,j])} for i,j in indices[:12]]}
    return result


def main():
    out = ROOT / 'results/local_audit_2026-11-24'
    out.mkdir(parents=True, exist_ok=True)
    config = io.StringIO()
    with contextlib.redirect_stdout(config):
        np.show_config()
    report = {'classification': 'LOCAL DEVELOPMENT AUDIT ONLY; not official RHEL results',
        'environment': {'platform': platform.platform(), 'machine': platform.machine(),
            'python': sys.version, 'packages': {p: importlib.metadata.version(p) for p in
            ('numpy', 'ml_dtypes', 'scikit-learn', 'scipy', 'threadpoolctl')},
            'numpy_build': config.getvalue()},
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'baselines/initial_feasibility').glob('*.py')},
        'reference_policy': 'Exact exponent for multiplication; FP64 real addition; nearest log code with ties to even; strict half-min flush; numerical signed zeros equivalent',
        'operators': exhaustive_report()}
    with np.errstate(all='ignore'):
        report['fp8_1000_converts_to_nan'] = bool(np.isnan(impl.e4m3_quant([1000.0])[0]))
    (out/'operator_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('environment',)},indent=2))

if __name__ == '__main__':
    main()
