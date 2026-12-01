# Pranav's LNS8 implementation — development milestone, November 28, 2026

## Status and ownership

`src/lns8_core` is a new, separately named development module for Pranav's LNS8 work. It is based on the audited earlier prototype and explicitly documented policy decisions below. It is not the missing expanded `FP8_LNS8_Study` package and is not a reproduction of its F=8 implementation. Ben's FP8 implementation remains a separate responsibility.

The original imported baseline and November 24 outputs remain unchanged. No official RHEL experiment, real-model checkpoint evaluation, hardware benchmark, or remote push was performed for this milestone.

## Implementation map

| File | Responsibility |
| --- | --- |
| `src/lns8_core/format.py` | F=4/F=8 format, conversions, encoded multiplication, LUT addition/subtraction, and policy metadata |
| `src/lns8_core/inference.py` | Frozen-weight dense layers and ReLU graph; mixed FP32 and full LNS accumulation |
| `tests/lns8_reference.py` | Independent 80-digit Decimal arithmetic and geometric-boundary quantizer |
| `tests/test_lns8_core.py` | Exhaustive operators, boundary conversion, signed zero, long accumulation, and small inference checks |
| `scripts/validate_lns8.py` | Portable test command with host/software metadata and source hashes; rejects existing output directory |
| `scripts/lns8_stress.py` | Same deterministic synthetic workloads for F=4/F=8, raw outputs and error/event metrics; rejects existing output directory |

## Numerical contract: `lns8-strict-underflow-v1`

Eight bits are stored per encoded value. Bit 7 is the sign; low bits q=0..126 represent magnitude `2**((q-64)/F)`. Both q=127 byte encodings are accepted as zero. All newly emitted zero values are canonical positive zero, byte 127.

| Property | F=4 | F=8 |
| --- | --- | --- |
| Log2 step | 1/4 | 1/8 |
| Minimum nonzero | 2^-16 | 2^-8 |
| Maximum magnitude | 2^15.5 | 2^7.75 |
| Flush threshold | 2^-17 | 2^-9 |
| Adjacent magnitude ratio | 2^(1/4) | 2^(1/8) |

- Inputs to `encode` are evaluated as float64, without first truncating to FP32. Complex/non-numeric inputs and NaN/infinity are rejected.
- Encoding selects nearest logarithmic magnitude using float64 geometric boundary tables. At an exactly stored boundary, choose the even q. This is a precisely specified software boundary policy, not a claim that irrational real boundaries are representable exactly in FP64. Immediate floating-point neighbors on both sides are tested.
- Values strictly below half the minimum magnitude flush to zero. At equality, retain the minimum magnitude. The interval from that threshold to the first log boundary also maps to the minimum.
- Finite values above the largest magnitude saturate. Negative values use the same magnitude policy with sign bit set.
- Multiplication adds log codes with bias removal and sign XOR. It checks zero and underflow before clamping. Integer intermediates are int16 to avoid byte wraparound.
- Addition chooses the larger magnitude, indexes same-sign or opposite-sign correction tables by code distance, and rounds the correction. Exact cancellation produces zero.
- Subtraction underflow is checked using a separate integer threshold table derived from the unrounded correction. This fixes the four previously identified F=4 numerical discrepancies. It must not be silently treated as the historical LUT behavior.
- `subtract(a,b)` negates b's sign and uses the same addition path.
- Three int16 correction/threshold arrays of 127 entries occupy 762 bytes total. This excludes encode boundaries, decode tables, array/object overhead, and hardware implementation costs. No area or latency claim follows from this count.

Differences from the original prototype are intentional: F=8 support, pre-round subtraction-underflow detection, canonical zero output, explicit input validation/nonfinite rejection, and float64 boundary-based encoding. Reproducing old results must use the old implementation or a clearly labeled compatibility policy.

## Understanding encoded multiplication

For F=4, byte 64 represents +1 and byte 68 represents +2. Multiplication gives `64 + 68 - 64 = 68`, or +2. The same exponent-code addition applies to other nonzero inputs, but sign, underflow, and saturation still require handling. Addition needs a correction because adding magnitudes is not equivalent to adding their logarithms.

## Interface for integration with the shared evaluator

```python
from lns8_core import LNS8, linear, forward

fmt = LNS8(8)
encoded = fmt.encode(values)
real = fmt.decode(encoded)  # float64 by default; float32 is explicit
product_codes = fmt.multiply(a_codes, b_codes)
sum_codes = fmt.add(a_codes, b_codes)

logits = forward(X, weights, biases, fmt, accumulation='fp32')
full_logits, layers = forward(
    X, weights, biases, fmt, accumulation='lns8', return_layers=True
)
```

Arrays follow `X[N,K]`, `W[K,M]`, `bias[M]`; weights/biases are lists for multiple layers. The evaluator supplies the frozen arrays. No training, resplitting, scaling, or model downloading happens in these functions.

- Every layer encodes input activations and weights and uses quantized eight-bit LNS products.
- The mixed path decodes each product to FP32 and performs separate left-to-right FP32 additions, then adds FP32 bias.
- The full path performs a quantized LNS addition at each step, then adds encoded bias and decodes the result to FP32.
- ReLU follows each layer except the last. The next layer re-encodes its inputs. Returned layer outputs are post-ReLU for hidden layers and logits for the final layer.
- These vectorized Python kernels are correctness scaffolding, not optimized performance implementations. No full-model accuracy has been measured for this new module.

Ben should use the same checkpoint, split, input order, graph, bias rules, reduction order, and explicitly agreed product policy for controlled comparisons. FP8 products retained in FP32 still differ from eight-bit LNS products; sharing an FP32 accumulator alone does not remove that distinction.

## Validation performed

Seven new test methods pass, plus the eight earlier prototype/candidate tests: 15 total. The new suite contains 393,216 exhaustive code-pair comparisons: 65,536 ordered pairs × three operators × two F settings. All multiplication/addition/subtraction results match the independent 80-digit Decimal reference, including canonical zero.

The reference evaluates real arithmetic and locates geometric quantization boundaries without calling the production encoder or correction LUTs. Multiplication evaluates the exact summed exponent before numerical conversion to avoid the prior FP64 half-minimum reference mistake. This validates the chosen semantics; it does not prove suitability for an unspecified hardware design.

Additional checks cover every decode code, all stored encoding boundaries and immediate neighbors for both signs, signed-zero canonicalization, saturation, rejected inputs, accumulation lengths 0 through 784, scalar-reference linear-layer outputs, ReLU placement, and input immutability.

Evidence: `results/lns8_validation_2026-11-28/validation.json` and `tests.txt`.

## First new synthetic experiment

Seed 20261128; 512 dot products of length 64 per distribution; identical FP32 source arrays for F=4 and F=8. Five distributions: signed near-zero, ReLU with signed weights, 70% sparse inputs, tiny values, and exact cancellation. The cancellation vectors group opposing terms in separate halves, making reduction error observable.

| Tiny-value workload | F=4 | F=8 |
| --- | ---: | ---: |
| Mixed FP32 accumulation normalized RMSE | 7.48% | 100.00% |
| Full LNS accumulation normalized RMSE | 24.15% | 100.00% |

For this generated tiny workload, all F=8 encoded products are zero. The result illustrates range loss before accumulation, not a general claim that F=8 is unsuitable for inference. F=4 retains more of these small products but still accumulates error. Scaling might help, but it has not been implemented or evaluated.

Use absolute errors for exact cancellation; normalized RMSE is omitted because the reference is exactly zero. Operand nonzero-to-zero events, above-maximum magnitudes, product underflows, and product saturations are counted separately. Product counts are conditional on encoded nonzero operands. Current metrics do not count accumulator saturation/underflow; do not infer those event rates from this output.

Raw metrics, exact workloads, outputs, commands, source hashes, and environment details are saved under `results/lns8_stress_2026-11-28/`. These are macOS development results and a new numerical policy/seed, not reproduction of any earlier table or official RHEL results.

## RHEL execution handoff

Select a supported Python environment on the designated RHEL host (Python 3.12 recommended for the recorded dependency version). Do not replace system Python. The new module, reference, and validation command require only NumPy plus Python's standard library; the older prototype tests additionally require ml_dtypes.

From the repository root, using a fresh environment:

```sh
python3.12 -m venv .venv-lns8
.venv-lns8/bin/python -m pip install -r requirements-lns8.txt
.venv-lns8/bin/python scripts/validate_lns8.py --out results/rhel_validation_RUN_ID
.venv-lns8/bin/python scripts/lns8_stress.py --out results/rhel_stress_RUN_ID
```

Replace RUN_ID with a unique identifier. The runners fail rather than overwrite an existing result directory. Record the host and use the same environment for official paired comparisons. Do not call these commands already executed on RHEL; host/access details are still pending.

## Next milestone

Recover the original expanded package/checkpoints and compare their policies with this module. Agree on the saved-model interface with Ben, then evaluate the same frozen model across all seven pathways on RHEL. After that, add layer-level event instrumentation, model error analysis, C++ kernels, and Fashion-MNIST. Hardware modeling remains later work.
