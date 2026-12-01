# Initial F=4 prototype audit — November 24, 2026

## Evidence and scope

Located `lns8_feasibility_tests.zip` in Downloads and imported its two Python files, README, and historical results unchanged into `baselines/initial_feasibility`. The import manifest contains archive and file SHA-256 hashes. Cached bytecode was excluded. This is the earlier prototype, not the expanded `FP8_LNS8_Study` package.

All new execution in this audit was on macOS arm64 using Python 3.12. These are local development results. No RHEL connection or official RHEL run has occurred. No files have been pushed.

## What each supplied file does

- `fp8_lns8_sanity.py`: ml_dtypes FP8 conversion; F=4 LNS encode/decode; encoded multiplication; integer correction-LUT addition; four synthetic dot-product workloads (2,048 vectors of length 128 each).
- `digits_mlp_compare.py`: loads bundled digits, divides pixel values by 16, uses a stratified 75/25 split with seed 20261123, trains an sklearn 32-hidden-unit MLP with seed 42 and L-BFGS, casts model coefficients to FP32, and compares four inference modes using the same in-memory model and inputs.
- `results.txt`: prior single-run classification, disagreement, and normalized error values.
- `README.md`: prototype format description, run commands, prior results, and limitations.

The archive has no unit-test suite, dependency lock, saved checkpoint, F=8 implementation, full-FP8 accumulator, C++ benchmark, or Fashion-MNIST runner. Those are reported contents of a different package still to be recovered.

## Confirmed findings

1. **FP8 saturation policy differs from the later study.** The converter casts directly to E4M3FN without clipping to 448. A local input of 1000 produces NaN. Preserve this prototype behavior for historical reproduction; Ben should implement any saturation policy as an explicit later configuration.
2. **Product precision differs.** FP8 multiplies decoded operands in FP32; LNS clamps/underflows the product in its eight-bit encoding before decoding. A matched-product comparison is still needed.
3. **Reduction order differs.** FP32 and FP8 use NumPy matrix multiplication; LNS uses a sequential loop. BLAS and reduction differences are confounding variables. No timing comparison was performed.
4. **LNS subtraction underflow is checked after correction rounding.** Four ordered signed input pairs differ from quantizing the real arithmetic result with the documented strict half-minimum threshold: `(1,131)`, `(3,129)`, `(129,3)`, `(131,1)`.
5. **Training is not saved.** Every model-script execution retrains; matching seeds does not establish identical checkpoints across environments. The source casts coefficients to FP32 after fitting. Training/optimizer precision should be inspected before describing the training process as wholly FP32.
6. **Convergence warnings are suppressed.** The script hides sklearn convergence warnings and does not record optimizer status. A robust runner should retain this information.
7. **Nonfinite LNS inputs lack a clear policy.** Specify and test NaN/infinity handling before claiming general conversion correctness.

## Independent arithmetic validation

Eight new unittest checks pass, covering all-byte decoding, signed-zero round trips, half-minimum encoding boundaries for both signs, exact cancellation, zero identities, exhaustive multiplication, exhaustive candidate addition, and repeated cancellation at lengths 2 through 784.

- Multiplication: 65,536 ordered pairs; zero numerical-code mismatches against the corrected reference.
- Original LUT addition: 65,536 ordered pairs; four numerical-code mismatches. There are also 128 signed-zero-only differences from the reference; these do not change numerical value and are reported separately.
- Candidate addition: all 65,536 pairs match the reference numerically, changing exactly the four underflow pairs.

Reference encoding uses nearest logarithmic code, ties to even, finite saturation, and a strict `< 2^-17` underflow test. Addition uses binary64 real arithmetic. Multiplication evaluates the algebraically exact power-of-two exponent before conversion to binary64, avoiding an artificial boundary error from multiplying rounded irrational magnitudes.

The first reference version produced 120 false multiplication mismatches at exactly half the minimum. Those provisional outputs are retained under `provisional_fp64_reference/` for auditability; they are superseded, not baseline bugs. A boundary comparison requires more care than simply using FP64 everywhere.

## Separate correction candidate

`experiments/lns8_underflow_candidate.py` preserves the baseline LUT arithmetic but tests the subtraction underflow threshold before rounding the correction. It precomputes an integer minimum-high-code table using the unrounded correction. For example, codes 3 and 129 sum to about 7.5162615e-6, below 2^-17 (~7.6293945e-6); the original returns 2^-16 while the candidate returns zero.

This is an explicit numerical-policy correction candidate, not a silent replacement of historical code. It has not been integrated into official model runs or benchmarked, and its extra lookup/logic costs must be included in future performance analysis. No inference-accuracy benefit is claimed.

## Local model execution (retraining, not checkpoint reproduction)

| Mode | Historical accuracy | Local retraining accuracy | Local disagreement vs FP32 | Local normalized logit RMSE |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 96.00% | 95.56% | 0.00% | 0.0000 |
| FP8 + FP32 | 95.78% | 96.00% | 1.33% | 0.0644 |
| LNS8 F=4 + FP32 | 95.11% | 94.44% | 1.33% | 0.1320 |
| LNS8 F=4 + LNS8 | 90.89% | 89.11% | 9.56% | 0.3355 |

All local modes used the same newly trained model and 450 test samples within that execution. The original script did not save the trained model, so this output cannot be reused as a frozen-checkpoint baseline. These differences cannot be attributed to CPU cores alone; training, dependencies, BLAS, and missing original artifacts are unresolved factors. Do not substitute this table for the earlier three-seed results.

## Commands and artifacts

Executed from the study workspace:

```sh
.venv-audit/bin/python scripts/audit_initial_lns8.py
.venv-audit/bin/python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv-audit/bin/python baselines/initial_feasibility/fp8_lns8_sanity.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv-audit/bin/python baselines/initial_feasibility/digits_mlp_compare.py
```

Raw output, package lock, source hashes, and environment/build metadata are in `results/local_audit_2026-11-24/`. The NumPy configuration command emitted a nonfatal optional-PyYAML warning; build metadata was still captured. Thread-related environment variables were set as shown; this is not a claim that CPU affinity or all backend behavior was independently controlled.

## Next work

1. Confirm the designated RHEL host, project directory, and access method.
2. Recover the expanded package and frozen checkpoints; compare its operators against the prototype before porting corrections.
3. Run the arithmetic tests on RHEL and preserve exact environment metadata.
4. Establish a shared checkpoint-saving runner and agreed product/reduction/bias semantics for Ben's FP8 and Pranav's LNS8 paths.
5. Extend to F=8 and the seven-mode comparison only after reviewing the expanded source. Fashion-MNIST and CPU benchmarking follow baseline validation.
