# Verified RHEL results — December 1, 2026

The returned archive `lns8_rhel_results_2026-12-01.tar.gz` was imported into `results/imported_rhel_2026-12-01/` without replacing prior runs. Its SHA-256 is recorded there.

## Execution evidence

- Validation host: engnx03a.utdallas.edu, Linux x86-64, RHEL 8.10 kernel.
- Python 3.12.15; NumPy 2.3.5.
- Policy: lns8-strict-underflow-v1, F=4 and F=8, no scaling.
- Seven validation test methods passed, including 393,216 exhaustive operator comparisons against the Decimal reference.
- Stress run: seed 20261128, five distributions, 512 vectors of length 64, 20 metric rows.
- All nine bundled source/document hashes match the local bundle. All source hashes recorded by both run manifests match current local source.

## Comparison with the November 28 Mac development run

All 35 saved arrays have identical shapes, dtypes, and bytes. All 20 CSV rows match field-for-field. This includes source workloads, reference outputs, and LNS inference outputs. The machine-readable comparison is `results/imported_rhel_2026-12-01/comparison_with_mac.json`.

This is evidence of reproducibility for this particular deterministic synthetic experiment and implementation. It does not guarantee cross-platform equality for neural-network training, arbitrary inputs, BLAS reductions, or performance measurements.

## Main numerical results

Normalized RMSE, expressed as percentages (not classification accuracy):

| Distribution | F=4 / FP32 sum | F=4 / LNS sum | F=8 / FP32 sum | F=8 / LNS sum |
| --- | ---: | ---: | ---: | ---: |
| Signed near-zero | 7.44 | 21.86 | 8.69 | 15.77 |
| ReLU/signed | 6.46 | 18.33 | 5.12 | 10.26 |
| 70% sparse | 7.15 | 15.81 | 8.06 | 10.54 |
| Tiny | 7.48 | 24.15 | 100.00 | 100.00 |

Exact-cancellation absolute RMSE is 5.837e-9 / 0.01336 for F=4 mixed/full accumulation, and 5.092e-9 / 0.00699 for F=8. Normalized error is intentionally omitted for a zero reference.

Finer F=8 resolution improves full accumulation on the non-tiny distributions, but its narrower range destroys the tiny products in this workload. FP32 accumulation cannot restore information lost during operand/product quantization.

## Limits and next milestone

These runs validate arithmetic and synthetic error behavior, not real-model accuracy or CPU speed. The stress manifest uses a generic 'local numerical stress study' purpose string and does not record a hostname; its Linux metadata and the user's run transcript establish this as the returned RHEL stress run. CPU model and BLAS details are not captured by these runners and will be needed before performance comparisons.

The next model milestone needs a shared frozen checkpoint and input/split artifacts. Recover the expanded original package if possible. If it is unavailable, deliberately establish a new RHEL-trained baseline and save artifacts for both Pranav and Ben; label it as a new experiment rather than historical reproduction.
