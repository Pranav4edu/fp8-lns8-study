# Shared digits seed-42 milestone — December 1, 2026

## Verified evidence

Imported the RHEL archive into `results/imported_digits_2026-12-01/`, preserving original bytes. Verified package checksums, trainer/evaluator copies, and every evaluation source hash. Host: engnx03a.utdallas.edu. The new Adam baseline has 1,347 training and 450 test samples, FP32 parameters, and a 64-32-ReLU-10 graph.

Training reached 400 iterations with a convergence warning. This is an initial frozen baseline, not a convergence claim or reproduction of the historical L-BFGS experiment. No training was performed during verification.

The local evaluator reproduced the saved FP32 reference exactly and ran all four LNS8 modes on those same saved test examples. All 16 arrays in predictions_and_logits.npz are byte-identical to RHEL; metrics.csv and layer_errors.csv also match byte-for-byte. See `comparison_with_mac.json` in the import directory. This establishes agreement for this checkpoint/run, not universal cross-platform determinism.

| Mode | Correct / 450 | Accuracy | Changed predictions vs FP32 | Normalized logit RMSE |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 434 | 96.44% | 0 | 0 |
| LNS8 F=4, FP32 accumulation | 435 | 96.67% | 6 | 0.072218 |
| LNS8 F=4, LNS8 accumulation | 430 | 95.56% | 16 | 0.235377 |
| LNS8 F=8, FP32 accumulation | 434 | 96.44% | 3 | 0.040328 |
| LNS8 F=8, LNS8 accumulation | 434 | 96.44% | 6 | 0.117611 |

F=8 preserves aggregate FP32 accuracy in both accumulation modes while changing some predictions. Mixed F=4 gets one additional example right, insufficient evidence of superiority. Fully quantized accumulation increases logit error for both formats. Results are limited to one seed and dataset. Ben's FP8 comparison, more seeds, operator-event diagnostics, and larger-model evaluation remain pending.

## Ben's shared model handoff

The prepared archive is `output/transfers/digits_seed42_v1.zip`; its SHA-256 is in the adjacent `.zip.sha256` file. It contains only the frozen model, shared data, FP32 reference outputs, manifest, and internal checksums. The ZIP and checksum are included in this repository for both collaborators.

After receiving and extracting the ZIP, run inside `digits_seed42_v1` on RHEL:

```sh
sha256sum -c SHA256SUMS
```

Use `numpy.load(..., allow_pickle=False)`:

- `model.npz`: w0 (64,32), b0 (32,), w1 (32,10), b1 (10,), classes (10,).
- `data.npz`: X_test and y_test, test_indices, plus train inputs/labels/indices. X_test is already divided by 16; do not normalize again.
- `fp32_reference.npz`: logits, predictions, hidden_relu.

Ben should load these exact arrays for FP8 evaluation, not retrain the model. Apply ReLU after the first layer and classify using `classes[argmax(logits)]`. The reference uses separate FP32 products and sequential left-to-right FP32 sums, then FP32 bias. Document any FP8 product rounding, accumulator/bias precision, activation quantization, or reduction changes explicitly.

Record the package checksums with each run and retain the original manifest and convergence warning. Do not modify the shared package; use new versions for model changes. The package is published alongside the trainer and evaluator in this repository.
