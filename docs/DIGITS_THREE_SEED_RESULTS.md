# Verified three-seed digits results — December 2, 2026

Seeds 42, 43, and 44 use the same preprocessed data and split: 1,347 training and 450 test images. All models used the fixed 400-iteration Adam procedure and retain convergence warnings. The original packages remain immutable.

For seeds 43/44, package checksums and evaluation source hashes were verified against downloaded artifacts; trainer/evaluator copies match local source. Replay of each frozen model reproduces all 16 output arrays and both metric CSVs byte-for-byte. Data arrays and split indices match seed 42. Verification evidence is in `results/imported_seeds43_44_2026-12-02/verification.json`.

| Mode | Seed 42 | Seed 43 | Seed 44 | Mean accuracy | Sample SD (pp) | Mean difference vs FP32 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 96.44% | 96.44% | 96.67% | 96.52% | 0.13 | 0.00 |
| F=4 mixed | 96.67% | 96.67% | 96.67% | 96.67% | 0.00 | +0.15 |
| F=4 full | 95.56% | 95.11% | 94.00% | 94.89% | 0.80 | -1.63 |
| F=8 mixed | 96.44% | 96.44% | 96.22% | 96.37% | 0.13 | -0.15 |
| F=8 full | 96.44% | 96.89% | 96.22% | 96.52% | 0.34 | 0.00 |

Mean normalized logit RMSE is 0.07934 (F=4 mixed), 0.25000 (F=4 full), 0.04126 (F=8 mixed), and 0.12067 (F=8 full). Full F=8 matches mean classification accuracy while its output values remain different from FP32. F=4 mixed's zero accuracy SD means identical correct-count totals on these three models, not zero numerical error or guaranteed robustness.

The means use unrounded per-seed metrics. Sample SD uses ddof=1; these are not confidence intervals. The same 450 images recur for every seed; do not treat them as 1,350 independent samples. Three seeds and one small dataset do not establish statistical superiority or general equivalence. FP8 results remain pending.

## Reproduce the summary

From the repository root:

```sh
.venv-audit/bin/python scripts/summarize_digits_seeds.py
```

The script reads the imported metrics, writes per-seed and aggregate CSVs plus provenance to `results/digits_three_seed_summary_2026-12-02`, and refuses an existing output directory. Preserve the checked-in output; select a new output path in a working copy when rerunning.

Shared model ZIPs and archive checksums for seeds 43 and 44 are prepared in `output/transfers/`, matching the seed-42 package structure. Ben should evaluate these same frozen packages, not retrain.

## Interpretation and next experiment

The full F=4 path loses accuracy for every seed; F=8 is more numerically viable in this small-model setting. Full/mixed paths also differ in bias precision, so attributing the entire gap to accumulator precision requires an additional control. The earlier tiny-value stress failure still limits F=8's range claims.

Next add per-layer operand, product, and accumulator underflow/saturation counters to the existing frozen-model evaluation. Instrumentation should preserve numerical results exactly. This can explain where the current errors arise before introducing scaling or changing the format. Complete the matched FP8 comparison and then extend to Fashion-MNIST. No hardware advantage has been measured.
