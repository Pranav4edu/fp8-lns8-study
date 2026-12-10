# FP8 versus LNS8 software feasibility study

Pranav Kumsi and Ben | Advisor: Professor William Swartz | University of Texas at Dallas

Can experimental LNS8 preserve useful neural-network inference accuracy, and does its complete arithmetic path justify further hardware investigation?

**Ownership: Ben = FP8; Pranav = LNS8. Both evaluate identical frozen FP32 weights and test data.** Official comparisons use the shared RHEL host `engnx03a.utdallas.edu`.

## Latest update — December 2, 2026

All three shared digits checkpoints (seeds **42, 43, 44**) have now been trained
and evaluated on RHEL. Download the exact packages below for Ben's FP8 comparison:

| Seed | Frozen package | Archive checksum |
| --- | --- | --- |
| 42 | [Model ZIP](output/transfers/digits_seed42_v1.zip) | [SHA-256](output/transfers/digits_seed42_v1.zip.sha256) |
| 43 | [Model ZIP](output/transfers/digits_seed43_v1.zip) | [SHA-256](output/transfers/digits_seed43_v1.zip.sha256) |
| 44 | [Model ZIP](output/transfers/digits_seed44_v1.zip) | [SHA-256](output/transfers/digits_seed44_v1.zip.sha256) |

All three packages use identical data and split indices. Each model is frozen;
Ben should evaluate these packages directly rather than retrain. Follow the
seed-42 instructions below, substituting 43 or 44 in package/output names.

| Mode | Mean accuracy | Sample SD (percentage points) |
| --- | ---: | ---: |
| FP32 | 96.52% | 0.13 |
| LNS8 F=4 + FP32 accumulation | 96.67% | 0.00 |
| LNS8 F=4 + LNS8 accumulation | 94.89% | 0.80 |
| LNS8 F=8 + FP32 accumulation | 96.37% | 0.13 |
| LNS8 F=8 + LNS8 accumulation | 96.52% | 0.34 |

All three training runs reached 400 iterations with convergence warnings.
Sample SD uses ddof=1; it is not a confidence interval. These are repeated
models on the same 450 test images, not 1,350 independent test examples.
The three-seed mean for full F=8 matches FP32, but that does not establish
identical predictions, superiority over FP8, or hardware benefit.

Package/source hashes were verified, and local replay matches RHEL outputs
exactly for each model. See the [three-seed research summary](docs/DIGITS_THREE_SEED_RESULTS.md),
[per-seed metrics](results/digits_three_seed_summary_2026-12-02/per_seed.csv),
[aggregate metrics](results/digits_three_seed_summary_2026-12-02/summary.csv), and
[seed-42 research analysis](docs/RESEARCH_ANALYSIS_2026-12-02.md).

Per-layer LNS8 range diagnostics are now verified on RHEL for all three seeds. Next: Ben's matched FP8 evaluation and a control holding bias precision fixed while comparing accumulator precision.

## Seed-42 milestone — December 1, 2026

- F=4/F=8 multiplication, addition, and subtraction passed **393,216 exhaustive operator comparisons** on RHEL. Seven current LNS8 test methods passed; the complete local suite has 15 methods including archived-prototype tests.
- Five synthetic stress distributions were evaluated. All 35 saved arrays and 20 metric rows match the Mac development run exactly.
- A **new shared digits model** was trained on RHEL, frozen, and evaluated in all four LNS8 modes. Returned artifacts and source hashes were verified. Local replay reproduces all 16 saved inference arrays and both metric files exactly.
- **Ben's matched FP8 evaluation is the next step.** Fashion-MNIST and performance benchmarks remain pending; the December 2 update above covers the additional seeds.

These are software numerical results. They do not measure GPU speed, hardware area, or energy.

### 1. Get the repository and shared package

Clone this private repository using your authenticated GitHub account, or pull its latest `main` if already cloned:

```sh
git clone https://github.com/Pranav4edu/fp8-lns8-study.git
cd fp8-lns8-study
```

The shared package is [digits_seed42_v1.zip](output/transfers/digits_seed42_v1.zip), with an [archive checksum](output/transfers/digits_seed42_v1.zip.sha256). The ZIP is included when you clone/pull. On RHEL, from the repository root:

```sh
(cd output/transfers && sha256sum -c digits_seed42_v1.zip.sha256)
unzip -n output/transfers/digits_seed42_v1.zip -d artifacts
(cd artifacts/digits_seed42_v1 && sha256sum -c SHA256SUMS)
```

Expect all four internal files to report `OK`. **Use this package directly; do not train a separate FP8 model.**

### 2. Understand the saved model

Architecture: **64 inputs -> 32 hidden units -> ReLU -> 10 logits**. Dataset: scikit-learn's 8x8 handwritten digits, with 1,347 training and 450 test examples. Training seed 42; split seed 20261123.

| File | Contents |
| --- | --- |
| `model.npz` | FP32 `w0` (64,32), `b0` (32,), `w1` (32,10), `b1` (10,), and `classes` |
| `data.npz` | `X_test`, `y_test`, `test_indices`; also training inputs, labels, and indices |
| `fp32_reference.npz` | Saved `logits`, `predictions`, and `hidden_relu` |
| `manifest.json` | Training setup, environment, preprocessing, reference policy, accuracy, and warnings |
| `SHA256SUMS` | Checksums of the four files above |

Load NPZ files with `numpy.load(path, allow_pickle=False)`. **Inputs are already divided by 16; do not normalize them again.** Predict classes using `classes[argmax(logits)]`.

This is a new Adam-trained baseline, not reproduction of the historical L-BFGS model. Training reached 400 iterations with a convergence warning. Native FP32 parameters were checked; we do not claim every optimizer intermediate used FP32. Preserve the warning and manifest when reporting results.

### 3. Reproduce the reference and LNS8 evaluation

Use Python 3.12 in a user environment; do not replace RHEL's system Python:

```sh
python3.12 -m venv .venv-study
.venv-study/bin/python -m pip install -r requirements-model.txt
.venv-study/bin/python scripts/validate_lns8.py --out results/validation_NEW_RUN
.venv-study/bin/python scripts/evaluate_shared_lns8.py --package artifacts/digits_seed42_v1 --out results/digits_seed42_NEW_RUN
```

Replace `NEW_RUN` with a unique identifier. Existing output directories are rejected. The evaluator checks all package hashes and reproduces the saved FP32 reference before evaluating LNS8; it never trains.

For arithmetic/stress work alone, `requirements-lns8.txt` installs NumPy without the model-training dependencies:

```sh
.venv-study/bin/python scripts/lns8_stress.py --out results/stress_NEW_RUN
```

### 4. Add FP8 results under the same contract

Ben owns FP8 E4M3FN operands with FP32 and full-FP8 accumulation. Use the same saved model, inputs, labels, and preprocessing. Document:

- Product rounding and saturation, including the planned FP8 finite limit of 448.
- Reduction order, accumulator precision, bias precision/order, and activation quantization.
- Any scaling policy; the current LNS8 runs use no scaling.

The shared FP32 reference uses separate FP32 products and sequential left-to-right FP32 additions, then FP32 bias. ReLU follows the hidden layer. Both current LNS8 and FP8 evaluators round products to eight bits before accumulation. A future comparison using FP32 products from decoded operands would have a different intermediate-precision budget and must be labeled separately.

Report accuracy, disagreement with saved FP32 predictions, logit RMSE/normalized RMSE, and per-layer errors. Record package hashes, source revision/hash, configuration, and host/software environment with each run. See [the current evaluator](scripts/evaluate_shared_lns8.py) for the CSV schema and reference checks.

## Verified model results

The first table uses the frozen seed-42 model and 450 test images; the following tables use the corresponding seed-43 and seed-44 packages. Normalized logit RMSE is a numerical-error ratio, not classification error.

FP8 results are preliminary: the committed [seed-42 evidence](results/digits_seed42_fp8_cloud_2026-12-10/) comes from a cloud sandbox, and all three seeds' FP8 metrics were reproduced locally during PR review. Official FP8 evaluation on the shared RHEL host remains pending. Each local run verified the package checksums and reproduced the saved FP32 reference exactly.

| Mode | Accuracy | Changed predictions vs FP32 | Normalized logit RMSE |
| --- | ---: | ---: | ---: |
| FP32 | 96.44% | 0 | 0 |
| LNS8 F=4 + FP32 accumulation | 96.67% | 6 | 0.072218 |
| LNS8 F=4 + LNS8 accumulation | 95.56% | 16 | 0.235377 |
| LNS8 F=8 + FP32 accumulation | 96.44% | 3 | 0.040328 |
| LNS8 F=8 + LNS8 accumulation | 96.44% | 6 | 0.117611 |
| FP8 + FP32 accumulation | 96.44% | 1 | 0.0448 |
| FP8 + FP8 accumulation | 96.22% | 4 | 0.1295 |

### FP8 seed 43

| Mode | Accuracy | Changed predictions | Normalized logit RMSE |
| --- | ---: | ---: | ---: |
| FP32 | 96.44% | 0 | 0 |
| FP8 + FP32 accumulation | 96.67% | 1 | 0.0470 |
| FP8 + FP8 accumulation | 95.33% | 10 | 0.1410 |

### FP8 seed 44

| Mode | Accuracy | Changed predictions | Normalized logit RMSE |
| --- | ---: | ---: | ---: |
| FP32 | 96.67% | 0 | 0 |
| FP8 + FP32 accumulation | 96.22% | 3 | 0.0509 |
| FP8 + FP8 accumulation | 95.11% | 10 | 0.1393 |

On seed 42, full F=8 preserves aggregate FP32 accuracy while changing some predictions. F=4 mixed precision gets one additional example right; this does not establish superiority. Findings remain limited to one small dataset and three models with training convergence warnings. Preliminary FP8 comparisons are shown above; they do not establish a hardware performance or energy advantage.

## Code, evidence, and documentation

| Location | Purpose |
| --- | --- |
| `src/lns8_core/` | Experimental F=4/F=8 conversions, operators, linear layers, and ReLU inference |
| `scripts/train_shared_digits.py` | New-baseline trainer; saves immutable model/data/reference packages |
| `scripts/evaluate_shared_lns8.py` | Four-mode LNS8 frozen-model evaluation |
| `tests/` | Independent Decimal reference, exhaustive tests, and archived-prototype checks |
| `results/imported_digits_2026-12-01/` | Original RHEL model and inference evidence, imported scripts, and comparison report |
| `results/digits_seed42_mac_verification_2026-12-01/` | Replay of the frozen RHEL model on the Mac |
| `results/imported_rhel_2026-12-01/` | RHEL arithmetic/stress evidence and cross-platform comparison |
| `baselines/initial_feasibility/` | Earlier four-mode F=4 prototype, preserved unchanged with provenance |
| `output/transfers/` | Shared model ZIP/checksum and earlier arithmetic transfer bundle |

Read [model results and loading details](docs/DIGITS_SEED42_RESULTS.md),
[training/package specification](docs/SHARED_DIGITS_MODEL.md),
[LNS8 numerical policies](docs/LNS8_IMPLEMENTATION.md),
[RHEL stress results](docs/RHEL_RESULTS_2026-12-01.md), and
[the progress log](RESEARCH_PROGRESS.md).
The [scope PDF](output/pdf/FP8_LNS8_Project_Scopes_Pranav_Ben.pdf) and
[historical handoff](docs/COMPLETE_TECHNICAL_HANDOFF.md) describe earlier planning;
use this README and the dated progress log for current completion status.

## Next experiments and boundaries

1. Run both FP8 modes on the shared RHEL host using the published packages; jointly review matched numerical policies.
2. Complete the official seven-mode comparison on the published seeds 42, 43, and 44; the four LNS8 modes are already evaluated on RHEL for each.
3. Hold bias precision fixed to isolate accumulator precision; range-event diagnostics are complete. Investigate product precision/scaling in separate controlled experiments.
4. Extend the validated pipeline to Fashion-MNIST (784 -> 128 -> ReLU -> 10).
5. Benchmark conversions, multiplication, addition, and complete accumulation paths on the same RHEL host.

Use a new package version for any model change; never overwrite a published checkpoint. Vortex RTL, SimX integration, FPGA synthesis, and compiler development remain outside this initial software study. The older expanded `FP8_LNS8_Study` package and its historical checkpoints have not been recovered; their reported results remain distinct from the new verified baseline above.

## Per-layer range diagnostics

The [diagnostic workflow](docs/LNS8_RANGE_DIAGNOSTICS.md) measures operand, product and accumulator range events. All 12 seed/mode combinations preserve logits byte-for-byte on RHEL. All three returned range-event CSVs match local replay exactly; package, baseline, and source hashes are verified. Evidence: `results/imported_range_rhel_2026-12-02/verification.json`. Transfer bundle: `output/transfers/lns8_range_diagnostics_2026-12-02.zip`.

GPU access is being discussed with the advisor; hardware model and rental duration are not yet confirmed. Existing experiments are CPU software simulations, with no measured GPU speed or energy advantage. Any GPU implementation must first reproduce the frozen numerical reference.
