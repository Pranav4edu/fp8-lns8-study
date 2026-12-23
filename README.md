# FP8 versus LNS8 software feasibility study

Pranav Kumsi and Ben | Advisor: Professor William Swartz | University of Texas at Dallas

Can experimental LNS8 preserve useful neural-network inference accuracy, and does its complete arithmetic path justify further hardware investigation?

**Ownership: Ben = FP8; Pranav = LNS8. Both evaluate identical frozen FP32 weights and test data.** Official comparisons use the shared RHEL host `engnx03a.utdallas.edu`.

## Standalone LNS8 hardware exploration — December 23, 2026

A separate [SKY130A RTL and physical-design prototype](hardware/lns8_sky130/)
implements encoded multiplication, addition and subtraction with registered
benchmark wrappers. The standalone combinational ALU passed all 196,608
encoded arithmetic comparisons against its own reference. The three
physical-design runs reported zero Magic DRC and LVS errors; only the
multiplier met the modeled 10 ns setup/hold target.

This exploration uses an experimental F=8 encoding and **is not bit-compatible
with the software study's numerical contract** (different zero-code and
underflow policies). It does not change the frozen-model results, demonstrate
FP8-versus-LNS8 hardware superiority, or constitute fabricated silicon.
[Physical results and limitations](hardware/lns8_sky130/PHYSICAL_README.md).

## Latest update — December 10, 2026

Ben's FP8 E4M3FN implementation, frozen-model evaluator, tests, and seed-42
cloud results are now merged. The study includes **seven inference modes**:
FP32, four LNS8 configurations, and two FP8 configurations.

- All three shared digits checkpoints (seeds **42, 43, 44**) were trained on RHEL;
  their LNS8 inference results and range diagnostics are verified on that host.
- Both FP8 modes reproduce locally for all three frozen packages, including
  exact reproduction of each saved FP32 reference. All 10 saved seed-42 arrays
  and all three FP8 CSV files match the committed cloud run exactly; package
  and recorded source hashes were checked.
- **All 24 unit tests passed locally** during PR review, including exhaustive
  FP8 addition and multiplication checks against Fraction references.
- **Official FP8 evaluation on RHEL remains pending.** Current FP8 evidence is
  from the cloud sandbox and local replay, not the shared RHEL host.

### Three-seed accuracy summary

FP32 and LNS8 rows summarize verified RHEL results. FP8 rows summarize the
December 10 local replays. This is a preliminary comparison across hosts;
the official seven-mode comparison requires the FP8 RHEL runs.

| Mode | Mean accuracy | Sample SD (percentage points) |
| --- | ---: | ---: |
| FP32 | 96.52% | 0.13 |
| LNS8 F=4 + FP32 accumulation | 96.67% | 0.00 |
| LNS8 F=4 + LNS8 accumulation | 94.89% | 0.80 |
| LNS8 F=8 + FP32 accumulation | 96.37% | 0.13 |
| LNS8 F=8 + LNS8 accumulation | 96.52% | 0.34 |
| FP8 E4M3FN + FP32 accumulation | 96.44% | 0.22 |
| FP8 E4M3FN + FP8 accumulation | 95.56% | 0.59 |

All three training runs reached 400 iterations with convergence warnings.
Sample SD uses ddof=1; it is not a confidence interval. These are repeated
models on the same 450 test images, not 1,350 independent test examples.
The three-seed mean for full F=8 matches FP32, but that does not establish
identical predictions, superiority over FP8, or hardware benefit.

Evidence: [LNS8 per-seed metrics](results/digits_three_seed_summary_2026-12-02/per_seed.csv),
[LNS8 aggregate metrics](results/digits_three_seed_summary_2026-12-02/summary.csv),
and [FP8 seed-42 cloud artifacts](results/digits_seed42_fp8_cloud_2026-12-10/).
The seed-43/44 FP8 replay artifacts are currently local; the commands below
regenerate them and the seven-mode summary from the published packages.
The [December 2 three-seed analysis](docs/DIGITS_THREE_SEED_RESULTS.md) and
[seed-42 research analysis](docs/RESEARCH_ANALYSIS_2026-12-02.md) describe the
earlier LNS8 milestone and predate the merged FP8 work.

These are software numerical results. They do not measure GPU speed, hardware
area, or energy. Next: official FP8 RHEL runs and a control holding bias
precision fixed while comparing accumulator precision.

## Frozen model packages

All three packages use identical data and split indices. Each model is frozen;
evaluate these packages directly rather than retrain for each number format.

| Seed | Frozen package | Archive checksum |
| --- | --- | --- |
| 42 | [Model ZIP](output/transfers/digits_seed42_v1.zip) | [SHA-256](output/transfers/digits_seed42_v1.zip.sha256) |
| 43 | [Model ZIP](output/transfers/digits_seed43_v1.zip) | [SHA-256](output/transfers/digits_seed43_v1.zip.sha256) |
| 44 | [Model ZIP](output/transfers/digits_seed44_v1.zip) | [SHA-256](output/transfers/digits_seed44_v1.zip.sha256) |

## Seed-42 milestone — December 1, 2026

- F=4/F=8 multiplication, addition, and subtraction passed **393,216 exhaustive operator comparisons** on RHEL. Seven core LNS8 test methods passed; the local suite at that milestone had 15 methods including archived-prototype tests.
- Five synthetic stress distributions were evaluated. All 35 saved arrays and 20 metric rows match the Mac development run exactly.
- A **new shared digits model** was trained on RHEL, frozen, and evaluated in all four LNS8 modes. Returned artifacts and source hashes were verified. Local replay reproduces all 16 saved inference arrays and both metric files exactly.
- Seeds 43 and 44 and their LNS8 range diagnostics followed on December 2; FP8 implementation and preliminary results followed on December 10. Fashion-MNIST and performance benchmarks remain pending.

## Reproduce the study

### 1. Get the repository and shared package

Clone this private repository using your authenticated GitHub account, or pull its latest `main` if already cloned:

```sh
git clone https://github.com/Pranav4edu/fp8-lns8-study.git
cd fp8-lns8-study
```

The three ZIPs and checksum files are included when you clone/pull. On RHEL, from the repository root, verify and unpack all three:

```sh
set -e
for seed in 42 43 44; do
  (cd output/transfers && sha256sum -c "digits_seed${seed}_v1.zip.sha256")
  unzip -n "output/transfers/digits_seed${seed}_v1.zip" -d artifacts
  (cd "artifacts/digits_seed${seed}_v1" && sha256sum -c SHA256SUMS)
done
```

Expect all four internal files in each package to report `OK`. On macOS, use `shasum -a 256 -c` in place of `sha256sum -c`. **Use the saved packages directly; do not train a separate FP8 model.**

### 2. Understand the saved model

Architecture: **64 inputs -> 32 hidden units -> ReLU -> 10 logits**. Dataset: scikit-learn's 8x8 handwritten digits, with 1,347 training and 450 test examples. Training seeds: 42, 43, 44; shared split seed: 20261123.

| File | Contents |
| --- | --- |
| `model.npz` | FP32 `w0` (64,32), `b0` (32,), `w1` (32,10), `b1` (10,), and `classes` |
| `data.npz` | `X_test`, `y_test`, `test_indices`; also training inputs, labels, and indices |
| `fp32_reference.npz` | Saved `logits`, `predictions`, and `hidden_relu` |
| `manifest.json` | Training setup, environment, preprocessing, reference policy, accuracy, and warnings |
| `SHA256SUMS` | Checksums of the four files above |

Load NPZ files with `numpy.load(path, allow_pickle=False)`. **Inputs are already divided by 16; do not normalize them again.** Predict classes using `classes[argmax(logits)]`.

This is a new Adam-trained baseline, not reproduction of the historical L-BFGS model. Training reached 400 iterations with a convergence warning. Native FP32 parameters were checked; we do not claim every optimizer intermediate used FP32. Preserve the warning and manifest when reporting results.

### 3. Set up Python and run the tests

Use Python 3.12 in a user environment; do not replace RHEL's system Python:

```sh
python3.12 -m venv .venv-study
.venv-study/bin/python -m pip install -r requirements-model.txt
.venv-study/bin/python -m unittest discover -s tests -v
.venv-study/bin/python scripts/validate_lns8.py --out results/validation_NEW_RUN
```

The full suite currently has 24 tests. `validate_lns8.py` runs only the seven
core LNS8 tests and saves host-labeled validation evidence. Replace `NEW_RUN`
with a unique identifier in all commands; existing output directories are rejected.

For arithmetic/stress work alone, `requirements-lns8.txt` installs NumPy without the model-training dependencies:

```sh
.venv-study/bin/python scripts/lns8_stress.py --out results/stress_NEW_RUN
```

### 4. Evaluate LNS8 and FP8 on the frozen models

```sh
set -e
for seed in 42 43 44; do
  .venv-study/bin/python scripts/evaluate_shared_lns8.py \
    --package "artifacts/digits_seed${seed}_v1" \
    --out "results/digits_seed${seed}_lns8_NEW_RUN"
  .venv-study/bin/python scripts/evaluate_shared_fp8.py \
    --package "artifacts/digits_seed${seed}_v1" \
    --out "results/digits_seed${seed}_fp8_NEW_RUN"
done
```

Both evaluators verify package checksums and exactly reproduce the saved FP32
logits, predictions, and hidden activations before evaluating quantized modes;
neither trains. Each saves `metrics.csv`, `layer_errors.csv`,
`predictions_and_logits.npz`, and a manifest with package/source hashes and
host/software details. The FP8 evaluator also saves per-layer `range_events.csv`.
Keep the complete run directories when transferring results for verification.

### 5. Build the seven-mode summary

```sh
.venv-study/bin/python scripts/summarize_seven_modes.py \
  --fp8 42=results/digits_seed42_fp8_NEW_RUN \
        43=results/digits_seed43_fp8_NEW_RUN \
        44=results/digits_seed44_fp8_NEW_RUN \
  --out results/seven_mode_summary_NEW_RUN
```

This combines the supplied FP8 runs with the **committed, verified RHEL LNS8
metrics** for each seed; it does not read the newly generated LNS8 directories.
It checks that the FP32 baseline accuracies agree and writes `per_seed.csv`,
`summary.csv`, and `provenance.json`. Use the evaluators' manifests to verify
package identity and host before treating a summary as an official comparison.

## Numerical policies

- **FP32 reference:** separate FP32 products and left-to-right FP32 additions,
  followed by FP32 bias; ReLU follows the hidden layer.
- **LNS8:** experimental F=4 and F=8 formats, with the conversion and arithmetic
  policies in [LNS8 implementation details](docs/LNS8_IMPLEMENTATION.md).
- **FP8:** E4M3FN with subnormals, round-to-nearest ties-to-even, finite overflow
  saturated to +/-448, and nonfinite inputs rejected on encode.
- **All quantized modes:** inputs and weights are encoded to the chosen format;
  every product is rounded to eight bits before accumulation. Reduction is
  left-to-right, with bias added last and no scaling. Hidden-layer ReLU outputs
  are encoded to the chosen format when used as inputs to the next layer.
- **FP32 accumulation:** decode each rounded product to FP32, accumulate in
  FP32, and add FP32 bias. **Full eight-bit accumulation:** round every addition
  in the chosen format, including the encoded bias addition.

Bias precision changes along with accumulator precision in the current modes,
so these results do not isolate the effect of accumulation alone. FP32 products
from decoded operands would also have a different intermediate-precision budget
from the current rounded eight-bit products and must be labeled separately.

## Per-seed model results

The first table uses the frozen seed-42 model and 450 test images; the following tables use the corresponding seed-43 and seed-44 packages. Normalized logit RMSE is a numerical-error ratio, not classification error.

FP8 results are preliminary: the committed [seed-42 evidence](results/digits_seed42_fp8_cloud_2026-12-10/) comes from a cloud sandbox, and all three seeds' FP8 metrics were reproduced locally during PR review. Official FP8 evaluation on the shared RHEL host remains pending. Each local run verified the package checksums and reproduced the saved FP32 reference exactly.

### Seed 42 — all seven modes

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
| `src/fp8_core/` | FP8 E4M3FN conversions, arithmetic, linear layers, and ReLU inference |
| `scripts/train_shared_digits.py` | New-baseline trainer; saves immutable model/data/reference packages |
| `scripts/evaluate_shared_lns8.py` | Four-mode LNS8 frozen-model evaluation |
| `scripts/evaluate_shared_fp8.py` | Two-mode FP8 frozen-model evaluation and range counters |
| `scripts/summarize_seven_modes.py` | Per-seed and aggregate comparison using supplied FP8 runs and committed RHEL LNS8 metrics |
| `scripts/diagnose_shared_lns8.py` | LNS8 range diagnostics with exact baseline-output checks |
| `tests/` | 24 tests covering Decimal/Fraction references, exhaustive arithmetic, inference, diagnostics, and archived prototypes |
| `results/imported_digits_2026-12-01/` | Original RHEL model and inference evidence, imported scripts, and comparison report |
| `results/imported_seeds43_44_2026-12-02/` | Frozen seed-43/44 packages and verified RHEL LNS8 results |
| `results/digits_seed42_mac_verification_2026-12-01/` | Replay of the frozen RHEL model on the Mac |
| `results/digits_seed42_fp8_cloud_2026-12-10/` | Committed preliminary FP8 seed-42 cloud evidence |
| `results/imported_range_rhel_2026-12-02/` | Verified LNS8 range diagnostics for all three seeds |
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
