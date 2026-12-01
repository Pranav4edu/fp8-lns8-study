# FP8 versus LNS8 software feasibility study

Investigators: Pranav Kumsi and Ben. Advisor: Professor William Swartz, University of Texas at Dallas.

Research question: can experimental LNS8 support useful neural-network inference, and does the complete arithmetic path justify further hardware cost modeling?

## Current status — December 1, 2026

LNS8 F=4/F=8 arithmetic and synthetic stress tests have now run on the shared
RHEL host `engnx03a.utdallas.edu`. Seven LNS8 validation tests passed, covering
393,216 exhaustive operator comparisons. All 35 saved workload/output arrays
and all 20 metric rows match the earlier Mac development run exactly.

See [verified RHEL results](docs/RHEL_RESULTS_2026-12-01.md) and
[implementation and run instructions](docs/LNS8_IMPLEMENTATION.md).
Frozen-model comparison with Ben's FP8 pathway remains the next milestone.

### Quick start for the current LNS8 module

```sh
python3.12 -m venv .venv-lns8
.venv-lns8/bin/python -m pip install -r requirements-lns8.txt
.venv-lns8/bin/python scripts/validate_lns8.py --out results/validation_NEW_RUN
.venv-lns8/bin/python scripts/lns8_stress.py --out results/stress_NEW_RUN
```

Choose a fresh output directory for each run. These commands require NumPy only;
the archived prototype tests also require ml_dtypes. Source hashes and run
metadata are saved with the outputs. The full 15-test suite passed locally before
this initial repository publication.

## Shared frozen models: workflow for Ben and Pranav

**Ben owns FP8; Pranav owns LNS8. Both download and evaluate the same saved
FP32 model and test data. Do not train separate models for the two formats.**

The agreed next step is to create a new shared digits baseline on RHEL if the
original checkpoints cannot be recovered. This will be labeled a new experiment,
not reproduction of the historical model results. No shared model package has
been generated or uploaded yet.

1. Train once on the designated RHEL host for each training seed, then freeze
   the model. Start with one seed to validate the pipeline before adding more.
2. Save a versioned package containing weights, biases, architecture, test
   inputs and labels, train/test split indices, preprocessing details, seeds,
   dependency versions, training configuration, and source revision. Include
   FP32 reference logits/predictions and metrics from the shared evaluator.
3. Publish the small digits package in this private repository with a SHA-256
   checksum manifest. Both collaborators download the same package version;
   there is no need to send separate copies manually.
4. Verify file checksums before evaluation. Matching hashes confirm identical
   artifact bytes; record the package version and hashes with every result.
   Preserve published packages and create a new version for any changes.
5. Pranav evaluates F=4/F=8 LNS8 with FP32/full-LNS accumulation. Ben evaluates
   FP8 with FP32/full-FP8 accumulation. Both compare against the shared FP32
   reference using identical inputs and frozen parameters.

Agree on product rounding, reduction order, bias precision, activation
quantization, and scaling before comparing outputs. In particular, eight-bit
LNS products and FP32 products from decoded FP8 operands have different
intermediate precision even when both use FP32 accumulation. Label this
explicitly and use a controlled matched-product comparison where appropriate.

Official comparisons run on the same RHEL host and software environment.
Downloading identical weights does not by itself guarantee identical execution
across different arithmetic kernels or machines. Fashion-MNIST follows once
the shared digits pipeline is validated.

## Earlier audit status — November 24, 2026

As of November 24, 2026, the earlier `lns8_feasibility_tests.zip` prototype has been located and imported unchanged into `baselines/initial_feasibility`. It supports four modes with LNS8 F=4, not the complete seven-mode study. The expanded package and original checkpoints remain missing.

Local macOS development checks now run: eight tests pass, exhaustive F=4 operator comparisons have been recorded, and a separate candidate fixes four signed-addition underflow mismatches against the real-result reference. The original prototype remains unchanged. A local retraining run differs from the historical accuracy table; it is not official RHEL evidence or saved-checkpoint reproduction.

See [initial prototype audit](docs/INITIAL_PROTOTYPE_AUDIT.md), [research progress](RESEARCH_PROGRESS.md), and [baseline audit checklist](docs/BASELINE_AUDIT.md).

### Local development checks

Use Python 3.10+ (the recorded local audit used Python 3.12). Dependencies and raw outputs are recorded under `results/local_audit_2026-11-24/`.

```sh
python3.12 -m venv .venv-audit
.venv-audit/bin/python -m pip install -r results/local_audit_2026-11-24/requirements-lock.txt
.venv-audit/bin/python -m unittest discover -s tests -v
.venv-audit/bin/python scripts/audit_initial_lns8.py
```

The audit script's output directory is specific to this development run; use a distinct directory for future official results. Validate the dependency lock on the intended RHEL host before adopting it there.

## Initial experiment

Use the scikit-learn digits classifier, 64 -> 32 -> ReLU -> 10, with 1,347 training samples and 450 test samples. Reproduce training seeds 42, 43, and 44 from the original package. Within each seed, reuse exactly the same frozen weights, split, inputs, and graph across these seven configurations:

| Format | Accumulation |
| --- | --- |
| FP32 | FP32 |
| FP8 E4M3FN | FP32 |
| FP8 E4M3FN | FP8 |
| Experimental LNS8 F=4 | FP32 |
| Experimental LNS8 F=4 | LNS8 |
| Experimental LNS8 F=8 | FP32 |
| Experimental LNS8 F=8 | LNS8 |

Retain the baseline FP8 finite-saturation policy at magnitude 448. Experimental LNS8 uses one sign bit and seven magnitude bits: magnitude code 127 represents zero, and codes 0 through 126 decode to magnitude 2^((q-64)/F). Exact rounding, underflow, and operator policies must be recovered from the baseline before implementation changes.

Record accuracy, prediction disagreement, logit and layer errors, underflow and saturation, and runtime. Validate operators separately using reference arithmetic and exhaustive eight-bit code pairs where practical.

## Sequence and boundaries

1. Preserve and audit the original package; reproduce tests and digits results.
2. Strengthen numerical tests and isolate operand, product, and accumulator errors.
3. Extend to Fashion-MNIST (784 -> 128 -> ReLU -> 10) after baseline validation, as requested in the research brief.
4. Improve C++ operator benchmarks and record raw trials, compiler settings, and environment.
5. Produce an evidence-based recommendation and identify missing hardware estimates.

Vortex RTL, FPGA synthesis, compiler development, and SimX integration are outside the initial scope. CPU timings cannot establish GPU cycles, silicon area, or energy benefits.

## Baseline handoff

Place `FP8_LNS8_Software_Research_Project.zip` or the extracted `FP8_LNS8_Study` directory in the workspace, including checkpoints and original results. Preserve the archive and raw results when importing. Do not regenerate checkpoints before attempting saved-model reproduction.

## Pranav's LNS8 development module (November 28)

The new `src/lns8_core` module implements F=4/F=8 conversions, multiplication,
LUT addition/subtraction, and mixed/full accumulation linear/ReLU inference.
It uses an explicitly versioned numerical policy and leaves the archived prototype
unchanged. See [implementation and RHEL handoff](docs/LNS8_IMPLEMENTATION.md).

```sh
.venv-audit/bin/python scripts/validate_lns8.py --out results/validation_NEW_RUN
.venv-audit/bin/python scripts/lns8_stress.py --out results/stress_NEW_RUN
```

Both commands reject an existing output directory. The arithmetic validation and
five-distribution synthetic study have passed on both macOS and RHEL; see the
December 1 results above. Frozen-model comparisons remain pending.
