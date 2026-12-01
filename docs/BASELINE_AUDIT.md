# Baseline audit checklist

Status: pending source package. Items below are investigation questions, not confirmed defects.

## Provenance and reproduction

- Record archive checksum, source revision, checkpoint hashes, split indices, preprocessing, training seeds, and training hyperparameters.
- Record OS, CPU, Python, resolved dependency versions, BLAS/thread settings, compiler version, and flags.
- Read README, proposal, format specification, decision gate, and original raw results before edits.
- Run existing tests and saved-checkpoint evaluations first; preserve raw outputs and commands separately from original results.
- Recompute per-seed accuracy and reported means/standard deviations. Identify whether standard deviation uses population or sample normalization.
- If retraining is necessary, label it separately from evaluation of original checkpoints.

## Arithmetic semantics and fairness

- Verify signed zero, reserved codes, NaN/infinity policy, rounding ties, underflow thresholds, saturation, and cancellation.
- Determine whether encoding rounds in logarithmic distance or real-value distance; these are distinct policies.
- Identify every rounding point: operands, products, partial sums, bias, activation, and layer boundaries.
- Check whether mixed LNS multiplication clamps its product to LNS8 before decoding while mixed FP8 multiplies decoded operands in FP32 without FP8 product rounding. If so, document the difference and add a separately labeled controlled comparison rather than silently changing the baseline.
- Verify reduction order, accumulator dtype, fused versus separate multiply-add behavior, and bias precision/order across pathways.
- Validate signed LUT addition against an independent reference, including equal-magnitude cancellation and near-cancellation.
- Exhaustively test all 256 code values and 65,536 ordered operand pairs per relevant operator and format where practical. Account for duplicate zero encodings explicitly.
- Record quantization, underflow, and saturation events separately, with explicit denominators; a zero output alone does not prove underflow.
- Define normalized error denominators and zero-reference behavior before reporting metrics.

## Model evaluation

- Assert the same checkpoint and input/split hashes for every mode within a seed.
- Verify that the reference really performs FP32 operations.
- Report per-seed metrics, paired prediction disagreement, per-layer error, and example-level error distributions.
- Keep training randomness distinct from split randomness.
- Never select scaling or tune format choices using test labels. Specify calibration data and match the scaling policy across formats if scaling is introduced.

## CPU benchmarks

- Use identical source workloads and document differences caused by encoding.
- Separate encode/decode, multiply only, multiply plus FP32 accumulation, and multiply plus low-precision accumulation.
- Preserve compiler settings and source/input hashes; report warm-up, repetitions, raw trial durations, and aggregate statistics.
- Prevent dead-code elimination with observable outputs; inspect generated code when timing suggests optimized-away work or unequal vectorization.
- Document table size, lookup behavior, loop dependencies, threading, and which setup costs are excluded.
- Distinguish host-specific reproduction from exact reproduction of prior Linux nanosecond timings.

## Decision gate

An advisor-approved accuracy tolerance is still unspecified. Report measured differences without inventing a pass/fail threshold. Hardware recommendations require evidence about the complete datapath, including correction tables, conversions, accumulation, and storage. Area, energy, and latency remain unmeasured until actual hardware modeling is performed.
