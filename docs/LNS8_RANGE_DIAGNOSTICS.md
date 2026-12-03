# Per-layer LNS8 range diagnostics

The observer wraps the existing arithmetic without changing it. Local Mac verification on December 2, 2026 reproduced all logits byte-for-byte and all predictions exactly for seeds 42/43/44 and four modes. Official RHEL runs on engnx03a.utdallas.edu are now verified: all three range-event CSVs match the local replay byte-for-byte, and package, baseline, and source hashes match. Verification evidence: `results/imported_range_rhel_2026-12-02/verification.json`. All 19 unit tests pass, including threshold, cancellation, overflow and mixed-bias checks.

`range_events.csv` records layer, mode, stage and counts. Layers are zero-based. Inputs and weights count stored elements once per layer; products and sums count every use. `nonzero_count` is the denominator for `nonzero_to_zero`. `event_count` includes exact zeros. `above_maximum` counts pre-round mathematical magnitudes above the representable maximum, not rounded-code clipping. `exact_zero` includes exact cancellation and zero operands; it is excluded from underflow. Sum magnitudes use float64 decoded operands. Mixed FP32 accumulator and bias operations are outside these LNS8 counters. LNS8 bias conversion and final bias addition are reported separately.

No above-maximum events were observed in any verified RHEL run. In full LNS8 mode, first-layer product underflows for seeds 42/43/44 were 92/396/80 at F=4 and 4707/5800/4855 at F=8, out of 921600 product operations per run (including zero operands). F=8 has more underflows despite smaller logit errors; event counts alone do not establish causality or measure ordinary rounding error. Bias precision also differs between mixed/full paths. No timing or hardware benefit is measured.

## RHEL execution

Transfer `output/transfers/lns8_range_diagnostics_2026-12-02.zip` to your RHEL home, then from the existing project directory:

```sh
unzip -n ~/lns8_range_diagnostics_2026-12-02.zip
~/.venv-lns8/bin/python scripts/diagnose_shared_lns8.py --package artifacts/digits_seed42_v1 --baseline results/digits_seed42_lns8_001 --out results/digits_seed42_range_rhel_001
```

Repeat with seeds 43 and 44. The ZIP adds the observer module and diagnostic script only. It requires the existing core and frozen packages. Every run verifies package checksums and baseline package identity, and refuses to save if its logits differ byte-for-byte. Output directories must be new. The manifest records source hashes, environment and baseline hashes. Preserve these outputs to compare against the local diagnostic CSVs before interpretation.
