# Research interpretation and next experiment — December 2, 2026

## Question and supported claim

Can the defined eight-bit logarithmic arithmetic preserve useful classifier behavior? On one shared, frozen digits checkpoint, both F=8 modes match FP32's 434 correct predictions out of 450, despite different predictions and nonzero logit error. This supports numerical feasibility for this specific checkpoint. It does not establish equivalence to FP8, general superiority, or a hardware benefit.

This note analyzes saved RHEL artifacts; it introduces no new training or test examples. The reproducible script is `scripts/analyze_digits_evidence.py`; its outputs and source/evidence hashes are in `results/digits_research_analysis_2026-12-02/`.

## What aggregate accuracy hides

| Mode | FP32 errors corrected | New errors introduced | Changed from one wrong class to another | Net correct-count change |
| --- | ---: | ---: | ---: | ---: |
| F=4 mixed | 3 | 2 | 1 | +1 |
| F=4 full | 3 | 7 | 6 | -4 |
| F=8 mixed | 1 | 1 | 1 | 0 |
| F=8 full | 2 | 2 | 2 | 0 |

Matching accuracy is not matching predictions. The F=4 mixed gain is one image (0.222 percentage points), insufficient evidence of superiority. Preserve paired outcomes, not only mean accuracy, when adding seeds and Ben's FP8 modes.

Prediction changes occur on examples with smaller FP32 decision margins in this run. A margin is the largest logit minus the second-largest; it is not a calibrated probability. For F=8 full, the median margin is 0.902 on changed examples versus 8.269 on unchanged examples. This is descriptive evidence of sensitivity near decision boundaries, not a causal proof or universal threshold. Individual dataset indices are saved in changed_examples.csv for inspection.

## Accumulation and range

Full-LNS accumulation increases normalized hidden-output and logit errors relative to mixed accumulation in both formats. For F=8, hidden error increases from 2.05% to 9.45%, and logit error from 4.03% to 11.76%. The same aggregate classification accuracy masks these changes.

The full/mixed comparison also changes bias precision, so it is not a pure accumulator-only intervention. A later ablation should hold bias handling fixed or independently vary it before attributing every difference to accumulation.

Synthetic tiny-value tests show F=8 product-range failure even with FP32 accumulation. That result and this classifier's accuracy are compatible: different workloads exercise different magnitudes. Model-level underflow/saturation counters are needed to connect the two findings. No scaling experiment has been performed.

## Training convergence review

Recorded training loss falls from 2.282216 at iteration 1 to 0.019484 at iteration 400. It falls from 0.020493 at iteration 370, a net decrease of 0.001009 over the last 30 iterations, with some individual increases. It has not satisfied the configured stopping criterion. The warning is therefore meaningful and must remain part of the evidence.

This does not invalidate comparisons among arithmetic modes on the same frozen checkpoint. It limits claims about the trained classifier. Do not extend training merely because of the observed test accuracy or choose the best-looking test result.

## Next experiment: fixed-budget seed robustness

Keep the published seed-42 checkpoint immutable. Use the same Adam configuration, maximum 400 iterations, split seed 20261123, and preprocessing for training seeds 43 and 44 on RHEL. Preserve all warnings and actual stopping iterations. Evaluate every saved checkpoint in all four LNS8 modes; Ben uses those exact packages for FP8.

This tests sensitivity to training randomness under a fixed procedure and a fixed split. It does not measure dataset/split uncertainty. Report each seed, paired accuracy differences, numerical errors, and explicitly labeled sample standard deviations; three seeds cannot establish broad generalization.

If a convergence study is desired, define a separate versioned experiment selected using training/validation evidence, with identical rules across seeds, rather than silently replacing seed 42 or selecting checkpoints by test performance.

Commands, from the RHEL study directory (run sequentially and inspect each output):

```sh
~/.venv-lns8/bin/python scripts/train_shared_digits.py --seed 43 --out artifacts/digits_seed43_v1
~/.venv-lns8/bin/python scripts/evaluate_shared_lns8.py --package artifacts/digits_seed43_v1 --out results/digits_seed43_lns8_001
~/.venv-lns8/bin/python scripts/train_shared_digits.py --seed 44 --out artifacts/digits_seed44_v1
~/.venv-lns8/bin/python scripts/evaluate_shared_lns8.py --package artifacts/digits_seed44_v1 --out results/digits_seed44_lns8_001
```

## Decision status

Continue numerical evaluation and the matched FP8 comparison. No go/no-go hardware recommendation is supported yet: acceptable accuracy tolerance is not advisor-approved; FP8 evidence for this checkpoint is pending; larger-model results, conversion/addition costs, and hardware estimates are absent.
