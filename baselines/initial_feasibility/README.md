# FP8 E4M3FN vs experimental LNS8: software feasibility tests

## Purpose

Small, reproducible CPU-based numerical compatibility study, **not** GPU simulation, synthesis, hardware-speed measurement, or test of Adith's 12-bit LNS core.

## Format definitions

- **FP8:** `ml_dtypes.float8_e4m3fn` for weights and activations.
- **Experimental LNS8:** 8-bit code: bit 7 = sign; bits 6..0 = logarithmic magnitude `q`.
  - For q=0..126, `log2(abs(value)) = -16 + q/4`, so representable magnitudes are approximately `2^-16` through `2^15.5`.
  - Code 127 represents zero. Both signs of zero decode as zero.
  - Encoding rounds logarithmic magnitude to the nearest quarter power of two, saturates above the largest code and flushes very small values to zero.
  - Multiplication is `q_prod = clamp(q_a + q_b - 64)`, sign XOR and exceptional handling.
  - Full-LNS addition uses 127-entry same-sign and opposite-sign correction lookup tables indexed by log-code difference. This is a provisional approximation; LUT rounding and accumulation order can materially affect results.
- **FP32 accumulation:** Full-precision addition of products derived from 8-bit operands; network biases stay FP32.
- **LNS8 accumulation:** Accumulator is requantized to LNS8 after each addition; network biases are also LNS8. This is a distinct diagnostic configuration and is not directly identical to the FP8+FP32 accumulation budget.

## Run

Python 3.10+ with `numpy`, `ml_dtypes`, and `scikit-learn` installed:

```sh
python fp8_lns8_sanity.py
python digits_mlp_compare.py
```

## Preliminary results (one run, seed 20261123 for data split)

Small fixed network `64 -> 32 ReLU -> 10`, trained once in FP32 with scikit-learn's bundled 8x8 digits data. 1,347 training and 450 test examples. The numerical comparison uses identical trained weights and test images.

| Inference path | Test classification accuracy | Prediction disagreement vs FP32 | Normalized logit RMSE |
| --- | ---: | ---: | ---: |
| FP32 | 96.00% | 0.00% | 0.0000 |
| FP8 E4M3FN input, FP32 accumulation | 95.78% | 1.11% | 0.0546 |
| LNS8 input/product, FP32 accumulation | 95.11% | 2.00% | 0.1179 |
| LNS8 input/product/accumulation | 90.89% | 6.89% | 0.3279 |

See `results.txt` for the exact output.

## Limitations

1. Only one preliminary LNS8 format, one small network, and one train/test split.
2. No measured CPU or hardware speedup; Python emulator timing would be dominated by implementation and vectorization differences.
3. LNS8 log addition is a lookup approximation and must be validated against the intended architecture's rules.
4. FP32 accumulation retains a higher-precision operation; it does not establish benefits for a fully LNS8 accelerator.
5. The dataset is grayscale handwritten digits, not Fashion-MNIST; next stage should use a larger frozen model and several datasets/seeds.
6. No energy, area, cycles, or memory-bandwidth figures have been measured.

## Practical decision

Run an encoding sweep (e.g., 1/8 vs 1/4 log2 step and scaling), improve LNS addition, and compare errors for the same model. Separately build a **native optimized C++** operator microbenchmark to measure *software* throughput; do not interpret those timings as GPU/ASIC speed. A decision to build a core requires at least an area/latency/energy model or synthesis study.
