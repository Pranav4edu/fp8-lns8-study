# LNS8 — experimental signed logarithmic arithmetic core

A standalone, combinational 8-bit ALU for multiply, addition and subtraction.
This is intentionally separate from the verified AI-01 INT8 MAC. No standardized
LNS8 encoding is assumed. The selected experimental 1/7 format can be modified.

## Scope in the FP8 versus LNS8 study

This is Pranav's independent hardware exploration dated December 23, 2026.
It uses an F=8 log grid, but **is not bit-compatible** with the existing
`lns8-strict-underflow-v1` software study in [the numerical contract](../../docs/LNS8_IMPLEMENTATION.md).
The software uses magnitude code 127 for zero and codes 0..126 for nonzero
values; this hardware uses code 0 for zero and codes 1..127 for nonzero values.
The underflow policies also differ. A contract-matched RTL implementation and
exhaustive cross-model verification are required before reusing the frozen-model
accuracy results as hardware accuracy results. The F=4 software mode is not
implemented here.

See [physical design and results](PHYSICAL_README.md) for registered wrappers,
post-route estimates, timing limitations, and the next validation steps.

## Format

Bit 7 is the sign. Bits 6:0 are a biased unsigned magnitude-log code c.
For c != 0, the represented magnitude is 2^((c - 64)/8).
Both 0x00 and 0x80 represent zero on input; output zero is canonical 0x00.
The grid has 1/8-bit spacing in log2. Nonzero magnitude range is
2^(-63/8) .. 2^(63/8), approximately 0.00426 .. 234.75.
We round to the nearest logarithmic grid coordinate (ties to even), clamp
codes above 127 to the maximum magnitude, flush rounded codes <= 0 to zero.
No infinities or NaNs are represented. This is a relative/log-grid rounding
rule, not necessarily nearest absolute real-value rounding.

| Number | code | hex |
|---|---:|---|
| 0 | 0 | 00 |
| 0.5 | 56 | 38 |
| 1 | 64 | 40 |
| 2 | 72 | 48 |
| -2 | 72, negative | C8 |
| 4 | 80 | 50 |
| 8 | 88 | 58 |

MUL (op=0): c_out = c_a + c_b - 64; sign = XOR.
ADD (op=1), SUB (op=2): choose the operand with larger magnitude; d is
the absolute difference in magnitude codes. Correct its code with:
  same sign: round(8 * log2(1 + 2^(-d/8)))
  opposite signs: round(8 * log2(1 - 2^(-d/8)))
Exact cancellation and zeros bypass the LUT. SUB flips the effective sign of b.
Reserved op=3 returns zero.

The multiplier needs a biased-log adder, sign XOR and zero/range checks.
The add/subtract unit needs a magnitude comparison, a difference, correction
LUTs, a signed adder and zero/range checks. This is why multiplication cost
alone does not establish that LNS is preferable for an entire MAC.

## Test on your Mac

In your regular terminal (outside the OpenLane pure Nix shell):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python golden.py
python -m unittest discover -s tests -p test_golden.py -v
make SIM=icarus
python benchmark.py
```

The Python tests compare the integer/LUT implementation with the independent
decode-operate-encode reference for all 196,608 encoded MUL/ADD/SUB cases and
check representation round trips and edge cases. They passed in the design workspace and on Pranav's Mac. Cocotb repeated the exhaustive comparison against the RTL on the Mac: all 196,608 encoded MUL/ADD/SUB cases passed, plus a reserved-op check. The three registered-wrapper tests were also reported passing. Real FPGA or fabricated ASIC performance has not been measured.
The combinational core has no clock, register stages or MAC transaction protocol.

The software benchmark reports MAE, RMSE and normalized RMSE against Python
double-precision reference dot products. The fixed seeded workload uses 16-element
signed uniform [-1,1] vectors. INT8 uses fixed scale 1/127 and a wide accumulator;
LNS8 is evaluated with a wide real sum and repeated narrow LNS8 addition. All
LNS8 products are quantized back into LNS8 before accumulation, while the INT8
products retain the full integer product. Thus this is a deliberately transparent,
format-specific preliminary comparison, not a fully matched multiplication or
neural network benchmark. Wide LNS8 summation models an idealized accumulator,
not the all-LNS hardware cost.

## Inspect generic synthesis

```bash
mkdir -p synthesis
yosys -p 'read_verilog -sv rtl/*.sv; synth -top lns8_mul; stat' | tee synthesis/mul.txt
yosys -p 'read_verilog -sv rtl/*.sv; synth -top lns8_addsub; stat' | tee synthesis/addsub.txt
yosys -p 'read_verilog -sv rtl/*.sv; synth -top lns8_alu; stat' | tee synthesis/alu.txt
```

Same hierarchy and target library, fixed I/O and timing constraints, matched
result precision and a registered MAC wrapper are needed before a fair
INT8/FP8/LNS8 PPA comparison. Registered wrappers and an OpenLane physical-design experiment are included. A full
dot-product accelerator and conversion circuitry are not implemented here.

Reference: B. Parhami, "Computing with logarithmic number system arithmetic:
Implementation methods and performance benefits", 2020,
https://web.ece.ucsb.edu/~parhami/pubs_folder/parh20-cee-comp-w-lns-arithmetic-final.pdf
