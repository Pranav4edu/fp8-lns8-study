# Registered LNS8 benchmark wrappers

The original standalone arithmetic RTL and golden reference are unchanged; registered wrappers are included in this directory. Each benchmark registers input
operands (and controls if needed), evaluates the combinational core, and registers
the result on the next rising edge. No backpressure is implemented: the wrapper
accepts one operation every cycle when in_valid is high and pulses out_valid
for every result, allowing consecutive valid cycles.

Benchmark the multiplier, adder/subtractor and complete ALU separately. The
full ALU is the primary integration case. Each config targets the same SKY130A
process and 10 ns clock period. This is a target, not a measured frequency.

## Simulate

From the LNS8 directory in the normal Python virtual environment:
```bash
for top in lns8_mul_reg lns8_addsub_reg lns8_alu_reg; do
    make SIM=icarus COCOTB_TOPLEVEL=$top COCOTB_TEST_MODULES=cocotb_registered SIM_BUILD=sim_build_$top
done
```

Pranav reported all three wrapper simulations passed on macOS, in addition to the exhaustive combinational test. Re-run these tests after any change.

## Physical design

Open the previously installed OpenLane Nix shell:
```bash
nix-shell --pure ~/openlane2/shell.nix
# From this hardware directory
openlane config_lns8_mul_reg.json
openlane config_lns8_addsub_reg.json
openlane config_lns8_alu_reg.json
```

All three configs use the same RTL directory and timing target. Run one at a
time to conserve laptop resources. OpenLane may produce warnings or setup
violations; record them rather than claiming timing closure prematurely.
The wrappers share equivalent register boundaries but have different control
ports and logic. The resulting PPA includes register and I/O/control overhead.
Do not compare these results directly with a full sequential INT8 dot16 MAC;
build matched INT8/FP8 arithmetic wrappers and use identical numerical output,
clock and activity assumptions for fair comparisons.

## Post-route results — December 23, 2026

SKY130A, 10 ns target period, OpenLane Classic flow. These are reported tool
estimates from Pranav's Mac, transcribed from the final metrics, not measured
silicon results. The runs used the generic fallback SDC constraints.

| Registered block | Cell area (µm²) | Footprint (µm²) | Est. power (mW) | Worst setup slack (ns) | Worst hold slack (ns) | Setup violations | Hold violations | Magic DRC / LVS errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Multiplier | 1597.78 | 5150.95 | 0.2673 | +4.5746 | +0.1018 | 0 | 0 | 0 / 0 |
| Add/subtract | 2959.09 | 8541.40 | 0.5919 | -0.2368 | +0.1107 | 15 | 0 | 0 / 0 |
| Complete ALU | 3697.30 | 9391.91 | 0.7084 | -0.7613 | +0.1159 | 24 | 0 | 0 / 0 |

Only the multiplier meets the modeled 100 MHz setup/hold target. The two
other blocks need timing optimization or a relaxed target and rerun. DRC/LVS
success does not establish timing closure or tapeout readiness. The power
figures depend on analysis activity assumptions; IR-drop source locations
were not provided. Review lint and physical-flow warnings, constraints,
equivalence and signoff reports before drawing stronger conclusions.

The combinational ALU's generic Yosys synthesis reported 348 cells including
five scope metadata cells (343 logic cells). These are not SKY130 standard-cell
counts. Results are available as a [transcribed CSV](results/physical_metrics.csv).
The [GDSII layouts](layouts/) and [raw final metrics](results/) are copied from Pranav's original Mac runs. The import verifies the reported numerical metrics against the raw JSON and hashes the layouts; it does not independently rerun physical signoff. Detailed timing and signoff reports remain pending.

## Next validation steps

1. Archive the actual GDSII, final metrics, timing reports, and tool/PDK versions.
2. Run post-synthesis and post-route netlist functional simulations with the
   corresponding standard-cell simulation models; perform timing-aware
   verification where supported. Close STA across the required corners.
3. Match the hardware encoding and rounding to the existing study's numerical
   contract and prove bit-exact results for all 196,608 pairs per format.
4. Replay the same frozen digits operands and complete reduction path using
   the hardware model. Quantify error, latency, throughput and power under
   matched assumptions with FP8.
5. Prototype on an FPGA (synthesize the RTL, not GDSII), or integrate into a
   chip-level design for eventual fabrication. Neither has been done yet.
