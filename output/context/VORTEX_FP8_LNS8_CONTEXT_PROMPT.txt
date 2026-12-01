# VORTEX GPGPU INDEPENDENT STUDY — COMPLETE TECHNICAL HANDOFF

**Researcher:** Pranav Sathyabodha Kumsi  
**Collaborator:** Ben  
**Advisor:** Professor William (Bill) Swartz  
**Institution:** University of Texas at Dallas  
**Research history:** August–November 2026  
**Current project window:** November 23–December 14, 2026  
**Last updated:** November 23, 2026

## 0. CURRENT HANDOFF STATUS AND LATEST DECISIONS

Read this section first. It records the latest decisions from the November 23, 2026 collaboration and supersedes older ownership or execution-environment recommendations in historical notes. This is a reusable research context prompt, not proof that the described experiments have been independently reproduced.

### Evidence labels

- **Verified in this Codex chat:** local workspace inspections; creation of the private study repository; the invitation response for Ben; and creation/render review of planning documents.
- **User-reported historical evidence:** all September numerical tables, November model/stress/quantization/timing tables, six passing tests, package contents, original environment versions, and prior Vortex/PR inspections supplied below. Preserve these details, but verify against source and raw artifacts before reporting independent reproduction.
- **Current decisions:** Ben owns FP8, Pranav owns LNS8, both use a common frozen FP32 baseline, and official experimental comparisons run on a controlled RHEL environment.
- **Planned / not completed here:** importing the numerical package, auditing source, running tests, reproducing model results, conducting RHEL benchmarks, and executing Fashion-MNIST.

No research accuracy or timing measurements have been generated in this Codex chat. The local PDF-generation script is documentation tooling, not the FP8/LNS8 study implementation.

### Latest ownership: Ben = FP8; Pranav = LNS8

Ben (GitHub `LoveRose77`) owns FP8 E4M3FN conversion, operator validation, mixed/full accumulation inference, FP8 diagnostics, and FP8 C++ benchmark kernels.

Pranav (GitHub `Pranav4edu`) owns experimental LNS8 F=4/F=8 conversion, encoded multiplication, signed LUT addition/subtraction, mixed/full accumulation inference, LNS diagnostics, and LNS C++ benchmark kernels.

Both own the shared experimental contract, cross-review, fair comparison, interpretation, and advisor-facing recommendation. Proposed support allocation in the scope PDF: Pranav leads shared FP32 checkpoint preparation with Ben verifying; Ben leads the common evaluation/timing harness with joint review. These support roles can be adjusted together without changing the primary format split.

### Shared FP32 baseline and seven configurations

For each training seed, freeze a single FP32 model and evaluate identical checkpoint weights, biases, inputs, split, preprocessing, and graph in:

1. FP32 reference.
2. FP8 E4M3FN + FP32 accumulation.
3. FP8 E4M3FN + FP8 accumulation.
4. LNS8 F=4 + FP32 accumulation.
5. LNS8 F=4 + LNS8 accumulation.
6. LNS8 F=8 + FP32 accumulation.
7. LNS8 F=8 + LNS8 accumulation.

Do not independently train an FP8 model and an LNS8 model for the primary comparison. Hash checkpoint and split artifacts. Record operand/product rounding, accumulator and bias precision, reduction order, activation quantization, and scaling policy. Reproduce the saved checkpoints before retraining.

The handoff reports an intermediate-precision mismatch: mixed LNS8 clamps/quantizes the product in the eight-bit representation, while mixed FP8 multiplies decoded operands at higher precision. Treat this as a reported methodological limitation to confirm in source. Preserve original semantics for reproduction, then evaluate a separately labeled matched-product-precision experiment.

### Official environment: UTD RHEL through NoMachine

The user plans to use Linux/RHEL machines accessed through NoMachine, avoiding Windows-versus-macOS laptop differences in official results. The laptops remain development clients. NoMachine provides remote access; the selected remote host and software stack determine the experiment environment.

Use the same designated RHEL host for official paired numerical and performance comparisons. This same-host policy is the scope document's reproducibility recommendation; the exact host has not yet been selected or accessed in this chat. Historical hosts `engnx03a` and `engnx01a` are candidates mentioned in the supplied history, not verified current execution targets.

RHEL on separate hosts does not itself guarantee identical numerical results or comparable timings. If more than one host is necessary, record host identities and analyze timings separately by host. Both researchers can develop in parallel; serialize official timing jobs and avoid competing workloads on the benchmark host.

Record RHEL release, kernel, CPU model, compiler/version/flags, Python version, resolved package versions, BLAS backend, thread counts, available CPU affinity/frequency-policy settings, source revision, checkpoint/input hashes, seeds, warm-up, repetitions, and raw trial times. Share pinned dependencies or an equivalent reproducible environment. Do not assume a matching OS guarantees bitwise-identical floating-point reductions.

The historical RHEL environment lists Python 3.6.8, while the supplied reproduction instructions require Python 3.10 or later and the November run reports Python 3.13.5. Verify current host capabilities and package requirements, then provision a suitable user environment; do not replace system Python or assume the historical software stack can run the package unchanged. The November environment was a separate Linux environment, not a confirmed UTD RHEL run.

### GitHub setup completed in this chat

- Standalone private research repository: https://github.com/Pranav4edu/fp8-lns8-study
- Created under authenticated account `Pranav4edu`.
- A collaborator invitation with write permission was successfully sent to `LoveRose77`.
- Invitation was pending at the last verified check. Acceptance has not been rechecked.
- The repository was created empty. No project files have been pushed by this chat.
- Local repository initially had an unborn `main` branch, no commits, and no remote. No subsequent remote configuration or local commit was performed here.

Keep this study separate from `vortexpranav`. Do not modify unrelated repositories. Show the intended remote destination and changes before pushing or opening a PR, following the user's existing instruction. Sending this context or the PDF to Ben is for the user to do unless explicitly requested otherwise.

### Local artifacts and remaining blocker

Workspace on Pranav's Mac:
`/Users/pranavsathyabodhakumsi/Documents/ChatGPT/Vortex GPGPU`

Files created locally in this chat:

- `README.md`: initial scope, experiment matrix, and source-package handoff instructions.
- `docs/BASELINE_AUDIT.md`: pending audit checks for semantics, fairness, reproducibility, and CPU timing.
- `RESEARCH_PROGRESS.md`: dated progress log, explicitly distinguishing completed setup from unverified experiments.
- `scripts/build_scope_pdf.py`: reproducible document-generation script.
- `output/pdf/FP8_LNS8_Project_Scopes_Pranav_Ben.pdf`: seven-page scope and collaboration plan, version 1.1; rendered and visually reviewed; includes updated ownership and the RHEL execution policy.
- `docs/COMPLETE_TECHNICAL_HANDOFF.md`: this consolidated context.
- `output/context/VORTEX_FP8_LNS8_CONTEXT_PROMPT.txt`: plain-text copy for sharing with another assistant.

The original `FP8_LNS8_Software_Research_Project.zip` / `FP8_LNS8_Study` source package, checkpoints, raw CSVs, and benchmark inputs are still absent at the latest workspace inspection. The supplied proposal PDF and this text do not substitute for those artifacts. A targeted Downloads search found proposal PDFs but no matching archive. Do not assume access to earlier ChatGPT temporary storage or the user's remote server.

### Open issues and consistency notes

- All reported numerical tables are preserved below; none has been independently validated here.
- Sections 27 and 28 have been rewritten to reflect the latest ownership. The earlier proposal assigning LNS8 to Ben is superseded.
- The exploratory November demo in section 16 lists six error values but does not unambiguously map them to six named configurations. Recover its CSV/configuration before interpreting the numbers; do not guess a mapping.
- The LNS tie-to-even/nearest-log-code policy and lack of scaling are reported by the handoff, not confirmed by current code inspection. Exact underflow and LUT behavior still need source validation.
- The old C++ E4M3 label does not prove bit-exact equivalence to the newer ml_dtypes E4M3FN implementation. Preserve the historical tables and independently validate them.
- Repository paths, PR status/comments, and upstream capabilities below are historical supplied context. They were not re-fetched for this consolidation; inspect the relevant revision and live source before making current upstream implementation claims.
- The proposed 1–2 percentage-point accuracy tolerance is not advisor-approved. No pass/fail threshold has been established.
- Softmax, Adith's LNS12 review, scaling, F=2, and hardware integration remain optional/future work unless explicitly scoped otherwise.

### Immediate instructions for the next assistant

1. Inspect the current workspace and available original package; do not confuse documentation scaffolding with the numerical implementation.
2. If the package is missing, request it or its actual remote location. Preserve the supplied historical context rather than inventing a replacement baseline.
3. Confirm the intended RHEL host and supported software environment before running official experiments. No remote access has been established in this chat.
4. Preserve original artifacts, read the format and methodology documents, run existing tests, and reproduce saved-checkpoint digits results.
5. Split FP8 work to Ben and LNS8 work to Pranav using a shared interface and evidence schema; cross-review numerical policies and tests.
6. After baseline validation, strengthen operator tests, isolate product precision, extend to Fashion-MNIST, and improve controlled C++ benchmarking.
7. Record actual commands, source revisions, environments, outcomes, limitations, and next steps. Keep historical claims separate from new measurements.

---

## 1. PURPOSE OF THIS DOCUMENT

This document contains the technical history, research context, experimental findings, implementation decisions, repository information, and remaining work from Pranav's Vortex GPGPU independent study.

Ben is joining the software research effort and is graduating at the end of Fall 2026. The intention is to allow him to continue from the current research baseline rather than repeat experiments that have already been performed.

If you are an AI coding or research assistant receiving this document, act as a research engineer helping Ben and Pranav continue their existing work.

Distinguish between:

- Experiments that were executed and have recorded results.
- Historical experiments reported in research notes but whose original source files need to be recovered.
- Existing upstream Vortex functionality.
- Research ideas that were discussed but never implemented.
- Future research objectives.

Do not claim that proposed GPU modifications, simulations, or hardware results have already been completed.

---

## 2. ORIGINAL RESEARCH OBJECTIVE

The GPU research group under Professor Swartz is investigating whether replacing or augmenting conventional floating-point arithmetic with Logarithmic Number System arithmetic could improve GPU computation for machine-learning inference.

The initial motivation was to investigate:

- Reduced arithmetic bit widths.
- Simpler multiplication operations.
- Lower computational complexity.
- Potential reductions in hardware area and energy consumption.
- Acceptable numerical accuracy for machine learning.
- Compatibility with existing GPU architectures.

The group uses Vortex GPGPU as a reference platform.

Official Vortex repository:

https://github.com/vortexgpgpu/vortex

Pranav's fork:

https://github.com/Pranav4edu/vortexpranav

Previous experimental branch:

`fp8-lns-experiment`

Vortex is an open-source RISC-V-based GPGPU architecture originally developed at Georgia Tech.

The project includes:

- RISC-V GPU instruction execution.
- SIMT-style execution.
- Warps, threads, and cores.
- Arithmetic logic units.
- Floating-point units.
- Tensor compute units.
- Load/store units.
- Register files and memory hierarchy.
- C++ simulation through SimX.
- RTL simulation.
- FPGA implementations.
- GPU kernel and runtime infrastructure.

Pranav's responsibility is primarily software research, numerical evaluation, and investigation of software integration.

Hardware synthesis, FPGA implementation, ASIC design, and fabrication are not his immediate deliverables.

---

## 3. TEAM CONTEXT

### Professor William Swartz

Professor Swartz is supervising the independent study and guiding the overall research direction.

His previous guidance has included:

- Investigating eight-bit arithmetic.
- Comparing floating-point and logarithmic representations.
- Studying machine-learning-relevant numerical ranges.
- Paying particular attention to values near zero.
- Investigating ReLU and Softmax behavior.
- Understanding accumulation errors.
- Developing working demonstrations.
- Evaluating ideas in software before committing to hardware.
- Documenting research progress regularly.

### Pranav

Pranav is an MS Computer Engineering student working primarily on software.

His work has included:

- FP8 arithmetic modeling.
- Numerical accuracy experiments.
- Accumulator-management experiments.
- GitHub repository setup.
- Vortex software-stack exploration.
- FP8/LNS architecture discussions.
- CPU-based numerical emulation.
- Neural-network inference evaluation.
- Preliminary C++ performance benchmarking.

### Ben

Ben has previous experience with a small GPU-like FPGA implementation and has been following the GPU architecture material shared by Professor Swartz.

He is comfortable working across software and hardware but has agreed to collaborate on software for the current research effort.

He is graduating this semester and wants to complete a meaningful contribution before graduation.

### Adith

Adith reportedly has an existing 12-bit logarithmic arithmetic implementation, including LNS addition/subtraction-related logic.

Ben received Adith's GitHub repository during November 2026.

The exact repository and implementation must be inspected before making claims about its encoding, supported arithmetic, synthesis results, or compatibility with the current LNS8 experiment.

Adith suggested evaluating FP12 against LNS12.

However, Pranav and Ben have since decided to focus the immediate software study on FP8 versus LNS8.

### Mahiyan

Mahiyan has been involved in the hardware side of the broader GPU effort.

Discussions about FPGA synthesis, bitstreams, and hardware implementation were primarily related to his responsibilities, not completed software work by Pranav.

---

## 4. RESEARCH HISTORY: AUGUST 2026

The independent study was initially organized around understanding Vortex's GPU architecture and investigating whether logarithmic arithmetic could be incorporated into its compute architecture.

Pranav began by studying:

- How GPUs differ from CPUs.
- GPU parallel execution.
- Warps and threads.
- Floating-point arithmetic.
- GPU arithmetic units.
- Multiply-accumulate operations.
- The software execution stack.
- GPU kernels.
- OpenCL.
- Vulkan.
- Compiler/runtime interaction.
- RISC-V instruction execution.
- SimX simulation.
- FPGA and RTL simulation concepts.

The Vortex research paper was also reviewed:

Vortex: Extending the RISC-V ISA for GPGPU and 3D-Graphics, MICRO 2021.

DOI: https://doi.org/10.1145/3466752.3480128

The initial architecture discussions concerned replacing floating-point multiplication with logarithmic arithmetic.

The central mathematical motivation was:

log₂(A × B) = log₂(A) + log₂(B)

However, the group recognized that logarithmic addition is substantially more complicated than multiplication.

This became one of the main research challenges.

---

## 5. EARLY ARCHITECTURAL IDEAS

Several architectural possibilities were discussed.

### Architecture A: Conventional FP8

FP8 storage → FP arithmetic → higher-precision accumulation → output.

### Architecture B: Fully logarithmic arithmetic

LNS storage → log-domain multiplication → log-domain addition and accumulation → output.

### Architecture C: Hybrid FP8 and LNS

FP8 storage → FP-to-LNS conversion → log-domain multiplication → LNS-to-FP conversion → FP32 accumulation.

### Architecture D: Partial-sum accumulation

Use low-precision operands while keeping intermediate partial sums in a higher-precision accumulator.

Periodically flush or requantize partial results.

Other accumulation approaches were discussed conceptually, including:

- FP16 accumulation.
- FP32 accumulation.
- Fixed-point accumulation.
- Block floating-point.
- Multiple partial accumulators.
- Kulisch-style accumulation.
- Fully logarithmic accumulation.

These were architectural research ideas, not all implemented systems.

A concern raised during the research was that repeatedly converting between FP and LNS could eliminate the savings obtained from simpler multiplication.

Professor Swartz also cautioned against unnecessarily moving different numerical representations between the FPU, LSU, and memory system.

The current project should not assume that a hybrid architecture is automatically more efficient.

---

## 6. DEVELOPMENT ENVIRONMENT AND REPOSITORIES

Pranav explored development using:

- UTD Linux servers accessed through NoMachine.
- Host `engnx03a`.
- Host `engnx01a`.
- macOS on a MacBook Air.
- WSL2 as an alternative Linux environment.
- Git and GitHub.

One recorded UTD environment included:

- Red Hat Enterprise Linux 8.10.
- GCC 8.5.0.
- Python 3.6.8.
- CMake initially unavailable.

The exact CPU model used for the original September C++ experiments was not recorded in the recovered notes.

A standalone numerical project was developed under the name:

`fp8_architecture`

Historical source files mentioned include:

- `fp8.h`
- `src/fp8.cpp`

The Vortex fork was cloned and a separate experimental branch was created:

`fp8-lns-experiment`

A later successful recursive clone on `engnx01a` included the Vortex submodules.

Do not assume that all historical files are present in GitHub.

The standalone `fp8_architecture` directory on the UTD Linux server should be recovered separately if possible.

---

## 7. ORIGINAL FP8 IMPLEMENTATION — SEPTEMBER 2026

Pranav implemented a standalone C++ model of FP8 E4M3 arithmetic.

The representation used:

- One sign bit.
- Four exponent bits.
- Three mantissa bits.

Historical functions included:

- `float_to_e4m3`
- `e4m3_to_float`
- `quantize_e4m3`
- `add_e4m3`
- `multiply_e4m3`

The purpose was to understand how reducing floating-point precision affects numerical representation and arithmetic.

These were CPU-based software experiments, not a modified Vortex hardware FPU.

The historical implementation was described as E4M3FN. Its special cases and exact rounding behavior should be independently checked against the original source before treating it as a bit-exact specification implementation.

### Recorded quantization results

| FP32 input | FP8 output |
|---|---:|
| 0.001 | 0.00195312 |
| 0.01 | 0.00976562 |
| 0.1 | 0.101562 |
| 0.25 | 0.25 |
| 0.5 | 0.5 |
| 0.75 | 0.75 |
| 1.0 | 1.0 |
| 1.5 | 1.5 |
| 2.0 | 2.0 |

The results demonstrated that some values can be represented exactly while others must be rounded.

### Recorded arithmetic results

| Operation | Mathematical result | Historical FP8 result |
|---|---:|---:|
| 0.1 + 0.2 | 0.3 | 0.3125 |
| 0.1 × 0.2 | 0.02 | 0.0214844 |
| 0.5 + 0.5 | 1.0 | 1.0 |
| 10 × 10 | 100 | 96 |

The `10 × 10 = 96` example became part of the discussion with Professor Swartz.

Important clarification:

This result is from FP8 E4M3 rounding. It is not an LNS8 result and does not mean that 96 is the maximum representable FP8 value.

---

## 8. ACCUMULATION EXPERIMENTS — SEPTEMBER 2026

One of the most substantial early experiments compared different ways of accumulating low-precision arithmetic results.

Experimental configuration:

- Vector length: 64.
- Number of trials: 100.
- Conventional floating-point reference.
- Multiple accumulation strategies.

Three accumulation approaches were investigated.

### Strategy 1: FP32 accumulation

Quantize low-precision operands while retaining the running accumulation in FP32.

### Strategy 2: Periodic FP8 requantization

Periodically requantize the entire running accumulated value into FP8.

Intervals tested:

- Every operation.
- Every four operations.
- Every sixteen operations.

### Strategy 3: Partial-sum flushing

Use intermediate partial sums and periodically merge them into a higher-precision total.

The flush interval determines how long each intermediate partial sum is maintained.

The exact rounding operations should be checked against the original implementation when it is recovered.

### Recorded mean absolute errors

| Accumulation strategy | Interval | Mean absolute error |
|---|---:|---:|
| FP32 accumulation | N/A | 0.114764 |
| Periodic requantization | 1 | 4.094950 |
| Periodic requantization | 4 | 0.881419 |
| Periodic requantization | 16 | 0.459273 |
| Partial-sum flush | 1 | 0.114764 |
| Partial-sum flush | 4 | 0.146412 |
| Partial-sum flush | 16 | 0.216416 |

Additional recorded metrics:

| Configuration | Mean relative error | Maximum absolute error |
|---|---:|---:|
| FP32 accumulation | 0.00731791 | 0.356124 |
| Requantization, interval 1 | 0.260431 | 7.69764 |
| Requantization, interval 4 | Approximately 0.0545 | 3.13369 |
| Requantization, interval 16 | 0.0283959 | 1.54065 |
| Partial flush, interval 4 | 0.00930695 | 0.594405 |
| Partial flush, interval 16 | 0.0136966 | 0.683617 |

These are historical results from the earlier C++ experiment, not measurements generated by the current November Python framework.

The original source and raw output should be recovered for exact reproduction.

### Findings

Repeatedly rounding the entire running sum into FP8 introduced substantial numerical errors.

At interval four:

- Requantization MAE: 0.881419.
- Partial-flush MAE: 0.146412.

Partial-sum flushing reduced the mean absolute error by approximately 83.4% relative to periodic requantization in that configuration.

Maintaining higher precision during accumulation significantly improved numerical behavior.

This finding is particularly relevant to LNS8 because repeated logarithmic addition may introduce similar or larger accumulation errors.

No hardware area or speed advantage was established by these experiments.

---

## 9. FIRST HYBRID FP8/LNS SOFTWARE EXPERIMENT

Around September 10, a standalone Python numerical harness was explored to compare:

1. FP32 reference arithmetic.
2. FP8 operands with FP32 accumulation.
3. FP8 operands converted into a quantized logarithmic representation for multiplication, followed by FP32 accumulation.

The proposed harness included:

- Python implementation.
- Makefile.
- Requirements.
- README.
- Unit tests.

This early hybrid experiment was different from the current direct FP8 versus LNS8 comparison because the hybrid pathway started with FP8 operands.

### Historical local sanity-check results

| Configuration | Result | Relative error |
|---|---:|---:|
| FP32 reference | 0.74000001 | Reference |
| FP8 E4M3 | 0.74902344 | 1.219382% |
| FP8-to-LNS hybrid | 0.74031746 | 0.042899% |

This isolated example showed that a logarithmic approximation could sometimes produce a result closer to FP32.

It did not establish that LNS consistently improves numerical accuracy.

### Historical 8×8 random matrix experiment

| Metric | FP8 | FP8/LNS hybrid |
|---|---:|---:|
| Mean absolute error | 0.01772 | 0.02314 |
| RMSE | 0.02211 | 0.02876 |
| Cosine similarity | 0.99965346 | 0.99941283 |

In this matrix experiment, FP8 had lower numerical error than the hybrid method.

Therefore, the earlier evidence was mixed.

The source files for this September harness were not successfully recovered from the Vortex GitHub branch. Treat these numbers as historically reported results requiring independent reproduction.

---

## 10. GITHUB CONTRIBUTION HISTORY

Pranav attempted to contribute the FP8/LNS experiment to the upstream Vortex repository.

Pull request:

https://github.com/vortexgpgpu/vortex/pull/417

Title:

`Add FP8 and LNS experiment harness`

Final status:

**Closed, not merged.**

The pull request contained only one changed file:

`tests/fp8_lns/README.md`

The README was 56 lines and described the following commands:

```
make setup
make e4m3
make e5m2
make sweep
make test
```

It also described running:

```
.venv/bin/python fp8_lns_experiment.py \
  --format e4m3 \
  --lns-int 3 \
  --lns-frac 4 \
  --matrix 64
```

However, the corresponding Python implementation, Makefile, and supporting environment files were absent from the actual PR diff.

A historical commit adding the README was reported as:

`c074b87ca`

There were initial GitHub write and non-fast-forward push difficulties.

The README was eventually present in the remote branch.

On November 23, the README was retrieved successfully, but the documented implementation and Makefile were still not found at their expected paths.

### Upstream feedback

On September 26, 2026, a contributor recommended moving the research writeup into the PR description and ensuring that the actual test followed existing Vortex conventions.

On September 27, 2026, the PR was closed by `tinebp`.

The closure was not a rejection of the LNS research direction.

The maintainer explained that the submission did not contain mergeable implementation code.

The maintainer recommended:

- Opening a GitHub issue containing the research question and results.
- Comparing LNS multiplication against the existing FP8 tensor datapath at matched bit widths.
- Estimating the cost of log and antilog conversion relative to the multiplier being replaced.
- Preparing a design proposal under `docs/proposals/` if the evidence is favorable.
- Eventually implementing a fused element dot-product variant behind a `VX_CFG_TCU_*` configuration selector.
- Adding corresponding tensor regression cases.

Original feedback:

https://github.com/vortexgpgpu/vortex/pull/417#issuecomment-5860983039

This is extremely important because the current FP8 versus LNS8 software project directly addresses the research question suggested by the upstream maintainer.

There is no confirmed merged upstream contribution or implemented LNS datapath yet.

---

## 11. SEPTEMBER PROFESSOR MEETING AND ML-RELEVANT NUMBERS

During later September meetings, Pranav showed Professor Swartz the FP8 conversion, multiplication, and accumulation results.

Professor Swartz emphasized that large-number examples such as 10 × 10 were insufficient for assessing ML inference viability.

The group needed to investigate:

- Values near zero.
- Negative and positive weights.
- ReLU activations.
- Softmax probabilities.
- Accumulation.
- Numerical distributions found in real models.

ReLU:

ReLU(x) = max(0, x)

This is relevant because ReLU produces nonnegative activations and exact zeros.

However, neural-network weights can still be negative, so eliminating sign support throughout the arithmetic representation would not be justified solely because ReLU is used.

Softmax was also identified as a relevant activation/probability operation.

There is no recovered evidence of a standalone completed September Softmax experiment.

Later November experiments did incorporate ReLU in a real neural network and included ReLU-like numerical stress tests.

---

## 12. VORTEX SOFTWARE-STACK INVESTIGATION

Pranav investigated the existing GPU software stack and how an arithmetic change might eventually become accessible to applications.

Conceptually:

Application → programming API → compiler → runtime/driver → GPU instruction execution → arithmetic unit.

Technologies studied or discussed included:

- OpenCL.
- Vulkan.
- C/C++.
- RISC-V.
- GPU kernels.
- SimX.
- Compiler construction.
- GPU runtime and driver interaction.

A full compiler was never implemented.

There is also no confirmed implementation of an LNS-specific ISA extension, OpenCL operator, Vulkan shader extension, or modified GPU execution backend.

The work in these areas was architecture study and integration planning.

### Earlier Vortex benchmark investigation

Potential workloads examined or discussed included:

- `vecadd`
- `dotproduct`
- `sgemm`
- `matmul`
- `conv3`
- `backprop`
- `kmeans`
- `saxpy`
- `relu`

One historically recorded command was:

```
./ci/blackbox.sh --cores=2 --app=vecadd
```

This was discussed in connection with Vortex's basic vector-add workload.

It is not an FP8 or LNS neural-network benchmark.

Its syntax may be version-dependent.

A successful custom FP8/LNS SimX execution cannot be confirmed from the recovered logs.

No verified GPU cycle measurements, custom LNS simulation results, or multithreading performance measurements exist in the recovered research history.

---

## 13. REPORTED UPSTREAM VORTEX FP8 SUPPORT AT THE PRIOR INSPECTION

By the time Pranav investigated the current upstream repository, Vortex already supported:

- FP8 E4M3.
- BF8 E5M2.
- FP32 tensor accumulation.
- Tensor compute units.
- Fused element dot-product functionality.
- SimX tensor simulation.
- Tensor regression tests.
- Multiple low-precision formats and configurations.

Important repository locations:

### Numeric representation and conversion

`sw/common/rvfloats.h`

`sw/common/rvfloats.cpp`

`sw/common/softfloat_ext.h`

`sw/common/softfloat_ext.cpp`

`sw/common/tensor_cfg.h`

### Arithmetic reference implementation

`sw/common/fedp.h`

### SimX implementation

`sim/simx/tcu/tcu_unit.cpp`

### GPU kernel interface

`sw/kernel/include/vx_tensor.h`

### RTL tensor implementation

`hw/rtl/tcu/`

`hw/rtl/tcu/tfr/VX_tcu_tfr_mul_f8.sv`

### Tensor regression

`tests/regression/sgemm_tcu/`

### CI configuration

`ci/testcases/tensor.yaml`

### Documentation

`docs/testing.md`

`docs/designs/tensor_core_wgmma_engine.md`

`CONTRIBUTING.md`

The relevant configuration identifiers include:

- `VX_CFG_EXT_TCU_ENABLE`
- `VX_CFG_TCU_FP8_ENABLE`
- `ITYPE=fp8`
- `ITYPE=bf8`
- `OTYPE=fp32`

A proposed baseline command, based on the upstream configuration, was:

```
CONFIGS="-DVX_CFG_NUM_THREADS=8 -DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_ISSUE_WIDTH=2 -DVX_CFG_TCU_FP8_ENABLE -DITYPE=fp8 -DOTYPE=fp32" \
./ci/blackbox.sh --driver=simx --app=sgemm_tcu
```

This command must be validated against the currently checked-out Vortex version and configured build directory.

It is not evidence that Pranav completed a successful SimX run.

The current upstream `sgemm_tcu` regression was inspected and found to generate primarily positive uniform random values for FP8/BF8, with an additional specialized BF8 zero-pair test.

An earlier November proposal suggested extending this coverage to signed values, cancellation, sparsity, and near-zero distributions.

That remains a possible future contribution but is no longer the primary project.

Our primary project is determining whether LNS8 is worth pursuing in the first place.

---

## 14. MEETING WITH BEN — NOVEMBER 20, 2026

Pranav and Ben discussed their understanding of GPU architecture and possible contributions.

The main outcomes were:

- Ben expressed interest in making a meaningful contribution before graduating.
- Ben agreed to collaborate with Pranav on software.
- Ben reported receiving Adith's existing LNS repository.
- Adith had suggested an FP12/LNS12 comparison.
- Pranav discussed his previous FP8 arithmetic and accumulation experiments.
- Both agreed that a small, achievable project was preferable to attempting a complete GPU design.
- They planned to meet on campus on November 23.
- They planned to present a finalized research scope to Professor Swartz.

During subsequent planning, the scope was narrowed from a general FP8/LNS evaluation to a specific eight-bit comparison.

---

## 15. FINALIZED PROJECT DIRECTION — NOVEMBER 23, 2026

**Project title:**

Software Feasibility Evaluation of FP8 versus LNS8 for Neural Network Inference.

**Core research question:**

Before building an LNS8 GPU arithmetic core, can we establish whether LNS8 is numerically compatible with real machine-learning models and whether its arithmetic characteristics justify further hardware investigation?

The intended methodology is:

1. Train a neural network once in FP32.
2. Freeze its parameters.
3. Run inference with the same model and inputs in FP8.
4. Run inference with the same model and inputs in LNS8.
5. Compare the outputs and classification accuracy.
6. Investigate multiplication, addition, and accumulation separately.
7. Benchmark software arithmetic implementations.
8. Determine whether further LNS8 hardware research is justified.

GPU integration is deliberately outside the immediate scope.

The purpose of the software project is to inform a future GPU architecture decision.

---

## 16. INITIAL NOVEMBER ARITHMETIC AND MODEL EXPERIMENTS

A small standalone Python feasibility package was developed.

Archive:

`lns8_feasibility_tests.zip`

Contents include:

- `fp8_lns8_sanity.py`
- `digits_mlp_compare.py`
- `README.md`
- `results.txt`

The arithmetic tests investigate an experimental eight-bit logarithmic representation.

The initial representation uses:

- One sign bit.
- Seven logarithmic magnitude bits.
- One reserved zero code.
- Quarter-step spacing in log₂ magnitude.

The first neural-network experiment used the scikit-learn handwritten-digits dataset.

Model:

64 → 32 → ReLU → 10

Dataset:

- 1,797 total samples.
- 1,347 training samples.
- 450 test samples.

The model was trained in FP32 and frozen.

### Initial single-model results

| Arithmetic configuration | Accuracy | Prediction disagreement vs FP32 | Normalized logit RMSE |
|---|---:|---:|---:|
| FP32 | 96.00% | 0.00% | 0.0000 |
| FP8 + FP32 accumulation | 95.78% | 1.11% | 0.0546 |
| LNS8 + FP32 accumulation | 95.11% | 2.00% | 0.1179 |
| Full LNS8 accumulation | 90.89% | 6.89% | 0.3279 |

This established preliminary software compatibility for LNS8.

It also indicated that fully logarithmic accumulation could be more problematic than logarithmic multiplication.

These results became the basis for the expanded research package.

An additional November exploratory meeting demo compared E4M3, E5M2, rounded products, an LNS proxy, and an FP8/LNS hybrid. Its recorded CSV reported normalized RMSE values of 3.75%, 6.69%, 3.84%, 8.90%, 1.59%, and 4.33%, respectively. Because the full generating implementation and experimental configuration are not available in the handoff package, do not use those values as primary scientific evidence.

---

## 17. EXPERIMENTAL LNS8 FORMAT — CURRENT VERSION

Unlike FP8 E4M3FN, there is no single standardized LNS8 encoding assumed by this research.

The current experimental representation is:

Bit 7: sign.

Bits 6 through 0: logarithmic magnitude code.

Let:

`q = encoded & 127`

Magnitude code 127 represents zero.

For magnitude codes 0 through 126:

Decoded magnitude = 2^((q − 64) / F)

The sign bit determines whether the decoded number is positive or negative.

The parameter F determines logarithmic resolution.

### Current format configurations

| Configuration | Log₂ step | Minimum nonzero magnitude | Maximum magnitude |
|---|---:|---:|---:|
| F=2, proposed | 1/2 | 2^-32 | 2^31 |
| F=4, tested | 1/4 | 2^-16 | 2^15.5 |
| F=8, tested | 1/8 | 2^-8 | 2^7.75 |

Increasing F gives finer precision but reduces the available dynamic range.

The current implementation uses:

- Nearest-log-code rounding.
- Ties-to-even through NumPy rounding.
- Saturation at the largest magnitude code.
- Explicit zero handling.
- Underflow handling.
- Sign handling.

### LNS multiplication

For two nonzero encoded numbers:

`q_product = q_a + q_b - 64`

Sign handling:

`sign_product = sign_a XOR sign_b`

Underflow and overflow must be handled according to the format specification.

### LNS addition

For logarithmic magnitudes a and b, with a ≥ b:

Same-sign addition:

a + log₂(1 + 2^(b − a))

Opposite-sign subtraction:

a + log₂(1 − 2^(b − a))

Exact opposite-sign cancellation produces zero.

The current implementation approximates these correction terms using precomputed lookup tables.

This experimental representation is not Adith's existing LNS12 implementation.

Do not confuse them.

---

## 18. CURRENT EXPANDED RESEARCH PACKAGE

The latest software project is distributed as:

`FP8_LNS8_Software_Research_Project.zip`

The extracted directory is:

`FP8_LNS8_Study`

This is the reported primary codebase both Ben and Pranav should continue working from once it is supplied and inspected.

The package contains the following:

```
FP8_LNS8_Study/
    README.md
    PROJECT_PROPOSAL.md
    RESULTS_SUMMARY.md
    Makefile
    pyproject.toml
    requirements.txt

    docs/
        FORMAT_SPEC.md
        DECISION_GATE.md

    src/lns8study/
        __init__.py
        formats.py
        model.py
        train.py
        evaluation.py
        quantization.py
        sweep.py
        plots.py

    scripts/
        operator_benchmark.cpp
        fashion_mnist_optional.py
        make_proposal_pdf.py

    tests/
        test_formats.py

    artifacts/
        digits_mlp_seed42.npz

    results/
        classification_metrics.csv
        dot_product_metrics.csv
        quantization_diagnostics.csv
        bench_inputs_q4.bin
        cpu_benchmark.txt
        environment.json
        methodology.json
        robustness_summary.txt
        run_log.txt

        robustness/
            accuracy_all_seeds.csv
            digits_mlp_seed42.npz
            digits_mlp_seed43.npz
            digits_mlp_seed44.npz
            seed42/
            seed43/
            seed44/

    figures/
        classification_accuracy.png
        dot_rmse.png
```

The archive also includes an advisor-facing PDF proposal.

The previously reported test status was six automated tests passing.

This package was developed and executed in a separate Linux environment, not the original UTD September environment.

Recorded environment:

- Python 3.13.5.
- NumPy 2.3.5.
- scikit-learn 1.8.0.
- ml_dtypes 0.5.4.
- Debian GCC/C++ 14.2.0.
- Linux x86-64.
- CPU model unspecified.

Reproduce the results on your own machine before treating the package as a final validated baseline.

---

## 19. CURRENT INFERENCE CONFIGURATIONS

The expanded project implements the following modes.

### FP32

Original FP32 model and inference.

This is the reference.

### FP8-FP32ACC

Weights and activations are quantized to FP8 E4M3FN.

Products are evaluated after decoding the quantized operands.

Accumulation and biases remain FP32.

### LNS8-FP32ACC

Weights and activations are quantized into the experimental LNS8 representation.

Multiplication operates through logarithmic code addition.

The quantized products are decoded.

Accumulation and biases remain FP32.

### FP8-FP8ACC

FP8 operands with repeated FP8 requantization during accumulation.

Bias is also quantized.

### LNS8-LNS8ACC

Logarithmic operands, logarithmic multiplication, and repeated LUT-based logarithmic accumulation.

Bias is also quantized.

Activations are requantized between layers.

FP8 uses a finite saturation policy of 448 rather than allowing overflow to produce NaNs.

There is no per-tensor scaling, per-channel scaling, or quantization-aware training in the current baseline.

Important methodological limitation:

The mixed FP8 and mixed LNS8 paths both use FP32 accumulation, but the LNS product is itself restricted to the experimental eight-bit code while the FP8 path forms a higher-precision product from decoded operands.

Therefore, equal storage width and accumulator width do not automatically mean identical intermediate precision.

Future experiments should explicitly match product precision as an additional controlled variable.

---

## 20. MULTI-SEED NEURAL-NETWORK RESULTS

Three independent FP32 models were trained using seeds:

42, 43, 44.

The same test split was retained.

Within each seed, identical weights and inputs were used across arithmetic configurations.

The following aggregate results were recorded.

| Arithmetic mode | Mean accuracy | Sample standard deviation |
|---|---:|---:|
| FP32 | 96.74% | 0.68 pp |
| FP8 + FP32 accumulation | 96.74% | 0.84 pp |
| LNS8 F=4 + FP32 accumulation | 96.07% | 0.84 pp |
| LNS8 F=8 + FP32 accumulation | 96.30% | 0.64 pp |
| FP8 + FP8 accumulation | 95.04% | 1.45 pp |
| LNS8 F=4 + LNS8 accumulation | 89.48% | 3.45 pp |
| LNS8 F=8 + LNS8 accumulation | 95.19% | 0.26 pp |

### Detailed seed-42 results

| Arithmetic mode | Accuracy | Disagreement | Normalized logit RMSE |
|---|---:|---:|---:|
| FP32 | 96.00% | 0.00% | 0.0000 |
| FP8 mixed | 95.78% | 1.11% | 0.0546 |
| FP8 full | 93.56% | 4.89% | 0.1872 |
| LNS8 F=4 mixed | 95.11% | 2.00% | 0.1179 |
| LNS8 F=4 full | 90.89% | 6.89% | 0.3279 |
| LNS8 F=8 mixed | 95.56% | 0.44% | 0.0573 |
| LNS8 F=8 full | 95.33% | 2.44% | 0.1679 |

### Preliminary interpretation

LNS8 F=8 appears numerically promising for this small neural network.

The fully logarithmic F=8 pathway achieved accuracy comparable to the fully FP8 pathway.

The F=4 pathway showed substantially worse full-precision-restricted accumulation behavior.

The difference between F=4 and F=8 demonstrates that LNS format selection is an important research variable.

However:

- Only one small dataset has been evaluated.
- There are only three training seeds.
- Each test set contains 450 samples.
- Standard deviations are not confidence intervals.
- The results do not establish statistically significant general superiority.

---

## 21. DOT-PRODUCT STRESS TESTS

The expanded framework evaluated five different numerical distributions.

Each distribution used:

- 512 dot products.
- 64 elements per dot product.

Distributions:

1. Signed near-zero values.
2. ReLU-like activations with signed weights.
3. Seventy-percent sparse inputs.
4. Very small numerical values.
5. Exact cancellation pairs.

### Recorded normalized RMSE

| Distribution | FP8 mixed | LNS8 F=4 mixed | LNS8 F=8 mixed |
|---|---:|---:|---:|
| Signed near zero | 3.70% | 6.59% | 8.12% |
| ReLU/signed | 3.87% | 6.97% | 5.14% |
| 70% sparse | 3.53% | 6.88% | 8.25% |
| Tiny values | 9.53% | 8.62% | 100.00% |

### Fully low-precision accumulation

| Distribution | FP8 full | LNS8 F=4 full | LNS8 F=8 full |
|---|---:|---:|---:|
| Signed near zero | 14.33% | 23.90% | 15.32% |
| ReLU/signed | 11.06% | 19.46% | 10.83% |
| 70% sparse | 9.64% | 16.93% | 10.56% |
| Tiny values | 100.00% | 25.52% | 100.00% |

The LNS8 F=8 configuration performed well in the small classifier but lost substantial information in the very-small-value stress test because of its narrower dynamic range.

This is particularly relevant to Professor Swartz's earlier guidance about near-zero values.

### Exact cancellation

The normalized error becomes unreliable when the reference result is approximately zero.

Use absolute RMSE or maximum absolute error for this distribution instead.

Recorded absolute RMSE for fully low-precision accumulation:

| Configuration | Absolute RMSE |
|---|---:|
| FP8 full | 0.00825623 |
| LNS8 F=4 full | 0.01542778 |
| LNS8 F=8 full | 0.00710717 |

The raw CSV also contains 95th-percentile absolute errors.

Do not interpret inflated normalized cancellation errors as meaningful percentage errors.

---

## 22. PER-TENSOR QUANTIZATION DIAGNOSTICS

The framework inspected numerical quantization independently of full model execution.

### First-layer weights

Total weights: 2,048.

| Representation | Nonzero weights mapped to zero | Normalized RMSE |
|---|---:|---:|
| FP8 | 7 | 0.027062 |
| LNS8 F=4 | 0 | 0.049795 |
| LNS8 F=8 | 14 | 0.024296 |

### Second-layer weights

| Representation | Normalized RMSE |
|---|---:|
| FP8 | 0.024876 |
| LNS8 F=4 | 0.047878 |
| LNS8 F=8 | 0.025933 |

### ReLU activations

| Representation | Normalized RMSE |
|---|---:|
| FP8 | 0.025990 |
| LNS8 F=4 | 0.050310 |
| LNS8 F=8 | 0.025399 |

### Model inputs

| Representation | Normalized RMSE |
|---|---:|
| FP8 | 0.000000 |
| LNS8 F=4 | 0.038191 |
| LNS8 F=8 | 0.023918 |

No saturations were reported for the inspected seed-42 model tensors.

These results illustrate the trade-off between logarithmic resolution and dynamic range.

F=8 has better precision for several of the tested distributions but underflows some values that F=4 can retain.

The fact that FP8 represented the particular digit-image inputs exactly also means that the dataset may favor FP8 in the input quantization stage.

---

## 23. C++ SOFTWARE PERFORMANCE EXPERIMENT

A native C++17 microbenchmark was implemented:

`scripts/operator_benchmark.cpp`

Experimental configuration:

- 131,072 pre-encoded operand pairs.
- LNS8 F=4.
- GCC optimization level `-O3`.
- 15 repetitions.
- Median execution time.
- Checksum output to retain computation results.

Compilation:

```
c++ -O3 -std=c++17 -DNDEBUG \
scripts/operator_benchmark.cpp \
-o scripts/operator_benchmark
```

Execution:

```
./scripts/operator_benchmark \
results/bench_inputs_q4.bin 15
```

### Recorded CPU timing

| Arithmetic pathway | Median ns per operand pair |
|---|---:|
| FP32 multiplication and accumulation | 0.813 |
| FP8 decoding, multiplication, FP32 accumulation | 0.812 |
| LNS8 code multiplication, decoding, FP32 accumulation | 1.501 |
| LNS8 multiplication and LUT accumulation | 7.386 |

The measured LNS8 software pathways were slower than the tested FP8 pathway on that execution host.

However, these measurements are limited.

They do not include:

- Full-model inference time.
- Input encoding time.
- All memory movement.
- GPU scheduling.
- GPU clock cycles.
- FPGA area.
- ASIC area.
- Hardware power or energy.

They are affected by:

- Compiler optimization.
- CPU vectorization.
- Lookup-table implementation.
- Conversion overhead.
- Dependency chains.
- Accumulation order.
- Host machine variability.

The benchmark must be repeated under controlled conditions.

An LNS8 CPU software implementation being slower does not establish that a dedicated logarithmic hardware multiplier would be slower.

The reverse is also true.

---

## 24. REPORTED REPRODUCTION COMMANDS — VERIFY AGAINST SOURCE

These commands are retained from the supplied handoff and have not run in this chat. Inspect CLI defaults and output paths before execution. Evaluate saved checkpoints before retraining; preserve existing outputs and use separate run directories.

Extract the latest ZIP package.

Use Python 3.10 or later.

```
cd FP8_LNS8_Study

python3 -m venv .venv

source .venv/bin/activate

python -m pip install -r requirements.txt

python -m pip install -e .
```

Run automated tests:

```
python -m pytest -q
```

Train the original FP32 classifier:

```
python -m lns8study.train \
--out artifacts/digits_mlp_seed42.npz
```

Run all numerical inference configurations:

```
python -m lns8study.evaluation \
--checkpoint artifacts/digits_mlp_seed42.npz \
--fracs 4,8
```

Run quantization diagnostics:

```
python -m lns8study.quantization
```

Run the multi-seed experiment:

```
python -m lns8study.sweep --seeds 42,43,44
```

Generate plots:

```
python -m lns8study.plots
```

Compile and run the C++ benchmark using the commands in the preceding section.

Preserve the original output files before overwriting them with new experimental runs.

Record the new environment, compiler flags, and actual results.

---

## 25. NEXT MODEL: FASHION-MNIST

The current digits model is sufficient for preliminary feasibility testing but is too small to support broad conclusions.

The recommended next model is a Fashion-MNIST classifier.

Architecture:

784 → 128 → ReLU → 10

Dataset:

- 28×28 grayscale images.
- Ten clothing categories.
- Standard training and test sets.

The architecture requires approximately 101,632 multiply-accumulate operations per inference, excluding bias and activation operations.

An optional runner already exists:

`scripts/fashion_mnist_optional.py`

Example invocation:

```
python scripts/fashion_mnist_optional.py \
--epochs 4 --eval-samples 1000
```

This requires PyTorch, torchvision, and dataset access.

**The Fashion-MNIST experiment has not been executed or validated in the existing package.**

Ben and Pranav should treat this as the next model experiment.

Train once in FP32 per seed and evaluate identical weights and test inputs under each arithmetic configuration.

---

## 26. UNCOMPLETED WORK — DO NOT CLAIM OTHERWISE

The following activities were studied, proposed, or identified as future work, but have not been confirmed as completed:

- Full Vortex SimX integration of LNS8.
- A custom LNS8 GPU arithmetic core.
- An LNS-specific RISC-V ISA extension.
- A modified GPU compiler.
- A custom OpenCL LNS implementation.
- Vulkan integration of LNS operators.
- Multithreaded performance characterization.
- FPGA synthesis of the experimental LNS8 design.
- ASIC synthesis.
- Hardware area comparison.
- Energy measurements.
- GPU cycle comparisons.
- Complete FP12 versus LNS12 evaluation.
- Independent validation of Adith's LNS12 core.
- Standalone Softmax evaluation.
- Fashion-MNIST execution.
- Larger neural-network inference experiments.
- Optimized end-to-end C++ inference.
- Matched-product-precision FP8/LNS8 comparison.
- Calibrated scaling experiments.
- Exhaustive validation of all arithmetic code pairs.
- A merged upstream Vortex pull request.

The existing project is a software feasibility baseline, not a completed GPU implementation.

---

## 27. BEN'S CURRENT SCOPE — FP8

This replaces the earlier recommendation assigning LNS8 work to Ben. Historical experiments remain useful starting points, but verification is required.

### A. Representation and operator correctness

Own FP8 E4M3FN encode/decode and arithmetic behavior. Audit the existing ml_dtypes implementation; preserve finite saturation at ±448 for the baseline. Document subnormals, signed zero, nonfinite inputs, tie rounding, underflow, saturation, and operand/product/accumulator precision separately.

Test positive and negative values, small values, extreme magnitudes, rounding boundaries, cancellation, and reductions of different lengths. Validate every encoded value and all ordered code pairs where practical against independent reference arithmetic. Do not use the same implementation to generate its own expected answers.

### B. Frozen-model inference and diagnostics

Own FP8 + FP32 accumulation and FP8 + FP8 accumulation under the shared graph contract. Document product rounding, bias precision, accumulator order, and inter-layer quantization. Use the identical shared checkpoint and split for each seed.

Export per-seed accuracy, disagreement with FP32, per-layer and logit errors, quantization errors, and clearly defined zero/underflow/saturation counters. Separate sources of error instead of attributing all degradation to FP8 storage.

### C. CPU kernels and integration

Provide FP8 encoding, decoding, multiplication-only, addition, mixed accumulation, and full accumulation kernels in C++17 or later. Use shared real-valued workloads and documented timing boundaries on the designated RHEL benchmark host.

Proposed shared support role: maintain the common evaluation/timing harness and metric aggregation, with joint review. Do not independently change shared schemas or checkpoint preparation without coordination.

### Deliverables and completion criteria

A documented FP8 format/operator policy; passing correctness tests; runnable mixed/full inference commands; raw metrics with checkpoint/input hashes; benchmark source and raw trials; and an explanation of error sources and limitations. Ben should review Pranav's LNS tests and be able to run the complete study.

---

## 28. PRANAV'S CURRENT SCOPE — LNS8

This replaces the earlier FP32/FP8-centered ownership recommendation. Pranav now owns the experimental logarithmic arithmetic pathway.

### A. Encoding and multiplication

Own sign/zero encoding, nearest-log-code policy validation, range handling, and encode/decode for F=4 and F=8. Document resolution and dynamic range explicitly. Implement/check encoded multiplication with sign XOR and a sufficiently wide intermediate integer to avoid accidental byte wraparound.

### B. LUT addition, subtraction, and correctness

Own deterministic correction-table generation, sign cases, table indexing/precision, exact cancellation, near-cancellation, and accumulated rounding. Validate all code values and all 65,536 ordered code pairs per relevant operator/F setting where practical. Distinguish approximation errors from implementation defects.

### C. Frozen-model inference and diagnosis

Own LNS8 + FP32 and LNS8 + LNS8 accumulation for F=4 and F=8, following the same reduction, bias, preprocessing, and layer-boundary policies as the shared contract. Produce the same metrics as Ben.

Investigate near-zero behavior, product underflow/saturation, cancellation, partial-sum error, and precision/range sensitivity. Treat F=2 or scaling as separately documented extensions, selected using validation/calibration data rather than test labels.

### D. CPU kernels and shared support

Provide LNS encode/decode, code multiplication, addition, and accumulation kernels. Report table storage, lookup behavior, conversion overhead, and dependent reduction work using the common RHEL harness.

Proposed shared support role: prepare and freeze the FP32 artifacts once per seed, with Ben checking their provenance. Both researchers use these artifacts; no independently trained per-format models.

Adith's LNS12 implementation may provide background if its repository becomes available, but its inspection is secondary to the immediate eight-bit study. Do not assume compatible encoding or completed synthesis.

### Deliverables and completion criteria

Documented F=4/F=8 policies; independent arithmetic tests; reproducible lookup-table generation; four LNS inference configurations with raw metrics; C++ kernels and timing trials; and analysis of range, precision, and accumulation effects. Pranav should review Ben's FP8 pathway and be able to run the complete study.

### Joint ownership and working agreement

- One shared FP32 baseline, dataset/split artifacts, graph contract, metric schema, and reproducible environment.
- Separate branches, for example `codex/fp8-ben` and `codex/lns8-pranav`, with small commits and cross-review before integration.
- Agree on format-module encode/decode, operator, and linear-layer responsibilities; the common evaluator loads shared artifacts and writes standardized results.
- Preserve original results; write new runs separately with revision/configuration identifiers. Do not commit local environments, caches, builds, or downloaded datasets.
- Run correctness work in parallel where resources permit; serialize official timing jobs on the common RHEL host.
- Report each pathway against FP32, compare matched FP8/LNS8 modes, then compare mixed/full accumulation within each format.
- Produce the report, figures, limitations, and final recommendation together. Neither researcher is expected to understand only their own format.

---

## 29. RESEARCH SUCCESS CRITERIA

The immediate project succeeds if it produces a rigorous answer to whether LNS8 deserves further investigation.

It does not require LNS8 to outperform FP8.

The numerical evaluation should establish:

- Classification accuracy under matched conditions.
- Accuracy difference in percentage points.
- Output error distributions.
- Near-zero behavior.
- Underflow and saturation.
- Cancellation behavior.
- Sensitivity to logarithmic encoding.
- Effects of accumulation precision.

The software performance evaluation should establish:

- Isolated multiplication costs.
- Addition costs.
- Conversion overhead.
- Complete arithmetic-loop timing.
- Software optimization opportunities.

A preliminary numerical screening criterion could be an LNS8 accuracy loss of no more than one to two percentage points relative to FP8.

This is a proposed threshold, not an approved requirement.

Professor Swartz should confirm the acceptable threshold.

---

## 30. FINAL HARDWARE DECISION

The project should distinguish three possible recommendations.

### Outcome 1: Proceed toward hardware feasibility modeling

LNS8 achieves acceptable numerical accuracy and the complete arithmetic pathway presents a plausible hardware efficiency advantage.

Further architecture modeling or synthesis should then be proposed.

### Outcome 2: Investigate mixed precision

LNS8 multiplication is promising, but logarithmic addition or accumulation introduces unacceptable errors or complexity.

A mixed-precision approach may deserve investigation, including the cost of conversions and the higher-precision accumulator.

### Outcome 3: Do not pursue the current LNS8 core

The accuracy loss, addition complexity, dynamic-range limitations, or conversion overhead make the approach unattractive.

This is still a scientifically meaningful research outcome.

The research must not be biased toward proving that LNS is better.

---

## 31. PROPOSED THREE-WEEK SCHEDULE

November 23–December 14, 2026.

### Week 1

- Reproduce the existing project.
- Audit arithmetic correctness.
- Finalize experimental policies.
- Develop exhaustive code-pair tests.
- Populate the already-created private study repository after reviewing the import and intended push. The source package is still pending.
- Obtain Professor Swartz's feedback.

### Week 2

- Execute Fashion-MNIST after successful baseline validation and subject to dataset/compute availability.
- Compare multiple LNS8 representations.
- Investigate accumulation.
- Study near-zero distributions.
- Improve the software benchmark.
- Collect detailed numerical results.

### Week 3

- Consolidate performance measurements.
- Analyze accuracy and arithmetic trade-offs.
- Prepare reproducible source code and documentation.
- Write the final research report.
- Present a hardware feasibility recommendation to Professor Swartz.

If the larger model or some optional tasks prove too expensive, prioritize correctness, reproducibility, and the core FP8/LNS8 comparison.

---

## 32. EXPECTED RESEARCH DELIVERABLES

The final project should include:

- Working FP8 and LNS8 software arithmetic models.
- A reproducible FP32-trained neural network.
- Identical-model inference comparisons.
- Comprehensive arithmetic unit tests.
- Multiple LNS8 format configurations.
- Dot-product and accumulation stress tests.
- C++ software benchmarks.
- Machine-readable experimental results.
- Research plots.
- Documented limitations.
- A final technical report.
- A recommendation about whether an LNS8 core warrants further investigation.

A well-supported upstream GitHub issue is a potential additional deliverable.

A new Vortex implementation or upstream pull request should only follow once the research evidence supports it.

---

## 33. INSTRUCTIONS FOR AN AI CODING ASSISTANT

If this document is provided to Codex, Claude Code, or another coding assistant:

Begin by inspecting the actual project archive and its source files.

Do not regenerate the entire project unnecessarily.

Your first tasks are:

1. Audit the existing implementation.
2. Run all automated tests.
3. Reproduce the numerical results.
4. Verify the numerical format specification against the source.
5. Identify unfair comparisons or implementation errors.
6. Preserve previous experimental outputs.
7. Develop additional arithmetic validation tests.
8. Begin the Fashion-MNIST and improved performance experiments.

Do not fabricate research findings.

Do not claim that any GPU modifications have been completed.

Do not claim that an LNS hardware core is faster based on CPU timing alone.

Do not modify unrelated repositories.

Do not push changes or open upstream pull requests without the collaborators' approval.

Maintain a research progress log containing:

- Date.
- Experiment.
- Hypothesis.
- Implementation changes.
- Environment.
- Command executed.
- Actual results.
- Interpretation.
- Limitations.
- Next experiment.

The ultimate objective is:

**Determine whether an experimental eight-bit logarithmic number system can deliver competitive neural-network inference accuracy and sufficiently promising computational characteristics to justify future development of an LNS-based Vortex GPU arithmetic core.**

Continue from the existing research baseline rather than starting from scratch.