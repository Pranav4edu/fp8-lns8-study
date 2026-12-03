# Research progress

## 2026-11-23 — Initial workspace inspection

- Read the supplied research brief for the FP8 versus experimental LNS8 software feasibility study.
- Inspected the workspace, including a recursive search for the archive and expected project files. The workspace initially contained only `.git`; there were no source files, documentation, checkpoints, datasets, or results.
- Git reports an unborn `main` branch, no commits, and no configured remotes.
- Blocker: provide `FP8_LNS8_Software_Research_Project.zip` or the extracted `FP8_LNS8_Study` directory in this workspace.
- No tests, model experiments, or benchmarks have been executed. All accuracy and timing numbers in the supplied brief remain prior reported results, not independently verified measurements.
- No numerical implementation or experimental semantics have been changed.

Next: inspect the supplied baseline documentation and code, preserve original artifacts, record the runtime environment, run existing tests, and reproduce frozen-checkpoint digits results before extending validation or beginning Fashion-MNIST.

## 2026-11-23 — Scope review and repository setup

- Created private GitHub repository `Pranav4edu/fp8-lns8-study` and verified a pending write-access invitation for `LoveRose77`.
- Read all four pages of the supplied proposal PDF and visually inspected the numerical-design and results tables on pages 2 and 3.
- Added a local README and baseline audit checklist. These are preparation artifacts, not an implemented study.
- Flagged product-rounding equivalence, reduction order, LUT reference correctness, and event-count definitions as audit questions. No implementation bug is confirmed without source inspection.
- The PDF makes Fashion-MNIST a possible extension; the user's broader brief requests it after successful digits reproduction. Preserve that sequence.
- The workspace still has no baseline package. A filename search in Downloads found the proposal PDFs but no matching FP8/LNS8 archive.
- No source code or documents were pushed to GitHub. No tests or experiments ran. The proposal's reported measurements remain unverified.

## 2026-11-23 — Parallel scope handoff

- Created a seven-page scope PDF assigning FP8 to Ben and LNS8 to Pranav, superseding the earlier ownership split.
- Included the shared FP32 experiment contract, detailed responsibilities, validation and reporting requirements, proposed interfaces, branch workflow, and milestones.
- Rendered and visually checked all seven pages. The PDF is a planning deliverable; it contains no newly measured results.
- Saved the reproducible PDF-generation script in `scripts/build_scope_pdf.py` and the deliverable in `output/pdf/FP8_LNS8_Project_Scopes_Pranav_Ben.pdf`.
- No files were pushed and no message was sent to Ben.

## 2026-11-23 — Consolidated technical handoff

- Incorporated the user's complete historical handoff into `docs/COMPLETE_TECHNICAL_HANDOFF.md` and a matching shareable text copy in `output/context/VORTEX_FP8_LNS8_CONTEXT_PROMPT.txt`.
- Preserved all 116 original table rows, including reported numerical values. Kept the original attachment unchanged.
- Replaced outdated ownership sections with Ben = FP8 and Pranav = LNS8. Added the common frozen FP32 contract, RHEL/NoMachine execution plan, repository/invitation status as last observed, scope PDF v1.1, and missing-package blocker.
- Distinguished user-reported historical evidence from setup/documentation work verified in this chat. Historical upstream links and numerical claims were not independently revalidated during consolidation.
- Flagged the exploratory demo's ambiguous six-value mapping and the historical Python 3.6.8 versus proposed Python 3.10+ environment mismatch.
- Verified matching Markdown/text copies and sections 0 through 33. No experiments ran and no files were pushed.

## 2026-11-24 — First source audit and local validation

- Found and imported the earlier `lns8_feasibility_tests.zip` unchanged, with archive/source hashes; the expanded package remains missing.
- Audited both Python source files, historical results, and README. Confirmed missing FP8 finite clipping, mixed-product precision and reduction-order differences, suppressed training convergence warnings, and four signed-addition underflow discrepancies.
- Added an independent exhaustive audit and eight passing validation tests. Multiplication matches across all 65,536 ordered pairs. A separate underflow correction candidate matches all addition pairs numerically; archived source remains unchanged.
- Corrected the initial audit reference's half-minimum multiplication-boundary error; retained provisional output to distinguish reference mistakes from implementation defects.
- Ran original sanity and digits scripts locally on macOS, using a Python 3.12 environment. Digits retraining differs from historical accuracy; no original checkpoint was supplied or reproduced. These are development checks, not official RHEL results.
- Raw evidence: `results/local_audit_2026-11-24/`. Technical report: `docs/INITIAL_PROTOTYPE_AUDIT.md`.
- Asked for the official RHEL host/project directory and SSH configuration. No remote runs, hardware claims, or pushes performed.

## 2026-11-28 — Pranav's F=4/F=8 arithmetic milestone

- Implemented a separate `src/lns8_core` development module: encoded multiplication, LUT addition/subtraction, conversion, and frozen-weight mixed/full accumulation linear/ReLU functions.
- Explicit policy version `lns8-strict-underflow-v1`: pre-round subtraction-underflow check, canonical positive zero, nonfinite rejection, float64 geometric encoding boundaries, and F=4/F=8. Archived sources and results remain unchanged.
- Added an independent 80-digit Decimal oracle and seven new test methods. All 393,216 ordered-pair operator comparisons pass; all 15 repository test methods pass. Additional tests cover conversion boundaries, cancellation, zero, saturation, reductions, and small inference fixtures.
- Executed a new deterministic synthetic study locally: five distributions, 512 length-64 vectors, seed 20261128. On the tiny workload, F=4 mixed/full normalized RMSE is 7.48%/24.15%; F=8 is 100% for both because all encoded products become zero. These are new development measurements, not old-result reproduction or hardware evidence.
- Saved immutable-run validation and stress runners, raw arrays/metrics, source hashes, and environment metadata. Documented usage and semantics in `docs/LNS8_IMPLEMENTATION.md`.
- Expanded package and frozen checkpoints remain missing; RHEL host/access has not been supplied. No official RHEL runs, real-model accuracy results for the new module, timing claims, or pushes.

## 2026-12-01 — RHEL evidence received and verified

- User executed validation and stress runners on engnx03a through NoMachine and transferred the results archive back to the Mac.
- Imported archive without overwriting prior outputs and saved archive SHA-256.
- Verified seven passing test methods and 393,216 exhaustive operator comparisons, Python 3.12.15 and NumPy 2.3.5.
- Confirmed all nine bundle hashes and both run source-hash maps match local files.
- Compared RHEL with the November 28 Mac run: all 35 workload/output arrays are byte-identical, and all 20 metric rows match field-for-field.
- Saved machine-readable comparison and `docs/RHEL_RESULTS_2026-12-01.md`. Cross-platform agreement is limited to this deterministic synthetic experiment; no training or performance equality claim is made.
- Frozen model/expanded package remains pending. No GitHub push performed.

## 2026-12-01 — Initial repository publication preparation

- User authorized pushing the current milestone to `Pranav4edu/fp8-lns8-study`.
- Confirmed the private remote repository is empty and reviewed the intended file set.
- All 15 tests passed before publication. Updated README to lead with verified RHEL evidence and portable quick-start commands.
- Included code, tests, original baseline, reports, shared scope artifacts, and raw validation/stress evidence. Local environments, bytecode, and temporary render files are excluded by `.gitignore`.

## 2026-12-01 — Shared model trainer prepared

- User confirmed scikit-learn 1.8.0 installation and digits shape (1797, 64) on RHEL.
- Added standalone `scripts/train_shared_digits.py` for a new 64-32-ReLU-10 baseline: Adam, seed 42, fixed stratified split seed 20261123, native FP32 parameter checks, one-thread training limit, and explicitly sequential FP32 inference.
- Saves model/data/reference NPZ files, split indices, preprocessing, training configuration, convergence warnings, environment metadata, script hash, and SHA256SUMS; rejects an existing destination.
- A two-iteration local smoke check verified training, artifact writing, and exact saved-checkpoint reload. Its low accuracy and expected convergence warning are plumbing-test outputs only, not research results. Official RHEL training has not run yet.
- Adam is a deliberate new-baseline choice; the historical prototype used L-BFGS. No historical reproduction claim.

## 2026-12-01 — RHEL model trained; LNS8 evaluator prepared

- User reports shared seed-42 model training completed on RHEL: 1,347 train / 450 test samples; native FP32 parameters; 96.44% FP32 reference accuracy; 400 iterations with a convergence warning. User also reports all four package checksum checks passed. Model artifacts have not yet been downloaded for independent local inspection.
- Added `scripts/evaluate_shared_lns8.py`: verifies all four artifact checksums, exactly reproduces saved FP32 logits/hidden activations/predictions, then evaluates four F=4/F=8 and FP32/LNS8 accumulation modes without training.
- Exports aggregate accuracy/disagreement/logit metrics, per-layer errors, per-example errors/predictions, and host/source/package provenance. No timing or quantization-event measurement is claimed.
- Local end-to-end smoke evaluation passed using the earlier two-iteration fixture. Those low-accuracy fixture outputs are not RHEL model results. Next: transfer evaluator and execute against the frozen RHEL package.

## 2026-12-01 — Frozen model and inference evidence verified

- Received the shared model/results archive. Verified internal package checksums, trainer/evaluator copies, and run source hashes; retained original archive and imported files.
- Re-evaluated saved checkpoint locally without training. All 16 prediction/logit/error arrays and both metrics CSV files match RHEL byte-for-byte.
- Confirmed FP32 434/450 correct; F=4 mixed/full 435/430; F=8 mixed/full 434/434. Single-seed findings retain the 400-iteration convergence warning and do not establish superiority over FP8.
- Prepared `output/transfers/digits_seed42_v1.zip` and its SHA-256 for Ben, with weights, shared data, FP32 reference, manifest, and internal checksums. Added results and exact loading instructions to `docs/DIGITS_SEED42_RESULTS.md`.
- No remote publication or message to Ben performed in this step.

## 2026-12-01 — Shared model GitHub publication preparation

- User authorized publishing all current work and updating README for Ben.
- Rewrote README with clone/download/checksum steps, model keys/shapes, preprocessing, exact reference policy, FP8 ownership and reporting contract, verified model metrics, convergence limitation, and next experiments.
- Included the shared ZIP/checksum, raw returned archive, imported model/results/source snapshots, local replay evidence, trainer/evaluator, and model dependencies. Local environments and temporary smoke fixtures remain ignored.

## 2026-12-02 — Research analysis of frozen-model evidence

- Added and executed a reproducible saved-evidence analysis: package/reference checks, paired corrections/new errors, changed-example indices and FP32 margins, and training loss extraction.
- F=8 full corrects two FP32 mistakes and introduces two new ones; equal accuracy does not mean identical decisions. F=4 mixed nets one extra correct example.
- Loss still declines over the last 30 iterations; retained convergence warning. Proposed fixed 400-iteration training budget for seeds 43/44, keeping split and all other settings fixed. No new official training run yet.
- Documented a further confound: current mixed/full inference changes bias precision as well as accumulator precision. A pure accumulation attribution needs an additional controlled experiment.
- Saved research interpretation and planned commands in `docs/RESEARCH_ANALYSIS_2026-12-02.md`. No GitHub push in this step.

## 2026-12-02 — Seeds 43/44 verified and three-seed summary

- Imported returned archive with path/type validation; recorded archive SHA-256. Verified package checksums, source hashes, and seed identities; all shared data/split arrays match seed 42.
- Replayed both frozen models locally with no training. All 16 arrays and both metric CSVs per seed match RHEL exactly.
- Added reproducible aggregation script and per-seed/summary CSVs. Means: FP32 96.52%, F=4 mixed 96.67%, F=4 full 94.89%, F=8 mixed 96.37%, F=8 full 96.52%. Sample SD and paired differences recorded separately.
- Retained all three convergence warnings; fixed-split repetitions are not independent test datasets. FP8 and hardware comparisons remain pending.
- Prepared seed-43/44 model ZIPs and checksums for Ben. Added `docs/DIGITS_THREE_SEED_RESULTS.md`. No GitHub push in this step.

## 2026-12-02 — Three-seed publication preparation

- User authorized pushing the current work to GitHub.
- Updated README with all three model download/checksum links, aggregate results, limits, and remaining FP8/range-diagnostic tasks.
- Rechecked seed-43/44 ZIP integrity and internal checksums. Included research analysis scripts, source evidence, replay results, summaries, and shared packages; temporary environments remain excluded.

## 2026-12-02 — Range instrumentation prepared

- Added observational per-layer range counters and checksum-verified diagnostic runner; original arithmetic is unchanged.
- All 19 tests pass. All 12 local model/mode combinations reproduce official logits byte-for-byte and predictions exactly. Local CSVs and provenance are saved separately from RHEL evidence.
- No above-maximum events observed; F=8 shows more product underflows. Counts do not isolate rounding or prove causality.
- Prepared transfer ZIP and documented RHEL commands; official diagnostic runs pending.

## 2026-12-02 — RHEL range diagnostics verified

- Imported the returned diagnostic archive with path/type validation and recorded its SHA-256.
- Seeds 42/43/44 report unchanged logits and predictions for all four modes on engnx03a.utdallas.edu. All three range-event CSVs match local replay byte-for-byte. Package, baseline and source hashes match; source hashes also match current local files.
- No above-maximum events observed. More F=8 product underflows coexist with smaller logit errors; counts alone do not identify the cause of accuracy differences.
- Updated README and range-diagnostic documentation. Next useful control is to hold bias precision fixed while comparing accumulation precision.

## 2026-12-02 — Range-diagnostic publication

- Prepared verified RHEL and local range-event evidence, observer/runner, four diagnostic tests, transfer bundle and updated documentation for GitHub. All 19 tests pass.
- Corrected README next steps: diagnostics are complete; fixed-bias accumulation control and matched FP8 evaluation remain pending. Potential rented GPU access is unconfirmed.
