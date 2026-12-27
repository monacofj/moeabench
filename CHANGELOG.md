<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - Pending release

### Added
- **Explicit SCIENTIFIC verification scope (PR #233)**: separate independent scientific conformity checks from ordinary BASIC tests; run via `make test-scientific` or `make test-scientific-ci`. Preserve exploratory replays in `docs/research/replay/`, original assertions and parameters, and all scientific certification requirements.
- **Paired reference API (#214; ADR 0061)**: Added `mop.rs`, `assess_rf()`, external `source_rf`/`source_rs`, aligned decision persistence and adaptive checkpoints. Custom `ps()` remains optional but strongly recommended. Canonical guide moved to `docs/rf.md`; existing objective-only references remain supported.
- **Reference-front quality and adaptive calibration (#175, #176, #214, #229; PR #212; ADRs 0057/0059)**:
  - Added the read-only `mop.rf` view of an explicitly calibrated finite
    objective-space reference, including defensive point copies, provenance,
    membership, coverage, components, density and regularity diagnostics.
    Removed legacy public `calibrated_gt`, `assess_gt()`, `source_gt`, `show_gt` and topology `gt` in favor of `rf.points`, `assess_rf()`, `source_rf`, `show_rf` and `rf` (ADR 0061). Historical persistence formats remain readable.
  - Added opt-in `mop.calibrate_adaptive()` with user-defined empirical
    quality targets, progressively larger samples, atomic round checkpoints,
    source/configuration identity, cost advisories and explicit authorization,
    optional round limits and stagnation/unsupported-target outcomes.
    Resume occurs between completed rounds; arbitrary target attainment is
    not guaranteed. Existing calibration defaults and frozen references
    are preserved.
  - Added independent geometry, feasibility, finite-probe coverage and
    spacing diagnostics, and explicit unverified outcomes rather than
    treating finite samples as proofs of continuous coverage.
- **Distributed reference verification (#216; PRs #217, #225; ADR 0060)**:
  - Added a common rootless Podman reference executor for local and hosted
    tests, with digest-pinned base, hash-pinned dependencies and numerical
    runtime verification; symmetric local/CI Make targets for basic scopes
    and separately requested scientific certification.
  - Added per-attempt artifacts, signed local evidence, independent receipt
    verification, publication retry and checkpoint/resume of scheduled
    scientific audit tasks. For same-repository draft and ready PRs to
    `main`, adaptive CI reuses independently validated, applicable BASIC
    evidence per scope and executes missing scopes (ADR 0064). Fork PRs do
    not reuse evidence, and native portability checks remain in place.
  - Scientific certification remains explicit and source-bound. Ordinary
    CI success is not a release certificate.
- **Resource-aware reference execution (#226; PR #227)**:
  - Added adaptive worker allocation, parallel independent scientific tasks
    and performance batches, explicit worker overrides, host-resource
    telemetry and advisory bottleneck reports. Archived local/hosted scaling
    and worker-equivalence evidence; expensive research workflows are opt-in.

- **Regression and Verification Contracts (#95, #97; PRs #90, #99)**:
  - Consolidated independent unit-test oracles for conventional multiobjective
    indicators, GT calibration, float64 behavior and persistence.
  - Added 23 permanent fixed-input numerical-stability cases in 2D/3D for
    GD, IGD, GD+, IGD+, EMD and `HV(raw/rel/abs)`, with explicit
    analytically derived reference values and independent standard-library
    cross-checks. The solver-front regression baselines were preserved.
- **Independent Numerical and Performance Certification (#96, #98, #108; PRs #91, #100, #110)**:
  - Preserved deterministic unit, integration and numerical-stability
    verification, with formal `--certify-numeric` and compact immutable
    source/environment/fixture-hash certificates by version.
  - Finalized independent `--record-performance-baseline` and
    `--certify-performance`; retired the provisional user-facing statistical
    protocols and CLI aliases before 1.0.0.
  - Recorded the **approved 0.18.0 historical performance reference**:
    six MOP–MOEA cases, 64 seeds each, 384 actual solver runs, 512-point
    frozen MOP objective references, and seed-wise IGD+, GD+ and EMD.
    [Initial capture](https://github.com/monacofj/moeabench/actions/runs/44401850675);
    [independent checksum and 18-run replay review](https://github.com/monacofj/moeabench/actions/runs/44409693329).
  - Established one-sided degradation decisions with simultaneous Student-t
    intervals, familywise 1% inference, fixed 0.1% per-case practical
    noninferiority margin, an independent eight-pair pilot and a bounded
    56-pair confirmatory pool (95% model-based planning target).
    Release decision is binary: `CERTIFIED` or `NOT_CERTIFIED`,
    with diagnostic explanations for regression or insufficient evidence.
  - Removed the retired GT-audit-data dependency from numerical regression
    tests, transferring their **exact frozen geometry points and unchanged
    thresholds** into a dedicated small reference fixture; no numerical
    solver-front baseline or assertion tolerance changed.
  - A previously certified version cannot silently overwrite the
    recorded source/environment reference. Mathematical GT calibration
    remains independent of both certification commands.


### Changed
- **Geometry-aware analytical references (#119, #175, #176; ADR 0057)**:
  - Explicit PS/PF budgets are requested counts; generation remains
    MOP-owned and does not implicitly persist or recalibrate references.
    Default calibration remains 2,000 DTLZ and 10,000 DPF points.
  - Improved deterministic reference sampling and independent verification
    of geometry, distinct points, component occupancy and numerical replay.
    No universal distribution or coverage threshold is assumed for mixed
    intrinsic dimensions.
- **Absolute Hypervolume (#89; ADR 0058)**:
  - Preserve scalar `raw`, `rel` and `abs` semantics and the explicit
    MOP-owned calibration prerequisite. Use an exact continuous-front
    denominator only for eligible original DTLZ1–4 and the proven
    DPF1(M=3,D=2) geometry with matching analytical provenance, true
    normalization bounds and canonical reference point.
  - Otherwise retain the sampled-reference denominator, which can produce
    ratios above one. Expose denominator, sample count and
    `hv_abs_reference_basis` diagnostics; no clipping or hidden recalibration.
- **Verification deployment (ADR 0060)**:
  - Superseded the experimental protected GitHub App/custom issuer gate
    with conventional CI checks, adaptive draft scheduling and fresh final
    checks. Historical qualification evidence remains available.
  - Strictly documentation-only same-repository merge candidates may reuse
    independently verified applicable basic receipts, with missing scopes
    executed and redundant native regression jobs omitted (PR #231).
    Explicit test dispatches and executable changes retain full validation.

### Fixed
- **Original benchmark geometry and references (#65, #119; ADR 0057)**:
  - Corrected DPF3/DPF4 local projection ordering and stable trigonometric
    evaluation, DPF3 angular sampling and DPF5 published P/D equations,
    branch boundary ownership and component-aware reference sampling.
  - Improved DTLZ1/DPF1 simplex landmarks, DTLZ7/DPF2 record-region
    sampling, DTLZ8 constrained line/patch construction and DTLZ9 true
    Pareto arc sampling.
- **Original DTLZ5/6 positive-radius fronts (#175, #209, #213; PR #212)**:
  - Corrected the reference generators beyond three objectives, retaining
    original problem equations. M=4 uses direct geometric construction;
    M>4 uses deterministic sufficient-condition proposals and maximin
    selection, with the qualified bounded steering refinement for DTLZ6
    M=10 when enough certified steering targets are available.
  - Archived exact rational/interval dominance and membership proofs,
    independent equation checks, finite coverage experiments and negative
    findings from prior samplers. Higher-M candidate qualification audited
    22,560 point occurrences per run over 30 configurations
    (M=5,6,10,20,40; K=1 at 2,000 points, K=5/10 at 128 points).
    All audited rows were globally Pareto-optimal in two local runs with
    identical matrix digests. Complete component coverage, untested
    configurations (including M=100) and universal acceptance remain
    unverified; this is provisional integration, not full certification.

- **DPF5 dimensional consistency (#65)**:
  - Default `N` now includes the `x_M` variable required by the DPF5
    distance function: `max(D + K - 1, M)`.
  - Explicit `N < M` fails at construction with an informative error;
    other DPF variants retain support for `M > N`.
  - Updated the old DPF-unlimited regression to use DPF1, which actually
    supports `M > N`, and extended focused DPF5 dimension checks.

- **Restored FAIR-Independent Core Contracts (#94; PR #88)**:
  - Restored `mop.calibrate()` and MOP-owned `calibrated_gt` as
    foundational Ground Truth functionality independent of FAIR.
    FAIR/clinical APIs remain unavailable in the active release.
  - Restored conventional Hypervolume semantics: `raw` uses the selected
    normalization geometry; `rel` uses the fixed reference denominator
    established by ADR 0047; `abs` normalizes against **calibrated
    MOP GT**, with an explicit `ref` influencing geometry only.
    GT must be calibrated before `abs`; `ref` does not supply its GT.
  - Restored public contracts and regression protection lost during the
    0.17.0 FAIR removal, without weakening numerical expectations.
- **NSGA-III × DPF1 Reference Numerical Reproducibility (#92; PR #101)**:
  - Reproduced the historical frozen three-point NSGA-III/DPF1 front
    under controlled NumPy `power` and OpenBLAS CPU dispatch on
    Ubuntu 22.04/24.04. Two reference CI workflows now explicitly
    select `NPY_DISABLE_CPU_FEATURES=X86_V4`,
    `OPENBLAS_CORETYPE=HASWELL` and single-threaded BLAS, with a
    fail-closed effective-kernel preflight.
  - All **41/41 basic numerical** reference checks passed in both
    regular workflows after the fix; no solver algorithm, seed, frozen
    reference, test assertion or certified manifest was changed.

### Documentation
- **Reference research and operational documentation**:
  - Consolidated mathematical derivations, independent audits, experiments,
    data and figures under `docs/rf.md` and `docs/research/`; documented
    reference-generation, absolute-HV and quality contracts in ADRs
    0057–0059 and distributed verification in ADR 0060.
  - PR #212 final ready-for-review checks passed; its draft complete basic
    suite recorded 2,102 unit, 16 integration and 41 numerical-stability
    successes. No new release certificate is implied.
  - Remaining RF/RS nomenclature and API migration (#214), advanced MaOP
    generation research (#215), complete scientific adequacy (#175/#176)
    and downstream indicator sensitivity (#228) remain separate work.
    RF/RS terminology and paired persistence are addressed by PR #232.

- **Verification and Architectural Traceability (#102)**:
  - Rewrote `docs/test.md` as the canonical detailed scope/level,
    deterministic numerical and opt-in statistical testing manual.
  - Added the confirmed reference-environment evidence and the
    three-stage recovery record to ADR 0050; aligned the environment,
    reproducibility and performance-protocol guides.
  - Corrected the distinction between the **historical 0.17.0**
    behavior described below and the subsequently restored,
    **current unreleased** core contracts.

### Release candidate certification
- **Intermediate 0.18.0 candidate (#106)**:
  - Updated the package metadata and public `mb.system.version()` to
    `0.18.0` **without publishing a tag or release**.
  - Executed the numerical runtime preflight and the complete
    `python test.py --basic` suite (**389/389 passed**), followed by
    the actual `python test.py --certify` rerun (**389/389 passed**)
    in the controlled reference environment. The resulting
    `moeabench/resources/certified_environment.json` was reviewed
    and committed unchanged from its generated values.
  - Documented that a clean checkout must generate the two existing
    integration-example archives before the complete basic suite.
    The first attempt failed closed when they were absent; no
    regression test or frozen numerical reference was modified.
  - Preserved the previous 0.16.1 version manifest in Git history.

**Release status:** the original **0.18.0 numerical certificate**
applies to its recorded source revision and controlled environment;
the independently reviewed historical **performance reference is approved**
as an experimental comparison input. These facts do not certify future
source changes merely because they retain the same version string.
No 0.18.0 GitHub release or tag has been published. A future
version, including 1.0.0, must undergo its own `--certify-numeric`
and `--certify-performance` operations against the archived reference.

## [0.17.0] - 2026-11-13

### Added
- **Execution Environment Verification (#68, #69)**:
  - Introduced `mb.system.verify_version()`, `verify_stability()`, `verify_experiment()`, and `verification_status()` for distinct checks of dependency identity, numerical behavior, and experiment provenance.
  - Recorded execution-time environment and dependency versions separately from export-time metadata, including their preservation in saved experiments.
  - Added developer certification, deterministic smoke references, compatibility advisories, and CI coverage. Version matching alone is not a guarantee of numerical reproducibility.

### Changed
- **FAIR Research Separation (Breaking, #87)**:
  - Withdrew the experimental FAIR/clinical diagnostic subsystem from the supported release, while retaining the experimental code and historical calibration artifacts in the `old-fair` branch.
  - Kept general-purpose performance metrics, statistical comparisons, topographic visualization, experiment management, and environment verification available independently of FAIR.
  - Updated public documentation, notebooks, and tests to describe and exercise the supported API.
- **Explicit Absolute Hypervolume Reference (Breaking, #87; at 0.17.0 release, subsequently superseded by PR #88)**:
  - `mb.metrics.hv(..., scale="abs")` now requires exactly one explicit `ref` front, rather than looking up an implicit FAIR calibration baseline.
  - Computes the absolute ratio using the reference front's HV with the same normalization bounds as the evaluated front.
  - The result is relative to the supplied discrete reference; values above 1 may occur and do not establish theoretical optimality.
- **Statistical Analysis Documentation (#70, #71)**:
  - Integrated statistical comparison methods more directly into the documented analytical workflows.

### Fixed
- **Analytical Pareto Regions (#78, #79)**:
  - Corrected Pareto-region sampling for DPF2 and DTLZ7.
- **Environment Provenance and Validation (#68)**:
  - Strengthened version compatibility checks, reporting of numerical stability, and the distinction between execution-time and export-time environments.
  - Improved deterministic reference checks and cross-environment validation behavior.

### Removed
- **Experimental FAIR/Clinical APIs (Breaking, #87; historical 0.17.0 snapshot)**:
  - Removed the `mb.clinic`/clinical diagnostic APIs, FAIR metrics, Q-scores, automated clinical audits, and clinic-only radar/ECDF views.
  - Removed `BaseMop.calibrate()` and FAIR-specific calibration registries, reference datasets, research scripts, figures, examples, and tests from the active release tree.
  - Removed implicit FAIR calibration resources from conventional HV and experiment persistence.

Research-stage FAIR corrections made after 0.16.1 and removed before 0.17.0 remain documented by their commits, issues, and ADRs rather than as shipped functionality in this release.

**Historical correction:** the #87 descriptions in this released entry
record the 0.17.0 FAIR-withdrawal state; they are **not** the current
post-hotfix API. PR #88 subsequently restored FAIR-independent
`BaseMop.calibrate()`, MOP-owned GT and `H_abs` semantics. Consult
`[Unreleased]` above and ADRs 0035, 0047, 0048 and 0050 for the
current contracts; do not interpret the older removal text as
prescribing an absent `calibrate()` API today.

## [0.16.1] - 2026-10-14

### Fixed
- **pymoo Polynomial Mutation Semantics (#56, #57)**:
  - Corrected the affected pymoo wrappers to apply polynomial mutation to every offspring (`prob=1.0`) while retaining the conventional per-variable rate `prob_var=1/Nvar` required by pymoo >= 0.6.
  - Centralized the shared mutation policy for MOEA/D, NSGA-III, U-NSGA-III, RVEA, and SPEA2 and added regression coverage for the individual- and variable-level gates.
  - Refreshed only the deterministic solver-front stability references affected by the corrected mutation semantics.
  - Many-objective DTLZ3 validation (M=15, 2000 generations) confirms the correction restores convergence across three independent seeds.
  - Original fix contributed by Luis Aires (@LeAresC); validation, regression coverage, and integration follow-up completed in PR #57.

## [0.16.0] - 2026-09-22

### Added
- **Relative Ordinal Hypervolume**:
  - `mb.metrics.ohv(..., scale="rel")` reports raw OHV relative to the best individual final reference front in one fixed ordinal context.
  - OHV reports and diagnostics distinguish relative performance from raw ordinal-box coverage.
- **NSGA-III Component Seed Metadata**:
  - Runs expose and persist the effective reference-direction seed through `run.component_seeds`.
- **Hypervolume Backend Diagnostics**:
  - Results record the selected backend, requested mode, and Monte Carlo sample/seed metadata.
  - Hypervolume progress now advances after every evaluated generation.
- **Hypervolume Reference Diagnostics**:
  - Self- and external-reference results expose diagnostic-only nbox/bbox geometry, global/local ND coverage, reference expansion, boundary fractions, and raw `HV / V_bbox` occupancy.
  - The compact report names concrete reference sources and summarizes affected objectives without dumping bound vectors in many-objective cases.
  - Only complete floor saturation emits a structural warning; dominated-reference coverage and expansion remain descriptive and never change the metric.

### Changed
- **Hypervolume Engine Selection**:
  - `mode='auto'` uses pymoo's exact backend through 8 objectives and switches to Monte Carlo only above that range.
  - Monte Carlo evaluation is reproducible, uses common random samples across generations, and delegates approximation to moocore's native backend.
  - The minimum supported pymoo version is now 0.6.2.
- **Consistent Metric References**:
  - `ref` now consistently denotes an external metric reference; Hypervolume derives fixed normalization bounds exclusively from it.
  - Hypervolume without `ref` remains self-referenced across one shared bounding box for all runs.
  - Removed the Hypervolume bounding-box toggle; pooled empirical contexts are now supplied explicitly through `ref`.

### Fixed
- **U-NSGA-III Reference Directions (#26)**:
  - The wrapper now supplies the required energy reference directions to pymoo and records their independently derived seed.
- **NSGA-III Random-Stream Coupling (#30)**:
  - Energy reference directions now use a deterministic seed distinct from the evolutionary run seed.
  - `ref_dirs_seed=<int>` fixes reference directions across runs without being forwarded to pymoo's NSGA-III constructor.
- **Hypervolume Runtime and Reference Validation**:
  - Seven- and eight-objective histories no longer enter the unnecessarily expensive 100,000-sample Monte Carlo path in automatic mode.
  - Every explicitly supplied reference must contain an evaluated front; unexecuted experiments are rejected instead of being silently ignored.
- **Comparable Hypervolume Evaluation**:
  - `raw`, `rel`, and `abs` reuse the same selected normalization bounds, preventing separately evaluated fronts from silently redefining their comparison context.
  - Reports distinguish self-referenced values from values evaluated against a fixed external reference.
- **Analytical DTLZ Pareto-front Sampling (#52)**:
  - DTLZ2, DTLZ3, and DTLZ4 now use deterministic, approximately surface-uniform sampling on the positive unit hypersphere instead of independent uniform angular parameters, eliminating the many-objective analytical-GT collapse.
  - DTLZ4 maps the corrected objective-space directions back through its `x_i^100` angular transformation, preserving Pareto-set/front correspondence.
  - DTLZ5 now defines its degenerate Pareto-set sampling explicitly so the DTLZ2 correction does not change its geometry.

## [0.15.0] - 2026-03-16

### Added
- **Integration and Stability Test Architecture**:
  - Formalized the test suite around `unit`, `integration`, and `stability` scopes.
  - Added scope/level-aware orchestration in `test.py`, with canonical documentation in `docs/test.md`.
  - Added dedicated integration coverage for topology GT inference, attainment pipelines, and Matplotlib display cleanup.

### Changed
- **Deterministic Validation Hardening**:
  - Standardized deterministic seeding across the official test suite and stabilized analytical sampling paths used by GT-sensitive checks.
  - Promoted numerical reproducibility expectations into the normative architecture and testing documentation.
- **Documentation Consolidation**:
  - Canonical API, FAIR metrics, and test architecture documentation were realigned across `README.md`, `docs/userguide.md`, `docs/reference.md`, `docs/api_sheet.md`, and `docs/CONTRIBUTING.md`.
  - Redundant transition documents in `misc/` were retired once their content had been absorbed by canonical docs.

### Fixed
- **Topology GT Inference**:
  - `mb.view.topology(show_gt=True)` now infers GT correctly from sourced `AttainmentSurface` inputs, preserving the documented contract for `show_gt` and explicit `gt=...`.
- **Matplotlib Figure Lifecycle**:
  - Internal plotting flows now release figures after display, eliminating the spurious "more than 20 figures have been opened" warning in long interactive walkthroughs.
- **Headless Rendering Stability**:
  - Non-interactive plotting paths remain deterministic and warning-free while preserving canonical view behavior.

## [0.14.0] - 2026-03-11

### Added
- **Canonical Compare Aliases**:
  - Performance: `mb.stats.perf_shift`, `mb.stats.perf_match`, `mb.stats.perf_win` (equivalent to `perf_compare(method='mannwhitney'|'ks'|'a12')`).
  - Topography: `mb.stats.topo_match`, `mb.stats.topo_shift`, `mb.stats.topo_tail` (equivalent to `topo_compare(method='ks'|'emd'|'anderson')`).
- **Headless-Safe Display Layer**:
  - Added `moeabench.core.display.show_matplotlib(...)` to preserve plotting behavior in both interactive and non-interactive backends.
  - Interactive backends keep window display (`plt.show()`), while headless backends perform deterministic canvas rendering (`canvas.draw()`) without interactive warnings.
- **API Breakage Tests**:
  - New unit coverage to assert removal of legacy public names and enforce canonical API surface.

### Changed
- **Major API Consolidation (Breaking)**:
  - Canonical diagnostics namespace is now `mb.clinic`.
  - Canonical view API is now chart-oriented:
    - `mb.view.topology`, `mb.view.bands`, `mb.view.gap`, `mb.view.density`, `mb.view.history`, `mb.view.spread`, `mb.view.ranks`, `mb.view.strata`, `mb.view.tiers`, `mb.view.ecdf`, `mb.view.radar`.
  - Canonical stats names:
    - `mb.stats.attainment` and `mb.stats.attainment_gap`.
    - Unified comparison APIs: `mb.stats.perf_compare(...)`, `mb.stats.topo_compare(...)`, with standardized result object for performance comparison (`PerfCompareResult`).
- **Diagnostics Contract Simplification**:
  - Public diagnostics reduced to `audit(...)` for high-level use.
  - Reporting standardized on `.report(show=True, full=False)`.
  - `summary()` removed from the diagnostic result objects.
- **Examples and Notebooks Fully Migrated**:
  - All example scripts and notebooks were rewritten to canonical API names.
  - Legacy method names were removed from executable paths and replaced with canonical calls (including compare aliases where method is explicit).
  - Verbose procedural terminal prints in examples were removed in favor of code comments.
- **Documentation Realignment**:
  - `reference.md`, `userguide.md`, and `api_sheet.md` now document canonical API only.
  - Legacy naming sections were removed/reworked; migration intent is now explicit.

### Fixed
- **Plot Rendering Robustness**:
  - Resolved warnings/errors in non-interactive plotting flows by removing direct `plt.show()` assumptions from core plotting paths.
  - Plotting now behaves consistently across desktop, notebook, and CI/headless environments.
- **API/Example Drift**:
  - Fixed multiple example and notebook mismatches introduced during rename transitions.
  - Corrected incomplete `example_05.ipynb` to mirror `example_05.py`.
- **Markdown/Docs Integrity**:
  - Fixed broken code fences and malformed snippets caused by intermediate mass renaming.
  - Corrected image references and mapping tables after function renames.

### Removed
- **Legacy Public Endpoints (Breaking)**:
  - Diagnostics:
    - `mb.diagnostics` as canonical user entrypoint (replaced by `mb.clinic` in user-facing API).
    - `fair_audit()` and `q_audit()` as public primary endpoints.
  - View:
    - `topo_shape`, `topo_bands`, `topo_gap`, `topo_density`,
    - `perf_history`, `perf_spread`, `perf_density`,
    - `strat_ranks`, `strat_caste`, `strat_tiers`,
    - `clinic_radar`.
  - Stats:
    - `perf_evidence`, `perf_distribution`, `perf_probability`, `perf_prob`,
    - `topo_distribution`, `topo_dist`, `topo_attain`, `topo_attainment`, `topo_gap`.

### Migration Guide
- Diagnostics:
  - `mb.diagnostics.audit(...)` -> `mb.clinic.audit(...)`
  - `result.summary()` -> `result.report(show=True, full=False)`
- View:
  - `mb.view.topo_shape(...)` -> `mb.view.topology(...)`
  - `mb.view.topo_bands(...)` -> `mb.view.bands(...)`
  - `mb.view.topo_gap(...)` -> `mb.view.gap(...)`
  - `mb.view.topo_density(...)` -> `mb.view.density(..., domain='topo')`
  - `mb.view.perf_history(...)` -> `mb.view.history(...)`
  - `mb.view.perf_spread(...)` -> `mb.view.spread(...)`
  - `mb.view.perf_density(...)` -> `mb.view.density(...)`
  - `mb.view.strat_ranks(...)` -> `mb.view.ranks(...)`
  - `mb.view.strat_caste(...)` -> `mb.view.strata(...)`
  - `mb.view.strat_tiers(...)` -> `mb.view.tiers(...)`
  - `mb.view.clinic_radar(...)` -> `mb.view.radar(...)`
- Stats:
  - `mb.stats.topo_attain(...)`/`topo_attainment(...)` -> `mb.stats.attainment(...)`
  - `mb.stats.topo_gap(...)` -> `mb.stats.attainment_gap(...)`
  - `mb.stats.perf_evidence(...)` -> `mb.stats.perf_shift(...)` or `mb.stats.perf_compare(..., method='mannwhitney')`
  - `mb.stats.perf_distribution(...)` -> `mb.stats.perf_match(...)` or `mb.stats.perf_compare(..., method='ks')`
  - `mb.stats.perf_probability(...)`/`perf_prob(...)` -> `mb.stats.perf_win(...)` or `mb.stats.perf_compare(..., method='a12')`
  - `mb.stats.topo_dist(...)`/`topo_distribution(...)` -> `mb.stats.topo_match(...)` or `mb.stats.topo_compare(..., method='ks')`

## [0.13.2] - 2026-03-09

### Added
- **FAIR Metrics Framework (Finite Approximation-Induced Resolution)**: 
    - Completed the project-wide rebranding from "Finite-Resolution Evaluation Framework" (FREF) to the **FAIR Metrics Framework**.
    - New didactic documentation in `docs/fair_metrics.md` providing technical depth and numerical examples for all diagnostic dimensions.
- **Longitudinal Search-Drive Assessment (Headway)**:
    - Redefined the `HEADWAY` metric as a longitudinal measure of search efficiency. It now explicitly computes progress relative to the initial population ($P_0$), providing a direct measure of an algorithm's "Search Drive" over time.
    - Updated `q_headway` to use a log-linear physical scale anchored to the noise floor of the initial generation.

### Changed
- **Nomenclature Synchronization**: Refined the FAIR acronym definition to **Finite Approximation-Induced Resolution**, ensuring consistent branding across all documentation, codebases, and architectural decision records.
- **Core Identifiers**: Renamed internal diagnostic modules and objects (`fr.py` $\to$ `fair.py`, `FrResult` $\to$ `FairResult`, `fr_audit` $\to$ `fair_audit`).
- **Regression Tier v2**: Refreshed the calibration reference targets to account for the new longitudinal Headway logic.

## [0.13.1] - 2026-03-09

### Changed
- **Internal Rebranding**: Initial transition of the diagnostic suite to the FAIR (Finite Approximation-Inherent Resolution) nomenclature. (Superseded by v0.13.2 refinement).
- **Core Renaming**: Migrated `moeabench/diagnostics/fr.py` to `fair.py`.

## [0.13.0] - 2026-03-04

## [0.12.1] - 2026-02-25

### Changed
- **Unified Legend Formatting**: Standardized the legend naming convention across all primary plotting functions (`mb.view.topo_shape`, `mb.view.perf_spread`, `mb.view.perf_density`) to strictly follow the canonical pattern `Name (run X, filter, gen Y)`. Redundant information is intelligently suppressed, improving chart legibility for scientific reports.

## [0.12.0] - 2026-02-22

### Added
- **Direct API Access**:
  - Performance views now accessible directly via `mb.perf_history`, `mb.perf_hv`, `mb.perf_density`, and `mb.perf_front_size`.
- **Clinical Metrology Engine Optimization**:
  - Upgraded distance computation underlying `mb.diagnostics.closeness` with logarithmic **KDTree** spatial indexing from SciPy, eradicating combinatorial dense-matrix bottlenecks for multi-thousand point Ground Truths.
  - Implemented dynamic baseline resolution (e.g., `baselines_v0.12.0.json`), allowing parallel co-existence of multi-generation calibration caches.
- **Geometric Integrity Protocol (Half-Normal Projection)**:
  - Transitioned the default baseline error model for `q_closeness` from Spherical Normal Blur to strict **Half-Normal Projection**. This fundamentally acknowledges the mathematical fact that errors can only extend *outward* from the true Pareto boundary, eliminating anomalous pseudo-super-optimal scores caused by symmetric density penetration into the infeasible space.
- **Multi-Perspective Hypervolume (Triple-Mode)**:
  - New `scale='abs'` normalization using problem **Ground Truth** ($H_{abs}$).
  - Renamed `scale='ratio'` to `scale='rel'` ($H_{rel}$) for semantic clarity. (Legacy `ratio` remains as deprecated alias).
  - Added explicit support for shared and self-referenced Hypervolume bounding-box perspectives.
  - Mandatory problem calibration requirement for absolute metrics.
  - MOP Homogeneity validation protecting against invalid physical comparisons.
- **Narrative Reporting Suite**:
  - Semantic reporting for all three Hypervolume perspectives in `.report()`.
  - Detailed didactic explanation of $H_{raw}$, $H_{rel}$, and $H_{abs}$ in docstrings and reports.
- **Standardized Plotting Engine**:
  - Unified legend generation logic: `Name (G: XX, R: YY)`.
  - Intelligent omission of `G` or `R` labels when redundant.
- **Example 15: The Perspective Paradox**:
  - A comprehensive study on how Bounding Box choices affect scientific interpretation of metrics.

### Changed
- **Legend Metadata**: `plot_matrix` now supports `labels` override and automatic metadata injection.
- **Diagnostic Tooling**: `mop.calibrate()` now correctly registers Ground Truth for absolute HV evaluation.

### Fixed
- **Plotting Pipeline**: Fixed a bug in `mb.view.perf_history` where metric keyword arguments such as `scale` were not being propagated to the calculation engine.

## [0.11.0] - 2026-02-20

### Changed
- **Unified Metric API**: Refactored `MetricMatrix` to a consistent "Reduction vs. Selection" model. Statistics (`mean`, `std`, `best`) are now methods that return scalars by default, while `gen` and `run` methods return vectors. 
- **API Simplification**: Removed redundant properties (`last_gen`, `last_run`, `final`) in favor of the unified method-based selector.
- **Convenience Shortcut**: Added `.last` property as a direct shortcut for the final mean performance.
- **New Metric: Front Size**: Added `mb.metrics.front_size` (alias `nd_ratio`) to calculate the proportion of non-dominated individuals (0.0 to 1.0) per generation.
- **New Visualization: Front Density**: Added `mb.view.perf_front_size` to track non-dominated set size evolution.
- **Advanced Experiment Reporting**: 
    - Automated **CC0-1.0** license assignment for anonymous authors.
    - Implementation of **Smart Name Detection** via caller frame introspection.
    - Enriched metadata display including problem dimensionality, algorithm settings, and stop criteria.
- **Scientific Persistence Layer v2**: Expanded `metadata.json` schema to include structured context (mop, moea, stop, repeat) for improved structured traceability.

## [0.10.9] - 2026-02-20

### Fixed
- **Type Casting**: Ensured that `MetricMatrix` properties (`.mean`, `.std`, `.best`, `.last`) return standard Python **floats** instead of NumPy scalars. This improves interoperability and provides a cleaner representation in interactive shells.

## [0.10.8] - 2026-02-20

### Added
- **Metric Shortcuts**: Introduced convenience properties to `MetricMatrix` for direct access to final state statistics: `.mean` (or `.last`), `.std`, `.best`, `.final` (distribution), and `.last_run`.
- **Improved Temporal Slicing**: Fixed a bug where `gens=-1` incorrectly excluded the final generation. It now correctly targets only the last generation.

## [0.10.7] - 2026-02-20

### Fixed
- **Algorithm Compatibility**: Updated default population size from 150 to **100** to ensure "out-of-the-box" compatibility with NSGA-II (which requires a multiple of 4 for tournament selection).

## [0.10.6] - 2026-02-20

### Added
- **Smart Arguments Pattern**: Implemented automatic normalization of the `gens` parameter across the visualization layer. Passing an integer (e.g., `gens=100`) is now correctly interpreted as a slice (`[:100]`), ensuring intuitive "Limit" behavior.
- **Architectural Documentation**: Added formal definitions for **Smart Arguments** and **Cloud-centric Delegation** patterns in the technical guides.
- **Documentation Summary**: Introduced Table of Contents with anchor links to `reference.md` and `userguide.md` for improved navigation.

### Changed
- **API Consistency**: Renamed the `gen` parameter to `gens` across the remaining diagnostic functions for universal consistency with the temporal viz layer.

## [0.10.1] - 2026-02-19

### Added
- **API Ergonomics**: Flattened the `mb.diagnostics` namespace. Core management functions (`use_baselines`, `reset_baselines`, `register_baselines`) are now accessible directly under `mb.diagnostics`.
- **Flexible Baseline Management**: Introduced `use_baselines()` context manager and `reset_baselines()` for switching between historical and custom baseline sources.
- **Polymorphic Reference Loading**: The diagnostic suite (`audit()`, `q_*` metrics) now supports passing file paths (`.npy`, `.npz`, `.csv`) as Ground Truth sources.
- **Enhanced Persistence (Schema v2)**: Experiment archives (`.zip`) now include a structured `metadata.json` for environment provenance and a human-readable `README.md` with auto-generated SPDX headers.
- **Scientific Metadata**: Added support for `authors`, `license` (with SPDX validation), and `year` attributes in the `experiment` class.
- **Numerical Validation Tier (Regression)**: Implemented a high-speed, bit-exact verification suite to ensure the integrity of clinical diagnostics against a validated reference.
- **Optimized Auditor Performance**: Introduced in-memory caching for registered baselines, reducing redundant I/O and achieving a ~10x speedup in diagnostic audits.
- **Standardized Reference Nomenclature**: Unified documentation and test data around "Calibration Reference Data" to enhance professional rigor and semantic clarity.

### Changed
- **Diagnostic Simplification**: Formally removed the obsolete `DiagnosticProfile` and the `profile` parameter from `audit()`. The system now operates on a universal Q-Score regime ($Q \in [0, 1]$).
- **License Naming**: Renamed `LICENSE` to `COPYING` for better compliance with standard software distribution practices.

## [0.10.0] - 2026-02-18

### Added
- **MOP Plugin & Calibration API**: Implemented a simplified, programmatic workflow for integrating custom problems with full diagnostic support.
  - **`mop.calibrate()`**: Automated "One-Click" calibration engine that materializes Ground Truth, calculates statistical baselines (ECDF), and registers the problem in the diagnostic system.
  - **Sidecar JSON Pattern**: Calibration data is now persisted in a portable, co-located JSON file (`<ProblemName>.json`), acting as a scientific "passport" for custom MOPs.
  - **Decentralized Baseline Loading**: The diagnostic engine now automatically resolves and loads sidecar files co-located with MOP source code.
- **Calibration Progress Bar**: Integrated `MoeaProgress` into the calibration engine for real-time feedback during baseline generation.
- **Smart Diagnostic Resolver**: Upgraded the internal cascade to prioritize "frozen" Ground Truth from registered sidecars, ensuring long-term scientific consistency for custom plugins.

### Fixed
- **GT Resolution Priority**: Fixed a bug in `_resolve_diagnostic_context` where the problem name was resolved too late for sidecar lookup.
- **Visual Consistency (GT)**: Changed the default visualization of automatically injected Reference Fronts in `topo_shape` to 'markers' (point-cloud) to satisfy user expectations and reveal sampling density.
- **Silent Diagnostic Failures**: Added explicit warnings to `clinic_radar` when baseline data is missing for a specific population size (K), preventing silent plot failures.
- **Robustness (Fair Metrics)**: Ensured that physical metrics always return `FairResult` objects instead of raw floats in edge cases.
- **Git Protocol**: Added `.gitignore` rules for sidecar JSONs to maintain repository cleanliness while supporting local calibration.

## [0.9.2] - 2026-02-18

### Added
- **Validation Hierarchy**: Documentation (User Guide 10.3) clarifying the administrative nature of "Certified Baselines" and the analytical origin of Q-Scores.
- **Functional Parity**: Explicit note in Reference Guide emphasizing that all algorithms (Certified or Compliant) share the same runtime diagnostics capabilities.
- **Version Abstraction**: Created canonical symlinks (`audit_report.html`, `baselines.json`) to decouple documentation from internal version numbers.

### Fixed
- **Section Numbering**: Corrected duplicate section headers in `userguide.md`, ensuring a sequential flow from 1 to 16.
- **Legacy Integrity**: Explicitly retained legacy baseline files (`v0.8.0`, `v2`, `v3`) to ensure full regression test compatibility.

## [0.9.1] - 2026-02-18

### Added
- **Clinical Visualization Suite (`mb.view.clinic_*`)**: Implemented a semantically-aligned diagnostic suite for deep algorithm analysis:
  - `clinic_radar`: Clinical Quality Fingerprint (Spider plot of 6 Q-Scores).
  - `clinic_ecdf`: Goal-attainment analysis with explicit **Median (50%)** and **Robust Max (95%)** drop-lines.
  - `clinic_distribution`: Morphological analysis of point-wise error.
  - `clinic_history`: Temporal trajectory of physical facts over generations.
- **Semantic Distribution Payload**: Refactored the diagnostic engine (`FairResult`) to carry `raw_data` for all instruments, enabling point-wise distribution analysis.
- **Improved Visual Standards**:
  - Standardized red dashed lines for 95th percentile (Headway) anchors.
  - Added concentric grids to radar plots for quality tier visualization.
  - Uniform nomenclature: All plots now use semantically correct metric names (e.g., "Closeness Distribution") instead of generic labels.
- **ADR 0030**: Formalized the Clinical Instrument Architecture.
- **Cascade Audit Architecture**: Transitioned diagnostics to a layered "Expert Biopsy" system, providing direct access to Physical Facts (`fair_audit`), Clinical Quality (`q_audit`), and Synthesis Narratives (`audit`).
- **Hierarchical Executive Narratives**: Implemented a decision-tree based `.summary()` method for audit results, providing automated, high-precision textual interpretations of algorithm performance.
- **Environment-Aware Reporting**: The `.report()` system now automatically optimizes output for Terminal (ASCII) or Jupyter Notebook (Markdown/HTML) environments.
- **New Diagnostic Examples**: Added `example_12.py` (Physical Layer), `example_13.py` (Clinical/Narrative Layer), and `example_14.py` (Visual Clinical Layer).
- **ADR 0028 & 0029**: Formalized the "Gate Rule" for monotonicity and the "Headway" nomenclature refactoring.

### Changed
- **Nomenclature Global Refactor**:
  - Renamed `DENOISE` to **`HEADWAY`** across all code, documentation, and baseline data.
  - Removed the redundant `fair_` prefix from physical metrics (`fair_closeness` $\to$ `closeness`, etc.).
  - Standardized diagnostic terminology: `Proximity` $\to$ `Closeness`, `Continuity` $\to$ `Gap`, `Parity` $\to$ `Balance`.
- **Streamlined Diagnostics API**: The `mb.diagnostics` namespace now prioritizes the two-tier pattern: `metric()` (Fact) and `q_metric()` (Score).
- **Calibration Report Enhancement**: Updated the visual report template with the new nomenclature, structural marker grammar, and the hierarchical summary narrative.

### Fixed
- **Headway Calibration Bug**: Resolved a critical unit mismatch in `q_headway` where normalized physical results were being compared against raw baseline distances, causing incorrect "Failure" scores.
- **UnboundLocalError in Q-Scores**: Fixed a regression in `qscore.py` where the resolution factor (`s_fit`) was uninitialized when processing pre-calculated scalar results.
- **AttributeError (Radar)**: Fixed invalid Matplotlib polar axis grid access.
- **Alpha Consistency (View)**: Standardized `perf_spread` to respect `defaults.alpha` instead of a hardcoded value, resolving an API asymmetry.

## [0.9.0] - 2026-02-09

### Added
- **Clinical Metrology Architecture (v0.9)**: Implemented a rigorous 3-layer diagnostic framework to separate physical measurements from engineering quality interpretations.
  - **Fair Metrics Layer**: Introduced physically meaningful, scale-invariant metrics:
    - `FAIR_FIT`: Convergence normalized by ground truth resolution.
    - `FAIR_COVERAGE`: Average IGD-based extent.
    - `FAIR_GAP`: Continuity/Hole detection ($IGD_{95}$).
    - `FAIR_REGULARITY`: Wasserstein distance to uniform lattice.
    - `FAIR_BALANCE`: Jensen-Shannon divergence to reference occupancy.
  - **Q-Score Layer**: Standardized engineering grades [0.0, 1.0] normalized against "Ideal" (FPS) and "Random" (Subset/BBox) baselines.
- **Fail-Closed Baseline Policy**: Enforced strict algorithmic auditing. Missing baselines in `baselines_v2.json` now trigger an `UndefinedBaselineError` instead of silent fallbacks, ensuring scientific integrity.
- **Enhanced Auditability**: Calibration reports now feature comprehensive tooltips for every quality cell, exposing the full derivation chain (Fair value, Ideal/Random references, and K-sampling metadata).
- **Consolidated Diagnostics Namespace**: Migrated all clinical and diagnostic logic from `moeabench.clinic` (deprecated) to `moeabench.diagnostics`.

### Changed
- **Renamed Metrics**: Standardized "Density" to **"Gap"** to correctly reflect the topological nature of holes in the Pareto approximation.
- **Improved Tooling**: Updated `generate_baselines.py` and `generate_visual_report.py` to support the new 3-layer architecture and v2 baseline JSON.

## [0.8.0] - 2026-02-04

### Added
- **Multi-Tier Testing Pyramid**: Implemented a comprehensive testing infrastructure with a central orchestrator (`test.py`).
  - **Unit Tier**: Functional validation of core components, including new algebraic support for `Population` objects (slicing, indexing, addition).
  - **Light Tier**: Fast validation of mathematical and geometric invariants for non-stochastic benchmarks.
  - **Smoke Tier**: Automatic regression checking against release-grade baselines.
  - **Regression Tier**: Numerical validation of clinical diagnostics against a validated reference.
  - **Heavy Tier**: Full statistical calibration and hypothesis testing suite.
- **Hybrid MOEA/D Strategy**: Implemented a problem-aware decomposition registry. MOEA/D now automatically switches between PBI and Tchebicheff (TCH) for problems prone to diversity collapse (e.g., DTLZ3, DTLZ6).
- **Visual Fidelity & Safety**:
  - **Micro-Jitter**: Added controlled noise to 3D scatter plots to prevent visual occlusion of overlapping solutions.
  - **Scale Auditing**: Automated "Out-of-Scale" detection in calibration reports to flag exploded or non-converged populations.
- **Universal Reporting Contract**: Implemented a unified `Reportable` interface across the entire library. Now, `Experiment`, `MetricMatrix`, and `StatsResult` all share consistent narrative diagnostic methods.

### Fixed
- **Diversity Collapse**: Resolved the "Diversity Collapse" bug in MOEA/D on multimodal problems by enforcing TCH decomposition where analytically necessary.
- **Population Algebra**: Fixed lack of robust indexing and concatenation in the `Population` class.
- **Sync Parity**: Synchronized all example scripts and notebooks to match the latest reporting and visual standards.


## [0.7.6] - 2026-01-31

### Added
- **Consolidated Interactive Dashboard**: Replaced legacy Markdown reports with a unified HTML Calibration Dashboard featuring interactive topography, statistical tables, and stabilization efficiency analysis.
- **Metric Terminology Refinement**: Transitioned from "Max Theoretical HV" to **"Sampled Reference HV"** to accurately reflect the discrete nature of Ground Truth reference sets.
- **DPF High-Density Policy**: Increased Ground Truth density to **10,000 points** for 1D degenerate curves (DPF family) to eliminate Hypervolume discretization artifacts.
- **Discretization Rigor Documentation**: Codified the interpretation of "Performance Saturation" (HV > 100%) in scientific reports.
- **DPF Family Scientific Rectification**: Implemented structured analytical sampling in `ps()` for the DPF family, ensuring perfectly geometric reference clouds.
- **DTLZ8 Analytical Solver**: Implemented a guided analytical manifold solver for the DTLZ8 problem, ensuring strictly feasible theoretical ground truth for any $M$.
- **Scientific Audit Suite (`Legacy2_optimal`)**: Implemented a comprehensive confrontation suite to validate v0.7.5 ground truth against high-precision legacy data.
- **Baseline Calibration Suite**: Introduced systematic quantitative benchmarking (`calibrate_baselines.py`) to establish definitive v0.7.6 IGD/KS thresholds.

### Changed
- **DPF Projection Restoration**: Restored squared projections in DPF2 and DPF4 to satisfy spherical parities, resolving previous geometric discrepancies.
- **Gallery Standardization**: Updated all benchmark audit notebooks to use NSGA-III as the default verification engine with optimized population/generation parameters.
- **DTLZ4 Geometric Rectification**: Replaced uniform decision-space sampling with uniform angular ($\Theta$) sampling to resolve spatial sparsity and "floating points" caused by extreme mapping bias ($x^{100}$).
- **Textbook-Style Reporting**: Introduced a new didactic narrative format for scientific reports (`docs/legacy2_optimal_report.md`) prioritizing technical depth over bulleted summaries.
- **Repository Curation**: Purged legacy v1 audit artifacts and redundant PoC notebooks; unhidden `wish.md` for better developer visibility.

### Fixed
- **Progress Bar Restoration**: Fixed missing progress updates in the `NSGA2deap` (DEAP) engine to ensure real-time feedback in notebooks.
- **DTLZ9 Parity**: Fixed per-objective sampling logic to strictly satisfy spherical parities in high dimensions.

## [0.7.5] - 2026-01-22

### Added
- **Data Export API (`mb.system.export_*`)**: Implemented new utilities to export experiment and population data directly to CSV files. 
  - `export_objectives()`: Extracts and saves the Pareto front (Experiment) or objectives (Population).
  - `export_variables()`: Extracts and saves the Pareto set (Experiment) or decision variables (Population).
- **Smart Naming & Resolution**: Added automatic data resolution and intelligent naming conventions that leverage the experiment's metadata for default filenames.
- **CSV Support**: Integrated `pandas`-based export with column headers (`f1, f2...`, `x1, x2...`), falling back to robust NumPy CSVs when pandas is unavailable.

## [0.7.4] - 2026-01-22

### Changed
- **Axis Nomenclature Standardization**: Unified all user-facing reports and visualizations to follow a **1-indexed** axis nomenclature (e.g., "Axis 1", "f1"). 
- **Fixed Inconsistency**: Updated `DistMatchResult.report()` in the statistics engine to match the visualization layer's convention, ensuring a consistent didactic experience across the entire framework.

## [0.7.3] - 2026-01-21

### Fixed
- **Synchronized Optimal Sampling**: Refactored `exp.optimal()` to ensure a strict row-by-row correspondence between the Pareto Set ($X$) and the Pareto Front ($F$).
- **Theoretical Manifold Filtering**: Implemented automatic non-dominance filtering in `optimal()` to handle benchmarks where $g=min$ amonts to a super-set of the Pareto front (e.g., DTLZ7).
- **Corrected DTLZ9 Manifold**: Updated the DTLZ9 analytical Pareto Set sampling to correctly represent the $(M-1)$-dimensional hypersphere manifold for $M > 2$ objectives.

## [0.7.2] - 2026-01-21

### Added
- **Many-Objective Support**: Removed artificial constraints on the maximum number of objectives ($M$) and variables ($N$) across the framework.
- **Didactic Error Messages**: Replaced generic `ValueError` or `IndexError` in DTLZ problems with detailed, textbook-style explanations of theoretical variable requirements (position vs. distance variables), including references to foundational literature.
- **Performance Guards**: Implemented `UserWarning` indicators for high-complexity operations (e.g., exact Hypervolume for $M > 8$), suggesting more efficient alternatives for many-objective scenarios.

### Changed
- **DPF Unlimited**: Removed the $M \le N$ constraint from the DPF (Degenerate Pareto Front) problem family, enabling high-dimensional objective mapping as originally intended.
- **Robust Metrics**: Updated the `normalize` function in the metrics evaluator to dynamically handle any number of objectives, preventing dimension fallback mismatches.

## [0.7.1] - 2026-01-20

### Added
- **Permanent Aliases**: Promoted `mb.spaceplot`, `mb.timeplot`, and `mb.rankplot` to permanent status due to their stability and widespread use in the literature.
- **Full Example Migration**: Updated all official examples (`examples/*.py` and `examples/*.ipynb`) to use the new **Scientific Domains** taxonomy as the standard nomenclature.
- **Policy Formalization**: Established the "Soft Deprecation" vs "Permanent Alias" tiers in the documentation.
- **Taxonomy Refinement**: Renamed `strat_hierarchy` to `strat_caste` for better conceptual alignment with population geology.
- **Custom Stop Criteria**: Restored and standardized the ability to inject custom termination logic (`exp.stop` or `exp.run(stop=lambda...)`) into any algorithm (Legacy/Pymoo), receiving the algorithm instance as context.

### Changed
- **Version Bump**: Updated library version to `0.7.1`.
- **Documentation Cleanup**: Purged all legacy breadcrumbs ("Successor to...") from the User Guide to focus exclusively on the Scientific Taxonomy.

## [0.7.0] - 2026-01-20

### Added
- **Scientific Domains Taxonomy**: Established a three-factor analytical framework for all visualizations and statistics:
  - **Topography (`topo_`)**: Focus on "Where solutions are". New views: `topo_shape` (successor to `spaceplot`), `topo_bands` (Search Corridors/EAF), `topo_gap` (Topologic Gap/EAF Difference), and `topo_density` (Spatial Density/KDE).
  - **Performance (`perf_`)**: Focus on "How well algorithms perform". New views: `perf_history` (successor to `timeplot`), `perf_spread` (Performance Contrast/A12 Boxplots), and `perf_density` (Quality Distribution/KDE).
  - **Stratification (`strat_`)**: Focus on "How population is organized". New views: `strat_ranks`, `strat_caste`, and `strat_tiers`.
- **Full Word Statistics API**: Renamed statistical functions for clarity and taxonomic consistency:

| Legacy Name | New Name | Analytical Domain |
| :--- | :--- | :--- |
| `perf_prob` | `perf_probability` | Performance (A12) |
| `perf_dist` | `perf_distribution` | Performance (KS) |
| `topo_dist` | `topo_distribution` | Topography (Match) |
| `topo_attain` | `topo_attainment` | Topography (EAF) |

### Changed
- **Modular Architecture**: Visualization layer refactored into domain-specific modules (`moeabench/view/topo.py`, `perf.py`, `strat.py`).
- **Stability Policy (Legacy Support)**: Established a two-tier support system:
  - **Permanent Aliases**: `spaceplot`, `timeplot`, and `rankplot` are maintained as first-class citizens.
  - **Soft-Deprecated**: Other legacy functions (`casteplot`, `tierplot`, `topo_dist`, `perf_prob`, etc.) are maintained for compatibility but will be restricted in future major releases.

### Fixed
- Fixed internal `AttributeError` in `HypothesisTestResult` reporting when calling renamed statistical methods.

## [0.6.3] - 2026-01-20
### Added
- Robust input validation guards for DPF problems to prevent mathematical inconsistencies.
- Population size validation for DEAP-based MOEAs (selTournamentDCD guard).
- Standardized `**kwargs` support across all benchmark constructors for improved extensibility.
- New regression test suite (`test/unit/test_consistency_regression.py`).

### Fixed
- Resolved numerical drifts in `DTLZ6` benchmark.
- Fixed `TypeError` collisions in custom MOP constructors.

## [0.6.2] - 2026-01-20

### Added
- **Integrated Testing Infrastructure**:
    - `test/test.py`: Unified CLI orchestrator with granular control (`--unit`, `--scripts`, `--notebooks`).
    - `test/nb_runner.py`: Headless Jupyter execution engine for validating notebooks in CI/CD.
    - `test/unit/`: Dedicated directory for unit tests, including initial system checks (`test_system.py`).
    - **Self-Healing**: Automated dependency checking and kernel registration prompts for notebook environment setup.

### Fixed
- **Notebook Regression**: Fixed legacy function call `topo_attain_diff` in `examples/example_07.ipynb` (renamed to `topo_gap`), restoring pass/fail integrity.

## [0.6.1] - 2026-01-20

### Changed
- **Taxonomy Alignment**: Migrated `attainment.py` to `topo_attain.py` to match the Topologic Domain nomenclature.
- **Refinement**: General internal visual and naming adjustments in the visualization layer.

## [0.6.0] - 2026-01-19

### Added
- **Final Semantic Taxonomy**: Standardized researcher-centric nomenclature for all analysis tools:
    - Performance Domain (`perf_*`): `perf_evidence` (Mann-Whitney U), `perf_prob` (Vargha-Delaney A12), `perf_dist` (Kolmogorov-Smirnov).
    - Topologic Domain (`topo_*`): `topo_dist` (Multi-axial KS/Anderson/EMD matching), `topo_attain` (Empirical Attainment Functions), `topo_gap` (EAF Differences).
- **API Symmetry**: Unified naming between statistics and visualization (e.g., `mb.view.topo_dist`).
- **Explicit Methodology**: All documentation and internal docstrings now explicitly state the underlying statistical methods (Mann-Whitney, KS, A12, EAF).
- **Scientific Distribution Plot (`mb.view.topo_dist`)**: High-quality academic visualization for probability densities (KDE), integrated with statistical matching results. Supports grid and independent layouts.
- **Example Version Reporting**: Integrated discreet library version printing (`Version: 0.6.0`) in the start of all 10 examples to improve reproducibility.

### Changed
- **Clean Slate Policy**: Removed all legacy aliases and deprecated shortcuts (formerly `mann_whitney`, `a12`, `ks_test`, `dist_match`, `attainment`, `distplot`). v0.6.0 establishes a clean break focused on semantic clarity.
- **Documentation**: Major rewrite of `userguide.md` and `reference.md` to establish the new taxonomy and remove all legacy cross-references.

### Fixed
- **Benchmark Robustness (DTLZ8/9)**:
    - Resolved critical $M=2$ crash in `DTLZ8` and improved input validation.
    - Implemented analytical Pareto Set sampling (`ps()`) for `DTLZ9` to support statistical metrics.
    - Added informative diagnostic messages for `DTLZ8` topological limitations.

## [0.5.0] - 2026-01-19

### Added
- **Topological Analysis (`mb.stats.topo_dist`)**: Implementation of a new multi-axial statistical engine to verify convergence equivalence. Supports multi-sample KS, Anderson-Darling, and Wasserstein (EMD).
- **Rich Result (`DistMatchResult`)**: Comprehensive reporting object for dimensional analysis, profiling exact axes where algorithms diverge.
- **Educational Examples**: Created `examples/example_10.py` and `.ipynb` demonstrating multimodality detection through decision-space matching.
- **ADR 0013**: Formalization of the "Ocean" centralized visual identity.

### Changed
- **Pedagogical Refinement**: Major rewrite of the `User Guide` (Sections 6-8) adopting a technical textbook narrative and the "Scale of Abstraction" framework for data selection.
- **Documentation Accuracy**: Exhaustive audit of selector equivalents (e.g., `exp.pop().objs`) and property documentation in the guide and technical reference.

### Fixed
- **Markdown Integrity**: Resolved multiple rendering failures in the User Guide due to unclosed code blocks in the Statistics and Persistence sections.

## [0.4.1] - 2026-01-18

### Fixed
- **DPF Mathematical Restoration**: Corrected a fundamental error in the Degenerate Pareto Front (DPF) benchmark engine. Chaotic weights are now **static and unsorted** (stored in `__init__`), restoring the characteristic "stepped" front geometry in DPF1-5.
- **Tabula Rasa v2 (Code Cleanup)**: Permanently removed the legacy code graveyard, including `problem_benchmark/`, `kernel_moea/`, and multiple orphan factory files (`problems.py`, `I_problems.py`, etc.).
- **Architecture Integrity**: Refactored `mops` and `moeas` module initializers to use explicit, modern imports, eliminating unsafe dynamic loading loops (`os.walk`).
- **Algorithm Reorganization**: Migrated essential `pymoo` kernels directly into `moeabench/moeas/` as internal helpers (`_*.py`), streamlining the internal execution layer.

## [0.4.0] - 2026-01-18

### Added
- **Ocean Palette**: Implemented a new custom categorical color palette for all visualizations. The 9-color sequence (Indigo → Emerald → Plum → Jade → Bordeaux → Deep Teal → Orange → Red → Yellow) provides a premium, high-contrast visual identity.
- **Centralized Style System**: Infrastructure for global theme management added in `moeabench/view/style.py`, ensuring consistent aesthetics between Matplotlib and Plotly backends.
- **Selective Persistence (Save/Load)**: Implemented a new, robust persistence system for experiments.
    - Added `mode` argument (`all`, `config`, `data`) to `exp.save()` and `exp.load()`.
    - ZIP-based archive format containing standardized CSVs (`result.csv`), metadata (`problem.txt`), and serialized trajectories (`Moeabench.joblib`).
    - Integrated with `joblib` for high-performance NumPy-aware serialization.

### Changed
- **Automatic Branding**: The new "Ocean" visual identity is now automatically applied upon importing `moeabench.view`.
- **Documentation Audit**: Completed a thorough audit of all guides (`userguide.md`, `reference.md`, `design.md`), renaming the benchmarks technical guide to `docs/mops.md` and standardizing all references to the namespaced API.
- **Reference Provenance**: Added formal DOI and arXiv links for DTLZ and DPF references across all documentation guides.

### Fixed
- **Notebook Robustness**: Fixed a critical literal newline encoding issue in `examples/example_08.ipynb` that caused syntax errors in certain cloud execution environments (Google Colab/GitHub).
- **Pickling Stability**: Resolved a critical `PicklingError` affecting DEAP-based algorithms. Implemented `__getstate__` in `BaseMoea` to automatically strip non-serializable attributes (like the `toolbox`) before saving, ensuring stability across standard and selective save modes.
- **Save/Load restoration**: Restored the broken persistence functionality, removing legacy dependencies on internal file modules and the defunct `CACHE` system.

## [0.3.0] - 2026-01-15

### Changed
- **Break The World (Alpha Policy)**: Refactored the core architecture to enforce strict namespaced API usage.
- **Tier Nomenclature Refactor**: Standardized all competitive analysis terminology on **"Tier"**.
    - Replaced `arena` with `tier` and `domplot` with `tierplot`.
    - Updated reporting to use **"Dominance Ratio"** and **"Displacement Depth"** as primary metrics.
    - **Tabula Rasa**: Removed all legacy aliases (`mb.arena`, `mb.domplot`) and backward compatibility notes ("formerly known as") across the entire codebase and documentation.
- **Advanced Tier Plot**: Improved `tierplot` to display **absolute population counts** on the y-axis, providing a dual view of dominance proportions and rank density.
- **Documentation Overhaul**: All documentation guides (`userguide.md`, `reference.md`, `design.md`, `mops.md`), scripts, and notebooks have been updated to exclusively use the new namespaced API and Tier nomenclature.

### Added
- **Metric Alias**: Added `hv` alias in `mb.metrics` (`mb.metrics.hv`) to streamline the most common metric call.

## [0.2.0] - 2026-01-15

### Added
- **Smart Hypervolume**: Implementation of automatic Monte Carlo approximation for high-dimensional problems ($M > 6$), with vectorized NumPy computation.
- **Rich Stats Results**: New structured output for statistical tests (`mb.stats`) featuring lazy evaluation of effect sizes (A12, structural EMD) and narrative reporting via `.report()`.
- **Mirror Parity Architecture**: Unified plotting functions (`spaceplot`, `timeplot`) with environment-aware `mode='auto'` (uses Plotly in notebooks and Matplotlib locally).
- **Environment Awareness**: Automated configuration for Google Colab and interactive backends.

### Changed
- **Standardized Examples**: Standardized all notebook examples with direct `pip install` commands and removed redundant `mb_path` imports.
- **Repository Migration**: Moved official repository to `https://github.com/monacofj/moeabench`.
- **Zen Cleanup**: Simplified all example scripts by removing redundant `mode='static'` manual overrides.

### Fixed
- **Robustness**: Implemented fallback guard mechanisms for metrics (IGD/GD) when analytical fronts are missing from custom MOPs.
- **Plotting Bug**: Fixed `TypeError` in `mb.timeplot`/`plot_matrix` when handling custom titles and restored missing mean calculation logic.
- **Packaging**: Corrected `pyproject.toml` to use automatic sub-package discovery, fixing `ModuleNotFoundError` in cloud environments.
- **Interactive Experience**: Improved Plotly hover tooltips to show exact coordinates and configured reliable renderers for Jupyter/Colab.

### Added
- **New Directory Structure**: `core/`, `metrics/`, `plotting/` packages established.
- **Performance**: Vectorized Non-Dominated Sort implementation (NumPy broadcasting) in `core/run.py`.
- **Type Hints**: Comprehensive Python typing added to all Core and Benchmark components.
- Static plotting support for `timeplot` and `spaceplot` via `mode='static'` argument.
- `verify_api.py` regression test to validate API functionality.
- New `example_01.py` demonstrating the updated API usage.
- **Statistical Analysis**: Created `mb.stats` module featuring **"Smart Stats"** API, allowing direct comparison of `Experiment` and `MetricMatrix` objects. Supported tests: **Mann-Whitney U**, **Vargha-Delaney A12**, and **Kolmogorov-Smirnov (KS)**.
- **Analytical Optimals**: Implemented `exp.optimal()`, `exp.optimal_front()`, and `exp.optimal_set()` for theoretical result sampling on standard MOPs.
- `example_06.py` demonstrating statistical comparison and Pareto testing.
- Comprehensive `docs/reference.md` (API) and `docs/userguide.md` (How-to) created.
- **Improved Metrics**: `MetricMatrix` now features `.gens()` and `.runs()` robust selectors.
- **System Module**: Added `mb.system` for environmental awareness (`version`, `check_dependencies`).

### Changed
- **Terminology**: Renamed `benchmarks` to **`mops`** and `BaseBenchmark` to **`BaseMop`** globally for technical accuracy and brevity.
- **Major API Refactoring**: Restructured `moeabench` to follow a new object-oriented design (e.g., `mb.experiment`, `mb.moeas`, `mb.mops`).
- **Clean Namespace**: Standardized filenames to `snake_case` and removed 20+ legacy interface files (`I_*.py`, `H_*.py`) and the `CACHE` system.
- **Dependency Hygiene**: Pruned unused packages (`ordered_set`, `deepdiff`, `PyGithub`) from `requirements.txt`.
- `example_01.py` updated to use the new `moeabench` API and `DTLZ2` benchmark.
- `README.md` Quick Start example updated to match the new API.

### Removed
- **Parallel Execution Support**: All support for parallel execution (`multiprocessing`, `concurrent.futures`) has been removed from the library core (`experiment.run`, `topo_gap`).
- **Rationale**: The overhead of Python's process-based parallelism (especially `spawn` mode required for stability) often exceeded the computational gains for typical MOEA runs. On standard hardware (e.g., 8GB RAM), the memory pressure from multiple worker processes proved unstable. Serial execution is now prioritized for robustness and simplicity.

### Fixed
- **CRITICAL**: Fixed `BaseMoeaWrapper` ignoring random seeds (`seed=...`), ensuring independent runs are now mathematically unique.
- **Plotting**: Fixed static 3D plots to use standard Matplotlib color cycle (`prop_cycle`), preventing identical colors for multiple runs.
- **API**: Restored missing metric shortcuts (`mb.hv`, `mb.igd`, `mb.gd`, `mb.gdplus`, `mb.igdplus`).
- Fixed plotting backends to correctly propagate the `mode` argument.
- Fixed typo "Vizualize" in `example_01.py` comments.
- **Fixed Parallel Reporting**: Resolved issue where workers failed to report progress due to missing local instantiation.

## [0.1.0] - 2025-01-10

### Added
- Initial import of project files from `fervat40`'s repository.

### Added
- **Automated Diagnostics**: New `moeabench.diagnostics` module for algorithmic pathology (Diversity Collapse detection, etc.).
