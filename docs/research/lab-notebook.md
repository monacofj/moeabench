# Computational laboratory notebook

Entries are dated summaries with links to source-bound research records.
Earlier investigations are indexed rather than retroactively described
as contemporaneous notes.

## 2026-11-26 to 2026-11-28 — Scalarized reference counterexamples

The historical M4 scalarized selected references contained rigorously
dominated decisions. Proof-gated alternatives and geometry-aware
selection were investigated; bounds for the then-proved subsets did not
establish complete-front coverage. See the historical experiments in
[rf.md](../rf.md) and [visual atlas](gt-visual-atlas.md).
These negative results concern the corresponding historical revisions.

## 2026-11-29 to 2026-12-01 — Constructive geometry and implicit verifier

The M4 characterization enabled a direct geometric generator on the
unit curve and two positive-radius surfaces. General-dimensional
constraint expansion, interval unions, implicit capacity, outer-angle
thresholds and the source-local derivative were developed. See
[research status](dtlz56-certification-status.md) for mathematical links.

## 2026-12-01 — Actual M5/M6 production reference audit

Question: can the implicit radial verifier certify every decision in
small actual production samples? Outcome: 31 of 32 globally PF;
no proved dominated rows; DTLZ5 M6 index 2 remains unresolved after
two refinements. See [experimental record](experiments/2026-12-01-dtlz56-production-audit.md)
and the permanent numerical summary linked there.

## 2026-12-01 — Derivative criterion integration

An independent expanded-polynomial oracle was added at
cae22293c23e71d451621d779d9cc178fd16ec0e. The verifier integrates
the local criterion at 2ea2dca6aa957824dd14b0587b1ef2d2169462cb.
The workflow exposes derivative diagnostics at
6f57b80fee0eb8ba6595c99fe8795729b7729e4f.
At the time of this entry, CI validation and the unresolved row's new
classification have not been established. A local exclusion does not
establish global membership.

## Evidence recovery backlog

Recover original numerical arrays, certificates and graphical evidence
before temporary artifact expiry. Cross-check recovered historical
summaries against source revisions. Preserve failed experiments and
their provenance. Reproduce publication figures from machine-readable
data, with explicit distinction between certified and empirical quantities.

## 2026-12-01 — Negative membership result for higher-dimensional production GT

At source e21e9531872376eb4c36697c6a129d6a0d834567, all seven CI workflows succeeded. The [production audit](https://github.com/monacofj/moeabench/actions/runs/46711319479), job 142871276374, classified 31 of 32 decisions as globally PF, one DTLZ5 M6 decision as dominated, and none as unverified. The previous audit had one unresolved row in the same configuration. The aggregate logs alone do not establish bitwise identity, row index, or the exact certificate basis; these require retrieval of the source-bound JSON. The current higher-M scalarized generator therefore fails membership acceptance. This is a negative scientific result, not an execution failure. See [follow-up record](experiments/2026-12-01-dtlz56-derivative-followup.md).

## 2026-12-01 — Constructive outer-angle interval survey

The [outer-bracket prototype](dtlz56-general-outer-brackets.md) was
introduced at 1aaf8a581321373b457c7741975d0cfc2164659a. The aim is
to construct exact-input Pareto subsets without approximate scalar
optimization. A bounded survey now compares 60 fixed-shape/radial
configurations. See [protocol](experiments/2026-12-01-dtlz56-outer-survey.md).
The experiment is planned and implemented; numerical results are pending.

## 2026-12-01 — Outer-angle survey results and exact counterexample

CI 46725957738, job 142923876044, completed 60 configurations: 30 bracketed, 30 proved empty. All conclusive trials were replayed. Leading-lower shapes become viable for DTLZ5 M6 and DTLZ6 M5/M6 at the tested tails, unlike M4. These are fixed-input results, not a full shape classification. See [archived CSV](data/2026-12-01-dtlz56-outer-survey.csv).

CI 46725263585, job 142921341105, identified the dominated DTLZ5 M6 row 2 and source-local derivative interval approximately [0.7646299250991906,0.7646299251031079]. The exact binary64 inputs and matrix digest are preserved in [counterexample log](data/2026-12-01-dtlz5-m6-counterexample.txt). Original rational certificate artifacts still require archival.

## 2026-12-01 — Symbolic active-polynomial degree obstruction

A necessary shape condition excludes every positive-radius inner pattern whose maximum active polynomial degree is at most one. The bound is independent of radial precision and follows from the source-local derivative theorem. See [proof](dtlz56-general-active-degree.md). Added an independent expanded-polynomial test; CI validation pending. No claim of sufficiency for higher degree.

## 2026-12-01 — Symbolic degree prefilter and archived counterexample replay

Integrated the necessary degree obstruction into the independent implicit classifier after radius and axis checks. Added a new source-bound test using the six archived binary64 coordinates of the dominated DTLZ5 M6 row, and cross-checked the low-degree exclusions against the rational derivative certificate. No existing regression or production reference changed. CI validation pending.

The survey viability chart is preserved as [SVG](figures/2026-12-01-dtlz56-outer-survey.svg), derived directly from the archived 60-row CSV. It describes only the tested configurations. A general reduction to one globally minimizing active polynomial has not been proved; the complete interval cover remains required.

## 2026-12-01 — Exact upper-prefix factorization

Derived a globally valid capacity factorization for consecutive outer upper angular endpoints, and a necessary-and-sufficient two-branch radial test for the continuous family with arbitrary innermost angle. See [proof](dtlz56-general-upper-prefix.md). Implemented a rational enclosure classifier and independent recurrence cross-checks. CI validation pending; no claim of completeness for other shapes.

## 2026-12-01 — Reusable constructive threshold

The upper-prefix factorization and prior archived counterexample tests passed in CI 46730538291 (unit job 142940357970; 2055 passed in the main suite). Derived the strict outer-coordinate threshold for the full upper-prefix family, independent of outer coordinate. See [proof](dtlz56-general-upper-threshold.md). Added interval implementation and 120 direct-classification comparisons. Validation of these new tests remains pending. Other angular families are not yet characterized.

## 2026-12-01 — General finite critical-radius theorem and shape survey

The reusable upper-prefix threshold tests passed in CI 46732168362 (2057 passed in the main suite). Extended the exact-real outer threshold to arbitrary inner shapes using finite lower-envelope intersection radii and concavity. See [theorem](dtlz56-general-critical-radii.md). Numerical root isolation of the general envelope is not yet implemented. A reflection-reduced survey of 78 ternary representatives across both problems and M=4,5,6 is now implemented in the existing adaptive workflow. It tests x1=0, K=1, tail=1, replays conclusive certificates and records unresolved outcomes. Results pending; these fixed representatives are not continuous strata.

## 2026-12-01 — Ternary survey results and reusable general outer scale

The survey evaluated 156 inputs (78 per problem; correcting the previous planned count), 53 globally PF and 103 dominated, no unverified. See [CSV](data/2026-12-01-dtlz56-ternary-survey.csv), CI 46734884161 job 142955926323. Added [general outer-scale verifier](dtlz56-general-outer-scale.md) with cached radius capacities and exact rational scale probes. New tests pending; no production repair or continuous coverage claim.

## 2026-12-01 — Certified constructive subset prototype

Implemented a bounded higher-dimensional candidate pool with reusable outer-scale proposals, exact binary64 membership certification and replay, explicit rejection counts, and deterministic distinct-image selection. See [experimental protocol](experiments/2026-12-01-dtlz56-constructive-pool.md). CI results pending. Production and ADRs unchanged; coverage remains unverified.

## 2026-12-01 — Held-out finite coverage experiment

Added a separate deterministic challenge set and raw Euclidean distance diagnostics for frozen constructive references. See [protocol](experiments/2026-12-01-dtlz56-held-out-coverage.md). Numerical distances are observations, not rigorous continuous coverage bounds; no acceptance threshold is selected. CI results pending.

## 2026-12-01 — Constructive pool results and continuous coverage bound

CI 46739064665, job 142970856803, produced 228 certified candidates across four configurations, no dominated or unresolved proposals, and passed independent objective alignment of eight selected rows per configuration. [CSV summary](data/2026-12-01-dtlz56-constructive-pool.csv) transcribes the log, not the raw artifacts. Developed a rigorous [continuous superset covering bound](dtlz56-general-continuous-superset.md) with rational objective boxes and bounded subdivision. New tests and quantitative covering experiments remain pending. The superset includes dominated regions; tightness is not established.

## 2026-12-01 — Continuous covering with uniform dominance pruning

Added [uniform cell exclusion](dtlz56-continuous-pruning.md) using exact unit-radius capacity on lower objective caps. Cells touching radius one are retained. Added bounded experiments at 0,32,128 splits on frozen constructive references and dedicated tests. CI results pending; neither tightness nor acceptance is established.

## 2026-12-01 — Held-out coverage results

CI 46740308639 job 142975330353 succeeded. Archived the four configurations in [CSV](data/2026-12-01-dtlz56-held-out-coverage.csv) and [analysis](experiments/2026-12-01-dtlz56-held-out-results.md). DTLZ6 M6 demonstrates a substantially larger held-out than within-pool maximum. Continuous bounds pending; no acceptance conclusion.

## 2026-12-01 — Controlled nested cardinality experiment

Implemented [8/16/32 comparison](experiments/2026-12-01-dtlz56-cardinality.md) on frozen candidate and challenge inputs, with nested selections, monotonicity checks and input/reference digests. CI results pending. No change to production or acceptance criteria.

## 2026-12-01 — Continuous bound and cardinality results

CI 46741303205 job 142978902554: 128-split upper bounds 0.5842089003, 0.7575425622, 1.1917160505, 1.6343744732 for DTLZ5 M5/M6 and DTLZ6 M5/M6 respectively; 34 and 22 DTLZ6 cells pruned. CI 46742879194: DTLZ6 M6 held-out maximum remains 0.7516101114 at 8, 16 and 32 points despite declining within-pool distances. Implemented [fixed-cardinality diversified pool experiment](experiments/2026-12-01-dtlz56-pool-resolution.md) to investigate this limitation. Results pending; production unchanged.

## 2026-12-01 — CI lifecycle cleanup

Consolidated automatic full unit/integration and pinned numerical-reference verification in the canonical unit-contract workflow. Specialist #65 retains its focused scientific checks and its full cross-environment replay on dispatch. Stability separation retains distinct contract checks; duplicate complete unit/smoke and pinned reference runs are manual. Issue 175 retains actual M4 global membership and all active higher-dimensional experiments automatically; historical M4 patch, union, offray and sidecar investigations remain available on dispatch. M4 covering optimality and completed outer/ternary surveys are manual. No test assertion, fixture, baseline, or research script deleted. ADR 0050 updated to reflect the trigger arrangement; contributor guidance now requires periodic CI review. Required branch-protection contexts have not been inspected; verify before merging. New CI validation pending.

## 2026-12-01 — Cross-framework scientific motivation

Added literature and framework reference strategies to gt.md (historical filename; now rf.md), plus a cross-framework comparison protocol and objective-array comparison utility. No claim of priority or completed external experiment. CI 46746365292 confirmed diversified pool improvement for DTLZ6 M6 (held-out maximum 0.751610 to 0.332397 at n=32); DTLZ6 M5 maximum slightly worsened. All six workflows succeeded.

## 2026-12-01 — Native pymoo comparison

Added actual installed pymoo PF comparison against the frozen enriched constructive selection at requested n=32, M5/M6 K1 for both problems. New challenge seed 17519 and budget 48, not used in prior tuning, with exact membership certificates and separate unit/positive-radius metrics. Raw objective and decision arrays, source hashes and versions archived by CI. Results pending; external objective-only membership not inferred.

## 2026-12-01 — Native pymoo results

CI 46749379741 job 143007937565 succeeded; all six workflows passed. Archived log-derived comparison CSV and reproducible SVG. DTLZ6 IGD1 improved about 69%; DTLZ5 M6 overall mean slightly worsened. Full artifact retention remains pending. Public higher-M sampler unchanged; production scale and cardinality need validation.

## 2026-12-01 — Scalable sufficient-condition construction

Implemented vectorized source-active unit-radius exclusion proposal sampler, with explicit exact-real proof scope and floating-point caveat. CI tests 32/128/2000 points and M5/6/10, K1/10 with rational audit subsets; all actual rows archived. No production change or all-row membership claim.

## 2026-12-01 — Fast proposal falsification and correction

CI 46756058608 job 143031779418 failed at DTLZ5 M5 K1 n32: 9 PF, 7 dominated of 16 audited, generation 0.016846039 s. Inspection identified a concrete implementation error: initialization filled the entire DTLZ5 decision matrix with 0.5, including the outer angle, although the threshold derivation requires x1=0 and unscaled inner caps. Explicitly reset x1=0 before evaluating caps and check last objective zero and inner squared norm U. Added a new regression test reproducing the audit selection for both problems. The mathematical sufficient condition is unchanged; CI must confirm whether this correction resolves all discrepancies. No production changes.

## 2026-12-01 — Scalable sufficient-condition results and coverage follow-up

CI 46761881934 job 143052340099 passed all eight configurations, with 128/128 audited rows globally PF and no unresolved or dominated rows. Generation of 2000 points took 0.523–0.565 s (excluding audit). [CSV](data/2026-12-01-dtlz56-fast-scaling.csv) transcribes logs. Added a matched 32-point comparison with the frozen external challenge, previous rational constructive reference and native pymoo; all 32 fast points per configuration are audited rather than sampled. This does not establish all-row membership for large references or continuous completeness. Production dispatch remains unchanged.

## 2026-12-01 — Matched fast comparison and targeted hybrid pilot

Archived all 12 comparison rows from CI 46763332837 (job 143057365441). All 128 fast rows certified. Added bounded scalarized refinement using independent steering and held-out seeds, fixed cardinality, unit anchors protected, exact membership gate and lexicographic worst/mean steering distance. No test-target tuning, no requirement that held-out improvements occur, no continuous-coverage claim. Production dispatch unchanged.

## 2026-12-01 — Hybrid research protocol and MaOP quality extension

Documented the targeted hybrid design, exact membership gate, steering/held-out distinction, fixed cardinality and scientific limitations in [the research protocol](dtlz56-hybrid-refinement.md). Added bounded M20/M40 K1 experiments at n128/2000 for both problems, with distinct-row counts, matrix storage, generation time, stratum-specific spacing and finite challenge coverage, and exact subset auditing. No continuous coverage or intrinsic density claim. CI results pending. No production API, ADR or existing regression tests changed.

## 2026-12-01 — Hybrid and MaOP results; CI budget consolidation

Run 46774233974, job 143095400254, source a315d4da2a8cb618964c3e808e6787f7bca0d630, logged all hybrid and MaOP results before cancellation. All 128 hybrid rows and 16 sampled MaOP rows certified; 47/48 scalar proposals accepted. All four held-out maximum and mean gaps improved; all eight MaOP configurations achieved unique requested cardinality. Log-derived CSVs preserve the metrics; raw artifact [15554984521](https://github.com/monacofj/moeabench/actions/runs/46774233974/artifacts/15554984521) uploaded successfully (90-day retention, ZIP SHA256 f5746c5eb39b81949a5c330748f981b841d33ba8efbac676bcbae4c78dd1cc1e). Continuous final step not completed. Separate manual MaOP replay job avoids repeating expensive M40 rational arithmetic on every PR update; prior continuous baseline remains manually reproducible. New automatic experiment compares equal-cardinality initial and hybrid references using rigorous continuous superset bounds with additional smaller-radius pruning. No acceptance threshold, public API, ADR or existing regression test changed.

## 2026-12-01 — Continuous coverage bounds and radial tightening

Archived eight continuous coverage results from CI 46790632828, job 143151872967, source d28399f. All six workflows passed. Added exact rational squared-norm/dot-product relaxation using fractional knapsack, retaining the minimum of the coordinate and radial bounds. See [derivation](dtlz56-radial-cover-tightening.md). Same split budget and reference configurations; new validation pending. No production API, ADR or existing regression test changed.

## 2026-12-01 — Negative radial tightening result and split scheduling

Run 46792594386, job 143158500333, source 0ad5e56: five workflows succeeded; the continuous experiment did not finish within its step budget. Three completed configurations reproduced the prior bounds exactly, at 118.176, 118.606 and 180.513 seconds versus 22.316, 22.917 and 31.101 seconds. The exact rational knapsack relaxation is retained as an opt-in research method, disabled in routine comparisons. New experiment prioritizes bisection by geometric sensitivity instead of raw parameter width: outer angular width scales with radius, inner width scales with g and preceding cosine products, radial width includes angular drift. Floating-point scores affect scheduling only, never a mathematical bound or exclusion. Compare against identical 64-split baseline; no acceptance claim. No ADR, public API or existing regression test changed.

## 2026-12-02 — Geometric splitting evidence and outward dyadic acceleration

Run 46798334020, job 143177964727, source 7903327, all six workflows succeeded. Seven of eight 64-split bounds improved relative to the width-based baseline; DTLZ6 M6 hybrid increased from 1.531337 to 1.538799. [CSV](data/2026-12-02-dtlz56-geometric-continuous.csv). Introduced cached exact trigonometric enclosures and directed 40-bit dyadic rounding of trigonometric endpoints and objective boxes. Floor lower and ceil upper endpoints preserve containment; rounding trades negligible additional enclosure width for bounded denominator sizes in distance and capacity calculations. No floating-point arithmetic enters the proof. Keep the best valid bound observed across iterations, including checkpoints at 64/128/256 splits, so one run is monotone in budget. New experiment uses the same references and 256 splits. Runtime and actual gains remain pending. No public API, ADR or regression test changes.

## 2026-12-02 — Dyadic acceleration results and continuous coverage brackets

Run 46876184531, job 143442847609, source 4853a96, all six workflows succeeded. Archived eight log-derived rows with 64/128/256 checkpoints in [CSV](data/2026-12-02-dtlz56-dyadic-continuous.csv). All 64-split bounds matched the prior geometric experiment at the reported precision. 256 splits took 3.17–4.50 seconds per reference; hybrid split throughput improved approximately 39–53 times versus prior 64-split runs. No claim of complete PF coverage. The next experiment extends to 1024 splits and adds a rigorous lower bound: for each independently re-certified held-out decision, interval separation gives a lower bound on distance to each exact reference image; minimize over references then maximize over targets. This encloses the continuous covering radius from below, while the superset algorithm encloses it from above. Unverified targets are excluded; record certified count and witness index, decision digest and bracket width. Bounds concern exact original objective images, not numerical evaluation error. No threshold or acceptance status changed. No ADR, public API or existing regression test changed.

## 2026-12-02 — Visual research archive

Committed three SVG figures derived from the archived CSVs: hybrid held-out coverage, MaOP generation and finite coverage, and dyadic performance/convergence. Embedded them in the corresponding research documents. Figures distinguish experimental finite coverage from continuous upper certificates. No numerical evidence or acceptance criteria changed.

## 2026-12-02 — Two-sided coverage evidence and necessary angular restriction

Both runs 46878908871 and 46879826897 completed all six workflows successfully and reproduced all reported bracket endpoints. [CSV](data/2026-12-02-dtlz56-continuous-brackets.csv) records run 46879826897 job 143455600506, source fc6c88f. The gap remains large and several upper bounds plateau; the hybrid DTLZ6 M5 upper bound is worse than the initial reference. [Figure](figures/2026-12-02-dtlz56-continuous-brackets.svg) shows the intervals rather than point estimates. Introduced an optional necessary outer-angle restriction for positive-radius root cells using the source-local degree obstruction d cos²(theta_1) t cot(t)>1, t=pi/(4r). Since t cot(t)<1 and d<=M-2, any positive-radius PF image requires cos²(theta_1)>1/(M-2). Outward rational cosine bisection bounds the admissible outer coordinate; the separate unit curve remains unrestricted. Added worst-cell parameter boxes to diagnose residual upper bounds. Same 1024-split budget and references. No acceptance threshold or production change. No ADR or existing regression test changed. New validation pending.

## 2026-12-02 — Angular restriction results and cell-wide local derivative exclusion

Run 46884147063, job 143470720121, source a749ce3: all six workflows passed. Archived restricted brackets and logged worst-cell boxes. Several worst cells reached widths near 1e-14, with virtually unchanged upper bounds: plain subdivision is no longer a sufficient strategy. Added a uniform source-local derivative upper bound for each cell, using upper squared objective caps, W(r) and dW/d(r²) upper enclosures. The latter is bounded by pi_upper*cos(pi/(4rh))_upper/(4 rl³ sin(pi/(4rh))_lower³). At each inner interval allow the active multiply branch whenever it contains 1 and the reset branch whenever it contains 0, taking the maximum over all possible branches. Because every exact active path is included and coefficients are nonnegative, the upper recurrence encloses the true maximum. If <=1 and rl>1, the source-local obstruction excludes the entire cell. Unit curve is never removed. The previous fixed-radius pruning is retained. Additionally audit binary64 midpoint proposals from eight residual cells and use only certified PF witnesses to improve the lower bound. Midpoint dominance is not a cell exclusion proof. These adaptive witnesses are separate from the frozen finite challenge; no held-out tuning or acceptance claim. New CI validation pending.

## 2026-12-02 — Residual dominated probes and adaptive cell witnesses

Run 46886714110, job 143479720117, source 04ba84b: all six workflows passed. All 64 midpoint proposals classified dominated, with no unresolved or PF points. Local derivative pruning tightened both M6 DTLZ5 bounds but did not resolve the other plateaus. [CSV](data/2026-12-02-dtlz56-local-brackets.csv). A dominated midpoint alone cannot exclude a whole cell. Added a bounded numerical search of 52 or fewer smaller radii, including dyadic near-source fractions up to 1-2^-40, ranked by approximate feasibility violation. The best four proposals are checked against the entire cell's exact lower squared caps using outward rational W bounds. Only a proven feasible radius strictly below the cell minimum radius permits exclusion. The numerical ranking never constitutes proof; failure to find a witness leaves the cell intact. The unit-radius case remains protected. Added logging of midpoint certificate bases to differentiate structural and radial exclusions. Same reference and subdivision budget; no claim of convergence, threshold satisfaction or production acceptance. CI pending.

## 2026-12-02 — Adaptive witness results and certified-reference repair

Run 46892277325, job 143499238694, source 666083a: all six workflows passed. All eight continuous upper bounds improved against local pruning alone. Five of 64 residual proposals were globally PF, all in DTLZ6 M6 initial. Its radius was bracketed at [1.1044264330994338, 1.1074963132850826], compared with [0.4351874217391014, 1.258326392620802]; bracket width fell by 99.6%. This demonstrates an actual gap in the n32 constructive reference, not a defect in membership. [CSV](data/2026-12-02-dtlz56-witness-brackets.csv). New fixed-cardinality repair pilot starts from the hybrid DTLZ6 M6 reference and considers certified residual witnesses as replacements. Protect unit rows, optimize lexicographic maximum/mean distance over historical reference images, witnesses and separate steering seed 17561. Re-certify every resulting row and independent objective alignment; evaluate a fresh challenge seed 17563 after selection and recompute continuous upper and lower bounds. The prior held-out challenge is no longer fresh evidence for this adaptive research sequence. Compare repaired upper against prior initial lower and hybrid upper; a smaller upper alone does not prove superiority over hybrid. No production promotion, ADR or existing regression test changes. Pending CI.

## 2026-12-02 — Repair pilot integration failure and correction

Run 46894629477, job 143507579411, source 8f0f8ce: five workflows passed. All eight witness bracket endpoints reproduced, but the repair pilot failed before selection because NumPy received an object-dtype matrix of exact rational steering decisions. Explicit binary64 conversion is now applied at the objective-evaluation boundary; rational source decisions remain available for certificates. Handle empty certified steering sets explicitly and check finite floating objective arrays. Include repair NPZ in CI artifacts. No experimental repair result is claimed. No ADR or existing regression test changed.

## 2026-12-02 — Repair pilot results and cardinality scaling protocol

Run 46899525509, job 143524964222, source bf46048: all six workflows succeeded. DTLZ6 M6 n32 repair accepted four replacements; every final row and objective alignment passed. The repaired continuous bracket is [0.4140929786954075, 0.9843144330661744], versus hybrid upper 0.984614270273596. Fresh seed 17563 maximum/mean: initial 0.5141782618223987/0.23134861268906096, hybrid 0.41409297892813574/0.17344806660184814, repaired 0.41409297892813574/0.18172297559706496. The 0.03% upper-bound reduction does not establish improved true radius over hybrid; fresh mean worsened 4.77%. Do not promote the repair. [CSV](data/2026-12-02-dtlz56-repair.csv). Next experiment compares n32 and n128 on all M5/M6 K1 configurations, same independent challenge seed 17571, complete row membership and objective alignment, continuous brackets at 1024 splits and stratum-specific nearest-neighbor spacing statistics. Cardinalities are independently generated, not nested; improvement is not assumed. Separate CI job avoids extending the serial historical audit. No threshold, ADR, existing regression test or production change. Results pending.

## 2026-12-02 — Full row certification and cardinality scaling

Run 46904080697, job 143541332944, source 01724c0: all six workflows passed. All 640 reference rows passed global membership and independent objective alignment. All four configurations improved finite maximum/mean and positive-stratum mean nearest spacing at n128; positive-spacing CV worsened for DTLZ5 M6 and DTLZ6 M6. DTLZ6 M6 continuous upper at n128 (0.9837991914246231) is below n32 lower (1.1044264330994338), proving at least 10.9% improvement in true radius. Other configurations have overlapping intervals. [CSV](data/2026-12-02-dtlz56-continuous-cardinality.csv). Next: independent dimensional stress pilot M10/M20/M40 with n128, K1, complete membership and alignment, fixed challenge budget and stratum spacing. Continuous upper experiment only M10, 256 splits; no implication of continuous completeness for M20/M40. Separate jobs and bounded budget. No acceptance thresholds, ADR or regression tests changed. Pending CI.

## 2026-12-02 — Dimensional audit and bounded exact arithmetic

Run 46907465364, source 421c762: all five other workflows and the original/cardinality jobs succeeded; M10 and M20 completed (512/512 PF, independent alignment passed). Both M40 jobs cancelled after about 25 minutes, without partial artifacts. [CSV](data/2026-12-02-dtlz56-dimensional-full.csv) and [figure](figures/2026-12-02-dtlz56-dimensional-full.svg). M10 upper bounds 0.675903 and 2.245203 remain loose; M20 continuous coverage unverified. Apply optional 64-bit outward dyadic image enclosures and W rounding to implicit membership (default exact path unchanged); all operations enclose the original decision image and recurrence endpoints. Unverified accelerated rows fall back to the original proof; preserve both records. Save exact-source digest and certificates every 16 rows, with progress logs, before final full-audit assertion. No acceptance threshold, ADR or existing regression changes. CI validation pending.

## 2026-12-02 — Research replay consolidation

The historical constructive pool, finite challenge, nested cardinality, diversification, external comparison, fast proposal pilot, hybrid pilot and n32 continuous repair experiments now run on manual dispatch as one dependent chain. Completed n32/n128 cardinality study also becomes manual replay. Their scripts, existing test assertions, artifacts and documented results remain unchanged. Automatic original production sample, mathematical/unit/regression and current dimensional audits remain active. The current dimensional job revalidates all M10/M20/M40 rows with the new enclosure; no certification prerequisite is removed. Actual runner savings not yet measured.

## 2026-12-02 — Missing workflow execution and audit ordering

Commit 4ff11c7 returned only four successful PR workflow runs in the Actions API (unit, stability, M4 sampler and adaptive scalar); the final selected/dimensional and #65 workflows were absent, not pending or passed. Push/dispatch queries also returned no runs. Cause not established. Re-trigger through this source update. The dimensional audit now persists reference membership before the independent challenge and uses optional outward dyadic bounds for challenge classification as well, so a slow challenge cannot prevent partial reference certificates. The historical manual replay job now receives a larger overall timeout (120 minutes) because it contains the consolidated experimental chain; automatic budget remains 20 minutes. No change to acceptance criteria or existing tests. Validation pending.

## 2026-12-02 — Complete dimensional membership and scalable coverage pilot

Run [46929979199](https://github.com/monacofj/moeabench/actions/runs/46929979199), source 1e5ccad: all seven automatic jobs in the selected-source workflow passed. All 768 reference rows across M10/M20/M40 passed membership and independent objective alignment, including both previously cancelled M40 cases. Total elapsed workflow duration 139 s versus 1525 s for the previous cancelled run (90.9% lower wall time, not aggregate runner minutes; changes combine arithmetic acceleration and historical replay consolidation). The commit-based API query was incomplete, but the exact run ID recovered all job logs. [CSV](data/2026-12-02-dtlz56-dimensional-certified.csv) and [figure](figures/2026-12-02-dtlz56-dimensional-certified.svg). Coverage at M10 remains loose; no continuous bounds yet for M20/M40. The next pilot computes continuous upper/lower bounds at all six dimensions with 256 splits. Optional exact integer distance calculation uses a common dyadic grid and the nonnegative dot-product norm identity. Each reference and target enclosure remains outward-rounded; integer distance bounds and radial bounds are independently valid, so their minimum is valid. Lower bounds use dyadic source enclosures and replayed membership, never approximate classifications. Default paths remain unchanged. No acceptance threshold, production API, ADR or existing regression change. New CI pending.

### 2026-12-02 — Local replay of dimensional continuous bounds at 97e8f7f

All six configurations completed the dimensional entry point with 128 verified decisions,
independent objective alignment, K=1 and 256 subdivisions. Exact radius endpoints,
64/128-split upper checkpoints, source digests, upper-bound timings and numbers of replayed
lower witnesses are in the [local CSV](data/2026-12-02-dtlz56-local-cover.csv).
Each segment in the [figure](figures/2026-12-02-dtlz56-local-cover.svg) brackets the
unknown continuous covering radius. The gap is substantial in all six cases.
A certified lower target witnesses a hole of at least the reported size. The upper
endpoint bounds the distance of every point in the retained superset. No acceptance
threshold or generalization to different M, K or n follows from these intervals.

For each reference, interval endpoint differences bound the coordinate distances.
The independent radial bound uses nonnegative coordinates: replacing both squared
norms by upper bounds and each product in the subtracted dot product by a lower bound
preserves an upper bound. Taking the smaller of these two upper bounds is valid.
Scaling by a common power of two preserves differences and products exactly. Directed
rounding precedes conversion to integers; the grid routine rejects nonintegral endpoints.

Reproduce with Python 3.12, NumPy 2.5.5 and SciPy 1.18.1 at source 97e8f7f:
run `python -m scripts.audit.dtlz56_dimensional_full --problem NAME --m M` for
DTLZ5 and DTLZ6 at M=10,20,40. Then run
`python -m scripts.audit.plot_dimensional_cover_replay --reports DIRECTORY`.
The six local processes ran concurrently with OPENBLAS_NUM_THREADS=1.
Upper-bound timings exclude witness replay. These are local research measurements.

The separate [membership timing figure](figures/2026-12-02-dtlz56-dimensional-membership-time.svg)
uses the archived chunk-time sums from CI run
[46929979199](https://github.com/monacofj/moeabench/actions/runs/46929979199)
at 1e5ccad. Rebuild it with `python -m scripts.audit.plot_dimensional_membership_time`.


## 2026-12-02 — CI recovery and independent dimensional replay

All six PR workflows for source `8fd067cda19262a1e387b90faeceb688fdf9c1cc` completed successfully after the missing-run interval. The [selected-source run 46935750246](https://github.com/monacofj/moeabench/actions/runs/46935750246) independently reproduced the local continuous radius endpoints (at the reported binary64 precision) for all six configurations in the [local CSV](data/2026-12-02-dtlz56-local-cover.csv) and [figure](figures/2026-12-02-dtlz56-local-cover.svg). Each reference has 128 distinct images, all globally PF, zero dominated/unverified and independent objective alignment passed. No fallback was required in the 48 membership chunks.

| Problem | M | CI job | Lower | Upper | Upper-bound seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| DTLZ5 | 10 | 143656854522 | 0.052509988425299525 | 0.6759031782858074 | 5.305484110 |
| DTLZ5 | 20 | 143656854331 | 0.07109879539348185 | 1.0582123431377113 | 6.064993757 |
| DTLZ5 | 40 | 143656854248 | 0.03501181909814477 | 1.1606598761864007 | 15.160421653 |
| DTLZ6 | 10 | 143656854433 | 0.4265071128029376 | 1.8942897655069828 | 11.712437895 |
| DTLZ6 | 20 | 143656854528 | 0.26000182516872883 | 2.1899435210507363 | 35.124674342 |
| DTLZ6 | 40 | 143656854373 | 0.48681278247386217 | 2.208990015788004 | 18.772020730 |

These decimal values transcribe CI logs; exact local endpoints are in the CSV. Exact equality of archived decision digests across environments has not been checked in this review. The actual production audit (job 143656853928) again found 31/32 globally PF and one dominated DTLZ5 M6 row (index 2, source-local derivative interval [0.7646299250991906, 0.7646299251031079], source decision matrix SHA256 aaecc3c2e35ed8fbd2054b980b617766bd5450c8d8e9631136ae2d302840b334). The experimental reference is not the production sampler. Unit/integration and reference numerical checks passed in run 46935750153. Historical manual-only steps were skipped, not newly validated. Continuous coverage remains loose and no acceptance threshold or production promotion follows. No ADR or regression change.


## 2026-12-02 — Spherical endpoint recurrence for continuous upper bounds

The recovered baseline at c59b78f passed all six PR workflows. The new opt-in spherical dot bound at 641b1a3 uses the original spherical factorization of the objectives. For nonnegative A and B, A cos(t)+B sin(t) is concave on [0,pi/2], so its minimum on a closed angular interval is at an endpoint. Start with the lower first reference coordinate, then recursively combine the suffix lower bound with the next lower reference coordinate, proceeding from the innermost to the outermost angle. Nonnegative sine and cosine preserve the induction. Lower rational trig endpoint enclosures and integer floor division round the recurrence downward on a common dyadic grid. Multiplication by the minimum target radius preserves the lower dot bound. The independent radius identity then yields a valid squared distance upper bound; take its minimum with the previous coordinate and radial bounds for each reference. The interval product domain may include impossible angle combinations, which only weakens the lower dot bound. This changes neither the PF superset nor membership criteria.

The dimensional experiment at d7a6e4b enables the new option for the same six n128, K1 configurations and 256 splits. Compare against the archived 46935750246 baseline, retaining exact endpoints, runtime, source digests and witness counts. A tighter per-cell bound does not guarantee a tighter final bound at a fixed adaptive split budget because cell scheduling may change. No performance improvement, production promotion, ADR or existing regression test change is claimed; new CI evidence pending.

## 2026-12-02 — Spherical endpoint CI results

The [run 46987220669](https://github.com/monacofj/moeabench/actions/runs/46987220669) at f68e2ba reproduced all 768 globally PF classifications and unchanged lower endpoints. At 256 splits all six spherical upper endpoints improved by 3.6–14.6%; M40 runtime increased substantially. See [log-derived CSV](data/2026-12-02-dtlz56-spherical-cover.csv) and [comparative figure](figures/2026-12-02-dtlz56-spherical-cover.svg). These are improvements in the bound, not in the reference distribution. Exact cross-run digest equality has not been checked. The next research objective is to improve the cost of the endpoint recurrence and quantify coverage convergence; no production or acceptance change follows.

## 2026-12-02 — Exact pruning of non-improving spherical evaluations

All six workflows at a70519d completed successfully. At 61a983b the spherical endpoint recurrence replaces a generator-based minimum by the equivalent direct integer minimum. For each reference, first incorporate its existing coordinate and radial upper bounds into the incumbent B. Write the spherical bound in grid-squared units as S = Rmax^2 + Pmax^2 - 2 Dlo, with the norm terms scaled appropriately. Dlo is a certified lower dot estimate, and the sum Dhi of products of nonnegative upper coordinate endpoints is an upper estimate of every actual dot product. Therefore Rmax^2 + Pmax^2 - 2 Dhi <= S. If this floor is >= B, evaluating S cannot reduce B and may be skipped exactly. Otherwise evaluate the unchanged directed endpoint recurrence. This preserves the numerical minimum over references for each cell, including ties, and does not change pruning or subdivision policy. The same six dimensional experiments provide a replay at 256 splits; compare all endpoints and timing against f68e2ba. Timing improvement is not assumed: the additional upper-dot calculation can cost more than the skipped recurrence. No production, ADR or existing regression test change. CI validation pending.

## 2026-12-02 — Pruning replay and convergence extension

All six workflows at 08e3088 passed. The [dimensional run 46997067081](https://github.com/monacofj/moeabench/actions/runs/46997067081) reproduced all reported lower and upper endpoints and 768 PF classifications. Runtime changes were mixed, from -37.2% to +51.1%; separate CI runners do not establish a controlled speedup. [CSV](data/2026-12-02-dtlz56-spherical-pruning.csv) and [figure](figures/2026-12-02-dtlz56-spherical-pruning.svg). Exact rational endpoint and source digest equality have not been independently compared in this replay. Retain the mathematically equivalent pruning for now. At 5acab33 the dimensional pilot increases the split budget from 256 to 1024, adding checkpoints at 512 and 1024, with the same reference generator, challenge and proof settings. Best-so-far upper bounds must be nonincreasing within one run; convergence or a useful final gap is not assumed. New CI pending. No ADR, production or existing regression test change.

## 2026-12-02 — Dimensional convergence and residual-cell diagnostics

All six workflows at 5a15833 passed. [Run 47010273266](https://github.com/monacofj/moeabench/actions/runs/47010273266) reproduced 768 certified reference decisions and unchanged reported lower endpoints. The 1024-split-budget upper bounds improved by 8–30% for M10/M20, but only 0.0032% and 0.223% for M40 DTLZ5/6. [CSV](data/2026-12-02-dtlz56-dimensional-convergence.csv) and [figure](figures/2026-12-02-dtlz56-dimensional-convergence.svg) compare log-derived final values. The actual performed subdivision counts were not emitted in those logs, so these are budget comparisons rather than proof of completed 1024 subdivisions. M40 starts with 1407 overlapping roots (one unit curve and 2 times binomial(38,2) positive strata), making root overlap and subdivision starvation plausible, not yet established causes. At a9c674b and 5b70bd9 the audit now logs actual split count, stopping reason, remaining/pruned cells, exact checkpoints and eight residual parameter boxes; the proof and budget are unchanged. Use these data before selecting a new mathematical pruning or scheduling strategy. No ADR, production or existing regression test changes. CI pending.

## 2026-12-02 — Confirmed subdivision starvation and grouped-root pilot

All six workflows at cbcd0cf passed. [Run 47012206687](https://github.com/monacofj/moeabench/actions/runs/47012206687) confirms exactly 1024 performed subdivisions and budget termination in every configuration. At M40 both problems start with 1407 roots and finish with 2431 cells, zero exclusions; worst residual boxes include the entire radius interval, and at least two fixed inner endpoints with all other inner coordinates free. This supports root-count starvation but does not isolate overlap as the sole cause. [Exact checkpoint CSV](data/2026-12-02-dtlz56-exact-convergence.csv) and [convergence figure](figures/2026-12-02-dtlz56-exact-convergence.svg) preserve the results. New optional grouped-root relaxation at c225436 replaces, for each fixed outer-inner endpoint i=1 (zero-based position i), the union over later fixed endpoint choices with its containing box, retaining that endpoint and freeing the later coordinates. Every original root lies inside a grouped root, so the continuous PF superset property is preserved; extra non-PF images may weaken the bound. The unit curve is retained unchanged. Root counts become M-2 (8,18,38), rather than 57,307,1407. Compare at the same 1024-split budget at 3a2f70b. Improvement is not assumed; this is not an exact PF decomposition. No ADR, production or existing regression test change. New CI pending.

## 2026-12-02 — Grouped-root results and bounded witness pilot

All six workflows at 0f11ba7 passed. [Run 47015190960](https://github.com/monacofj/moeabench/actions/runs/47015190960) shows tighter upper bounds in all six configurations, including DTLZ5 M40 (1.0419245637 to 0.4922725246) and DTLZ6 M40 (1.9219252504 to 1.4955131519). All 768 reference decisions again classified globally PF. DTLZ5 M40 took 1199.49 seconds for the upper bound, so computational cost remains a concern. [CSV](data/2026-12-02-dtlz56-grouped-roots.csv) and [figure](figures/2026-12-02-dtlz56-grouped-roots.svg) preserve log-derived results. At 179994a the grouped-box relaxation is tightened by excluding positive-radius boxes in which no ordered upper endpoint followed by an endpoint is possible, using the same necessary pattern as the original root decomposition. The unit-radius curve and boxes touching radius one are protected. The optional dyadic witness path replaces the expensive exact rational W evaluation for the two fixed-radius proposals with the existing conservative directed dyadic feasibility check; a failed check does not exclude a cell. Both changes are experimental and enabled in bea4129 at the same 1024-split budget. Log separate endpoint exclusions. Neither runtime improvement nor identical endpoints is assumed. No production, ADR or existing regression test changes. CI pending.

## 2026-12-03 — Archived matrix comparison

All seven workflows at 35485ed passed. [Run 47107678162](https://github.com/monacofj/moeabench/actions/runs/47107678162) compared the actual archived DTLZ6 M20/M40 matrices from the 4096-split and witness-extension experiments. Decisions differ in 14 and 9 elements respectively (max 2 ULP, absolute 1.1102230246251565e-16); objectives differ in 48 and 88 elements (max 5 and 8 ULP). All nearest indices correspond, and the observed bidirectional objective-space nearest maximum is at most 4.2307484795238866e-16. [CSV](data/2026-12-03-dtlz56-archived-reproducibility.csv) and [figure](figures/2026-12-03-dtlz56-archived-reproducibility.svg) preserve the measurements. These results establish close numerical agreement for the compared samples, not bitwise identity or general cross-platform acceptance. The originating floating-point operation is not isolated. No ADR, production or existing regression test change. The public higher-M generator defect and the continuous coverage gap remain open.
