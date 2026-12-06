# Radial-geometry tightening of continuous DTLZ5/6 covering bounds

2026-12-01. The coordinate box bound ignores correlations among objective
coordinates. For original DTLZ5/6, a target y at radius r satisfies
||y||²=r². A reference p has an independently enclosed exact radius R.
For a target cell with r in [l,h] and nonnegative objective intervals
[a_i,b_i], and reference lower coordinate bounds c_i, use

    ||y-p||² <= h² + R_upper² - 2 sum(c_i y_i).

Write y_i=a_i+z_i. Since y_i²-a_i² <= (a_i+b_i) z_i,
the variables v_i=(a_i+b_i)z_i obey
0<=v_i<=b_i²-a_i² and sum(v_i)>=max(0,l²-sum(a_i²)).
Consequently the dot product is bounded below by sum(a_i c_i)
plus the minimum of sum(c_i v_i/(a_i+b_i)) over those linear constraints.
Nonnegative costs make this a fractional knapsack problem, solved by
ascending cost and exhausting capacity until the residual is met.
Fixed coordinates require no allocation. The exact rational relaxation
is valid even when its minimizer is not a feasible spherical image.

Take the minimum of this radial bound and the independent coordinate
box bound for each reference, then the minimum over references.
For each fixed cell this cannot worsen the old bound. Adaptive splitting
may choose different cells, so a finite-budget run is not guaranteed
to improve the final result. No claim of tightness or acceptance.

The experiment uses the same four M5/M6 K1 n32 initial/hybrid pairs
and 64 splits. Prior results are archived in
[data](data/2026-12-01-dtlz56-hybrid-continuous.csv) from run 46790632828,
job 143151872967, source d28399f3e76b7647e861b1d1008c540b23984145.
All six workflows succeeded. The prior bounds remain valid but loose;
the DTLZ6 M5 hybrid bound increased despite better finite-target coverage.

The change is research-only. It neither changes the production sampler
nor constitutes a complete coverage certificate at a chosen tolerance.

## 2026-12-01 — Negative radial tightening result and split scheduling

Run 46792594386, job 143158500333, source 0ad5e56: five workflows succeeded; the continuous experiment did not finish within its step budget. Three completed configurations reproduced the prior bounds exactly, at 118.176, 118.606 and 180.513 seconds versus 22.316, 22.917 and 31.101 seconds. The exact rational knapsack relaxation is retained as an opt-in research method, disabled in routine comparisons. New experiment prioritizes bisection by geometric sensitivity instead of raw parameter width: outer angular width scales with radius, inner width scales with g and preceding cosine products, radial width includes angular drift. Floating-point scores affect scheduling only, never a mathematical bound or exclusion. Compare against identical 64-split baseline; no acceptance claim. No ADR, public API or existing regression test changed.

## 2026-12-02 — Geometric splitting evidence and outward dyadic acceleration

Run 46798334020, job 143177964727, source 7903327, all six workflows succeeded. Seven of eight 64-split bounds improved relative to the width-based baseline; DTLZ6 M6 hybrid increased from 1.531337 to 1.538799. [CSV](data/2026-12-02-dtlz56-geometric-continuous.csv). Introduced cached exact trigonometric enclosures and directed 40-bit dyadic rounding of trigonometric endpoints and objective boxes. Floor lower and ceil upper endpoints preserve containment; rounding trades negligible additional enclosure width for bounded denominator sizes in distance and capacity calculations. No floating-point arithmetic enters the proof. Keep the best valid bound observed across iterations, including checkpoints at 64/128/256 splits, so one run is monotone in budget. New experiment uses the same references and 256 splits. Runtime and actual gains remain pending. No public API, ADR or regression test changes.

## 2026-12-02 — Dyadic acceleration results and continuous coverage brackets

Run 46876184531, job 143442847609, source 4853a96, all six workflows succeeded. Archived eight log-derived rows with 64/128/256 checkpoints in [CSV](data/2026-12-02-dtlz56-dyadic-continuous.csv). All 64-split bounds matched the prior geometric experiment at the reported precision. 256 splits took 3.17–4.50 seconds per reference; hybrid split throughput improved approximately 39–53 times versus prior 64-split runs. No claim of complete PF coverage. The next experiment extends to 1024 splits and adds a rigorous lower bound: for each independently re-certified held-out decision, interval separation gives a lower bound on distance to each exact reference image; minimize over references then maximize over targets. This encloses the continuous covering radius from below, while the superset algorithm encloses it from above. Unverified targets are excluded; record certified count and witness index, decision digest and bracket width. Bounds concern exact original objective images, not numerical evaluation error. No threshold or acceptance status changed. No ADR, public API or existing regression test changed.

## Visual evidence

![Dyadic performance and convergence](figures/2026-12-02-dtlz56-dyadic-performance.svg)

The left panel compares different split budgets (64 versus 256); the right panel shows certified upper bounds, not the true covering radius. Source: archived geometric and dyadic CSVs.

## 2026-12-02 — Two-sided coverage evidence and necessary angular restriction

Both runs 46878908871 and 46879826897 completed all six workflows successfully and reproduced all reported bracket endpoints. [CSV](data/2026-12-02-dtlz56-continuous-brackets.csv) records run 46879826897 job 143455600506, source fc6c88f. The gap remains large and several upper bounds plateau; the hybrid DTLZ6 M5 upper bound is worse than the initial reference. [Figure](figures/2026-12-02-dtlz56-continuous-brackets.svg) shows the intervals rather than point estimates. Introduced an optional necessary outer-angle restriction for positive-radius root cells using the source-local degree obstruction d cos²(theta_1) t cot(t)>1, t=pi/(4r). Since t cot(t)<1 and d<=M-2, any positive-radius PF image requires cos²(theta_1)>1/(M-2). Outward rational cosine bisection bounds the admissible outer coordinate; the separate unit curve remains unrestricted. Added worst-cell parameter boxes to diagnose residual upper bounds. Same 1024-split budget and references. No acceptance threshold or production change. No ADR or existing regression test changed. New validation pending.

![Certified coverage intervals](figures/2026-12-02-dtlz56-continuous-brackets.svg)

## 2026-12-02 — Angular restriction results and cell-wide local derivative exclusion

Run 46884147063, job 143470720121, source a749ce3: all six workflows passed. Archived restricted brackets and logged worst-cell boxes. Several worst cells reached widths near 1e-14, with virtually unchanged upper bounds: plain subdivision is no longer a sufficient strategy. Added a uniform source-local derivative upper bound for each cell, using upper squared objective caps, W(r) and dW/d(r²) upper enclosures. The latter is bounded by pi_upper*cos(pi/(4rh))_upper/(4 rl³ sin(pi/(4rh))_lower³). At each inner interval allow the active multiply branch whenever it contains 1 and the reset branch whenever it contains 0, taking the maximum over all possible branches. Because every exact active path is included and coefficients are nonnegative, the upper recurrence encloses the true maximum. If <=1 and rl>1, the source-local obstruction excludes the entire cell. Unit curve is never removed. The previous fixed-radius pruning is retained. Additionally audit binary64 midpoint proposals from eight residual cells and use only certified PF witnesses to improve the lower bound. Midpoint dominance is not a cell exclusion proof. These adaptive witnesses are separate from the frozen finite challenge; no held-out tuning or acceptance claim. New CI validation pending.

## 2026-12-02 — Residual dominated probes and adaptive cell witnesses

Run 46886714110, job 143479720117, source 04ba84b: all six workflows passed. All 64 midpoint proposals classified dominated, with no unresolved or PF points. Local derivative pruning tightened both M6 DTLZ5 bounds but did not resolve the other plateaus. [CSV](data/2026-12-02-dtlz56-local-brackets.csv). A dominated midpoint alone cannot exclude a whole cell. Added a bounded numerical search of 52 or fewer smaller radii, including dyadic near-source fractions up to 1-2^-40, ranked by approximate feasibility violation. The best four proposals are checked against the entire cell's exact lower squared caps using outward rational W bounds. Only a proven feasible radius strictly below the cell minimum radius permits exclusion. The numerical ranking never constitutes proof; failure to find a witness leaves the cell intact. The unit-radius case remains protected. Added logging of midpoint certificate bases to differentiate structural and radial exclusions. Same reference and subdivision budget; no claim of convergence, threshold satisfaction or production acceptance. CI pending.

![Residual midpoint audit](figures/2026-12-02-dtlz56-residual-audit.svg)

## 2026-12-02 — Adaptive witness results and certified-reference repair

Run 46892277325, job 143499238694, source 666083a: all six workflows passed. All eight continuous upper bounds improved against local pruning alone. Five of 64 residual proposals were globally PF, all in DTLZ6 M6 initial. Its radius was bracketed at [1.1044264330994338, 1.1074963132850826], compared with [0.4351874217391014, 1.258326392620802]; bracket width fell by 99.6%. This demonstrates an actual gap in the n32 constructive reference, not a defect in membership. [CSV](data/2026-12-02-dtlz56-witness-brackets.csv). New fixed-cardinality repair pilot starts from the hybrid DTLZ6 M6 reference and considers certified residual witnesses as replacements. Protect unit rows, optimize lexicographic maximum/mean distance over historical reference images, witnesses and separate steering seed 17561. Re-certify every resulting row and independent objective alignment; evaluate a fresh challenge seed 17563 after selection and recompute continuous upper and lower bounds. The prior held-out challenge is no longer fresh evidence for this adaptive research sequence. Compare repaired upper against prior initial lower and hybrid upper; a smaller upper alone does not prove superiority over hybrid. No production promotion, ADR or existing regression test changes. Pending CI.

![Certified gap in DTLZ6 M6](figures/2026-12-02-dtlz56-certified-gap.svg)

## 2026-12-02 — Repair pilot results and cardinality scaling protocol

Run 46899525509, job 143524964222, source bf46048: all six workflows succeeded. DTLZ6 M6 n32 repair accepted four replacements; every final row and objective alignment passed. The repaired continuous bracket is [0.4140929786954075, 0.9843144330661744], versus hybrid upper 0.984614270273596. Fresh seed 17563 maximum/mean: initial 0.5141782618223987/0.23134861268906096, hybrid 0.41409297892813574/0.17344806660184814, repaired 0.41409297892813574/0.18172297559706496. The 0.03% upper-bound reduction does not establish improved true radius over hybrid; fresh mean worsened 4.77%. Do not promote the repair. [CSV](data/2026-12-02-dtlz56-repair.csv). Next experiment compares n32 and n128 on all M5/M6 K1 configurations, same independent challenge seed 17571, complete row membership and objective alignment, continuous brackets at 1024 splits and stratum-specific nearest-neighbor spacing statistics. Cardinalities are independently generated, not nested; improvement is not assumed. Separate CI job avoids extending the serial historical audit. No threshold, ADR, existing regression test or production change. Results pending.

![Repair comparison](figures/2026-12-02-dtlz56-repair.svg)

## 2026-12-02 — Full row certification and cardinality scaling

Run 46904080697, job 143541332944, source 01724c0: all six workflows passed. All 640 reference rows passed global membership and independent objective alignment. All four configurations improved finite maximum/mean and positive-stratum mean nearest spacing at n128; positive-spacing CV worsened for DTLZ5 M6 and DTLZ6 M6. DTLZ6 M6 continuous upper at n128 (0.9837991914246231) is below n32 lower (1.1044264330994338), proving at least 10.9% improvement in true radius. Other configurations have overlapping intervals. [CSV](data/2026-12-02-dtlz56-continuous-cardinality.csv). Next: independent dimensional stress pilot M10/M20/M40 with n128, K1, complete membership and alignment, fixed challenge budget and stratum spacing. Continuous upper experiment only M10, 256 splits; no implication of continuous completeness for M20/M40. Separate jobs and bounded budget. No acceptance thresholds, ADR or regression tests changed. Pending CI.

![Cardinality scaling](figures/2026-12-02-dtlz56-continuous-cardinality.svg)

## 2026-12-02 — Dimensional audit and bounded exact arithmetic

Run 46907465364, source 421c762: all five other workflows and the original/cardinality jobs succeeded; M10 and M20 completed (512/512 PF, independent alignment passed). Both M40 jobs cancelled after about 25 minutes, without partial artifacts. [CSV](data/2026-12-02-dtlz56-dimensional-full.csv) and [figure](figures/2026-12-02-dtlz56-dimensional-full.svg). M10 upper bounds 0.675903 and 2.245203 remain loose; M20 continuous coverage unverified. Apply optional 64-bit outward dyadic image enclosures and W rounding to implicit membership (default exact path unchanged); all operations enclose the original decision image and recurrence endpoints. Unverified accelerated rows fall back to the original proof; preserve both records. Save exact-source digest and certificates every 16 rows, with progress logs, before final full-audit assertion. No acceptance threshold, ADR or existing regression changes. CI validation pending.

![Dimensional audit](figures/2026-12-02-dtlz56-dimensional-full.svg)

## 2026-12-02 — Complete dimensional membership and scalable coverage pilot

Run [46929979199](https://github.com/monacofj/moeabench/actions/runs/46929979199), source 1e5ccad: all seven automatic jobs in the selected-source workflow passed. All 768 reference rows across M10/M20/M40 passed membership and independent objective alignment, including both previously cancelled M40 cases. Total elapsed workflow duration 139 s versus 1525 s for the previous cancelled run (90.9% lower wall time, not aggregate runner minutes; changes combine arithmetic acceleration and historical replay consolidation). The commit-based API query was incomplete, but the exact run ID recovered all job logs. [CSV](data/2026-12-02-dtlz56-dimensional-certified.csv) and [figure](figures/2026-12-02-dtlz56-dimensional-certified.svg). Coverage at M10 remains loose; no continuous bounds yet for M20/M40. The next pilot computes continuous upper/lower bounds at all six dimensions with 256 splits. Optional exact integer distance calculation uses a common dyadic grid and the nonnegative dot-product norm identity. Each reference and target enclosure remains outward-rounded; integer distance bounds and radial bounds are independently valid, so their minimum is valid. Lower bounds use dyadic source enclosures and replayed membership, never approximate classifications. Default paths remain unchanged. No acceptance threshold, production API, ADR or existing regression change. New CI pending.

![Dimensional certification](figures/2026-12-02-dtlz56-dimensional-certified.svg)
