<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Reference Fronts and Sets in MoeaBench: Mathematical Foundations, Generation, and Quality Assurance

This document specifies how finite **Reference Fronts (RF)** and **Reference Sets (RS)** are generated, calibrated, persisted, validated, and used alongside mathematical Ground Truth (GT). It distinguishes mathematical Pareto truth, finite computational representations, and certified metric reference volumes. The first sections explain the scientific purpose and current reference contract; the subsequent sections develop mathematical results, numerical methods and indicator applicability. Historical investigations and their original evidence identifiers are retained for traceability. For current configuration-specific acceptance and limitations, consult the [release acceptance matrix](audits/release-100-acceptance-matrix.md); historical observations do not supersede the current implementation or acceptance scope.

The DPF3/DPF5 findings were established by independent mathematical arguments and reproducible experiments in [issue #119](https://github.com/monacofj/moeabench/issues/119) and [PR #139](https://github.com/monacofj/moeabench/pull/139). **The proofs concern the originally published mathematical models.** A theorem about a model does not imply that every software implementation reproduces its equations correctly. Implementation defects below refer to the audited version and must not be mistaken for permanent mathematical properties of those benchmark problems.

## Contents

- [Scientific purpose](#1-why-mathematical-truth-and-finite-references-matter) and [mathematical definitions](#2-mathematical-definitions-and-terminology)
- [Current RF/RS contract](#current-rfrs-contract), [implementation and certification status](#current-implementation-and-certification-status-2026-12-08), and [MOP ownership and API architecture](#3-mop-ownership-and-api-architecture)
- [Original DTLZ5/DTLZ6: global Pareto geometry and proofs](#36-original-dtlz5dtlz6-mathematical-ground-truth-and-global-dominance-proofs)
- DPF3: [mathematical definition](#4-dpf3-mathematical-definition-and-chaotic-thresholds) and [numerical accuracy and coverage](#5-dpf3-numerical-cancellation-finite-samples-and-geometric-coverage)
- DPF5: [mathematical components](#6-dpf5-mathematical-definition-of-its-two-components), [implementation and cardinality](#7-dpf5-implementation-discrepancies-and-effective-cardinality), and [component coverage](#8-covering-both-components-of-dpf5)
- [Consequences for IGD, IGD+ and Hypervolume](#9-consequences-for-igd-igd-and-hypervolume)
- [Historical references and certification](#10-historical-references-regression-and-certification), [strength of scientific claims](#11-what-can-be-proven-measured-and-claimed), and [reference-generator requirements](#12-scientific-requirements-for-a-trustworthy-gt-generator)
- [Mathematical sources and audit traceability](#13-mathematical-sources-and-audit-traceability)
- [Detailed historical investigations](#provisional-evidence-capture-for-expensive-gt-experiments)

## 1. Why mathematical truth and finite references matter

MoeaBench organizes experiments involving **Multiobjective Optimization Problems (MOPs)** and **Multiobjective Evolutionary Algorithms (MOEAs)**. A single-objective problem seeks to optimize one function. In a multiobjective problem, several objectives must be optimized simultaneously, even though their minima may be mutually incompatible.

Consider minimizing the cost, energy consumption, and completion time of a design. A cheap design may be slow; a fast one may consume more energy. Many feasible designs are available, but a **Pareto-optimal** solution is one for which no other feasible solution improves at least one objective without worsening another.

Evaluating an MOEA by the number of returned solutions is insufficient. We also need to know whether its results approach optimality, whether they cover the meaningful trade-offs, whether extremes are represented, and whether two algorithms are compared against the same scientific reference. A cloud of apparently regular points may still cover only a narrow part of the actual optimal front.

A finite **Reference Front (RF)** is the computational reference used for these comparisons. Ground Truth denotes mathematical truth. When a problem admits a mathematically known optimal set, GT should derive from that mathematical model, rather than being declared correct merely because a solver was run for many generations.

Three distinct concepts must be kept separate:

- **Mathematical truth:** the exact Pareto set (PS) and Pareto front (PF), defined over all feasible decisions.
- **Computational representation:** a finite sample intended to represent the continuous PF with documented quality.
- **Reference artifact:** saved, versioned data used by an experiment, metric, or certification, with traceable provenance.

A small sample can contain only globally optimal points yet be inadequate for coverage assessment. A dense sample can follow the wrong geometry. A historically reproducible reference can contain values that were later shown to be mathematically incorrect. These cases require different interpretations.


### 1.1. Reference-front quality as a scientific contribution

The arithmetic of distance indicators is distinct from the scientific
validity of their reference. For a finite approximation A and reference R,
the common mean-nearest-distance conventions are

\[
 GD_1(A,R)=|A|^{-1}\sum_{a\in A}\min_{r\in R}\|a-r\|_2,\qquad
 IGD_1(A,R)=|R|^{-1}\sum_{r\in R}\min_{a\in A}\|r-a\|_2.
\]

Other power and normalization conventions exist and must be recorded
when comparing implementations. For minimization, IGD+ replaces the
Euclidean point distance from reference r to approximation a with
the norm of the componentwise positive part of a-r. An indicator
implementation does not establish global Pareto membership or reference
coverage. HV uses a reference point instead of a sampled PF, although
normalization and reference-volume calibration can depend on GT.

For original DTLZ5/6 at M>3, the unit-radius g=0 curve is a genuine
subset of the PF, but it excludes positive-g Pareto-optimal regions.
GD can therefore assign positive error to genuinely optimal solutions
outside that subset; IGD can reward an approximation of only the
represented curve. IGD+ improves dominance compliance but cannot
supply absent reference targets. Rankings can change with reference
geometry, cardinality, weights, and normalization. Such a ranking change
is a testable hypothesis, not a claim that every published result is
invalid.

#### Reference strategies in other frameworks

| Framework | Observed reference strategy and scope |
| --- | --- |
| pymoo | DTLZ1 uses simplex directions; DTLZ2–4 use spherical directions. In the inspected upstream DTLZ5/6 source, M=3 loads remote reference files, and M>3 constructs the g=0 curve with equally spaced first angle and all remaining angles pi/4. Indicators accept reference arrays. |
| PlatEMO | Problem-specific reference generators; a 2024 peer-reviewed study explicitly identifies the intended degenerate DTLZ5/6 references as inadequate for IGD+ at M>3. |
| jMetal / Mooses | Distributes objective-space reference files; the inspected Mooses inventory lists DTLZ5 references at M=2,3. Absence of higher-dimensional data in this inventory is not evidence of incorrect higher-dimensional generation elsewhere. Empirical references can also be formed from pooled algorithm outputs. |
| MOEA Framework 5.1 | Analytical solution generators; DTLZ6 API documentation acknowledges that the original DTLZ5/6 definitions have additional optimal solutions beyond the intended geometry. This warning is not a certificate of completeness of its generated references. |
| MoeaBench (PR #212 research) | Problem-specific geometric construction, exact-real membership arguments, rational interval certificates on actual decision rows, independent numerical objective alignment, finite held-out coverage and rigorous continuous covering bounds. M>4 was subsequently integrated provisionally; complete support and general finite-reference adequacy remain unverified. |

Sources inspected 2026-12-01 (moving upstream source must be pinned
in quantitative experiments):

- [pymoo DTLZ implementation](https://github.com/anyoptimization/pymoo/blob/main/pymoo/problems/many/dtlz.py), especially DTLZ5/6 _calc_pareto_front; [indicator documentation](https://pymoo.org/misc/indicators.html).
- [jMetal Mooses reference inventory](https://github.com/jMetal/Mooses); [jMetalPy documentation](https://jmetal.github.io/jMetalPy/).
- [MOEA Framework 5.1 DTLZ6 API](https://moeaframework.org/javadoc/org/moeaframework/problem/DTLZ/DTLZ6.html).
- H. Ishibuchi, H. Masuda, Y. Nojima, *Pareto Fronts of Many-Objective Degenerate Test Problems*, IEEE Transactions on Evolutionary Computation 20(5), 2016, pp. 807–813 [bibliographic search](https://ieeexplore.ieee.org/search/searchresult.jsp?queryText=Pareto%20Fronts%20of%20Many-Objective%20Degenerate%20Test%20Problems).
- *A many-objective evolutionary algorithm based on learning assessment and mapping guidance of historical superior information*, Journal of Computational Design and Engineering 11(2), 194–229 (2024), [doi:10.1093/jcde/qwae022](https://doi.org/10.1093/jcde/qwae022). Its experimental discussion identifies incomplete PlatEMO reference sets for DTLZ5/6 above three objectives (and WFG3 from three objectives); the authors restrict their applicable IGD+ comparisons accordingly.

The geometric defect is already known in the literature. The prospective
scientific contribution here is a reproducible construction and validation
method for the original mathematical problems, not priority for discovery
of the defect. Exact global membership and representation of relevant
components are essential. Absolute optimality of the finite distribution
among all possible samples is not a prerequisite for a useful reference;
coverage, regularity, cost and fitness for the declared indicators must
instead be quantified against explicit acceptance criteria (ADR 0059).

See the [cross-framework comparison protocol](research/experiments/2026-12-01-cross-framework-gt.md).


#### First quantitative comparison: native pymoo versus constructive MoeaBench

[CI run 46749379741](https://github.com/monacofj/moeabench/actions/runs/46749379741),
job 143007937565, source 4edfc9938ede1d65bf9ea1e9be4a3fb283769dec,
completed successfully on 2026-12-01. Both references returned 32
points, K=1, M=5 or 6. The constructive reference is experimental,
not the public higher-dimensional sampler. Targets were generated
using a new seed (17519), budget 48, and certified by the existing
membership oracle; this is independent input selection, not a separate
membership oracle. No framework-specific normalization was applied.

| Problem | M | Maximum constructive | Maximum pymoo | IGD1 constructive | IGD1 pymoo | Positive-radius IGD1 constructive | Positive-radius IGD1 pymoo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DTLZ5 | 5 | 0.131849 | 0.194640 | 0.055233 | 0.090964 | 0.058210 | 0.101764 |
| DTLZ5 | 6 | 0.171955 | 0.200239 | 0.100650 | 0.100047 | 0.103147 | 0.110969 |
| DTLZ6 | 5 | 0.365069 | 0.934805 | 0.215455 | 0.704953 | 0.218229 | 0.803851 |
| DTLZ6 | 6 | 0.369049 | 0.941139 | 0.222546 | 0.723343 | 0.225760 | 0.809485 |

The constructive reference improves the observed maximum in every
configuration. DTLZ6 mean distance decreases by approximately 69%
in both dimensions; DTLZ5 M6 mean distance is slightly worse despite
improved maximum and positive-radius mean. These observations are not
continuous covering certificates, nor a ranking study of actual MOEAs.
The native pymoo arrays were not individually certified by this
experiment. The comparison measures the references against the same
finite certified target set, not against one another as presumed truth.

[Log-derived CSV](research/data/2026-12-01-dtlz56-pymoo-comparison.csv),
[figure](research/figures/2026-12-01-dtlz56-pymoo-comparison.svg),
[reproduction code](../scripts/audit/dtlz56_external_experiment.py).
Full arrays, GD1/IGD+/spacing and metadata are in the CI artifact;
the CSV summarizes only the values printed to the log. Preserve full
artifacts before expiration. No claim of exhaustive framework superiority.

## 2. Mathematical Definitions and Terminology

### 2.1. Multiobjective functions and dominance

Let \(N\) be the number of decision variables and \(M\) the number of objectives. A multiobjective evaluation is

\[
F:X\subseteq\mathbb R^N\longrightarrow\mathbb R^M,\qquad
F(x)=(f_1(x),f_2(x),\ldots,f_M(x)),
\]

where \(X\) denotes the feasible decisions. The DPF problems discussed here minimize every objective.

A decision \(a\) **dominates** \(b\) if

\[
f_i(a)\le f_i(b)\quad\text{for every }i,
\qquad
f_j(a)<f_j(b)\quad\text{for at least one }j.
\]

The word *nondominated* must always identify the **domain of comparison**. If no two points in a sample of 100 dominate one another, the points are nondominated **within that sample**. A feasible point outside the sample may still dominate some of them. Thus, applying nondominated filtering to a finite candidate set does **not** prove global Pareto optimality.

### 2.2. Pareto set and Pareto front

The **Pareto set (PS)** consists of feasible decisions not dominated by any other feasible decision; the **Pareto front (PF)** is its image in objective space:

\[
PS=\{x\in X:\nexists y\in X\text{ that dominates }x\},
\qquad PF=F(PS).
\]

PS lives in \(N\)-dimensional decision space; PF lives in \(M\)-dimensional objective space. Different decisions may map to the **same** objective vector, particularly under degeneracy or redundancy.

Within the DPF family, \(D\) identifies the number of **essential objectives** in the formulation; additional \(M-D\) objectives can be redundant projections. Configuration parameter \(K\) also influences the number of variables. \(D\) is not the total number of decision variables and must not be confused with \(N\).

### 2.3. Intrinsic dimension, degeneracy, and components

A front with \(M\) objective coordinates need not have intrinsic dimension \(M-1\). A **degenerate** PF lies on a lower-dimensional manifold. A **mixed-dimensional** PF can comprise components of different intrinsic dimensions, such as a surface and a curve.

Consequently, assigning equal numbers of samples to a curve and a surface does not produce equal geometric coverage. Likewise, uniform decision-space sampling is not generally uniform in **objective space**. The evaluation map can distort distances, collapse coordinates, and create duplicate objective vectors.

### 2.4. Sampling, effective cardinality, and coverage

A finite reference requires several independent counts:

1. **Requested points:** the nominal input, often called \`n_points\`.
2. **Generated decisions:** the actual number of rows in the returned PS sample.
3. **Returned objectives:** the PF sample rows after evaluation and any subsequent filtering.
4. **Distinct numerical objectives:** the number of different objective vectors under a stated numerical equality rule and precision.
5. **Mathematically distinct objectives:** a stronger notion that cannot be established merely through exact comparison of floating-point arrays.

A directed geometric coverage error between a continuous PF \(P\) and a reference sample \(R\) is

\[
h(P,R)=\sup_{p\in P}\min_{r\in R}\|p-r\|_2.
\]

The **Hausdorff distance** is \(d_H(P,R)=\max\{h(P,R),h(R,P)\}\). If every point of \(R\) lies exactly on \(P\), then \(h(R,P)=0\). Proving a bound on \(h(P,R)\) is substantially stronger than measuring nearest-neighbor distances at finitely many probes. A maximum over finite random probes is **not** a certified bound on the entire continuous front.

Coverage must also account for **extreme points**, interfaces between components, disconnected regions, density, and spacing, rather than relying only on a mean or median distance.

### 2.5. Mathematical, numerical, and statistical fidelity

A scientifically defensible GT requires several independent properties:

- **Equation correctness:** implementation follows the published mathematical model for all supported dimensions, boundaries, and branches.
- **Global membership:** reference points are globally Pareto-optimal, not just nondominated within a candidate set.
- **Mathematical completeness:** the parameterization reaches every relevant part of the PF.
- **Finite coverage:** point number and distribution adequately represent the continuous PF.
- **Numerical fidelity:** the chosen arithmetic can represent the points, including inverse transformations and rounding.
- **Computational cost:** time and memory are appropriate for the purpose of reference generation.
- **Reproducibility and provenance:** configuration, seeds, mathematical version, source revision, numerical environment, and reference identity are recorded.

These requirements are not substitutes for each other. A spherical identity is a necessary mathematical condition for some problems, but by itself does not prove global Pareto membership. Conversely, a proof of the continuous PF does not automatically guarantee an adequate finite sample.

## Current RF/RS contract

GT denotes mathematical truth; PF and PS are the mathematical Pareto front
and set. RF and RS are finite objective and decision references, respectively.
A finite reference may be incomplete or empirical. Older research passages
below retain investigation-time terminology and identifiers for traceability.

Only `evaluation(X)` is mandatory for custom MOPs. Implementing `ps(n_points)`
is optional but strongly recommended. The default `pf(n_points)` evaluates
that sample. A custom objective-only `pf()` is supported; calling an
unimplemented `ps()` raises an explanatory NotImplementedError.

```python
import moeabench as mb

mop = mb.mops.DTLZ2(M=3)
mop.calibrate(source_baseline="reference.json", n_points=128)
F = mop.rf.points
X = mop.rs.points                 # None if no decision witnesses exist
if mop.rs.available:
    import numpy as np
    np.testing.assert_allclose(mop.evaluation(X)["F"], F)
print(mop.rf.report())
audit = mop.assess_rf()
```

Use `source_rf=F` for an external objective reference, optionally
`source_rs=X` for explicitly aligned decisions, or `source_search=moea`
for an empirical nondominated reference. Alignment is checked against
evaluation; it does not establish global Pareto membership. When no
decision witnesses exist, RS is explicitly unavailable. Ordinary `assess_rf()` uses
stored aligned RS rows; explicit references and opt-in local-descent protocols
never inherit unrelated witnesses. `mop.rf.history` returns a defensive copy of
completed adaptive rounds, or `None` for a non-adaptive reference. The JSON sidecar retains its original fields
and optionally includes `rs_reference`. Calibration is explicit.

```python
result = mop.calibrate_adaptive(
    targets={"mean_nearest_neighbor": 0.05},
    checkpoint="ref-progress.json",
    source_baseline="ref-adaptive.json",
    initial_points=128,
    max_rounds=3,
)
print(result["status"])
```

Repeat the call with identical checkpoint configuration to resume completed
rounds; max_rounds limits each invocation. The target is illustrative, not
a scientific acceptance threshold. Supported targets are max_probe_gap,
mean_probe_gap, mean_nearest_neighbor and cv_nearest_neighbor, where the
independent oracle supplies the requested measure. Cost estimates can
request authorization (allow_expensive=True or confirm callback).
Status can be targets_met, round_limit, stagnation, unsupported_target,
authorization_required or interrupted. Only targets_met installs the
reference. Checkpoint v2 retains decision rows and their digest;
earlier implementation-bound checkpoints must be restarted.
RF diagnostics distinguish membership, feasibility, components, coverage,
density and regularity; finite-probe coverage is not a continuous guarantee.

## Current implementation and certification status (2026-12-08)

The current mainline sampler policies are summarized below. Historical
experiments refer to their own source revisions, not automatically to
the current implementation.

| MOP | Current native PS sampling policy | Shared implementation |
| --- | --- | --- |
| DTLZ1 | Decision-parameter sampling with simplex vertices | Simplex anchors with DPF1 |
| DTLZ2 | Positive hypersphere directions, inverted to angles | DTLZ3 and DTLZ4 |
| DTLZ3 | Inherited DTLZ2 PS | DTLZ2 |
| DTLZ4 | Hypersphere directions with inverse power-100 transformation | DTLZ2 kernels |
| DTLZ5/6 | Historical unit-radius sampling for M<=3; constructive geometry for M=4; provisional sufficient-condition construction for M>4 | Shared DTLZ5/6 front generator |
| DTLZ7 | Exact disconnected record intervals, stratified parameter sampling | DPF2 |
| DTLZ8 | Published-geometry construction and decision-block inverse | Dedicated kernel |
| DTLZ9 | Equal objective-space arc-length discretization | Dedicated kernel |
| DPF1 | Base parametric sample with simplex anchors | BaseDPF and DTLZ1 anchors |
| DPF2 | Disconnected record intervals with redundant projection | BaseDPF and DTLZ7 kernel |
| DPF3 | Angular tensor grid, objective deduplication, Sobol replenishment | Dedicated policy |
| DPF4 | Inherited parameter sampling and squared projection | BaseDPF |
| DPF5 | Separate intrinsic angular components, grids, Sobol and coverage-aware allocation | Dedicated policy |

BaseMop supplies RF/RS generation, calibration and read-only assessment. These policies are not equivalent to uniform objective
space probability measures or certificates of finite-reference adequacy.

PR #212 integrated direct M4 construction and provisional higher-M
sufficient-condition generation with deterministic maximin selection,
superseding the historical production scalarization. The exact-real
M4 geometry and bounded higher-M membership studies are distinct from
complete finite coverage and indicator fitness. The [single release
acceptance matrix](audits/release-100-acceptance-matrix.md) records source
identities, configurations, budgets and limitations.
Earlier observations remain in the [research evidence index](research/dtlz56-certification-status.md).

## 3. MOP Ownership and API Architecture

### 3.1. Reference-generation strategy belongs to each MOP

**Each MOP and configuration must own its scientifically justified reference-generation strategy.** The problem knows its objective functions, constraints, intrinsic dimensions, geometry, extremes, and disconnected or mixed-dimensional components. A general-purpose sampler must not be imposed on different MOPs merely to reduce implementation effort.

This **does not forbid shared infrastructure**. Vectorized evaluation, numerical kernels, deterministic random generation, validation, serialization, seed allocation, and geometrical operations that are mathematically equivalent may be shared. The criterion for reuse is **demonstrated scientific equivalence**, not code reuse as an end in itself. A shared hyperspherical kernel can serve distinct problems with genuinely matching geometry; it must not replace, without a separate proof, a power-100 angular parameterization or a PF containing components of different dimensions.

The corresponding public sampling operations belong to the MOP. A reference budget should reflect the geometry, purpose, target accuracy and bounded computational cost.

### 3.2. What the public operations mean

**\`evaluation(X)\`** maps a matrix of decision vectors to objective vectors. An error here changes the **optimization problem itself** and can influence every result obtained by an MOEA.

**\`ps(n_points)\`** produces decision-space samples intended to lie on PS. A requested count does not automatically imply an equal number of unique objective vectors.

**\`pf(n_points)\`** produces an objective-space reference. In **\`BaseMop\`**, the default implementation evaluates **\`ps()\`**. It therefore inherits sampling defects and mathematical evaluation defects. Individual MOPs can override \`pf()\`; the audited DPF3 implementation additionally filtered by nondominance, reducing its effective cardinality and breaking any assumption that row \(i\) of PS always corresponds to row \(i\) of the returned PF.

**\`calibrate()\`** is the **explicit** operation for obtaining and persisting a finite RF and, when available, its RS. Ground-truth calibration predates and is independent of the discontinued FAIR metric research; it remains part of MoeaBench's scientific API.

**\`mop.rf.points\`** exposes a defensive copy of the calibrated RF; **\`mop.rs.points\`** exposes its aligned decision rows when available. 

The audited **\`moeabench/mops/calibration.py\`** implementation can load an existing sidecar, accept an external **\`source_rf\`**, use empirical **\`source_search\`**, or generate a reference through **\`pf(n_points)\`**. Saved data includes a **\`gt_reference\`** payload and basic metadata in JSON schema **\`mop_gt_v1\`**. Explicit **\`force\`** controls replacement of a persisted artifact.

### 3.3. Visualization, evaluation, and calibration have different purposes

A lightweight PF used in interactive visualization need not have the same density as a scientific reference used by metrics. Display-oriented reduction may preserve important extrema and components without becoming the metric's GT. Ordinary **\`ps()\`** or **\`pf()\`** calls must not implicitly create persistent files or disk caches.

The current default budgets and the distinction between an operational budget and mathematical sufficiency are explained in Section 3.4 below.

Preservation of the **exact GT actually used** when exporting an experiment falls under the experiment's persistence contract. Export must not silently generate a new reference.

### 3.4. Calibration provenance and applicability to indicator references

A GT sidecar using schema `mop_gt_v1` stores the problem identity
(`problem_id`), objective count (`mop_dimension`), `gt_reference`,
timestamp and `gt_source`. Current source kinds are `analytical`
(generated by the MOP's own `pf()`), `external` (supplied using
`source_rf`) and `empirical_search` (obtained from an optimization
search). Loading a sidecar restores the recorded source provenance
without recomputing the GT; absent or unrecognized provenance is
**not** proof of analytical sampling. An instance exposes the calibrated
objective matrix through `mop.rf.points`.

A label of `analytical` alone does **not** certify that a sampled GT
is exhaustive or that its Hypervolume equals the continuous optimum.
It identifies its generation route; separate mathematical evidence is
required for any stronger claim. Similarly, finite reference cardinality,
deterministic replay, and a small change after refinement are
quality diagnostics, not a proof of complete coverage.

The default density remains 2,000 points for DTLZ and 10,000 for
DPF when `calibrate()` is called without an explicit point budget.
[ADR 0057](adr/0057-proposed-purpose-specific-gt-budgets.md)
accepts the direction of geometry-aware, purpose-specific calibration
but does not yet authorize an automatic replacement numerical budget.
Neither `ps()` nor `pf()` implicitly persists a sidecar. This contract
is independent of deferred FAIR research.

### 3.5. Status of further MOP-specific GT geometry

The principles in Sections 3.1–3.4 apply beyond the detailed DPF3/DPF5
case studies below. The current original **DTLZ5 and DTLZ6**
implementations use `moeabench/mops/_dtlz56_front.py` to sample
the original front geometry for `M>=4`, including Pareto-optimal regions
with `g>0`, instead of incorrectly assuming that `g=0` alone
always describes the complete original front. For `M>4`, integration is provisional and the sufficient-condition proposals do not characterize the complete front. For `M<=3`, they
retain their analytically supported historical degenerate
sampling strategy. These are **MOP-specific PF/PS facts** and
do not certify the continuous HV denominator; DTLZ5/6 must not
inherit DTLZ2's spherical exact-volume formula merely because
they share spherical expressions in parts of the evaluator.

For other special geometries, including DPF4's own ordered
projection thresholds, DPF5's distinct P/D components and
DTLZ8's constrained line-and-patch front, the mathematical
definition and configuration-specific coverage requirements
take precedence over a generic sampler. Any unverified
sampler candidate remains a **research candidate**, not an
automatic certified GT, until its component-wise/global
membership, constraints, effective cardinality and numerical
quality are independently established. See
[ADR 0057](adr/0057-proposed-purpose-specific-gt-budgets.md)
and [issue #119](https://github.com/monacofj/moeabench/issues/119)
for the adopted scope and outstanding requirements.

## 3.6. Original DTLZ5/DTLZ6: Mathematical Ground Truth and Global Dominance Proofs

This section is the **current technical reference** for the original
DTLZ5 and DTLZ6 Pareto geometry and its independent audit. It consolidates
the mathematical results investigated in [issue #65](https://github.com/monacofj/moeabench/issues/65)
and the incremental verification work in
[issue #175](https://github.com/monacofj/moeabench/issues/175) and
[superissue #176](https://github.com/monacofj/moeabench/issues/176).
Experimental chronology and exploratory counterexamples remain in
[the issue #65 research record](research/dtlz5-dtlz6-original-front-issue65.md).
**All proofs below concern the original mathematical problems over real
numbers.** The software's floating-point checks have narrower claims.

### 3.6.1. Original feasible objective image (exact parameterization)

Let \(M\ge 2\), \(K=N-M+1\ge 1\), \(x\in[0,1]^N\), and minimize all
\(M\) objectives. The original distance functions are

\[
g_5(x)=\sum_{j=M}^{N}(x_j-\tfrac12)^2,\qquad
g_6(x)=\sum_{j=M}^{N}x_j^{0.1}.
\]

Consequently their **exact attainable ranges** are

\[
g\in[0,g_{\max}],\qquad
g_{\max}=
\begin{cases}
K/4 &\text{(DTLZ5)},\\
K   &\text{(DTLZ6)}.
\end{cases}
\]

Every value in its respective interval is attainable: set each
distance variable to \(1/2+\sqrt{g/K}\) for DTLZ5, or
\((g/K)^{10}\) for DTLZ6. For the position variables, set

\[
\theta_1=\frac{\pi x_1}{2},\qquad
\theta_i=\frac{\pi(1+2gx_i)}{4(1+g)}
\quad (2\le i\le M-1).
\]

Writing \(H_M(\theta)\) for the standard **nonnegative unit**
hyperspherical vector, the objectives are

\[
F(x)=(1+g)H_M(\theta),\quad
F(x)\ge 0,\quad
\|F(x)\|_2=1+g.
\tag{DTLZ56-1}
\]

For each fixed \(g\), the exact independently attainable angular
intervals are

\[
\theta_1\in[0,\pi/2],\qquad
\theta_i\in[a(g),b(g)]\ (i\ge2),
\]

\[
a(g)=\frac{\pi}{4(1+g)},\qquad
b(g)=\frac{\pi(1+2g)}{4(1+g)}
=\frac{\pi}{2}-a(g).
\tag{DTLZ56-2}
\]

At \(g=0\), the inner angles \(\theta_i\) for \(i\ge2\) are all
\(\pi/4\), leaving a degenerate **one-dimensional curve** controlled
by \(\theta_1\). For \(M\ge4\), that curve is **not** the complete
Pareto front of the original problems: globally optimal regions
with positive \(g\) also exist. All statements and software checks
below preserve that distinction. The feasible image parameterization
itself is **not** a characterization of which feasible points are Pareto-optimal.

### 3.6.2. Theorem 1 — least feasible radial distance in each direction

For any feasible nonnegative objective vector \(y\ne0\), consider
**a feasible angular representation** of its objective direction,
with inner angles \(\theta_2,\ldots,\theta_{M-1}\). Such a
representation is unique away from hyperspherical coordinate
singularities; when leading coordinate groups vanish, multiple
angle tuples can represent the same direction.
Define

\[
q(\theta)=\max_{2\le i\le M-1}
\left|\frac{4\theta_i}{\pi}-1\right|,
\qquad
g_{\min}(\theta)=\frac{q(\theta)}{1-q(\theta)},
\tag{DTLZ56-3}
\]

with \(q=0\) when \(M=2\). Feasible points necessarily have \(q<1\).
The angular constraints (DTLZ56-2) are equivalent to

\[
\left|\frac{4\theta_i}{\pi}-1\right|
\le \frac{g}{1+g},\qquad i=2,\ldots,M-1.
\]

**Theorem.** For a **specified feasible angular tuple**
\(\theta\), \(g_{\min}(\theta)\) is the smallest attainable
\(g\) realizing that tuple. A feasible point with
\(g>g_{\min}(\theta)\) is strictly Pareto-dominated by another
feasible point on **the same objective-space ray**. At a
hyperspherical coordinate singularity, the least feasible \(g\)
of the ray itself may be even smaller, because the same ray can
admit several angular tuples.

**Proof.** Taking the maximum of the angular inequalities yields
\(q\le g/(1+g)\), equivalent to \(g\ge q/(1-q)\). At
\(g=g_{\min}\), each angular value is still inside its admissible
interval; the independent position variables can realize those
angles and the distance variables can realize \(g_{\min}\), which
also lies below the original feasible candidate's \(g\le g_{\max}\).
With identical angles, the vectors differ only in the common
scale \(1+g\). Reducing \(g\) decreases every positive objective
without increasing any other objective, and at least one coordinate
strictly decreases because the vector has positive norm. Hence the
larger-\(g\) point is dominated. \(\square\)

**Corollary.** Every globally Pareto-optimal vector must satisfy
\(g=g_{\min}(\theta)\) for **every** feasible angular realization
of that vector. If \(g>0\), at least one inner angle in each
such realization lies at an endpoint of (DTLZ56-2), equivalently
at least one position variable \(x_i\), \(2\le i\le M-1\), equals
zero or one. A degenerate ray that also admits a \(g=0\)
realization cannot contain a Pareto-optimal \(g>0\) point. **This is a necessary condition, not a sufficient
global-optimality proof**: different boundary directions may
dominate one another.

**Coordinate-singularity refinement.** The inverse angular
representation is nonunique whenever an objective and all
preceding coordinates in its hyperspherical subvector
vanish simultaneously. In that case `atan2(0, 0)`
is a library convention, **not** a mathematically
determined angle. Since the original angular intervals
always contain `pi/4`, an undetermined inner angle
may be chosen as `pi/4` in a feasible representation;
its contribution to the minimum required radial
`g` is therefore zero. This choice is independent
for every undetermined angle and realizes the
minimum feasible `g` over representations of
the same objective ray.

For example, the original endpoint
`(0, ..., 0, 1)` is feasible and Pareto-optimal
at `g=0` (take `theta_1=pi/2`); forcing its
indeterminate inner angles to the numerical
value `atan2(0, 0)=0` incorrectly rejects it.
The independent inverse-geometry auditor
explicitly handles only **exactly zero**
numerator-and-subradius pairs in this way.
Near-zero but determined angles still require
the ordinary mathematical feasibility checks;
this is not a blanket numerical tolerance
that makes an impossible direction feasible.
A positive-`g` vector on the same last-axis
ray remains provably radially dominated by
its unit-radius representative.

The independent implementation
[`_dtlz56_independent_audit.py`](../moeabench/mops/_dtlz56_independent_audit.py)
uses objective norms, inverse angles and (DTLZ56-3). It detects
infeasible angular/radial images and points with provable same-ray
dominance. Numerical residual checks are subject to the declared
tolerance; the algebraic theorem does not inherit their rounding error.

### 3.6.2a. Constructive exact-rational near-endpoint same-ray descent

The necessary minimum-ray-radius condition above admits a **fully
constructive exact-rational certificate**, without a numerical
dominance search or a fixed positive improvement margin.

Let \(u=(u_1,\ldots,u_{M-1})\) be original feasible DTLZ5/6 position
variables, and let \(g>0\) be the independently feasible original
distance value. For each constrained inner angle \(i\ge2\), define

\[
d_i=\frac{g(2u_i-1)}{1+g},\qquad
q=\max_{i\ge2}|d_i|,\qquad
g_{\min}=\frac{q}{1-q},
\tag{DTLZ56-3a}
\]

with \(q=0\) when \(M=2\). If \(g_{\min}<g\), take
\(g'=(g+g_{\min})/2\), and define

\[
u_1'=u_1,\qquad
u_i'=\frac12+\frac{d_i(1+g')}{2g'},\quad i\ge2.
\tag{DTLZ56-3b}
\]

Then \(0\le u_i'\le1\) follows directly from
\(|d_i|\le g'/(1+g')\), and \(0<g'<g\).
The original angular equation gives

\[
\frac{1+2g'u_i'}{1+g'}
=\frac{1+2gu_i}{1+g}
\quad\text{for every }i\ge2.
\]

The first angle also remains unchanged. Hence the new point has the
**same original angular direction**, and its objective vector is exactly

\[
F(g',u')=\frac{1+g'}{1+g}\,F(g,u).
\tag{DTLZ56-3c}
\]

All coordinates are nonnegative, at least one is strictly positive, and
the scale is strictly less than one. Thus the constructed point
**strictly dominates** the original point, for arbitrarily small
positive \(g\) and without a prescribed positive `g` gap.
Both original distance functions realize the smaller
\(g'\in[0,g_{\max}]\), so this is a feasible dominator.
If any constrained inner position is at \(0\) or \(1\), then
\(g_{\min}=g\) may hold and this *same-ray method* abstains:
it does not claim global Pareto efficiency at such a boundary.

The independent helper
[`scripts/audit/dtlz56_exact_same_ray.py`](../scripts/audit/dtlz56_exact_same_ray.py)
implements these algebraic steps using exact Python `Fraction` values,
returning the rational witness positions, smaller radial distance and
objective scale in lossless hexadecimal form. Its replay function
reconstructs the same certificate and verifies every angular equality
and strict radial reduction. No floating-point trigonometry, numerical
optimizer or production GT generator is used. Supplied numerical inputs
are interpreted as exact rational declarations; an external objective
GT row still requires separate *independent feasibility and alignment*
evidence before this conditional theorem can be used as a scientific
claim about that row. The helper therefore leaves
`scientific_certification=unverified` in its output.

This settles a **negative-membership subset** of the open-endpoint
problem; the hard positive-membership problem for \(M\ge4\) remains on
the minimal-ray-radius boundary and requires excluding *different-ray*
dominators as \(g'\uparrow g\). Theorem 1 already identifies this
necessary boundary; this corollary adds an exactly replayable constructive
witness and zero-gap tests, not a general converse.

### 3.6.3. Theorem 2 — globally Pareto-optimal unit-radius points

**Theorem.** Every **feasible** objective vector satisfying \(g=0\)
is globally Pareto-optimal.

**Proof.** By (DTLZ56-1), every feasible objective vector \(z\)
has norm \(\|z\|_2=1+g(z)\ge1\). Assume that a feasible \(z\)
dominates a feasible \(y\) with \(g(y)=0\). Since all coordinates
are nonnegative, \(0\le z_i\le y_i\) for every \(i\), with at least
one strict inequality, implies
\(\sum_i z_i^2<\sum_i y_i^2=1\). This contradicts
\(\|z\|_2\ge1\). Therefore no feasible dominator exists.
\(\square\)

**Scope:** this establishes membership of **individual**
\(g=0\) points. It does **not** certify an entire finite GT
consisting only of such points when the original PF contains
positive-\(g\) regions. In particular, the original \(M\ge4\)
full-front assessment is not automatically `pass` merely
because these points are valid.

### 3.6.3a. Theorem — a certified positive-g global PF stratum for M>=4

The original DTLZ5 and DTLZ6 problems admit an explicitly
characterized **globally Pareto-optimal positive-\(g\) stratum** for
every \(M\ge4\), not merely numerical evidence of positive-\(g\)
front existence.

Fix any \(0<g_y\le g_{\max}\) and any valid original position
variables \(u=(x_1,\ldots,x_{M-1})\) such that

\[
x_1=0,\qquad x_2=1,\qquad x_3=0,
\tag{DTLZ56-PF1}
\]

with the remaining \(x_i\in[0,1]\) arbitrary. Let
\(y=F(g_y,u)\). Then **\(y\) is globally Pareto-optimal**.

**Proof.** By the original angular equations,
\(\theta_1=0\),
\(\theta_2=b(g_y)=\pi/2-a(g_y)\) and
\(\theta_3=a(g_y)\), where
\(a(g)=\pi/[4(1+g)]\).
The candidate's last objective is \(y_M=0\),
and its \((M-2)\)-th objective is exactly

\[
y_{M-2}
=(1+g_y)\cos\theta_2\sin\theta_3
=(1+g_y)\sin^2 a(g_y)
=:h(g_y).
\tag{DTLZ56-PF2}
\]

Suppose another original feasible vector \(z\le y\)
strictly dominates \(y\). The nonnegative spherical
norm law (DTLZ56-1) implies that the dominator has
\(g_z<g_y\). Because \(z_M\le y_M=0\),
it must have \(z_M=0\), forcing
\(\theta_1(z)=0\). For every \(g\ge0\)
and every feasible pair of inner angles,
\(\cos\theta_2\ge\sin a(g)\) and
\(\sin\theta_3\ge\sin a(g)\). Consequently

\[
z_{M-2}\ge
(1+g_z)\sin^2 a(g_z)=h(g_z).
\tag{DTLZ56-PF3}
\]

It remains to establish that \(h\) decreases
**strictly** on the entire original \(g\ge0\)
domain. Write \(r=1+g\ge1\) and
\(t=\pi/(4r)\in(0,\pi/4]\).
Direct differentiation yields

\[
\frac{dh}{dr}
=\sin t\,(\sin t-2t\cos t).
\tag{DTLZ56-PF4}
\]

The tangent function is convex on
\([0,\pi/4]\) and lies below the chord joining
its endpoint values \(0\) and \(1\).
Thus \(\tan t\le4t/\pi<2t\) for \(t>0\);
hence \(dh/dr<0\). Since \(g_z<g_y\),

\[
z_{M-2}\ge h(g_z)>h(g_y)=y_{M-2},
\]

contradicting \(z\le y\). Therefore no
feasible strict dominator exists. \(\square\)

This is a **sufficient global positive-membership
theorem** for a specific nontrivial stratum;
it does not classify every original positive-\(g\)
boundary point. It also applies at \(g_y=0\)
by Theorem 2, although the positive-\(g\)
statement concerns \(g_y>0\).

The research helper
[`scripts/audit/dtlz56_positive_g_global_pf.py`](../scripts/audit/dtlz56_positive_g_global_pf.py)
checks the exact rational declarations
\(x_1=0,x_2=1,x_3=0\), original
distance range, problem identity and dimension,
and emits a lossless replayable symbolic theorem
record. It does not compute a floating-point
global optimum or invoke the production GT
generator or evaluator. New independent tests
cover original DTLZ5/6 for \(M=4,5,10\),
arbitrarily small positive rational \(g\),
rational endpoints and abstention outside
this stratum.

**Scientific acceptance separation.** The proof
establishes global membership for a *genuinely
feasible and aligned original candidate with
these exact positions*. An objective-only
floating-point GT row must first have
independent source/decision alignment and
feasibility verification before this theorem
can be applied to it. The helper does not
promote the public `assess_rf()` status,
certify a finite GT's component coverage,
or bypass the environment/result gates of
ADR 0059. The full positive-\(g\)
membership problem for arbitrary \(M\ge4\)
points remains open.

### 3.6.3b. Generalized theorem — global positive-g PF strata for all supporting objectives

The positive-\(g\) global-membership argument in Theorem
3.6.3a extends beyond the single \((M-2)\)-th
objective. For every original DTLZ5/6 problem with
\(M\ge4\), each objective index
\(j\in\{1,\ldots,M-2\}\) supplies a separate
**sufficient global Pareto-membership stratum**.

Let \(g_y\in(0,g_{\max}]\) and let
\(y=F(g_y,x)\) be an independently feasible
original decision. Require \(x_1=0\) and:

* For the first objective (\(j=1\)), set
  \(x_2=\cdots=x_{M-1}=1\). Then
  \(p_j=M-2\).
* For \(2\le j\le M-2\), set
  \(x_2=\cdots=x_{M-j}=1\) and
  \(x_{M-j+1}=0\), leaving every subsequent
  position coordinate unrestricted. Then
  \(p_j=M-j\).

All listed exponents satisfy \(p_j\ge2\).
For either pattern, the original hyperspherical
product equations give

\[
y_M=0,\qquad
y_j=h_{p_j}(g_y),\qquad
h_p(g)=(1+g)\sin^p\!\left(\frac{\pi}{4(1+g)}\right).
\tag{DTLZ56-PF5}
\]

**Proof of global nondominance.** Suppose a
feasible \(z\le y\) strictly dominates \(y\).
The nonnegative norm identity requires
\(g_z<g_y\); and \(y_M=0\) forces
\(\theta_1(z)=0\).
At any original feasible \(g\ge0\),
every constrained cosine factor satisfies
\(\cos\theta_i\ge\sin a(g)\), and every
constrained sine factor satisfies
\(\sin\theta_i\ge\sin a(g)\), where
\(a(g)=\pi/[4(1+g)]\). The \(j\)-th
objective therefore obeys

\[
z_j\ge h_{p_j}(g_z).
\tag{DTLZ56-PF6}
\]

Writing \(r=1+g\) and \(t=\pi/(4r)\),
direct differentiation gives

\[
\frac{d}{dr}\bigl(r\sin^p t\bigr)
=\sin^{p-1}t\,(\sin t-p\,t\cos t).
\tag{DTLZ56-PF7}
\]

For \(0<t\le\pi/4\), convexity of tangent
yields \(\tan t\le4t/\pi<2t\le p\,t\).
Thus \(h_p\) is strictly decreasing for
every \(p\ge2\). In particular,

\[
z_j\ge h_{p_j}(g_z)>
h_{p_j}(g_y)=y_j,
\]

contradicting \(z\le y\). Therefore \(y\)
is globally Pareto-optimal. \(\square\)

The previous theorem with
\(x_1=0,x_2=1,x_3=0\) is recovered by
taking \(j=M-2\) and \(p_j=2\).
For \(j=1\), the theorem supplies an
additional all-upper-angle stratum not
covered by that construction. It gives
a family for every other
\(j=2,\ldots,M-3\), including
higher-order powers \(\sin^p a(g)\).
The range of admissible \(g\) is the
full original range; no positive
radial gap, sampling density or
numerical tangent argument is assumed.

The independent research helper
[`scripts/audit/dtlz56_generalized_positive_g_pf.py`](../scripts/audit/dtlz56_generalized_positive_g_pf.py)
checks exact rational position declarations,
reports the supporting objective and sine
power, and records a replayable symbolic
theorem identifier. Tests independently
evaluate the original hyperspherical
equations for DTLZ5/6 with
\(M=4,5,7,10\), all eligible supporting
objectives, very small positive \(g\),
and rational invalid/boundary examples.

This is a **set of sufficient strata**,
not a complete positive-\(g\) front
characterization. A stored objective-only
GT point must first establish independently
that its claimed decision coordinates
and \(g\) really produce that point.
Theorem application does not automatically
pass ADR 0059 method, environment or
result gates, GT component coverage,
or indicator fitness. No default GT
generator or public `assess_rf()` status
is changed.

### 3.6.3c. A nonzero first-angle interval of globally optimal positive-g points

The support construction of Section 3.6.3b can be
extended from the hyperplane \(x_1=0\) to a
**nonzero interval of first-angle positions**, with
a fully global, sufficient non-dominance condition.

Fix an original DTLZ5/6 problem with \(M\ge4\).
Take an independently feasible candidate at radial
\(r_y=1+g_y>1\), where its inner-angle position
variables satisfy one of the support patterns
(DTLZ56-PF5) for an objective
\(j\in\{1,\ldots,M-2\}\) with \(p=p_j\ge2\).
The first angle is now
\(\theta_1=\pi x_1/2\), with \(x_1\ge0\)
**not required to vanish**. Let

\[
c=y_M=r_y\sin\theta_1,\qquad
a(r)=\frac{\pi}{4r}.
\]

The supporting objective of the candidate equals

\[
y_j=\sqrt{r_y^2-c^2}\,\sin^p a(r_y).
\tag{DTLZ56-PF8}
\]

For any hypothetical strictly dominating feasible
\(z\), nonnegative norm ordering gives
\(1\le r_z<r_y\), while the last objective cap
requires \(0\le z_M\le c\). If \(c<1\), then

\[
z_j\ge \sqrt{r_z^2-c^2}\,\sin^p a(r_z)
=: H_p(r_z;c).
\tag{DTLZ56-PF9}
\]

The inequality follows because the candidate's
\(j\)-th objective consists of \(\cos\theta_1\)
and precisely \(p\) constrained inner-angle
sine/cosine factors; each such factor is at
least \(\sin a(r_z)\). Moreover
\(r_z\cos\theta_1(z)=\sqrt{r_z^2-z_M^2}
\ge\sqrt{r_z^2-c^2}\).

**Strict global monotonicity condition.** With
\(t=\pi/(4r)\), logarithmic differentiation
of \(H_p(r;c)\) gives

\[
r\frac{\partial}{\partial r}\log H_p(r;c)
=\frac{r^2}{r^2-c^2}-p\,t\cot t.
\tag{DTLZ56-PF10}
\]

For every \(r\ge1\) and \(0\le c<1\),

\[
\frac{r^2}{r^2-c^2}\le\frac{1}{1-c^2},
\qquad
p\,t\cot t\ge \frac{p\pi}{4}.
\tag{DTLZ56-PF11}
\]

The second inequality follows from the fact
that \(t\cot t\) decreases in \(t\) on
\((0,\pi/4]\), while \(t=\pi/(4r)\le\pi/4\).
Consequently, the **strict sufficient condition**

\[
\boxed{\quad c^2<1-\frac{4}{p\pi}\quad}
\tag{DTLZ56-PF12}
\]

makes \(H_p(r;c)\) strictly decreasing on the
**entire domain \(r\ge1\)**. Thus every
hypothetical dominator obeys

\[
z_j\ge H_p(r_z;c)>H_p(r_y;c)=y_j,
\]

a contradiction. Every candidate meeting the
support pattern and (DTLZ56-PF12) is globally
Pareto-optimal for its original problem, even
with \(x_1>0\), for the **entire open range**
\(0\le g_z<g_y\). The result also contains the
previous \(x_1=0\) strata as a special case.

**Exact-rational implementation without approximate
trigonometry.** The independent helper
[`scripts/audit/dtlz56_positive_g_open_first_angle.py`](../scripts/audit/dtlz56_positive_g_open_first_angle.py)
uses exact rational declarations of \(x_1\)
and \(g_y\), the original support-pattern
checker, and certified rational bounds
\(\pi_{\rm lo}<\pi<\pi_{\rm hi}\) from Machin's
identity. Since \(0\le\sin\theta_1\le\theta_1\),

\[
c^2\le B^2,\qquad
B=\frac{r_y\pi_{\rm hi}x_1}{2}.
\]

The machine-readable proof is accepted only if

\[
\boxed{\quad B^2<
1-\frac{4}{p\pi_{\rm lo}}\quad,}
\tag{DTLZ56-PF13}
\]

which is **strictly stronger** than
(DTLZ56-PF12), and is decided through
exact rational arithmetic. The lossless
hexadecimal certificate records the rational
strict margin and all supplied positions.
An independent replay procedure recomputes
the complete inequality. A failure to satisfy
the conservative bound returns `unverified`:
the candidate may still be Pareto-optimal and
the result must never be interpreted as
a proof of domination.

New tests check nonzero \(x_1\) for all
supporting objectives at \(M=4,5,7,10\),
both original distance functions, very small
positive \(g\), strict global bound behavior,
tampering, invalid inputs and safe abstention.
The independent finite-trigonometric sanity
checks are not premises of the proof.

As for earlier theorems, scientific
application to a stored **objective-only**
GT row requires separately verified
original decision-to-objective alignment,
feasible \(g\), source/environment/result
provenance and adequate finite-reference
coverage under ADR 0059. This is a
sufficient global membership certificate for
a **wider positive-dimensional subset**
of the original front, not a complete
characterization for arbitrary \(M\ge4\).

### 3.6.4. Theorem 3 — exact global Pareto criterion using only scalar g

Let \(y\) be any feasible objective vector and let
\(g_y=\|y\|_2-1\). Define the feasible objective image at radius
parameter \(g\) by

\[
\mathcal F(g)=\{(1+g)H_M(\theta):
\theta_1\in[0,\pi/2],\
\theta_i\in[a(g),b(g)]\ (i\ge2)\}.
\]

**Theorem (necessary and sufficient).**

\[
\boxed{
y\in PF
\iff
\nexists\,g\in[0,g_y),\
z\in\mathcal F(g)\ \text{with }z_i\le y_i
\text{ for all }i.
}
\tag{DTLZ56-4}
\]

**Proof, forward direction.** If such \(g\) and \(z\) exist,
then \(g<g_y\) gives
\(\|z\|_2=1+g<1+g_y=\|y\|_2\). Therefore \(z\ne y\).
Together with \(z\le y\), this implies strict Pareto
dominance of \(y\), contradicting \(y\in PF\).

**Proof, reverse direction.** If \(y\notin PF\), there exists
a feasible dominator \(z\le y\) with at least one strict
coordinate inequality. Nonnegativity implies
\(\|z\|_2<\|y\|_2\). By (DTLZ56-1),
\(g(z)=\|z\|_2-1<g_y\), establishing precisely the point
excluded by the right-hand side. \(\square\)

This theorem is **exact for every supported \(M,N\)** under
the original DTLZ5/6 equations. It reduces a global comparison
over decision vectors to **one continuous scalar \(g\) plus an
exact fixed-\(g\) feasibility predicate**. It neither presumes
convexity nor mistakes the minimal-radius necessary condition
for a proof of Pareto efficiency.

A particularly important consequence is the **open endpoint**
\(g<g_y\). Inspecting only \(g\le g_y-\delta\) for any
\(\delta>0\) leaves the interval \((g_y-\delta,g_y)\)
unresolved. An arbitrarily small improvement may still
dominate the candidate. Conversely, for \(g_y=0\) the search
domain is empty, recovering Theorem 2.

### 3.6.5. Theorem 4 — exact feasibility predicate at a fixed g

Fix a feasible \(g\) and a nonnegative objective-space cap
\(y=(y_1,\ldots,y_M)\). The predicate

\[
D(g;y)\ \Longleftrightarrow\
\exists\,z\in\mathcal F(g): z_i\le y_i\quad\forall i
\tag{DTLZ56-5}
\]

has a deterministic **\(O(M)\)** decision procedure in exact
real arithmetic, without discretizing any angle.

**Construction.** Start with residual hyperspherical radius
\(R=1+g\). The last objective is \(z_M=R\sin\theta_1\), where
\(\theta_1\in[0,\pi/2]\). Allocate the largest permissible
value \(z_M=\min(y_M,R)\); the remaining radius becomes
\(R\leftarrow\sqrt{R^2-z_M^2}\). For the subsequent objectives
\(j=M-1,M-2,\ldots,2\), each relevant angle lies in
\([a(g),b(g)]\). At current radius \(R\), feasibility
requires

\[
R\sin a(g)\le y_j.
\tag{DTLZ56-6}
\]

If (DTLZ56-6) fails, return infeasible. Otherwise allocate

\[
z_j=\min\big(y_j,R\sin b(g)\big),\qquad
R\leftarrow\sqrt{R^2-z_j^2}.
\tag{DTLZ56-7}
\]

After processing those coordinates, return feasible exactly when
\(R\le y_1\).

**Why greediness is exact.** At each step every allowed choice
is a nonnegative contribution bounded by both its objective cap
and the angular interval. The largest contribution leaves the
smallest nonnegative residual radius. For every later coordinate,
a smaller residual weakly decreases its minimum permissible
contribution and does not make the remaining objective caps
harder to satisfy. Thus, if the greedy choice fails to satisfy
a remaining cap, any smaller preceding allocation would fail
as well. Conversely, each allocation is realizable by an
allowed angle, so a successful recursion constructs a feasible
vector in \(\mathcal F(g)\). \(\square\)

For \(M=2\), there are no constrained inner angles and the
intermediate loop is empty. This predicate is independently
represented in
[`scripts/audit/dtlz56_fixed_g_dominance_oracle.py`](../scripts/audit/dtlz56_fixed_g_dominance_oracle.py).
Floating-point implementations require slack near angle/radius
boundaries; passing finite tests is not equivalent to directed-rounded
certification of (DTLZ56-5).

### 3.6.5a. Corollary — squared-energy fixed-g feasibility recurrence

The fixed-\(g\) predicate of Theorem 4 admits an **equivalent
exact-real recurrence without intermediate square roots**. This
reformulation is useful when constructing independently verified
numerical enclosures, but does not itself certify floating-point
computations.

Put \(r=1+g\), \(a=\pi/(4r)\), and
\(\beta(g)=\sin^2(a)\). The upper constrained angular limit
is \(b=\pi/2-a\), so \(\cos^2(b)=\beta\).
If \(y_M\ge r\), choose \(\theta_1=\pi/2\);
the last-axis point fits every nonnegative cap.

Otherwise, after greedily allocating \(z_M=y_M\), define
the **squared residual** \(q=r^2-y_M^2>0\).
Process \(j=M-1,M-2,\ldots,2\). The necessary
minimum contribution \(z_j=\sqrt q\sin a\)
fits the cap precisely when

\[
q\beta(g)\le y_j^2.
\tag{DTLZ56-17}
\]

If it does not fit, the candidate caps are infeasible at
this \(g\). If it fits, maximize the feasible contribution:
\(z_j=\min(y_j,\sqrt q\sin b)\). The squared residual
after this allocation is exactly

\[
q_{\mathrm{new}}
=q-\min(y_j^2,q\sin^2 b)
=\max\bigl(q-y_j^2,\ q\beta(g)\bigr).
\tag{DTLZ56-18}
\]

After the inner objectives have been processed,
the remaining first objective fits if and only if
\(q\le y_1^2\). For \(M=2\), the inner loop is
empty.

**Proof.** The minimum and maximum angle bounds,
monotonicity of sine on \([0,\pi/2]\), and
Theorem 4's optimal greedy allocation establish
(DTLZ56-17). Squaring the nonnegative admissible
contributions and applying the Pythagorean residual
identity establishes (DTLZ56-18). Each step is
equivalent to Theorem 4's exact-real construction,
so the final first-coordinate condition is also
necessary and sufficient. \(\square\)

This exposes a fixed-\(g\) decision predicate built
from nonnegative arithmetic, comparisons, one
\(\sin^2\) expression and \(\max\). In particular,
the original repeated floating-point square-root
recursion is **not necessary** for the fixed-\(g\)
decision. A future validated interval evaluator can
enclose the sine term and all squared quantities,
while explicitly marking uncertain comparisons.

The independent research implementation
[`scripts/audit/dtlz56_energy_recurrence.py`](../scripts/audit/dtlz56_energy_recurrence.py)
returns only `numerically_feasible` or
`numerically_infeasible` **observations** and
records `scientific_status=unverified`. New tests
compare it to an independently written original
angle/length construction at \(M=2,3,4,5,10\),
including singular-axis boundaries. These are
ordinary floating-point consistency tests, not
directed-rounding proofs.

**Conservative continuous-interval extension.** For any
closed interval \([L,U]\subseteq[0,g_{\max}]\),
the functions \(r(g)^2=(1+g)^2\) and
\(\beta(g)=\sin^2(\pi/(4(1+g)))\) are respectively
increasing and decreasing. For every \(g\in[L,U]\),

\[
q_0(g)\ge q_0^-=
\max\{0,(1+L)^2-y_M^2\},\qquad
\beta(g)\ge\beta^-=
\sin^2\!\left(\frac{\pi}{4(1+U)}\right).
\tag{DTLZ56-19}
\]

The maps \(q\beta\) and
\(\max(q\beta,q-y_j^2)\) are nondecreasing
in nonnegative \(q,\beta\). Consequently the
fixed-\(g\) recurrence admits a conservative
interval **lower bound**, using
\(q_0^-\) and \(\beta^-\) throughout. If
\(q^-\beta^->y_j^2\) at an inner objective,
or the final \(q^->y_1^2\), every
\(g\in[L,U]\) is infeasible. Otherwise the
interval is **unresolved**: the optimistic
lower bound cannot prove that a feasible
dominator exists. This implication holds in
exact real arithmetic, including degenerate
intervals and coordinate singularities.

The independent
`observe_interval_energy_exclusion()` helper
in the same module implements this conservative
recurrence. Its `numerically_excluded` outcome
is **not a certified exclusion**, because
ordinary floating-point evaluation has not yet
established outward error enclosures. In
particular, for a candidate at \(g_y>0\),
checking \([0,g_y-\delta]\) cannot resolve
the open interval \((g_y-\delta,g_y)\);
even applying the bound to \([0,g_y]\)
typically remains unresolved because it
contains the original feasible candidate.

**Exact-rational interval exclusion (research implementation).**
The new independent helper
[`scripts/audit/dtlz56_rational_interval.py`](../scripts/audit/dtlz56_rational_interval.py)
evaluates the conservative exclusion implication
(DTLZ56-19) with exact Python rational arithmetic.
It does **not** call hardware sine or use heuristic
floating-point slacks. Instead, it constructs
provable rational upper and lower bounds on
\(\pi\), using Machin's identity

\[
\pi=16\arctan(1/5)-4\arctan(1/239)
\tag{DTLZ56-20}
\]

and alternating rational \(\arctan\) series.
For \(0\le t\le\pi/4<1\), an even number
of terms of the alternating sine Taylor
series gives a rigorous lower bound on
\(\sin t\). Combining these bounds with
the monotonicity of sine on this domain
gives an **exact-rational lower bound**
on \(\beta(g)\) throughout \([L,U]\).

The lower squared-residual recurrence
then uses only exact rational addition,
multiplication, subtraction, \(\max\)
and strictly positive comparisons. If
a lower bound proves \(q^-\beta^->y_j^2\),
or the final \(q^->y_1^2\), **no feasible
original DTLZ5/6 objective vector with
any \(g\in[L,U]\) satisfies the supplied
caps**. If strict separation cannot be
proved, the method returns `unresolved`,
even if an ordinary floating-point
implementation happens to report infeasibility.

Floating-point **inputs** supplied to
this helper are first converted to their
exact binary-rational values. The
conclusion therefore concerns those
precisely specified objective caps
and interval endpoints. It is independent
of the host machine's BLAS, libm and
floating-point trigonometric behavior.

The machine-readable result states
`rigorously_excluded` or
`unresolved`, the rational interval,
the failed objective and the exact
positive rational separation (numerator and denominator encoded
as hexadecimal integers to avoid Python's decimal-digit conversion
limit). It
retains `scientific_certification=unverified`:
a sound partial interval exclusion is
not an independent proof that the
candidate \(y\) is a feasible original
GT point, nor a complete exclusion
of \([0,g_y)\), nor a demonstration of
finite GT coverage or indicator fitness.
Source- and result-bound acceptance
under ADR 0059 remains required.

**Bounded, replayable continuous-domain partitions.**
The independent
[`dtlz56_rational_partition.py`](../scripts/audit/dtlz56_rational_partition.py)
builds a binary partition of a **specified closed**
\(g\)-interval with exact rational endpoints.
Each excluded leaf stores a separate strict-rational
certificate from the preceding oracle; unresolved
leaves, including those caused by the explicit node
or depth budget, retain their exact endpoints.
Because adjacent leaves share their endpoints and
their union covers the specified input range,
**a complete partition of excluded leaves proves
the absence of dominated feasible points throughout
that closed interval for the exact supplied objective
caps**. A separate replay method recomputes every
strict inequality from those caps and verifies
continuous endpoint coverage rather than trusting
the stored exclusion labels or margins.

Rational split endpoints are retained exactly
(in particular, not converted to binary floats
when the denominator becomes large). Their
serialized form uses hexadecimal numerator
and denominator. The implementation has finite
node and recursion-depth budgets and never
interprets exhaustion or unresolved leaves as
an absence of possible dominators. It preserves
the original distinction between a mathematical
exclusion of the examined domain and a certified
**GT membership** result.

**Open-endpoint limitation:** even a replay-verified
exclusion of \([0,g_y-\delta]\) does not prove the
absence of dominators for \(g_y-\delta<g<g_y\).
Choosing \(\delta\) smaller or increasing the
partition budget is not a substitute for an exact
endpoint argument. The routine therefore exposes
only `rigorously_excluded_closed_range` or
`unverified`; it never emits a global Pareto
membership `pass`. Candidate feasibility,
sample coverage and all ADR 0059 result/environment
gates remain separate obligations.

**Crucial remaining difficulty:** a test at one
fixed \(g\), even if rigorously evaluated, cannot
prove \(\neg D(g;y)\) for every
\(0\le g<g_y\). Full positive-\(g\)
Pareto certification for \(M\ge4\) still needs
a mathematically exhaustive treatment of the
continuous scalar domain and its open endpoint.
Neither this corollary nor the new helper changes
public `assess_rf()` status, numerical baselines
or any accepted certification gate.

### 3.6.6. Theorem 5 — sound continuous-interval *relaxation*

For any \(0\le L\le U\le g_{\max}\), the angular domain is
**nested**: \([a(g),b(g)]\subseteq[a(U),b(U)]\)
whenever \(g\in[L,U]\). Consider a hypothetical
\(z\in\mathcal F(g)\) for some \(g\in[L,U]\). Radially
contracting \(z\) to

\[
z'=\frac{1+L}{1+g}z
\]

preserves every angular coordinate and moves to radius
\(1+L\), which is no greater in any nonnegative coordinate.
The contracted vector belongs to the **optimistically
relaxed** spherical patch of radius \(1+L\) with inner
angles in \([a(U),b(U)]\). Therefore

\[
\left(
\text{no point of the relaxed patch lies below }y
\right)
\Longrightarrow
\neg D(g;y)\quad\forall g\in[L,U].
\tag{DTLZ56-8}
\]

**Proof.** If a true fixed-\(g\) feasible vector \(z\le y\)
existed in the interval, the radial contraction would be
a member of the relaxed patch with \(z'\le z\le y\).
This contradicts its infeasibility. \(\square\)

This is an **exact real-arithmetic implication** that justifies
covering a continuous \(g\)-interval through branch-and-bound
rather than checking an arbitrary grid of \(g\) values. The
relaxed patch may admit vectors that are not feasible at any
actual \(g\in[L,U]\); in that case the branch-and-bound may
need more subdivisions or remain unresolved. *Optimistic
relaxation cannot, by itself, prove the existence of a true
dominator.* Any positive witness must instead be reconstructed
and checked against (DTLZ56-1)–(DTLZ56-2).

### 3.6.7. Theorem 6 — exact dominance by the entire g=0 curve

For \(M\ge2\), write the analytical \(g=0\) Pareto curve as

\[
C(t)=\big(a_1\cos t,\ldots,a_{M-1}\cos t,\sin t\big),
\quad t\in[0,\pi/2],
\]

where \(a_1=2^{-(M-2)/2}\) and
\(a_j=2^{-(M-j)/2}\) for \(2\le j\le M-1\).
For an arbitrary **nonnegative** objective vector \(y\),
the curve contains a weakly dominating vector if and only if

\[
y_j\ge a_j\sqrt{1-\min(y_M,1)^2}
\quad\text{for all }j=1,\ldots,M-1.
\tag{DTLZ56-9}
\]

**Proof.** The last coordinate constraint
\(\sin t\le y_M\) bounds the feasible angle by
\(t\le\arcsin(\min(y_M,1))\). Every other coordinate
of \(C(t)\) is a nonnegative multiple of \(\cos t\),
which decreases as \(t\) increases in the prescribed
interval. Thus the largest admissible angle minimizes
**all** those coordinates simultaneously, producing
(DTLZ56-9). If \(y_M\ge1\), the endpoint \(t=\pi/2\)
has zero first \(M-1\) coordinates and the same
formula applies. \(\square\)

This test is **necessary and sufficient for weak
dominance by the complete \(g=0\) curve**, not for
global Pareto membership against all positive-\(g\)
feasible points. A point outside the curve's
dominance region may still be dominated by a
positive-\(g\) point. This distinction was essential
to the diagnosis in issue #65; it prevents mistaking
a dense or continuously checked \(g=0\) reference
for the full original PF.

**Implemented independent check.** The module
[`_dtlz56_g0_curve.py`](../moeabench/mops/_dtlz56_g0_curve.py)
constructs the complete-curve candidate with
`t=asin(min(y_M,1))` directly from the analytical
coefficients in (DTLZ56-9), without sampling `pf()`, `ps()`,
or calling the original evaluator or production scalarizer.
If the reconstructed curve vector lies strictly inside the
candidate's first (M-1) objective caps by a declared numerical
safety margin, and the candidate has positive radial (g),
it reports a provisional **dominance witness**. If a cap
fails the complete-curve inequality by more than tolerance,
it reports `no_curve_dominator`; boundary cases remain
`unverified`. These are finite-arithmetic outcomes,
not directed-rounded interval certificates.

The structured `mop.assess_rf()` result includes
`curve_dominance` and its numerical witness count and rows
for original DTLZ5/6; `mop.report()` includes the same
evidence for an existing calibrated RF. **Its scientific
status stays `unverified`** until the numerical result has
passed the ADR 0059 environment and output gates. In
particular, finding no point on the `g=0` curve that
dominates (y) does **not** establish global efficiency
against the positive-(g) feasible image.

### 3.6.7a. Exact-rational decision for complete g=0-curve dominance

The complete-curve criterion (DTLZ56-9) can be decided
**without a numerical square root, trigonometric evaluation,
or a nonzero tolerance**, when the input objective caps are
specified as rational numbers.

Let \(c=\min(y_M,1)\), and assume all \(y_j\ge0\).
Since the two sides of (DTLZ56-9) are nonnegative,
the necessary-and-sufficient conditions are exactly

\[
 y_j^2\ge a_j^2(1-c^2),
 \qquad j=1,\ldots,M-1,
 \tag{DTLZ56-9a}
\]

where \(a_1^2=2^{-(M-2)}\) and
\(a_j^2=2^{-(M-j)}\) for \(2\le j\le M-1\).
Every coefficient is dyadic rational. Hence the predicate
requires only exact rational products and comparisons.

If all inequalities hold and \(\|y\|_2^2>1\),
the constructed \(g=0\) vector has unit norm and
is componentwise no larger than \(y\); it must be
strictly different from \(y\) and therefore **strictly
dominates** it. This applies to angular-boundary
candidates and a dominating direction different from
the candidate's original ray. If \(\|y\|_2^2=1\),
a curve fit gives only weak dominance and cannot be
promoted to strict membership rejection. If any
inequality fails, the **entire \(g=0\) curve** is
excluded as a dominator, but a positive-\(g\)
dominator may still exist for original \(M\ge4\).

The independent helper
[`scripts/audit/dtlz56_exact_g0_curve.py`](../scripts/audit/dtlz56_exact_g0_curve.py)
implements this predicate with `Fraction` and returns
a losslessly encoded rational comparison and a
replayable result. Ordinary float inputs are
interpreted as their exact binary-rational values.
The test is mathematically exact **for those values**,
including arbitrarily small rational strict
separations. As with all objective-only tests, an
actual GT row must separately pass the original
feasible-image/decision alignment oracle before
a conditional dominance result can justify a
scientific rejection. The helper does not change
the public assessment's scientific status.

The **still-unsolved** part of the open-endpoint
problem comprises the candidates on minimal
same-ray radial boundaries for which the complete
\(g=0\) curve does not dominate them. A globally
sufficient oracle must also decide possible
different-ray dominators with \(0<g'<g_y\),
including as \(g'\uparrow g_y\).

### 3.6.8. Theorem 7 — global Chebyshev scalarization and Pareto tie-breaking

Let \(w\in\mathbb R_{>0}^M\) be a positive vector
of objective weights. Consider the **global**
weighted Chebyshev problem over the entire original
feasible decision domain:

\[
t^\star(w)=
\min_{x\in[0,1]^N}\max_{1\le i\le M}\frac{f_i(x)}{w_i}.
\tag{DTLZ56-10}
\]

**Coverage of strictly positive Pareto vectors.**
For any globally Pareto-optimal \(y\in\mathbb R_{>0}^M\),
choose \(w=y\). Its own feasible realization gives
\(t^\star(w)\le1\). If the global optimum were strictly
less than one, some feasible vector would improve
**every** objective relative to \(y\), contradicting
Pareto optimality. Hence \(t^\star(y)=1\), and \(y\)
is itself a global minimizer. Consequently the union
of global minimizers over positive weights includes
every strictly positive Pareto vector, without any
convexity assumption.

**Safe tie-breaking.** Select a global minimizer of
(DTLZ56-10) having the **smallest \(g\)** among all
global minimizers with the same optimal value.
It is Pareto-optimal. Otherwise a feasible
dominator would have Chebyshev value no greater
than the global optimum, hence would also be a
global minimizer; by Theorem 3, its strictly
smaller norm would give strictly smaller \(g\),
contradicting the tie-break. \(\square\)

The *global* qualifier is essential: a locally
minimized scalarization value or a solver that
stops at a finite numerical tolerance does not
automatically certify its objective vector as
Pareto-optimal. Zero-weight or zero-objective
boundary cases are **not** covered by this
strictly positive weight construction; such
points require direct boundary checks or a
separate limiting argument.

The production full-front sampler corrected in
[#65](https://github.com/monacofj/moeabench/issues/65)
uses bounded scalarization to **construct finite
candidate references**, while the independent
global criterion of Theorem 3 and its audits
in #175 are used to **check** objective-space
dominance without trusting the same production
scalarizer as an oracle. The mathematical
coverage theorem does not guarantee that any
fixed collection of weights or any finite point
budget covers every relevant component at an
acceptable resolution.

### 3.6.9. What has and has not been certified numerically

Three **separate layers** implement these results:

| Layer | Implemented independent code | What is established | What remains unresolved |
|---|---|---|---|
| Feasible-image and same-ray audit | `moeabench/mops/_dtlz56_independent_audit.py` | Feasible angular/radial constraints; minimal-\(g\) lower bound; pointwise \(g=0\) proof; rejection of radially dominated candidates | Global efficiency of positive-\(g\) minimal-radius candidates |
| Objective-coordinate margin exclusion | `moeabench/mops/_dtlz56_dominance_bounds.py` | Numerically excludes a dominator that improves any coordinate by at least a selected \(\delta_f>0\), across all \(g\) intervals examined | Improvements below \(\delta_f\); formal directed-rounding guarantees |
| Radial-gap global audit | `moeabench/mops/_dtlz56_global_radius.py` | Searches the continuous **closed** subinterval \(0\le g\le g_y-\delta_g\); records a reconstructed numerical witness, optimistic interval exclusion, or unresolved budget | The open interval \(g_y-\delta_g<g<g_y\); directed-rounding and full source-bound environment verification |

The **global mathematical criterion** (DTLZ56-4) is exact.
**Its current executable implementation is not an exact
zero-gap oracle.** In particular, an interval discarded using
ordinary IEEE floating-point arithmetic with an outward
heuristic slack is **not** a formal interval-arithmetic
certificate; comparisons near a boundary can depend on
rounding, transcendental functions, BLAS/libm and platform.
The current audit appropriately preserves
`global_dominance.status = "unverified"` and full-original
DTLZ5/6 `validity.status = "unverified"` for \(M\ge4\),
even when all checked finite-gap intervals were numerically
excluded. A reconstructed dominance witness is actionable
evidence that requires independent feasibility verification,
not automatic promotion to a portable certificate.

Users may request these additional read-only measurements explicitly:

```python
mop = mb.mops.DTLZ5(M=4)
candidate = mop.assess_rf(
    n_points=32, probes=128,
    dominance_margin=0.01,          # coordinate improvement >= 0.01
    dominance_max_intervals=4096,
    dominance_g_gap=1e-4,           # radial improvement >= 0.0001
    dominance_g_max_intervals=8192,
)
print(candidate.validity.to_dict())
print(candidate.dominance.to_dict())
print(candidate.global_dominance.to_dict())
```

Both optional audits also appear in `mop.report(...)`
when explicitly requested for an already calibrated RF.
Neither changes the MOP, GT, calibration sidecar or
historical regression baseline. They are disabled by default
because their cost scales with points and interval subdivisions.

The next **mathematical** task in [#175](https://github.com/monacofj/moeabench/issues/175)
is a *zero-gap* decision method for (DTLZ56-4), including
precise treatment of the open boundary \(g\uparrow g_y\).
The next **numerical** task is to implement its conclusions
with independently checked, directed-rounded interval
bounds (or another demonstrably rigorous decision procedure)
and certify the execution environment and resultant artifacts
under [ADR 0059](adr/0059-gt-quality-measurement-and-acceptance.md).
Only then can the front membership of positive-\(g\) points
be promoted beyond `unverified`; **finite-sample coverage,
regularity, component completeness and indicator sensitivity
still require their separate certification gates**.

### 3.6.10. Independent decision-space witnesses and limits

A GT is generally saved as a cloud of **objective** vectors;
those coordinates alone cannot establish that any **feasible
decision** actually produced them. For original DTLZ5/6,
`assess_rf()` now accepts an explicitly aligned
`decision_reference`, in addition to the objective
`reference`:

```python
mop = mb.mops.DTLZ5(M=4)
decisions = ...  # exact rows whose objective evaluations formed the GT
objectives = ... # matching rows, in the same order
a = mop.assess_rf(
    reference=objectives,
    decision_reference=decisions,
)
print(a.feasibility.to_dict())
# With an existing, explicitly calibrated objective GT:
mop.report(decision_reference=decisions)
```

The independently implemented
[`_dtlz56_decision_witness.py`](../moeabench/mops/_dtlz56_decision_witness.py)
checks every supplied decision against the original
\(x\in[0,1]^N\) bounds, independently computes the exact
DTLZ5 or DTLZ6 distance function and angular transform in
(DTLZ56-1)–(DTLZ56-2), reconstructs the objective vector, and
compares it row-for-row with the claimed GT using the declared
numerical tolerance. It does **not** invoke the production
`evaluation()`, `ps()`, `pf()`, or scalarizer.

A `feasibility.status="pass"` certifies the **stated
decision/objective correspondence within the numerical
tolerance** for the original DTLZ5/6 equations, **not**
the global Pareto efficiency of those points, which is
governed independently by (DTLZ56-4). Incorrect row
alignment, missing decisions, bounds violations and
objective mismatches must not be hidden by merely
rechecking finite objective-space nondominance.

The witness is optional, read-only and has to be
**supplied explicitly**. For on-demand
`n_points` samples, decision correspondence is
not assumed automatically: use an explicit
`reference` and matching decisions instead.
The reporting method similarly never regenerates a
PS or changes an existing calibration sidecar.
Other MOPs may have their declared decision bounds
checked, but without a verified independent
equation/constraint oracle, their general
`feasibility` remains `unverified`.
Independent replay, constrained decision equations
for other families and platform-certified numerical
comparison remain separate #175 obligations.

### 3.6.11. Theorem 8 — sufficient zero-gap local dominance by a feasible differential path

The exact global condition (DTLZ56-4) has an open endpoint
\(g\uparrow g_y\), which cannot be certified by increasing
the resolution of an ordinary positive-gap search. There is,
however, a separate **constructive sufficient condition for
non-Pareto-optimality** that works without prespecifying any
positive radial improvement.

Write the original feasible objective parameterization as
\(F(g,u)\), with \(u=(x_1,\ldots,x_{M-1})\in[0,1]^{M-1}\)
and \(g\in[0,g_{\max}]\), as in (DTLZ56-1)–(DTLZ56-2).
At a feasible candidate with \(g_0>0\) and position \(u_0\),
choose a one-sided path

\[
u(g)=u_0+(g-g_0)v,\qquad g\le g_0.
\tag{DTLZ56-11}
\]

For this path to remain in the original position bounds
for all sufficiently small reductions of \(g\), the
direction \(v\) must satisfy

\[
v_i\le0\quad\text{when }u_{0,i}=0,\qquad
v_i\ge0\quad\text{when }u_{0,i}=1,
\tag{DTLZ56-12}
\]

with no sign restriction when \(0<u_{0,i}<1\).
The distance variables can independently realize every
nearby \(g\ge0\) using the constructions in Section 3.6.1.

**Theorem (strict differential sufficiency).** If such a
feasible \(v\) exists with

\[
\left.
\frac{dF_j(g,u(g))}{dg}\right|_{g=g_0}
>0\quad\text{for every }j=1,\ldots,M,
\tag{DTLZ56-13}
\]

then the candidate is **not** globally Pareto-optimal:
there exists a feasible \(g'<g_0\), arbitrarily close
to \(g_0\), with

\[
F_j(g',u(g'))<F_j(g_0,u_0)\quad\forall j.
\]

**Proof.** For \(g_0>0\), the original spherical map and
its angle formulas are continuously differentiable in
a neighborhood of \((g_0,u_0)\). By (DTLZ56-12), the
path is feasible for sufficiently small positive
\(\varepsilon\) with \(g'=g_0-\varepsilon\ge0\).
By (DTLZ56-13) and continuity of every derivative,
each objective is strictly increasing with \(g\)
throughout some left-neighborhood of \(g_0\) along
the path. Consequently reducing \(g\) strictly
decreases **all** objectives, furnishing a feasible
dominator. \(\square\)

An equivalent **linear feasibility problem** follows
from differentiating the original equations:

\[
\frac{dF}{dg}=b(g_0,u_0)+A(g_0,u_0)v.
\]

Here \(b\) contains the radial derivative and
the fixed-position angular derivatives, while
\(A\) contains the angular Jacobian multiplied
by the derivatives with respect to \(v\).
One can maximize a common derivative floor \(t\)
subject to

\[
b+Av\ge t\mathbf 1,\qquad
v\text{ obeys (DTLZ56-12)}.
\tag{DTLZ56-14}
\]

A strictly positive **mathematically verified** feasible
solution \(t>0\) establishes (DTLZ56-13).
A zero, negative, solver-failed or merely unverified
numerical value **does not prove global Pareto
optimality**: other feasible paths, nonlocal dominators
or higher-order improvements can exist.

The independent implementation
[`_dtlz56_local_descent.py`](../moeabench/mops/_dtlz56_local_descent.py)
uses product differentiation of the original
hyperspherical equations (avoiding divisions by
zero at coordinate boundaries), a bounded-variable
linear program to search for \(v\), and **directly
reconstructs a finite feasible objective-and-decision
witness** at some smaller \(g\). It is available
on request through

```python
audit = mop.assess_rf(
    reference=objectives,
    decision_reference=decisions,
    local_descent=True,
)
print(audit.local_descent.to_dict())
# Also: mop.report(decision_reference=decisions, local_descent=True)
```

The extra optimization cost is **opt-in** and requires
aligned decision witnesses; objective coordinates alone
do not preserve the necessary original position
variables. The public `local_descent.status` is
`unverified` at the **portable scientific certificate**
level, even when a strictly improving numerical
witness was found: the derivative calculation,
LP and trigonometric reconstruction use ordinary
floating point and have not been certified through
the three ADR 0059 gates. Such a witness is useful
actionable evidence against that candidate's
membership. Absence of a witness is **never**
a global Pareto certificate.

**Scope relative to the remaining blocker.** This
theorem rigorously identifies some candidates for
which dominance exists at arbitrarily small positive
\(g\)-gaps. It does **not** establish the complementary
zero-gap global nondominance needed to certify
every positive-\(g\) true-front point. A complete
method must still prove exclusion of all smaller
feasible \(g\), including the entire open endpoint
of (DTLZ56-4), or provide an equivalent independently
proved characterization.

## 4. DPF3: Mathematical Definition and Chaotic Thresholds

### 4.1. Essential objectives

In published DPF3, the first \(D-1\) position variables define the angles

\[
\theta_j=\frac{\pi}{2}x_j^{100},\qquad j=1,\ldots,D-1,
\]

and the distance function is

\[
g(x)=\sum_{i=D}^{N}(x_i-0.5)^2\geq0.
\]

Let \(H_D(\theta)\) denote a nonnegative \(D\)-coordinate unit hyperspherical vector, so that \(\|H_D(\theta)\|_2=1\). The essential objectives are

\[
\gamma(x)=(1+g(x))(\mathbf1-H_D(\theta(x))).
\]

The first \(D-1\) published objectives are the corresponding first coordinates of \(\gamma\). Its final essential coordinate is represented through a sequence of saturating projections that produce redundant objectives.

The **power 100** is fundamental: a uniform grid in \(x_j\) is very far from uniform in \(\theta_j\), leaving substantial regions of the PF underrepresented.

### 4.2. What are the “chaotic” parameters \(\eta\)?

DPF3 uses \(U=M-D\) threshold values \(\eta_1,\ldots,\eta_U\), which determine the **interval boundaries** of its redundant-objective projections. They are generated by a deterministic sequence of a nonlinear **logistic map**, of the form

\[
z_{n+1}=3.8z_n(1-z_n).
\]

“Chaotic” describes the nonlinear, sensitive behavior of that dynamical system. The thresholds are **not** independently randomized on every objective evaluation or solver run. Once fixed, they form part of the problem's mathematical definition.

The paper requires the thresholds to be **used in ascending order**. For example, values generated in the order \(0.34,0.85,0.47\) must be used as \(0.34,0.47,0.85\).

### 4.3. How do those thresholds affect the objectives?

Let \(t=\gamma_D\) be the final essential coordinate. The \(U+1\) projected objectives are

\[
\begin{aligned}
p_0(t)&=\min(t,\eta_1),\\
p_i(t)&=\min\{\max(t,\eta_i),\eta_{i+1}\},
\quad i=1,\ldots,U-1,\\
p_U(t)&=\max(t,\eta_U).
\end{aligned}
\]

With **ordered thresholds**, each interval of \(t\) affects one projected coordinate while the others remain constant. The crucial conservation identity is

\[
\sum_{i=0}^{U}p_i(t)=t+\sum_{j=1}^{U}\eta_j.
\]

It also allows us to recover the **order** of the essential coordinate from the projection vector: if all projected coordinates at \(t_a\) are less than or equal to those at \(t_b\), then necessarily \(t_a\le t_b\).

With unsorted thresholds, intervals can be inverted or overlap, some projections can become artificially constant, and the identity need not hold. The resulting objective functions and PF geometry can differ from the paper and affect quality indicators. Unsorted thresholds **alone** do not prove that every generated point becomes dominated.

### 4.4. What was wrong in the audited implementation?

The audited DPF3 implementation received a chaos sequence from **\`BaseDPF\`** and used it without enforcing the strictly ascending order required by the DPF3 paper. When \(M-D\ge2\), this may change the objective values. For \(M=3,D=2\), only one threshold exists, so that case's cardinality defect cannot be blamed on unsorted thresholds.

Comparing **identical** \(g=0\) decisions through the incumbent evaluator and an independent reconstruction of the published equations yielded the following **maximum per-coordinate differences in the tested samples**:

| DPF3 | Maximum observed difference |
|---|---:|
| \(M=3,D=2\) | 0 |
| \(M=5,D=2\) | 0.3844009575 |
| \(M=6,D=3\) | 0.3844009575 |
| \(M=7,D=4\) | 0.3844009575 |

These are **sample maxima**, not universal error bounds. Sorting a shared base-class generator indiscriminately would also risk changing other DPFs. A production correction must apply the DPF3-specific mathematical requirement without unintentionally altering other benchmarks.

### 4.5. Global proof of the published DPF3 PS and PF

Take a feasible decision \(y\) with \(g(y)=0\). Suppose a different feasible \(x\) strictly dominates \(y\). The ordered-projection identity would force the essential vector \(\gamma(x)\) to dominate \(\gamma(y)\). Since \(g(x)\ge0\), that would require the nonnegative unit vector \(H_D(\theta(x))\) to be componentwise at least \(H_D(\theta(y))\), with a strict improvement compatible with dominance.

However, **two nonnegative vectors of unit Euclidean norm cannot satisfy a strict componentwise ordering**: increasing any coordinate without decreasing another increases the norm. Hence a \(g=0\) point cannot be strictly dominated.

Conversely, for every feasible \(x\) with \(g(x)>0\), keep its angular parameters and set all distance variables to \(0.5\). The resulting feasible point has \(g=0\), and its essential objectives improve componentwise, strictly in at least one coordinate; the ordered projections preserve strict improvement in at least one output.

Thus, for the **published mathematical model**,

\[
\boxed{PS_{DPF3}=\{x:g(x)=0\}},\qquad PF_{DPF3}=F(PS_{DPF3}).
\]

The proof holds across valid intrinsic dimensions under the published hypotheses. It certifies the **complete continuous mathematical parameterization**, not the correctness of every software evaluator. See the [full proof](research/gt-issue119/gt-dpf3-global-pareto-proof-issue119.md).

## 5. DPF3: Numerical Cancellation, Finite Samples, and Geometric Coverage

### 5.1. Catastrophic cancellation in \(1-\cos(\theta)\)

For \(D=2\), the first essential objective uses

\[
1-\cos(\theta),\qquad\theta=\frac{\pi}{2}x_1^{100}.
\]

At small positive \(\theta\), \(\cos(\theta)\) is extremely close to 1. Under **float64**, it can round to exactly 1, making the subtraction return **zero** even though the true mathematical value is positive. This is **catastrophic cancellation**.

The trigonometric identity

\[
1-\cos(\theta)=2\sin^2(\theta/2)
\]

avoids subtracting nearly identical numbers and is more stable. For extremely small values, however, **underflow** can still produce zero when the result is below the representable range. Replacing one kernel therefore does not automatically resolve discretization or other objective-precision problems.

A **160-decimal-digit reference calculation** for 512 decision points found 511 mathematically positive first-objective values (the point \(x_1=0\) is exactly zero). Of those positive values:

| float64 expression | Mathematically positive values rounded to zero |
|---|---:|
| Direct \(1-\cos(\theta)\) | 423 |
| Stable \(2\sin^2(\theta/2)\) | 12 |

Counting the **true** zero at \(x_1=0\), the respective totals of numerical zeros are **424** and **13**. At a requested sample size of 128, the direct expression lost 105 of 127 mathematically positive results; the stable form lost three. Reports must distinguish **positive values lost** from the **total number of numerical zeros**.

Experimentally replacing only the first-component kernel improved the number of sample-nondominated points, but did **not** correct the unsorted thresholds, every other precision issue, or the sample's geometric distribution.

### 5.2. Nondominated filtering is not a GT generator

The audited DPF3 code returned approximately:

| Requested count | Decisions from ps() | Objectives returned by pf() |
|---|---:|---:|
| 128 | 128 | 23 |
| 512 | 512 | 88 |

These counts occurred for the investigated \(D=2\) cases with \(M=3\) or \(M=5\). The \`pf()\` method filtered an internally evaluated sample using **sample-relative nondominance**, reducing cardinality. Besides not proving **global** Pareto optimality, filtering destroys any automatic position-by-position correspondence between PS decision rows and the returned PF objectives.

### 5.3. A certified angular reference for D=2

Rather than uniformly sampling the decision parameter \(x_1\), sample the **actual hyperspherical angle**:

\[
\theta_i=\frac{i}{n-1}\frac{\pi}{2},
\qquad
x_{1,i}=\left(\frac{2\theta_i}{\pi}\right)^{1/100},
\quad i=0,\ldots,n-1.
\]

For \(D=2\), the published PF is **1-Lipschitz** in \(\theta\). Its ordered projections cannot increase geometric distances beyond the corresponding scalar change. Every angle is at most **half a grid step** away from a selected value, giving the **exact-real-arithmetic** bound

\[
\boxed{d_H(PF,GT_n)\le\frac{\pi}{4(n-1)}}.
\]

Distances use **unnormalized Euclidean objective space**. The bound concerns the exact image of the angular grid under the **published** model, with every point already proved to lie on PF. For \(n=128\) it is approximately **0.00618424**; for \(n=512\), **0.00153698**.

The independent candidate produced **128 and 512 distinct objective vectors**, respectively, in the tested \(M=3,5,10\) configurations, unlike the 23 and 88 points returned by the audited incumbent \`pf()\`. This is a **mathematically supported, reproducible candidate construction**, not merely a visually smoother plot.

### 5.4. Extending the bound to arbitrary intrinsic dimension

The angular parameterization \(H_D\) has mutually orthogonal angular partial derivatives, each with Euclidean norm at most 1. Hence the hyperspherical map is **1-Lipschitz** in its angular coordinates, and composing it with the ordered projections preserves that property.

An endpoint-inclusive **tensor grid** with \(k\) values along each of the \(D-1\) free angular axes has \(k^{D-1}\) nominal decision rows and guarantees, in exact real arithmetic,

\[
\boxed{d_H(PF,GT_k)\le
\frac{\sqrt{D-1}\,\pi}{4(k-1)}}.
\]

The bound does not depend on the number of redundant objectives \(M\), provided the published definition and ordered thresholds are respected. It is **conservative**, but applies to the full continuous PF, unlike distances observed at finitely many random probes.

Two limitations matter. First, nominal cost grows **exponentially** in \(D\), so tensor grids can become impractical at high intrinsic dimension. Second, hyperspherical parameterization singularities can map different decisions to the same objective vector, reducing effective cardinality.

| DPF3 | Values per angle | Grid decision rows | Exactly unique numerical objectives (float64) | Mathematical bound |
|---|---:|---:|---:|---:|
| \(M=5,D=3\) | 5 | 25 | 23 | 0.277680 |
| \(M=5,D=3\) | 9 | 81 | 75 | 0.138840 |
| \(M=6,D=4\) | 4 | 64 | 45 | 0.453450 |
| \(M=6,D=4\) | 7 | 343 | 266 | 0.226725 |

Those uniqueness counts are **numerical**, not proof of mathematical uniqueness. Spherical singularities identify different angular parameter combinations with the same objective vector, and rounding can introduce or conceal distinctions.

### 5.5. Precision of the inverse-angle transformation

To realize a desired angular grid point as a decision vector, the construction uses \(x_j=(2\theta_j/\pi)^{1/100}\). Storing \(x_j\) in float64 and reconstructing \(\theta_j\) through \(x_j^{100}\) introduces rounding.

With **100-decimal-digit mpmath calculations**, the studied cases showed angular discrepancies around **\(10^{-15}\) to \(10^{-14}\)** and similar objective-space round-trip discrepancies.

**An observed high-precision discrepancy is not a rigorous IEEE rounding-error enclosure.** The Hausdorff certificate holds for the **ideal exact-arithmetic grid**. A claim about a deployed float64 generator additionally requires conservative bounds on the inverse transform, power reconstruction, and objective evaluation. See the [D=2 proof](research/gt-issue119/gt-dpf3-d2-angular-cover-proof-issue119.md) and the [higher-dimensional proof and measurements](research/gt-issue119/gt-dpf3-nd-cover-and-acceptance-issue119.md).


## 6. DPF5: Mathematical Definition of Its Two Components

### 6.1. Dimensions and distance function

DPF5 has two branches of the Pareto front, conventionally labeled **P** and **D**. Branch P has intrinsic geometric dimension \(M-1\), whereas the degenerate branch D has intrinsic dimension \(D-1\). The published formulation requires \(N\ge M\).

Its distance function is

\[
g(x)=(x_M-x_1)^2+\sum_{i=M+1}^{N}(x_i-0.5)^2.
\]

Consequently \(g\ge0\). The condition \(g=0\) requires **\(x_M=x_1\)** and all variables \(x_i\), \(i>M\), to equal \(0.5\). The first \(M-1\) variables determine the position along the front.

### 6.2. Correct equations for P and D

Let \(H_q\) be the standard nonnegative **unit hyperspherical map** with \(q\) coordinates and \(q-1\) angular parameters.

On branch **P**, objective directions use a hypersphere of \(M\) coordinates and all \(M-1\) angles:

\[
u_P=H_M(\theta_1,\ldots,\theta_{M-1}),
\quad\theta_j=(\pi/2)x_j.
\]

On branch **D**, first construct

\[
h=H_D(\theta_1,\ldots,\theta_{D-1}).
\]

The first component \(h_1\), divided by \(\sqrt{M-D+1}\), is repeated \(M-D+1\) times; the other \(D-1\) coordinates are appended:

\[
u_D=(\underbrace{h_1/\sqrt{M-D+1},\ldots,
h_1/\sqrt{M-D+1}}_{M-D+1\ \mathrm{terms}},h_2,\ldots,h_D).
\]

Both maps satisfy \(u\ge0\) and \(\|u\|_2=1\). The published objective function is

\[
F(x)=(1+g(x))u(x)
\]

with the **strict branch definition**

\[
u(x)=
\begin{cases}
u_P(x),&x_1<1/3,\\
u_D(x),&x_1\ge1/3.
\end{cases}
\]

In particular, **\(x_1=1/3\) belongs to D**. This boundary can matter when a structured sampling grid includes that exact value, although a continuous random sampler almost never draws it.

### 6.3. A powerful independent spherical invariant

It follows from the published equations that

\[
\boxed{\sum_{i=1}^{M}f_i(x)^2=(1+g(x))^2}.
\]

The identity holds on both branches and for both \(g=0\) and \(g>0\). It is a useful **necessary** check for repeated or omitted angular coordinates, incorrect indexing, or wrong scale factors. By itself, it does **not** establish Pareto-optimality or sufficient finite sample coverage.

The audited DPF5 evaluator disagreed with the published P branch in several higher-dimensional configurations and with the published D branch in some configurations, notably intrinsic \(D=4\). It also assigned the exact equality case \(x_1=1/3\) to P instead of D.

### 6.4. Global proof of the published DPF5 PS and PF

For a point \(y\) with \(g(y)=0\), we have \(\|F(y)\|_2=1\). If a feasible \(x\) strictly dominated \(y\), nonnegativity of all objective coordinates would imply \(\|F(x)\|_2<1\). Yet every feasible point satisfies \(\|F(x)\|_2=1+g(x)\ge1\), a contradiction.

The same argument applies **across P and D**: a globally optimal point on one branch cannot be dominated by another feasible point from the other branch.

Conversely, for any \(x\) with \(g(x)>0\), preserve its first \(M-1\) position variables and construct a feasible decision \(y\) with \(y_M=y_1\) and \(y_i=0.5\) for \(i>M\). Then \(g(y)=0\), the branch and direction \(u\) remain unchanged, and

\[
F(x)=(1+g(x))F(y).
\]

Thus \(y\) strictly dominates \(x\). Therefore, for the **published model**,

\[
\boxed{PS_{DPF5}=\{x:g(x)=0\}},\qquad PF_{DPF5}=F(PS_{DPF5}).
\]

This proves global membership and completeness on **both** components and at their branch boundary. It does **not** prove that a particular finite sampler covers those components adequately. See the [full mathematical proof](research/gt-issue119/gt-dpf5-global-pareto-proof-issue119.md).

## 7. DPF5: Implementation Discrepancies and Effective Cardinality

### 7.1. Equation discrepancies across dimensions

Independent reconstruction found indexing errors and reuse of trigonometric expressions in the incumbent P branch for larger \(M\). With \(D=2\), interior branches matched the published equations at \(M=3\) and \(M=4\), but P diverged for \(M\ge5\). For intrinsic \(D=3\) or \(D=4\), additional cases diverged, including D at \(D=4\).

A check of the **maximum residual of the sum-of-squares invariant** for P with \(g=0\) found:

| \(M,D\) | Maximum residual, audited evaluator | Maximum residual, published reconstruction |
|---|---:|---:|
| \(3,2\) | \(2.22\times10^{-16}\) | \(2.22\times10^{-16}\) |
| \(5,2\) | 0.9943366 | \(4.44\times10^{-16}\) |
| \(6,3\) | 0.171273 | approximately zero at numerical precision |
| \(6,4\) | 0.314780 | approximately zero at numerical precision |

For branch **D** at \(M=6,D=4\), the maximum observed residual was approximately **0.321684**, while the independent reconstruction respected the identity. These are **equation defects**, not mere choices of PS sampling or filtering.

In trials with **\(g=0.04\)** and \(D=2\), the P branch discrepancy persisted. The maximum residual of the scaled spherical invariant was approximately **0.07764** at \(M=5\), **0.17928** at \(M=6\), and **0.49334** at \(M=10\). Thus the evaluator defect also exists **off** the Pareto set.

### 7.2. Far fewer unique objectives than requested

For \(M=3\), the audited \`DPF5.ps()\` generated a square grid with **\`floor(sqrt(n_points))\`** coordinates on each axis. Consequently:

| \(M=3,D=2\) | Requested decisions | Returned decisions | Unique objectives, audited evaluator | Unique objectives, published reconstruction |
|---|---:|---:|---:|---:|
| Example 1 | 128 | 121 | 51 | 51 |
| Example 2 | 512 | 484 | 190 | 169 |

The counts **190 and 169 are not contradictory**. They describe the **same decision grid**, evaluated under **two different definitions of the P/D boundary**. A grid with 22 values per axis contains \(x_1=1/3\). The incumbent evaluator sends those points to P; the published model sends them to D.

Under the published equations at requested count 512, **154 P decisions** produce 154 unique objectives, while **330 D decisions** produce only **15 unique objectives**. The degenerate branch therefore contains many distinct decisions mapping to the same objective vector.

### 7.3. Sample-relative dominance under the defective evaluator

For DPF5 with \(M=5,D=2\), of 512 generated decisions, **462 objective vectors were dominated within the sample** under the audited evaluation. Branch P had 183 decisions, 151 of which were dominated within P; counting dominance relationships across both branches increased the total to 462.

Re-evaluating those **same decisions** with the independent **published model** eliminated all 462 observed dominance cases, consistent with the theorem that every \(g=0\) point is globally Pareto-optimal.

This illustrates why **evaluator defects** must be distinguished from **sampler defects**. A sample can remain poorly distributed even after every generated point is mathematically optimal. Filtering alone cannot replace correct equations.

## 8. Covering Both Components of DPF5

### 8.1. What was actually measured?

The study evaluated **unchanged decision samples from the incumbent generator** under the **independent published DPF5 equations**. Independent probe decisions were generated separately on P and D. For each branch, the Euclidean objective-space distance to the nearest **same-branch** unique sampled objective was measured. Separating the branches prevents many D points from concealing missing coverage on P.

Finite-probe medians and maxima describe **tested configurations**. They are not certified upper bounds on the continuous Hausdorff error.

| \(M,D\) | Actual PS rows, requested 512 | Distinct published objective vectors | P median | P observed maximum | D median | D observed maximum |
|---|---:|---:|---:|---:|---:|---:|
| \(3,2\) | 484 | 169 | 0.02977 | 0.07854 | 0.01596 | 0.03738 |
| \(5,2\) | 512 | 512 | 0.12904 | 0.32301 | 0.00128 | 0.01118 |
| \(6,3\) | 512 | 512 | 0.16216 | 0.49741 | 0.02042 | 0.09446 |
| \(6,4\) | 512 | 512 | 0.16216 | 0.49741 | 0.04946 | 0.18339 |

For example, at \(M=5,D=2\), the median sampled gap in P was about a hundred times the median in D. This is an **allocation and geometry** disparity, not proof that one branch does not mathematically exist.

### 8.2. Why a universal fixed P/D fraction is unjustified

P is an \((M-1)\)-dimensional manifold while D has dimension \(D-1\). At larger dimensions, P may require many more points than D for similar geometric coverage. Nevertheless, ideal allocations also depend on component extent, curvature, extremes, interfaces, and the total budget.

Allocating **50% of samples to each branch** is not equivalent to balancing geometric error. A rule such as **two-thirds to P** is not universally justified either. The geometry of a mixed-dimensional front does not itself prescribe a unique probability measure over its components.

This does not imply that a good sampler cannot be designed. It means that each **configured DPF5 instance** needs a geometrically supported strategy with explicit effective budget, extremes, and error criterion.

### 8.3. Comparing the incumbent sampler to scrambled Sobol sampling

An experimental alternative used **deterministically scrambled Sobol sequences**, augmented with selected boundary points. It preserved the **exact same count of unique objectives separately on P and D** as the incumbent sample. P used \(M-1\) angular parameters; D used only its \(D-1\) essential angular parameters.

Median nearest-reference distance, 95th percentile, and largest observed distance were compared using **three independently seeded probe sets**, at requested budgets 128 and 512. Results were **mixed**, even at equal effective branch budgets.

For illustration, the table shows the change in **median** nearest-reference distance (incumbent minus Sobol; **positive favors Sobol**):

| \(M,D\) | Requested | Three P median differences | Three D median differences |
|---|---:|---|---|
| \(3,2\) | 128 | +0.00262, −0.00102, +0.00247 | −0.00423, −0.00839, −0.00731 |
| \(5,2\) | 512 | +0.00435, +0.00546, +0.00815 | +0.00036, +0.00034, +0.00038 |
| \(6,3\) | 128 | −0.01026, −0.02384, −0.01700 | +0.00294, +0.00386, +0.00189 |
| \(6,3\) | 512 | +0.00281, −0.00250, +0.00244 | +0.00204, +0.00201, +0.00081 |

**Simply replacing an existing sampler with Sobol does not universally resolve objective-space coverage.** A better median may coexist with poorer extremes or larger maximum gaps. The selected boundary anchors were useful landmarks, not a proof that **all** component boundary features had been covered.

### 8.4. P/D allocation under a fixed total effective budget

A separate experiment held the **total count of branchwise unique objectives fixed** and compared the incumbent distribution with alternatives allocating **half** or **approximately two-thirds** of points to P. It used three sampling seeds and three probing seeds, sampling probes independently per branch.

Values show the **largest observed conditional gap, maximized across sampler seeds**, for requested count 512; **smaller is better**:

| \(M,D\) | Incumbent allocation | 50% to P | Approximately 67% to P |
|---|---:|---:|---:|
| \(3,2\) | **0.07705** | 0.10917 | 0.08702 |
| \(5,2\) | 0.41784 | 0.34187 | **0.33189** |
| \(6,3\) | 0.45091 | 0.42947 | **0.38824** |
| \(6,4\) | 0.45091 | 0.42947 | **0.38824** |

At \(M=3,D=2\), the incumbent's **unique-objective** allocation already put approximately **91% of points in P**, so a fixed two-thirds rule **removed** points from P and worsened the diagnostic. In the studied higher-dimensional cases, increasing P's proportion reduced the largest observed gap. At budget 128, effects likewise depended on geometry and were sometimes substantial.

This establishes **geometry- and budget-sensitive empirical behavior**, not a universally optimal ratio or a certified worst-case distance on the full continuous PF. It is not a statistically exhaustive comparison of all sampling methods.

### 8.5. An analytic conditional covering bound for DPF5 tensor samples

The two DPF5 components also admit **mathematically certified finite covering constructions**, provided each component contains a **complete angular tensor grid**. This follows from the same hyperspherical 1-Lipschitz argument used for DPF3, applied independently to P and D. The replicated-coordinate mapping defining D is a Euclidean isometry: duplicating its first essential coordinate after division by \(\sqrt{M-D+1}\) preserves Euclidean distances.

For P, use \(k_P\ge2\) angular positions per independent coordinate, with first decision coordinate ranging from \(0\) to the closest representable number **strictly below** \(1/3\). Write \(\delta_P=(\pi/2)(1/3-\operatorname{nextafter}(1/3,0))\). The ideal continuous directed-covering bound is

\[
\varepsilon_P(k_P)
\le \frac{\pi}{4(k_P-1)}\sqrt{\frac19+(M-2)}+\delta_P.
\]

For D, use \(k_D\ge2\) angles along each essential coordinate; the first parameter belongs to \([1/3,1]\) and the others to \([0,1]\):

\[
\varepsilon_D(k_D)
\le \frac{\pi}{4(k_D-1)}\sqrt{\frac49+(D-2)}.
\]

If a finite sample retains a complete grid in **both** branches, then every point on the published two-component PF is within

\[
\boxed{d_H(PF,GT)\le\max\{\varepsilon_P(k_P),\varepsilon_D(k_D)\}}
\]

of a sample point in unnormalized Euclidean objective space, under **exact mathematical arithmetic**. In particular, the proof needs **no** probability measure combining manifolds of different intrinsic dimensions. For DPF5, a complete grid requires nominal budgets \(k_P^{M-1}\) and \(k_D^{D-1}\), respectively, so the cost can grow rapidly in high dimensions. Spherical singularities can produce duplicate objective images without invalidating the geometric support of a full grid.

The proposed MOP-specific finite sampler in the DPF3/DPF5 correction work retains nested angular grids whenever its available branch budget permits them, fills objective duplicates with deterministic interior samples, and uses a **conditional** criterion to choose the total P/D allocation. **A returned sample receives this analytic support guarantee only when it contains a complete grid in each component.** Small budgets, high-dimensional cases without complete grids, and fully certified float64 rounding are separately qualified. A finite-probe statistic must never be confused with the real-arithmetic continuous-covering bound.

The [full DPF5 angular covering proof and implementation conditions](research/gt-issue119/gt-dpf5-angular-cover-candidate-issue119.md) explain the assumptions, branch boundary, conditional guarantee and remaining numerical distinctions.

## 9. Consequences for IGD, IGD+, and Hypervolume

The research isolated two effects that must not be confused.

**Evaluation effect:** hold exactly the same **decision vectors** fixed, then compute objectives under the incumbent and independently reconstructed published evaluator. Differences indicate that the mathematical problem being optimized changes, potentially affecting the algorithm's evaluated solutions and search trajectory.

**Reference effect:** hold exactly the same **objective-space population** fixed and recompute quality indicators against two different GT references. Differences are attributable to GT choice, **without rerunning any MOEA**.

The second experiment verified objective-population identity using **SHA-256**. Each trial used 64 candidate reference points and 16 frozen population points, and the repository's actual **IGD, IGD+, and HV** implementations.

For \(M=5,D=2\), seed 101, changing **only the reference** gave the following differences (*published-model reconstruction minus incumbent*):

| Quantity | Observed difference |
|---|---:|
| IGD | +0.02731 |
| IGD+ | +0.00270 |
| GT-relative/absolute HV ratio | +0.02663 |

At \(M=5,D=2\), seed 202, the differences were **+0.02933**, **−0.00076**, and **+0.01801**. At \(M=6,D=3\), seed 101, they were **+0.00967**, **−0.00020**, and **+0.00562**; at \(M=6,D=4\), seed 202, they were **+0.03978**, **+0.01271**, and **−0.00845**. Signs vary; the data do **not** show that correcting GT always increases or always decreases any indicator.

Two additional distinctions are essential:

- The audited **IGD and IGD+** implementation uses **reference-dependent zero-to-one normalization**. Changing GT can change both point locations and the internal scaling. A difference should not be described solely as geometric distance under unchanged normalization bounds.
- The **HV** experiment used common **ideal = 0**, **nadir = 2**, and normalized reference point **1.1**. The **solution population's hypervolume remained unchanged**; the **GT's hypervolume changed**, affecting the ratio. It would be incorrect to claim that the MOEA's solution hypervolume changed when only GT was replaced.

These are controlled numerical sensitivity studies, not universal forecasts of future MOEA performance. To assess the full effect of changing the objective evaluator, one must evaluate comparable decision histories under both definitions or run new studies on the corrected problem.

### 9.1. Finite-PF sampling and the absolute-HV denominator

The exact Pareto front `PF` and a finite calibrated sample
`G\subseteq PF` are different objects. For fixed minimization
normalization and reference point, set inclusion gives
`HV(G) \le HV(PF)`. The inequality may be strict even if **all**
points in `G` are globally Pareto-optimal. Consequently, an
evaluated Pareto-valid population `P` can satisfy
`HV(P)>HV(G)`, producing `HV(P)/HV(G)>1` without exceeding
the true mathematical front.

For example, on the original two-objective DTLZ1 front
`f_1+f_2=0.5`, the sampled endpoints `(0,0.5)` and
`(0.5,0)` have normalized HV `0.21` at reference
`(1.1,1.1)`. The midpoint `(0.25,0.25)` has HV `0.36`;
the old finite-reference ratio is `12/7`. This is an
independently checked **discretization counterexample**, not a
Hypervolume engine defect. Neither clipping values to 1 nor
projecting an already Pareto-optimal point onto the front addresses
the missing reference volume.

A nested sequence of GT samples yields nondecreasing HV under
**unchanged** normalization because of set inclusion. However,
a fresh deterministic `pf(n_points)` grid need not contain
the earlier grid. More importantly, apparent numerical convergence,
even at high density, cannot certify the undiscovered volume of
an arbitrary, disconnected or black-box Pareto front. Density
is an engineering/accuracy choice, not a mathematical certificate.

### 9.2. Current scalar absolute-HV reference specification (ADR 0058)

For `mb.metrics.hv(..., scale="abs")`, MoeaBench still
requires an **explicitly calibrated MOP-owned GT**, returns the usual
scalar `MetricMatrix`, and uses exactly the same normalization
geometry and HV backend conventions as `raw`. The `ref` parameter
chooses normalization bounds; it **does not** supply or replace the
MOP's calibrated RF. The normalized HV reference point is the vector
`(1.1,...,1.1)`, as defined by
[ADR 0020](adr/0020-standardized-reference-point-strategy-for-normalization.md).

Let `V(P)` be the raw HV of the evaluated population in the selected
fixed geometry. The absolute result is

\[
H_{\mathrm{abs}}(P)=\frac{V(P)}{D},\qquad
D=\begin{cases}
HV(PF_{\mathrm{true}}), & \text{if certified and applicable},\\
HV(G), & \text{otherwise}.
\end{cases}
\]

The exact continuous denominator is selected only if **all** of these
conditions hold: the MOP is an **original supported built-in class**
(not a subclass or instance with overridden `pf`, `ps`, or
`evaluation`); GT calibration provenance is explicitly
`analytical`; the selected ideal/nadir match the proved **true
per-axis extrema** of that precise problem configuration; and the
normalized reference geometry is the adopted 1.1 endpoint.
Otherwise, including externally provided or empirically searched GT,
legacy sidecars with unknown provenance, and different normalization
bounds, the denominator is the **finite sampled GT HV**.

The currently certified continuous denominators are:

| Original MOP / configuration | Exact normalized continuous-front HV |
|---|---|
| DTLZ1, any supported `M>=2` | `1.1^M - 1/M!` |
| DTLZ2, DTLZ3 or DTLZ4, any supported `M>=2` | `1.1^M - pi^(M/2) / (2^M Gamma(M/2+1))` |
| DPF1, exactly `M=3, D=2`, with verified projection weights/extrema | `((1.1^3 - 0.1^3)/3) + 0.1*(1.1^2)` |

The formulas describe the **complete original continuous true front**,
not its finite sampling. They cannot be extended by analogy to DTLZ5/6,
other DPF projections, constrained or mixed-dimensional fronts, or
user-defined MOPs. An analytically generated GT that lacks proof of
these conditions still uses `sampled_gt`.

The result diagnostics identify the actual denominator basis:
`hv_abs_reference_basis="continuous_exact"` or `"sampled_gt"`,
`hv_abs_denominator` (positive scalar volume), and
`hv_abs_gt_points` (calibrated finite GT size). The report exposes
the same distinction. When the numerator is **exact** and the
evaluated population is **feasible** in the certified continuous
geometry, `H_abs\le1` follows mathematically. Under the sampled
basis, 1 means equality with the **calibrated sample**, and
`H_abs>1` is permitted and not clipped. With `mode="fast"`,
the numerator is a seeded Monte Carlo estimate, so even an exact
denominator does not certify an approximate numerator. No
HV-specific `value ± uncertainty` return type is introduced.

`scale="raw"` continues to return dominated volume;
`scale="rel"` retains the competitive denominator in
[ADR 0047](adr/0047-conventional-hypervolume-relative-scaling.md),
which may legitimately be exceeded. The three scales preserve
their scalar interface. Their values are comparable across calls
only with matching normalization/basis and their appropriate
reference context. `H_abs=1` denotes a **theoretical optimum**
only in the certified case, never unconditionally.

### 9.3. Reference calibration, indicators and preservation

The finite GT remains required and useful even when `H_abs`
uses a mathematically certified continuous denominator: it is
used by other GT-dependent indicators, remains a calibrated
artifact with provenance, and must not be silently regenerated
or replaced. Updating GT may change IGD/IGD+ and the finite
fallback denominator; it does **not** authorize changing frozen
regression baselines. The exact continuous denominator is an
**indicator reference scalar**, not a substitute PF sample.

The specification of this behavior is governed by
[ADR 0058](adr/0058-scalar-absolute-hv-certified-reference.md)
together with ADRs 0018, 0020, 0043, 0047, 0056 and 0057.
Historical failures, analytic derivations, sampler-density
experiments, and rejected remedies are preserved in the
[issue #89 memorial](research/hv-issue89-research-memorial.md)
and its linked specialized research notes.


### Fast constructive reference comparison (2026-12-01)

CI [46763332837](https://github.com/monacofj/moeabench/actions/runs/46763332837), source `a5c88cbd5802f7228d1370bc9615eaf7e65762fe`: all 128 fast reference rows (32 per problem/dimension) independently audited as globally Pareto-optimal, with no dominated or unresolved rows. The fast generator improves finite-target mean distance relative to native pymoo in all four configurations, but has a larger maximum distance than the earlier constructive reference in all four. The full observed metrics are in [the comparison CSV](research/data/2026-12-01-dtlz56-fast-coverage.csv). These are finite-target distances, not continuous coverage certificates. The production sampler remains unchanged.

### 9.4. Read-only GT quality assessment (ADR 0059)

MoeaBench exposes a read-only `mop.assess_rf()` method and includes the
assessment in `mop.report()` when the instance has an explicitly
calibrated RF in memory. Neither operation generates a hidden
calibration, reads an on-disk sidecar on the user's behalf, writes files,
or replaces scientific references.

```python
mop = mb.mops.DTLZ2(M=3)
candidate = mop.assess_rf(n_points=128, probes=128, seed=42)
print(candidate.validity.status, candidate.coverage.value)
# 'pass' on the independent unit-sphere membership oracle;
# empirical covering statistics without a certified bound.

mop.calibrate(source_baseline="dtlz2-gt.json", n_points=2000)
assessment = mop.assess_rf()   # examines the actual calibrated RF
print(assessment.to_dict())
mop.report()                  # includes the same GT diagnostics
```

The assessment returns a structured `GTAssessment` carrying
`GTProperty` entries for: exact row count, numerical uniqueness,
independent true-front membership when an approved oracle exists,
mathematically known components/extremes, finite-probe covering
distances, nearest-neighbor spatial regularity, feasibility and
reproducibility. Each property has `status`, `value`, `basis`,
`threshold`, and `unit` fields; statuses are `pass`, `fail`,
`unverified` or `not_applicable`. The `summary()` method provides
a compact textual representation and `to_dict()` returns
machine-readable evidence.

**Current implementation limits are explicit.** Independent
objective-space analytical membership oracles are implemented for
original DTLZ1–4, DTLZ7–9 and DPF1–5. These test exact simplex,
positive unit sphere, disconnected DTLZ7 record regions, constrained
DTLZ8 line/patch geometry, DTLZ9 constrained curve and DPF1
nonnegative linear projections, as applicable. Unmodified original
class identity is required. Unsupported MOPs or custom subclasses
are deliberately `unverified` for analytical membership,
not presumed correct. No objective-only GT can independently establish decision
feasibility. Original DTLZ5/6 now accept explicit aligned
`decision_reference` rows for independent decision-bound and
equation verification (Section 3.6.10); all other unproved
decision/constraint claims remain `unverified` without a
corresponding scientific oracle.

Where an independent continuous-PF sampler is scientifically justified,
covering gaps are computed against seeded **independent true-front
probes** in the original Euclidean objective geometry. These are
**finite-sample measurements, not proven continuous Hausdorff
bounds**. For disconnected or separately characterized components,
covering reports independent probe gaps **per component**, explicitly
recording missing regions as unavailable; regularity reports
nearest-neighbor statistics within each known component rather than
combining incompatible geometric measures. On single-component
fronts, it reports ordinary objective-space nearest-neighbor
statistics. These data do not define a canonical mixed-dimensional
probability weighting.
Without independently approved, configuration/budget-specific
acceptance limits, such quality measures remain marked
`unverified` even though their numerical values are available
and comparable under matching geometry and protocol.

The initial unit battery injects incorrect off-front samples,
missing proved extrema/components, and duplicate-heavy samples,
and verifies a corresponding diagnostic failure. For original DTLZ5/6, an independent geometric audit now extracts
`g=||f||_2-1`, verifies the original feasible angular interval
and minimum attainable radial `g` for the point's angular direction,
and rejects points provably radially dominated at the same direction.
At `g=0`, **individual-point** global Pareto membership follows
from the minimum possible objective norm. For `M>=4`, even a GT
consisting exclusively of these proved points remains
`validity=unverified` as a full-original-front assessment, since
it omits the known positive-`g` Pareto regions. For `g>0`, these
are **necessary but not sufficient**
conditions for Pareto efficiency: the quality API reports
`validity=unverified` on otherwise feasible positive-`g` points,
with diagnostic counts and `g=0`/`g>0` occupancy. It does **not**
mislabel this partial characterization as global certification.

A separate optional numerical bound is now available for DTLZ5/6:
`mop.assess_rf(reference=..., dominance_margin=0.01,
dominance_max_intervals=4096)`. Its `dominance` result
reports how many objective vectors **numerically exclude**
all feasible dominating improvements of at least the stated
objective-space margin over the continuous `g` interval.
`mop.report(dominance_margin=0.01)` includes the same
opt-in diagnostic on an existing in-memory calibrated RF.
No run is triggered by default.

This establishes **neither** exact Pareto efficiency (an
improvement smaller than the margin is not ruled out) **nor**
a portable rigorous numerical proof (ordinary floating point
is used with conservative numerical slack, not verified
directed rounding). For those reasons its property status
remains `unverified` regardless of a successful finite-margin
exclusion. The original full-front validity status for
`M>=4` remains `unverified` until stronger independent
scientific evidence is accepted.

An **exact global dominance equivalence** is now available for
the original DTLZ5/6 feasible objective image: a feasible `y`
is globally Pareto-optimal if and only if there is **no**
feasible `z <= y` with `g(z) < g(y)`. This follows directly
from the exact nonnegative spherical norm
`||f||_2 = 1+g`: any strict coordinatewise improvement
must strictly decrease the norm, and vice versa under
`z <= y`. It reduces global dominance to a continuous
**one-scalar g feasibility** problem.

The read-only, opt-in `assess_rf(..., dominance_g_gap=1e-4,
dominance_g_max_intervals=8192)` checks this condition
**only for improvements in g at least the specified gap**.
The result is available as `assessment.global_dominance`
and in `mop.report(dominance_g_gap=1e-4)`. Numerical
witnesses, excluded gap intervals and unresolved attempts
are recorded separately; the default assessment does not
run this potentially costly branch-and-bound. The finite
gap and ordinary floating-point slack prevent a claim
of **exact zero-gap Pareto certification**, so
`global_dominance.status` and the original `M>=4`
overall `validity.status` remain `unverified`.
This is a stronger diagnostic than simple finite-cloud
non-dominance, but not the final scientific certificate.

New source-bound scientific qualification suites must establish
independent sufficient global membership for DTLZ5/6 `g>0`
regions, branch-aware regularity, feasibility and replay checks,
and scientifically grounded acceptance thresholds before claiming
**all** supported built-in GTs are certified. The inspection API does not override
[ADR 0057](adr/0057-proposed-purpose-specific-gt-budgets.md)
or certify an exact continuous-HV denominator under
[ADR 0058](adr/0058-scalar-absolute-hv-certified-reference.md).


## 10. Historical References, Regression, and Certification

### 10.1. In what sense is a historical baseline “wrong”?

A baseline may play two different roles:

1. **Historical behavioral record:** documents what a particular version of the program actually computed. Even if that program is later recognized as mathematically incorrect, the record can remain valid **as evidence of that version's behavior**.
2. **Scientific gold standard for the intended published problem:** is only justified after the mathematical definition, generation, and numerical fidelity of the reference have been validated.

Therefore, a GT produced by an evaluator that diverges from the paper **must not continue to be represented without qualification as the correct published PF**. This does not imply that every MoeaBench baseline is wrong or that all legacy regression tests should be deleted.

Historical preservation requires **identifying the old reference with its original mathematical definition and source version**. A scientifically corrected successor should be a **new versioned, verified artifact**. Never overwrite historical evidence merely to make the test suite pass.

**An important inaugural-calibration distinction:** provisional numerical fixtures that were generated from a mathematically incorrect evaluator are not necessarily previously accepted *scientific* GT calibrations. With explicit maintainer approval and independent proof-based verification, such a fixture can be replaced by the **first accepted scientific calibration** of the corrected MOP, without pretending the defective provisional values constitute a preceding validated scientific version. Ordinary Git history remains available for technical audit. Once this first calibration is accepted, the usual frozen-reference safeguards apply. This narrowly scoped case is documented in [ADR 0056](adr/0056-versioned-certification-and-performance-reference-lifecycle.md) and [ADR 0057](adr/0057-proposed-purpose-specific-gt-budgets.md).

### 10.2. Correcting objective evaluation and changing GT are separate interventions

Correcting **\`evaluation()\`** changes the evaluated mathematical problem and can alter solver trajectories and final outcomes. Replacing **GT** changes the reference used by indicators and can alter results even if every solver-produced objective value is frozen. These interventions therefore need independent comparisons and provenance.

Relevant architectural decisions have complementary roles:

- [ADR 0006](adr/0006-benchmarks-reimplementation.md): MOP-owned implementation and analytical PS/PF.
- [ADR 0017](adr/0017-comprehensive-calibration-and-testing-framework.md): scientific GT and independent calibration requirements.
- [ADR 0018](adr/0018-consolidated-scientific-report-and-gt-density-refinement.md): historical reference densities. ADR 0057 partially supersedes the idea of a universally fixed density, while retaining current runtime defaults until an operational policy is approved.
- [ADR 0056](adr/0056-versioned-certification-and-performance-reference-lifecycle.md): separate lifecycles for numerical certification, performance baselines, and performance certificates, including immutable versioned records.
- [ADR 0057](adr/0057-proposed-purpose-specific-gt-budgets.md): MOP- and purpose-specific GT generation; explicit calibration; automatic budget selection accepted **in principle**, without a general approved numerical rule.

A historical test may check an **unchanged mathematical invariant**, or intentionally freeze numbers from a previous implementation. Its purpose must be understood before classifying a behavioral change as a correction or regression. **Every change to an existing regression test requires advance warning and explicit maintainer authorization**, and any change conflicting with an accepted ADR requires prior review and authorization.

The investigation identified sensitive references including **\`tests/stability_reference_gt.json\`**, **\`tests/stability_gt_geometry_reference.json\`**, **\`tests/unit/test_dpf3_emd_regression.py\`**, and calibrated sidecars. They serve different purposes and must not be replaced en masse. Persisted references should identify their formula, parameters, origin, and source version.

### 10.3. Calibration, certification, and FAIR are distinct

**GT is a core scientific concept and API capability in MoeaBench, independent of FAIR.** Removing experimental FAIR indicators does not remove the need for correct PS/PF, nor does it make \`calibrate()\` a method of that discontinued research.

Likewise, a **numerical certificate** establishes that a prescribed set of numerical tests and invariants passes in a specified environment; it does not automatically create a new historical reference. A **performance baseline** is an approved, versioned empirical study. Its failure is not permission to overwrite it. ADR 0056 explicitly separates these procedures.

### 10.4. Release disposition of historical FAIR analytical sources (#78)

This bounded review concerns main at `79dd23f0fc18ac6d21cb5e8a522664a0fb3f4fcd`
(2026-12-08), rather than the historical research branch described above.
It does not constitute the RF/RS adequacy matrix of #175.

| Source | Current implementation and evidence | Release disposition |
| --- | --- | --- |
| DPF2 | `mops/DPF2.py`, `mops/_dtlz7_pareto_regions.py`; merged [PR #79](https://github.com/monacofj/moeabench/pull/79), historical [CI 43079092475](https://github.com/monacofj/moeabench/actions/runs/43079092475); existing `tests/unit/test_dtlz7_dpf2_pareto_sources_issue78.py` | Retain restricted Pareto-record intervals; parameter-uniform, not uniform objective area. Historical unrestricted frozen FAIR reference is not repaired by this sampler. |
| DTLZ7 | `mops/DTLZ7.py`, same shared kernel, PR and regression evidence | Retain stratified disconnected Pareto-record sampling. Historical unrestricted frozen FAIR reference remains distinct. |
| DPF3 | `mops/DPF3.py`; [#119](https://github.com/monacofj/moeabench/issues/119), [PR #139](https://github.com/monacofj/moeabench/pull/139), Sections 4–5 and linked proofs; `tests/unit/test_dpf3_dpf5_geometry_samplers_issue119.py` | Retain angular tensor grid and deterministic replenishment. Historical FAIR incompatibility does not invalidate the repaired analytical source; it does not authorize a FAIR calibration either. |
| DPF5 | `mops/DPF5.py`; #119, PR #139, Sections 6–8 and linked proofs; `tests/unit/test_dpf5_componentwise_cover_issue119.py` | Retain componentwise geometric allocation. Row frequencies are not a universal mixed-dimensional probability law. |
| DTLZ8 | `mops/DTLZ8.py`, `mops/_dtlz8_gt.py`; #119 and `tests/unit/test_dtlz8_published_geometry_issue119.py` | Retain published-geometry sampling and aligned decision-block inverse. Historical FAIR incompatibility remains unresolved as a calibration claim. |

The current public RF/RS contract follows ADR 0061. The current native
samplers above are not the historical frozen FAIR sources. Existing
analytical proofs and independent tests concern specified geometries,
configurations and tolerances; no general finite-coverage, numerical or
metric-suitability certification is inferred here. The separate #175
acceptance scope is unchanged.

The historical [PR #80](https://github.com/monacofj/moeabench/pull/80)
and ADRs 0053/0055 document a measure ambiguity in the old DPF5 M3/D2
reference: 67% of the original 100-by-100 decision grid fell on the
degenerate branch, whereas deduplication retained 67 of 3,367 distinct
objective rows (approximately 1.99%). Those are historical source counts,
not current sampler weights. The proposed decision-pushforward and
distinct-anchor null laws are experimental, not approved release
calibrations. Neither equal row weights, uniform intrinsic area nor the
current coverage-aware allocation establishes a normative Closeness law.

Current consumer boundary: `moeabench/__init__.py` exports no experimental
FAIR/clinical diagnostics module; `experiment.run(diagnose=True)` explicitly
raises NotImplementedError. Existing
`tests/unit/test_api_breakage_expected.py` protects removal of the
experimental diagnostics interface. Ordinary RF/RS calibration remains
available through `moeabench/mops/calibration.py` and `BaseMop`;
conventional metrics are not FAIR calibration consumers. Frozen FAIR
references and the historical research branch are not restored or
silently unblocked. DPF3 and DTLZ8 historical independent FAIR sources
remain unsupported; DPF2/DTLZ7 historical dominated references and DPF5
measure-dependent calibration remain unqualified.

No mathematical generator, runtime behavior, frozen reference, baseline,
regression test, or historical research branch is changed by this
disposition. Future FAIR calibration claims and alternative probability
laws remain outside #78 release scope (#81/#249); no new scientific
certificate is conferred.

### 10.5. Historical FAIR/Closeness calibration boundary for 1.0.0 (#81)

The release-scope review at main `c2cec81ef0790aaadac49acd32b1aea4063b79bd`
uses the integrated #78 disposition above. FAIR, Closeness, Q-scores and
Headway are not supported public analytical endpoints in 1.0.0.
The historical FAIR implementation, calibration data and reports are
research provenance, not distributed production calibration.

**Exposure and distribution.** The current package exports conventional
metrics, statistics, visualization and RF/RS operations.
`moeabench/__init__.py` and `metrics/__init__.py` do not export FAIR
diagnostics; `experiment.run(diagnose=True)` rejects the unavailable
experimental operation. Existing `tests/unit/test_api_breakage_expected.py`
guards the absence of clinical/diagnostics and ECDF/radar views.
`pyproject.toml` discovers only `moeabench*` packages and declares JSON
resources under `moeabench/resources`; `MANIFEST.in` includes those
resources. The tracked resource inventory contains the environment,
stability-smoke and versioned numerical/performance records, not FAIR
baselines or ECDFs. This is a source/package-configuration inspection,
not an isolated wheel-install qualification (#248).

**Historical migration.** `mops/calibration.py` accepts a supplied legacy
sidecar containing `gt_reference` for RF migration. It checks problem
identity, objective count, finite nonempty shape and aligned RS when
present, and retains recognized origin metadata. It does not compute
or interpret FAIR/ECDF payloads; unsupported calibration options raise
NotImplementedError. Loading a legacy RF is not independent proof of
Pareto membership or a certificate, especially for the historical
DPF2/DTLZ7 dominated sources discussed in Section 10.4. Use a separately
chosen output path for new calibration, not a frozen archive with
`force=True`. Conventional metrics and RF/RS calibration remain distinct
from FAIR research (ADR 0061).

**Historical evidence and limitations.**

| Topic | Recorded finding and interpretation |
| --- | --- |
| Frozen v0.14.0 baseline | `ideal_res=0` was obtained by selecting from the same finite reference; it is not an independent estimate of discretization residue. Missing evidence must not be encoded as a measured zero. Producer version is provenance, not an automatic regeneration trigger. |
| Candidate revisions | The 528-record (12 MOPs × 44 K) screen was reduced to 396 conditionally reviewable records (9 × 44); DPF2, DTLZ7 and DPF5 held, DPF3 and DTLZ8 unsupported. Neither candidate is certified or installed. See [ADR 0051](adr/0051-fair-conformance-audit.md) and [historical CI 43085834834](https://github.com/monacofj/moeabench/actions/runs/43085834834). |
| DPF5 ideal reference | Historical decision-pushforward law gives the collapsed component 2/3 probability, unlike the distinct-objective anchor law (67/3367). Proposed laws and finite paired Q sensitivities in [ADR 0053](adr/0053-dpf5-mixed-dimensional-reference-measure.md) and [PR #80](https://github.com/monacofj/moeabench/pull/80) do not authorize a production law. Current coverage allocation is not a probability calibration. |
| Negative ECDF | Historical geometric blur uses one vote per distinct archived reference row. The corrected outward-only half-normal construction was tested in [PR #84](https://github.com/monacofj/moeabench/pull/84); the proposed dual-reference protocol in [ADR 0055](adr/0055-dpf5-closeness-reference-protocol.md) and [CI 43240515113](https://github.com/monacofj/moeabench/actions/runs/43240515113) separates ideal sampling from the negative anchor law. The controller's 5% target on a calibration draw is not a guarantee on independent draws. Neither that study nor ECDF compression sensitivity establishes certified Q anchors or a new baseline. |
| Headway | The 985 archived final-only runs lack genuine generation-zero P0, so historical Headway/Q-Headway are unavailable for these runs. No synthetic initial population may substitute for missing provenance. Genuine longitudinal experiments are a separate historical evidence class. |

The historical [baseline](https://github.com/monacofj/moeabench/blob/old-fair/moeabench/diagnostics/resources/baselines_v0.14.0.json)
and [audit report](https://github.com/monacofj/moeabench/blob/old-fair/calibration/audit_report.html)
remain available in the preserved `old-fair` history, not current
certified calibration resources. The historical evidence is cited as
recorded, not rerun or promoted by this review.

No current FAIR computation or calibration claim was identified in the
production API or package inventory. Therefore the release disposition is
explicit unavailability, not repaired historical Q values. New calibration,
probability laws, independent uncertainty studies, paired experiments and
versioned data publication belong exclusively to post-release
[#249](https://github.com/monacofj/moeabench/issues/249).
No historical source, baseline, report, regression, ADR or scientific
certificate is modified by this disposition.

## 11. What Can Be Proven, Measured, and Claimed

DPF3/DPF5 provide a useful hierarchy of scientific evidence:

| Claim | Required evidence | What is insufficient |
|---|---|---|
| Implementation matches the published benchmark | Independent equation comparisons, including boundary and dimensional cases | Plausible plots |
| Reference points lie on the globally optimal PF | Analytic proof or another sound global argument | Sample-relative nondominated filtering |
| Parameterization covers the entire PF | Completeness proof including all components | A necessary geometric identity alone |
| Finite GT has bounded coverage | Continuous geometric bound in the declared metric, with roundoff included when applicable | Largest gap among random probes |
| Requested count was achieved | Actual decision/objective counts and stated uniqueness semantics | The \`n_points\` input |
| Numerical precision is guaranteed | A rigorous implementation-specific error analysis or enclosure | Agreement at a handful of high-precision probes |
| Indicators are comparable | Consistent reference, documented normalization and provenance | Identical indicator names |
| Historical reference remains traceable | Immutable, versioned artifact with an explicit interpretation | Recomputing historical values using new source |

For **published DPF3**, global PF membership/completeness and an **exact-real-arithmetic angular grid coverage bound** have been demonstrated. High-precision numerical experiments measured errors of order \(10^{-14}\) in selected configurations, but they are **not** a general IEEE floating-point certificate. Tensor cost grows as \(k^{D-1}\), so this particular method may require prohibitive resources for large \(D\).

For **published DPF5**, global PF membership and completeness of **both components** have been proved. A complete angular tensor grid on **each** component now also provides a conditional **exact-real-arithmetic continuous Hausdorff covering bound**; this is distinct from empirical diagnostics of non-grid samples and from a deployed float64 error certificate. The mathematical definition alone does not prescribe a universal sample ratio between components of different intrinsic dimensions.

These distinctions delimit what can be claimed scientifically without elevating tentative hypotheses or finite-probe measurements to universal guarantees.

## 12. Scientific Requirements for a Trustworthy GT Generator

A trustworthy MoeaBench reference generator should:

1. **Use the correct mathematical equations** and feasible constraints across all supported configurations.
2. **Generate points from a characterized PS**, or explicitly justify an approximate/empirical source when an analytic solution is unavailable.
3. **Represent all relevant components and extremes** of PF, including interfaces and lower-dimensional regions.
4. **Report cardinality transparently:** requested count, actual decision rows, returned objective rows, duplicate counts, and effective numerical uniqueness.
5. **Assess coverage** in an appropriate declared objective-space metric, distinguishing proved bounds from empirical probe statistics.
6. **Control numerical errors**, including cancellation, underflow, inverse transformations, and parameterization singularities.
7. **Bound computational cost** according to purpose, dimension, and required fidelity.
8. **Be deterministic or reproducibly stochastic**, recording seeds and environment.
9. **Record GT provenance:** MOP identity and parameters, mathematical version, source revision, generator, actual effective budget, normalization, and quality assumptions.
10. **Preserve historical references** and treat evaluator corrections, sampler corrections, and calibration policy changes as independent interventions.

None of these requirements forces different MOPs to use one generator. On the contrary, **MOP geometry determines the scientific method**; shared implementation facilities are justified only when that method remains mathematically equivalent.

## 13. Mathematical Sources and Audit Traceability

**Primary mathematical source:** Zhen and collaborators, *Multiobjective Test Problems with Degenerate Pareto Fronts*, arXiv:1806.02706v2 (2022), Sections IV-C, IV-E, IV-F and Equations (15)–(16), (19)–(21). [arXiv record](https://arxiv.org/abs/1806.02706) and [author-hosted manuscript](https://liangli-zhen.github.io/assets/pdf/arxiv2022_DPF.pdf).

**Complete mathematical proofs:** [DPF3 global PS/PF](research/gt-issue119/gt-dpf3-global-pareto-proof-issue119.md); [DPF5 global PS/PF](research/gt-issue119/gt-dpf5-global-pareto-proof-issue119.md); [DPF3 angular coverage at D=2](research/gt-issue119/gt-dpf3-d2-angular-cover-proof-issue119.md); [DPF3 angular coverage at general intrinsic D](research/gt-issue119/gt-dpf3-nd-cover-and-acceptance-issue119.md).

**Implementation and precision checks:** [initial sample-cardinality and sample-dominance audit](research/gt-issue119/gt-dpf3-dpf5-audit-issue119.md); [published-formula triage](research/gt-issue119/gt-dpf-published-formula-triage-issue119.md); [general-D formula reconstruction](research/gt-issue119/gt-dpf-general-d-evidence-issue119.md); [numerical kernels and spherical invariants](research/gt-issue119/gt-dpf-numeric-kernel-evidence-issue119.md); [high-precision sweep](research/gt-issue119/gt-dpf-high-precision-sweep-issue119.md); [off-front evaluation and optional dependency isolation](research/gt-issue119/gt-dpf5-offpareto-issue119.md).

**Finite sampling and indicator impact:** [DPF5 analytical angular covering](research/gt-issue119/gt-dpf5-angular-cover-candidate-issue119.md); [DPF5 branch-conditional coverage](research/gt-issue119/gt-dpf5-finite-sampler-coverage-issue119.md); [fixed-budget Sobol comparison](research/gt-issue119/gt-dpf5-branch-sobol-comparison-issue119.md); [P/D allocation study](research/gt-issue119/gt-dpf5-branch-allocation-issue119.md); [IGD, IGD+, and HV impact](research/gt-issue119/gt-dpf5-paired-indicator-impact-issue119.md).

**Change governance and historical research artifacts:** [production impact inventory](research/gt-issue119/gt-dpf-production-impact-inventory-issue119.md), [versioned correction/migration proposal](research/gt-issue119/gt-dpf-correction-migration-proposal-issue119.md), and [research PR pre-merge audit](research/gt-issue119/gt-dpf-premerge-review-issue119.md). These specialized documents contain experiments, historical hypotheses, negative results, and migration decisions. The present reference explains the enduring principles and consolidated findings without requiring readers to follow the investigation chronologically.

**Hypervolume finite-discretization and calibration research:** [consolidated #89 memorial](research/hv-issue89-research-memorial.md) with chronology, reproducible scripts, and negative results; [minimal finite-front counterexample](research/hv-finite-reference-issue89.md); [sample-density sensitivity](research/hv-reference-density-issue89.md); [degenerate DPF1 three-objective proof](research/hv-dpf1-degenerate-issue89.md); [arbitrary-M DTLZ1/2 analytical proof](research/hv-analytic-dtlz-any-m-issue89.md); [DTLZ3/4 spherical equivalence](research/hv-dtlz234-equivalence-issue89.md); and [disconnected/degenerate GT-refinement study](research/hv-gt-refinement-issue89.md). The governing adopted scalar policy is [ADR 0058](adr/0058-scalar-absolute-hv-certified-reference.md), not a research hypothesis.

[Issue #119](https://github.com/monacofj/moeabench/issues/119) retains the discussion history. [PR #139](https://github.com/monacofj/moeabench/pull/139) contains independent reconstructions, reproducible data, new tests, and supporting reports.

---

**Governing principle:** GT must represent the **correct mathematical problem** with **coverage, numerical fidelity, and provenance appropriate for its intended purpose**. Each MOP owns its geometry and reference-generation strategy; supporting infrastructure can be shared only where its scientific validity is established.

### 3.6.11a. Exact-rational first-order boundary dominance certificates

The differential sufficiency theorem (DTLZ56-13) also admits
**machine-checkable strict rational certificates** for rational
position variables \(u\), distance \(g>0\), and one-sided rational
velocity \(v\). This is useful specifically at the
\(g=g_{\min}(\text{ray})\) angular boundary where
the exact same-ray witness necessarily abstains.

For the original hyperspherical product
\(F_j(g,u)=(1+g)\prod_i h_{ji}(\theta_i)\),
each factor \(h_{ji}\) is either \(\sin\theta_i\),
\(\cos\theta_i\), or \(1\). Along the feasible path
\(u(g')=u+(g'-g)v\), the angle derivatives are

\[
\theta_1'=\frac{\pi v_1}{2},\qquad
\theta_i'=\pi\left(
\frac{2u_i-1}{4(1+g)^2}
+\frac{gv_i}{2(1+g)}
\right),\quad i\ge2.
\tag{DTLZ56-14a}
\]

Product differentiation expresses each \(dF_j/dg\)
using sums and products of \(\sin\theta_i\),
\(\cos\theta_i\), rational quantities and \(\pi\).
Machin rational bounds enclose \(\pi\) exactly;
alternating Taylor sums and monotonicity of
sine and cosine on \([0,\pi/2]\) give rational
lower and upper bounds for each trigonometric
factor. Applying interval arithmetic to the
product derivative yields a rational enclosure
\([\underline d_j,\overline d_j]\) containing
the exact \(dF_j/dg\).

If the prescribed \(v\) obeys the one-sided
box constraints (DTLZ56-12) and all
\(\underline d_j>0\), the strict differential
sufficiency theorem proves that **some feasible
\(g'<g\), arbitrarily close to \(g\), strictly
improves every objective**. This establishes a
zero-gap local non-Pareto-membership proof without
needing to construct a numerically separated
finite-distance witness.

The independent helper
[`scripts/audit/dtlz56_rational_tangent.py`](../scripts/audit/dtlz56_rational_tangent.py)
accepts a rational \(u,g,v\), calculates exact
outward enclosures for the complete original
derivatives, records exact hex-rational margins
and independently replays a certificate.
New tests cover M=4 angular-boundary points
with exact rational directions (including
one or multiple active inner-angle bounds),
finite checks against separately implemented
original spherical equations, and safe
abstention when derivatives are not all
strictly positive.

A **nonpositive or undecidable** derivative
enclosure must return `unverified`. Failure to
find such a direction does not prove
Pareto optimality, because possible dominators
may follow curved paths with higher-order
improvement or arise nonlocally. The supplied
candidate's original feasible-image
correspondence remains a separate requirement,
and public `assess_rf()` and ADR 0059
certification statuses are unchanged.
The global positive-membership problem for
original M>=4 remains open.

### 3.6.11b. Bounded independent discovery of certified tangents

The rigorous first-order derivative certificate of
Section 3.6.11a needs a user-supplied feasible
one-sided rational velocity. A small deterministic
search can find such a direction without trusting
a numerical LP solver or adopting its approximate
derivative output as proof.

The standalone helper
[`dtlz56_rational_tangent_search.py`](../scripts/audit/dtlz56_rational_tangent_search.py)
enumerates a fixed sequence of low-complexity rational
directions (first-angle moves and selected individual
inner-angle moves), skips those violating the original
one-sided box constraints, and sends each feasible
candidate to the **independent exact-rational
Machin/Taylor derivative verifier**. Search cost is
bounded by `max_candidates` (default 16; hard cap 128).
Every accepted witness carries its exact rational
velocity and complete lower/upper derivative certificate.
Replaying it recomputes the enumeration and checks the
underlying proof. This is an opt-in research diagnostic
and does not change GT calibration or public assessment.

This deterministic search can discover zero-gap
different-ray domination of some original
DTLZ5/6 angular-boundary candidates. Nevertheless,
**absence of a found witness is unverified**, even
when the finite search exhausts every candidate.
The enumerated directions are not exhaustive;
strict first-order tangent certificates themselves
are only *sufficient* for negative membership.
The unresolved global-positive-membership problem
includes nonlocal, higher-order and tangential
dominators, as well as full scientifically certified
feasibility and finite reference adequacy. No
ADR 0059 certification gate is promoted by this search.

### 3.6.12. Theorem 9 — complete zero-gap dominance for M=2 and M=3

For **original** DTLZ5 and DTLZ6 with \(M=2\) or \(M=3\),
every feasible point with \(g>0\) is globally dominated by
a feasible point on the \(g=0\) Pareto curve. Hence, for
these objective counts, the **entire mathematical Pareto
front** is exactly the \(g=0\) curve. This statement does
not extend to the original \(M\ge4\) fronts.

**Proof for \(M=2\).** Every feasible point is
\((1+g)(\cos\theta_1,\sin\theta_1)\). The feasible
\(g=0\) point with identical \(\theta_1\) has both
objectives no larger and a strictly smaller norm
when \(g>0\), so it strictly dominates the original
point.

**Proof for \(M=3\).** Write \(r=1+g>1\),
\(t=\theta_1\), and \(s=\theta_2\).
The feasible objective vector is

\[
y=r(\cos t\cos s,\ \cos t\sin s,\ \sin t).
\]

The angular constraint gives
\(s\in[a(g),\pi/2-a(g)]\), with
\(a(g)=\pi/(4r)\). Thus
\(\sin s,\cos s\ge\sin(\pi/(4r))\).
On \([0,\pi/4]\), sine is concave and vanishes at
zero. Taking the chord between zero and \(\pi/4\),

\[
\sin\!\left(\frac{\pi}{4r}\right)
\ge \frac1r\sin\!\left(\frac\pi4\right)
=\frac{1}{r\sqrt2}.
\tag{DTLZ56-15}
\]

Consequently \(y_1,y_2\ge\cos t/\sqrt2\)
and \(y_3=r\sin t\ge\sin t\).
The \(g=0\) curve point

\[
z=(\cos t/\sqrt2,\ \cos t/\sqrt2,\ \sin t)
\]

is feasible and satisfies \(z\le y\).
Since \(\lVert z\rVert_2=1<r=\lVert y\rVert_2\),
the two vectors cannot be identical: \(z\)
strictly dominates \(y\), including all boundary
angles and arbitrarily small positive \(g\).
Combined with Theorem 2, this establishes the
claimed **necessary and sufficient mathematical
membership characterization** for \(M=2,3\).
\(\square\)

**Independent numerical diagnostic.**
[`_dtlz56_lowdim_curve.py`](../moeabench/mops/_dtlz56_lowdim_curve.py)
constructs the same-\(\theta_1\), \(g=0\) vector from
the objective norm and last coordinate without
calling the production PS/PF, evaluator or scalarizer.
It checks original feasible-image conditions,
componentwise numerical dominance and strictly
smaller norm. This helper is not yet wired into the
public `assess_rf()` result; it is a new directly
tested independent research diagnostic. Its numerical
`witness` status is provisional until ADR 0059's
three source/environment/result gates are satisfied.
Near-boundary cases remain `unverified` instead
of receiving unsupported floating-point certification.

**Remaining global problem:** For \(M\ge4\),
genuine \(g>0\) Pareto-optimal regions exist. Neither
this low-dimensional theorem nor its implementation
supplies the required exhaustive zero-gap nondominance
oracle for those regions. Their scientific certification,
finite-GT covering quality and indicator suitability
remain open under #175/#176.

### 3.6.13. Objective-only reconstruction for M>=4 local-dominance diagnostics

A saved objective-space reference does not normally retain an aligned
decision-space witness. For an original DTLZ5/6 objective vector
\(y\) with independently checked feasible image, the radial
parameter is \(g=\lVert y\rVert_2-1\). Away from angular
coordinate singularities, the published hyperspherical equations
recover \(\theta_1,\ldots,\theta_{M-1}\) by inverse `atan2`
coordinates. For \(g>0\), the original position variables follow

\[
x_1=2\theta_1/\pi,\qquad
x_i=\frac{4(1+g)\theta_i/\pi-1}{2g},
\quad 2\le i\le M-1.
\tag{DTLZ56-16}
\]

For a genuinely indeterminate inner angle (exact zero
numerator and subradius), \(\pi/4\) supplies a feasible
representative; the reconstructed decision then has
\(x_i=1/2\). The distance variables independently realize
\(g\) using the formulas in Section 3.6.1. The resulting
decision must be **re-evaluated by independent equations**
and compared row-for-row to the supplied objective vector;
the feasibility check alone is not sufficient to accept
floating-point inversion.

The research helper
[`_dtlz56_objective_descent.py`](../moeabench/mops/_dtlz56_objective_descent.py)
implements this checked reconstruction and then runs the
existing independent first-order local dominance oracle.
This gives a way to seek **negative membership evidence**
from an objective-only GT, without assuming that the
production `ps()` or `pf()` can supply an aligned witness.
A returned numerical dominance witness is provisional
under ADR 0059; no witness or an ill-conditioned inversion
returns `unverified`.

The helper is also available as an **explicit, opt-in public diagnostic**
through `assess_rf(..., objective_only_local_descent=True)`
and `mop.report(objective_only_local_descent=True)` when a calibrated
GT is already present. It records numerical witnesses in
`local_descent` without writing or changing any GT. This is **not**
a globally sufficient positive-membership test, and **not** a
certificate of any \(M\ge4\) positive-\(g\) front region. Complete zero-gap nondominance,
cross-platform numerical verification, and finite coverage
remain separate #175/#176 acceptance gates.

## Provisional evidence capture for expensive GT experiments

The following investigations preserve the original research-time terminology, sample identities, intermediate results and gating statements. Read these findings with the current implementation summary and release acceptance matrix above; provisional or pending statements refer to the investigated revision and are not general claims about the present release.

The lightweight command-line helper
[`scripts/audit/gt_evidence_manifest.py`](../scripts/audit/gt_evidence_manifest.py)
can record a reproducible **identity manifest** beside an expensive
locally generated experiment artifact. The helper deliberately does
not implement or claim the three scientific certification gates of
ADR 0059.

The input configuration is a JSON object with at least
`problem`, `parameters`, `seed`, `budget`, `oracle` and
`tolerance`. Include normalization, component definitions, reference
identity, parallelism and any other scientifically relevant settings
under `parameters` for a real experiment. The artifact may be a
binary NumPy result or another immutable output file.

```bash
python scripts/audit/gt_evidence_manifest.py capture \
  --artifact gt-results.npz \
  --config gt-config.json \
  --manifest gt-results.manifest.json

python scripts/audit/gt_evidence_manifest.py verify \
  --artifact gt-results.npz \
  --manifest gt-results.manifest.json \
  --expected-commit FULL_40_CHARACTER_COMMIT_SHA
```

Capture rejects a dirty tracked Git working tree and refuses to overwrite an existing manifest, output artifact or configuration file. It records the
full commit, Python/platform information, installed dependency
versions, NumPy build/BLAS configuration when available,
experiment configuration, artifact digest and canonical manifest
digest. Verification checks recorded manifest integrity and artifact
identity (optionally against an externally supplied expected SHA).
A matching manifest is only evidence of **byte identity and
recorded provenance**, not of mathematical validity, actual
environment certification or equivalent results on a second
platform. The tool leaves `mathematical_oracle`,
`execution_environment` and `result_reproducibility`
explicitly `unverified` and rejects attempts to promote
those fields to `pass` using this helper.

To obtain a scientific GT certificate, the same source-bound
artifact must separately pass the independent mathematical
oracle, the numerical stability controls on its actual execution
environment, and the verified-result/cross-platform comparison
specified by ADR 0059. Certification decisions belong in a
separately reviewed acceptance record, not in this hash manifest.

Large 2,000/10,000-point GT quality matrices and multi-budget
indicator sensitivity runs may benefit from running locally,
but **do not start those until the specific MOP configurations,
independent oracle, thresholds and acceptance artifact are
fixed**. Otherwise heavy computations would produce
reproducible but scientifically inconclusive data.

## Paired original DTLZ5/6 GT evidence: independent alignment preflight

The original **M≥4 DTLZ5/6** `ps()` implementation uses
globally bounded **numerical weighted Chebyshev scalarization** and
greedy objective-space sampling to approximate the original
positive-\(g\) front. Its scalarization tolerance is finite.
Consequently, a point produced by `ps()` and `pf()` should
not be assumed to possess a *mathematically exact global PF
membership certificate*. The exact positive-membership
theorems in Section 3.6 instead apply to independently
verified **specific original decision strata**.

The current `mop.calibrate()` `mop_gt_v1` sidecar stores
the **objective-only** `gt_reference`, source label and
dimensions. It does not contain the decision vectors that
produced its rows. The separate `decision_reference` option
in `mop.assess_rf()` can inspect an explicitly supplied
pair, but it cannot recover the original generating decisions
from a pre-existing objective-only sidecar. Generating
`mop.ps(n_points)` again merely supplies a new candidate;
without explicit row alignment it must not be presented
as proof that it produced the archived sidecar.

For source-bound research **without changing either public
calibration or the existing sidecar schema**, use the
independent provisional artifact helper
[`scripts/audit/dtlz56_paired_gt_evidence.py`](../scripts/audit/dtlz56_paired_gt_evidence.py).
Its `sample` command invokes the original `ps()` **once**,
evaluates those decisions with the original production
MOP for capture, and stores both arrays in one
immutable-on-create NPZ bundle:

```bash
python scripts/audit/dtlz56_paired_gt_evidence.py sample \
  --problem DTLZ5 --m 4 --k 4 --points 2000 \
  --bundle dtlz5-M4-paired.npz

python scripts/audit/dtlz56_paired_gt_evidence.py verify \
  --problem DTLZ5 --m 4 --k 4 \
  --bundle dtlz5-M4-paired.npz \
  --expected-sha256 ARTIFACT_SHA256
```

The verifier computes the original DTLZ5/6 position
angles and distance function **independently of the
production MOP evaluation**, checks every decision
against \([0,1]^N\), compares each objective row
against the corresponding independently recomputed
one, and optionally compares the same ordered
objective matrix against an already existing
`mop_gt_v1` sidecar using `--sidecar PATH`.
Any mismatched row, dimension, original problem,
artifact digest or existing-sidecar ordering is
reported as a failed alignment, not silently repaired.
The sampling command refuses to overwrite an
existing candidate bundle or sidecar.

A complete **source- and environment-bound** record
must additionally apply
[`gt_evidence_manifest.py`](../scripts/audit/gt_evidence_manifest.py)
to the produced NPZ, with exact seed, budget,
M, K, algorithm, original evaluator and tolerance
in the configuration. Neither program, alone
or together, proves exact mathematical Pareto
membership of numerically scalarized positive-\(g\)
points, finite GT coverage or the complete
method/environment/result certification gates of
ADR 0059. Those remain `unverified`.

**Cost and location:** generating the current
full 2,000-point DTLZ5/6 samples can involve
thousands of globally bounded scalarizations
plus an objective-space farthest-point selection.
It should be performed locally **only after**
fixing the precise M/K cases, computation budget,
source commit and acceptance thresholds. Do not
start that expense merely to repeat objective-only
calibration. The unit tests for the paired evidence
helper use small explicitly constructed decision
matrices and therefore never invoke the expensive
sampler.

## Conditional per-row mathematical triage of paired GT evidence

The independent paired candidate artifact (above) makes it possible
to ask a narrower and more informative question than a whole-GT
`pass`: **which exact decision vectors underlying the stored
floating-point objective rows fall into a mathematically proved
original DTLZ5/6 stratum?**

The read-only research helper
[`dtlz56_paired_symbolic_audit.py`](../scripts/audit/dtlz56_paired_symbolic_audit.py)
takes an already captured paired NPZ and emits a per-row ledger.
It **never** invokes `ps()`, `pf()` or any production MOP
evaluator and does not modify the bundle:

```bash
python -m scripts.audit.dtlz56_paired_symbolic_audit \
  --bundle dtlz5-M4-paired.npz --problem DTLZ5 --m 4 --k 4 \
  --expected-sha256 ARTIFACT_SHA256
```

Each row can be marked
`symbolic_decision_global_pf` (the unit-radius norm theorem
or the exact supporting-stratum/open-first-angle sufficient
theorems), `symbolic_decision_dominated` (the exact
same-ray construction), or `unverified` (no applicable
mathematical proof, uncertain exact radial value, or failed
objective-row numerical alignment). The ledger reports counts,
row indices, theorem identifiers and exact rational `g`
when demonstrable. It does **not** classify unverified rows
as globally efficient or dominated.

Crucially, a stored floating-point **decision coordinate**
is interpreted as the precise binary rational it encodes.
The original DTLZ5 squared-distance function can then be
recomputed with exact rational arithmetic. DTLZ6 uses tenth
roots of tail variables; the helper requires each rational
tail to be a provable perfect tenth power of a rational
number (using integer root tests). Otherwise, the
radial value is **unverified**, not silently replaced by
a float. For instance, the exact dyadic \(1/1024\)
has tenth root \(1/2\); a stored `0.5`
does not have a rational tenth root.

**The ledger is a conditional decision-image classification,
not a certification of stored floating-point objective
coordinates.** Even when an independent numeric evaluation
agrees with the saved objective row within tolerance,
the stored float is not generally *exactly equal*
to the mathematically defined point involving
transcendental angular functions. Such an observation
is reported separately from the symbolic result.
Accordingly, the whole-reference membership, finite
coverage, and scientific acceptance fields remain
`unverified`. The helper also does not change the
existing public `assess_rf()` semantics or the
calibration sidecar schema.

There is a further sampling implication. The default
DTLZ5/6 M>=4 sampler computes positions using
floating-point scalarization; it need not return
**exact** inner boundary positions required by
the supporting-stratum theorems. A low proportion
of provable rows therefore indicates the reach
of the *present proof predicates* on the
captured decisions, not a demonstrated defect
or low Pareto efficiency of the sampler.
The next scientific gate is to evaluate these
proportions on source-bound representative outputs,
then formulate and validate a suitable global
oracle or explicit GT geometry-aware generation
policy **before** costly full-budget runs.

## Bounded source-bound pilot before full DTLZ5/6 GT generation

To measure the *actual* source code's behavior without prematurely
committing to costly \(n=2000\) references, the independent research
preflight
[`dtlz56_small_scalarization_pilot.py`](../scripts/audit/dtlz56_small_scalarization_pilot.py)
runs **four fixed preference rays** each for the original DTLZ5 and
DTLZ6 at \(M=4,K=1\). The input rays are obtained by evaluating
four fixed, valid decisions with the original MOP and applying
the production sampler's positive weight floor. The audit then
calls the **actual** production `scalarized_candidate()` and
`decision_vector()` for each ray, evaluates the recovered decisions
with the real MOP and the independently implemented original
equations, and applies the conservative per-row symbolic triage
(Section above).

The source-bound GitHub Actions job
[`gt-dtlz56-small-pilot-175.yml`](../.github/workflows/gt-dtlz56-small-pilot-175.yml)
runs that finite pilot for both original problems under an explicitly
declared Python environment, with one numerical BLAS thread and a
15-minute job budget. It records source SHA, versions, problem/M/K,
all four fixed rays, optimizer scalar gaps and explored nodes,
recovered radial values, original decision/objective byte digests,
independent alignment residuals and per-row theorem categories.
Full raw JSON reports are retained as source-bound workflow
artifacts for 90 days. This CI job does **not** run either
`mop.ps(n_points=2000)` or a large reference calibration.

To reproduce the same limited experiment from a pinned checkout:

```bash
python -m scripts.audit.dtlz56_small_scalarization_pilot \
  --problem DTLZ5 --m 4 --k 1 --abs-tol 1e-5 \
  --max-nodes 5000 --output gt175-dtlz5-M4-K1-small-pilot.json
python -m scripts.audit.dtlz56_small_scalarization_pilot \
  --problem DTLZ6 --m 4 --k 1 --abs-tol 1e-5 \
  --max-nodes 5000 --output gt175-dtlz6-M4-K1-small-pilot.json
```

**Interpretation:** These are **eight optimizer-derived candidate
decisions**, four for each problem, not the `ps()`
farthest-point-selected front or a statistically representative
sample of it. Neither the fraction of decisions covered by
our sufficient mathematical proofs nor the returned scalarization
gap implies a certified GT membership rate, empirical coverage
probability, or a Hausdorff bound for the entire continuous front.
DTLZ6 tail tenth roots may not be rational for stored floats, so
a low proof count must not be interpreted as a defect in
the original GT generator. All whole-GT, finite-reference and
ADR 0059 scientific acceptance statuses remain `unverified`.
The finite pilot cannot replace full-budget experiments or
a complete global positive-membership oracle.

## Exact positive-membership certificates with irrational DTLZ6 radial distance

The original DTLZ6 distance is
\(g=\sum_{i=M}^{M+K-1}x_i^{1/10}\).
A saved floating-point tail coordinate is an *exact binary rational
declaration*, but its mathematical tenth root is generally
irrational. The per-row classifier introduced above therefore
correctly abstains when it cannot represent \(g\) as a rational.
That necessary safeguard does **not** imply that its conditional
global-PF theorems are inapplicable.

The independent opt-in extension
[`dtlz56_dtlz6_radial_enclosure.py`](../scripts/audit/dtlz56_dtlz6_radial_enclosure.py)
rigorously encloses the exact root of each rational tail value
\(v\in[0,1]\) in a dyadic rational interval
\([n/2^b,(n+1)/2^b]\). The integer \(n\) is found **only through
exact comparisons** \(n^{10}v_{\rm den}\le
v_{\rm num}2^{10b}\); perfect tenth powers have coincident exact
endpoints. Summing yields exact rational bounds
\(g_-\le g\le g_+\), with the original range
\(0\le g\le K\) enforced. Any nonzero tail coordinate proves
\(g>0\), even if \(g_-=0\) at finite precision.

For a supporting inner-angle pattern of
Section 3.6.3b with \(p\ge2\), the first angle
\(x_1\) need not vanish. The actual last
objective is
\(c=(1+g)\sin(\pi x_1/2)\).
Machin's exact bounds
\(\pi_-\le\pi\le\pi_+\) and
\(\sin t\le t\) give

\[
c^2\le B_+^2,\qquad
B_+=\frac{(1+g_+)\pi_+ x_1}{2}.
\]

Consequently the **strict rational test**

\[
\boxed{B_+^2 < 1-\frac{4}{p\pi_-}}
\tag{DTLZ56-PF14}
\]

proves the actual strict global condition
(DTLZ56-PF12) for the *irrational* real \(g\).
The original positive-\(g\) theorem therefore
proves global Pareto membership of that exact
decision-image point over all \(0\le g'<g\).
This applies even when a float approximation
to \(g\) would not be acceptable as a
scientific proof.

The helper returns an exact hexadecimal rational
root enclosure and strict proof margin; its
replay recomputes the integer-power comparisons
and sufficient inequality. A separate **opt-in**
per-row audit checks source-decision/objective
numerical alignment and reports proved decision
images and unresolved rows. Importantly, the
earlier exact-rational per-row audit and its
existing regression contracts are **unchanged**;
the source-bound eight-ray pilot reports both
classifiers separately.

**Interpretation remains conditional.** An exact
decision-image theorem is not an exact identity
between transcendental original objectives and
their saved floating-point matrix, nor a proof
of GT-wide coverage, general positive-g PF
classification, method/environment identity or
ADR 0059 numerical/result acceptance. These
fields stay `unverified`. An unresolved row
does not establish that it is dominated. The
new pilot is still only four fixed optimizer-derived
rays per original problem, not a representative
full reference.

## Certified distance from original DTLZ6 decisions to proved Pareto-support strata

The source-bound four-ray pilot identified a specific limitation
of the strict supporting-boundary predicates: an optimizer may return
a binary-floating decision with a constrained inner position
*extremely close to*, but not **exactly equal to**, its required
boundary value \(0\) or \(1\). Replacing such a coordinate by its
nominal boundary **without an explicit mathematical distinction**
would turn an approximate generated point into a falsely
certified exact Pareto member. The proper separate question is:
**how far is its exact-real original objective image from
a separately proven Pareto point?**

For original DTLZ6, fix a feasible decision with first-angle
position \(x_1\) and tail \(x_M,\ldots,x_{M+K-1}\);
the exact radial distance \(g\) may be irrational. Consider an
inner-angle position vector \(u'\) obtained by snapping only
the constrained positions needed for a supporting stratum of
Section 3.6.3b (all-upper, or the relevant upper-prefix and
one lower position). Keep \(x_1\) and the **entire tail unchanged**.
The independent irrational-radial theorem of
Section *Exact positive-membership certificates with irrational
DTLZ6 radial distance* must first prove that
\(F(u',g)\) is globally Pareto optimal.

Let \(m\) be the objective dimension and
\(\Delta=\sum_{i=2}^{m-1}|x_i-x'_i|\).
Changing one inner hyperspherical angle at a time and integrating
its original angle derivative gives the **exact-real Euclidean bound**

\[
\bigl\|F(u,g)-F(u',g)\bigr\|_2
\le \frac{\pi g}{2}
  \sum_{i=2}^{m-1}|x_i-x'_i|.
\tag{DTLZ56-PF15}
\]

Indeed, the norm of every angular partial derivative of the
unit hypersphere parameterization is at most \(1\);
multiplication by the radial factor \(1+g\)
and the original relation
\(|\Delta\theta_i|=
\pi g|\Delta x_i|/[2(1+g)]\)
produce (DTLZ56-PF15).

The independent, read-only
[`scripts/audit/dtlz56_dtlz6_support_proximity.py`](../scripts/audit/dtlz56_dtlz6_support_proximity.py)
enumerates the finitely many objective-support patterns,
verifies that the **snapped** decision satisfies the rigorous
global theorem, and reports the smallest **certified**
upper bound among those enumerated strata. It replaces
\(\pi\) and the potentially irrational \(g\) by rigorously
computed **rational upper bounds** from Machin series and
integer tenth-power comparisons. It records the full original
decision declaration, snapped decision, supporting-PF
certificate, objective index, and hexadecimal rational
distance bound for exact replay.

This is a **one-sided distance-to-front upper bound**:
it proves that a particular globally Pareto-optimal point is
within the stated distance of the *exact-real image of the
source decision*. It does not prove that the source decision
is itself Pareto optimal or dominated, that the selected
front point is the closest on the entire Pareto front,
or that a stored IEEE-754 objective row is *identically*
equal to the exact-real objective image. All public and
whole-reference ADR 0059 certification statuses therefore
remain `unverified`.

The source-bound pilot records its complete four source
decision vectors alongside the existing original symbolic
membership ledger and the new proximity result, so that
a tiny boundary reconstruction discrepancy remains
scientifically inspectable rather than being silently
rounded away. The pilot is not the full `ps()` GT,
and neither its few proof outcomes nor the distances
estimate statistical reference coverage.

## Stratified intermediate audit of the original DTLZ5/6 candidate-pool mechanism

Before running the full \(n=2000\) calibration, a
**source-bound, budgeted intermediate diagnostic** now measures the
three distinct preference-ray families that feed the existing
\(M\ge4\) DTLZ5/6 global scalarization mechanism:

1. Sobol rays formed by evaluating original decisions with
   deterministic angular boundary faces;
2. strictly positive Gaussian preference vectors;
3. sparse Gamma preference vectors.

The opt-in research procedure
[`scripts/audit/dtlz56_stratified_medium_pilot.py`](../scripts/audit/dtlz56_stratified_medium_pilot.py)
mirrors the **existing** deterministic ray-source construction at
\(M=4,K=1\), `n_points=64` (source pool size 256), and selects
**eight evenly spaced source indices per ray family**.
It executes the production `scalarized_candidate()` and
`decision_vector()` on the resulting **24 source rays for
each original problem**, with a strict limit of 5,000
branch-and-bound nodes **per scalarization** and
absolute gap budget \(10^{-5}\). It stores the actual
aligned decision/objective matrices and their byte digests;
checks the original equations independently; evaluates
the previous, scientifically conservative exact-decision
Pareto/dominance predicates; and reports per-family
optimizer cost and theorem applicability. The original
source algorithm, branch-and-bound, `ps()` and
the public calibration interface are left unchanged.

The CI workflow
[`gt-dtlz56-stratified-medium-175.yml`](../.github/workflows/gt-dtlz56-stratified-medium-175.yml)
uses a source-bound Python 3.12 runner, one BLAS thread,
a **15-minute job budget**, the same source seed and
no unbounded optimizations. Raw JSON artifacts and
the resulting per-family counts are preserved for 90 days.
Run explicitly from a pinned checkout with:

```bash
python -m scripts.audit.dtlz56_stratified_medium_pilot \
  --problem DTLZ5 --m 4 --k 1 --abs-tol 1e-5 \
  --max-nodes 5000 --output gt175-medium-DTLZ5-M4-K1.json
python -m scripts.audit.dtlz56_stratified_medium_pilot \
  --problem DTLZ6 --m 4 --k 1 --abs-tol 1e-5 \
  --max-nodes 5000 --output gt175-medium-DTLZ6-M4-K1.json
```

**What is and is not measured.** This intermediate run
tests **48 selected, actual optimizer-derived candidate
rays in total**. It samples each preference-source
mechanism but **does not reproduce the production sampler's
full candidate pool** (448 scalarizations for nominal 64
points), its greedy maximin selection, or the geometry
of the resulting finite GT. The eight fixed source
indices per family are not a random sample suitable
for population inference. Per-family proof counts
measure the *reach of known sufficient theorems*, not
the proportion of Pareto-optimal points.
The reported scalarization gaps bound weighted
Chebyshev optimality, not pointwise Pareto membership
or a finite reference's Hausdorff coverage.

The appropriate interpretation gate is:
(i) all original decision/objective rows are
numerically independently aligned;
(ii) every scalarized optimizer stays within its
declared node and gap budgets;
(iii) exact-decision membership, dominance and
unknown counts and any DTLZ6 proven-PF proximity
bounds are reported **separately**;
(iv) the source SHA, seed, ray indices, versions and
matrix digests are preserved. An unsuccessful
optimization or source inconsistency is a
**pilot failure to investigate**, not an accepted GT;
a low exact-theorem applicability count is
**scientifically inconclusive** about GT quality.
No outcome in this pilot automatically certifies
the full GT, changes an ADR 0059 gate, changes
`assess_rf()`, or justifies replacing stored
references or frozen numeric baselines.

The intermediate stage supplies a reproducible
cost/behavior checkpoint before making the distinct
decision to run production \(n=2000\) on a
source/environment-pinned, potentially faster
local machine with the full reference-coverage
and indicator-adequacy acceptance protocol.

### Observed 48-ray stratified diagnostic (2026-11-24, PR #207)

The original bounded workflow
[`run #45480846865`](https://github.com/monacofj/moeabench/actions/runs/45480846865)
passed its new 13 tests and both 24-source-ray production
scalarizations. Its raw output is
[`issue175-stratified-medium-source-ray-audit`](https://github.com/monacofj/moeabench/actions/runs/45480846865/artifacts/14960139061).
The GitHub runner checkout recorded source SHA
`27a7c84cf54f82a56e404d28c8c6233541947561`,
NumPy 2.5.5 and SciPy 1.18.1. The experiment used
the explicitly stated deterministic indices and
M=4, K=1, \(10^{-5}\) scalarization absolute-gap
budget and 5,000 max nodes per solve.

**Observed decisions, not inferences about the final GT:**

| Problem | Total rays | Exact \(g=0\) rows | \(g>0\) rows | Conditional globally efficient exact-decision images | Remaining unverified |
|---|---:|---:|---:|---:|---:|
| Original DTLZ5 | 24 | 22 | 2 | 24 | 0 |
| Original DTLZ6 | 24 | 22 | 2 | 23 | 1 |

In both problems, the only two positive-\(g\) rows
were indices 10 (positive-Gaussian source index 32)
and 18 (sparse-Gamma source index 16).
DTLZ5 had \(g=0.25\) for both; DTLZ6 had
\(g=1.0\) and approximately
\(g=0.9025764465332031\), respectively.
The first DTLZ6 positive-\(g\) row satisfies
the exact-rational supporting-stratum theorem;
its independent irrational-radial certificate
also applies (the latter is **not an additional
distinct row**). The second remains unverified
by the exact membership predicates, but a
separately proved Pareto-support proximity
bound exists; that is **not** a proof of
membership or of domination.

All 24 DTLZ5 source decisions and 23/24 DTLZ6
source decisions had conditional exact
global-membership proofs. In **both**
problems, **22/24** were \(g=0\) anchors of
the known unit-radius theorem. A high total
count therefore says little about the
**difficult positive-\(g\) component**.
Independent original-equation residual maxima
were about \(1.11\times10^{-16}\) for DTLZ5
and exactly zero in the observed DTLZ6
finite-precision comparison. The maximum
scalarization nodes over the selected rays
were 69 (DTLZ5) and 151 (DTLZ6), both below
the declared 5,000 bound; reported finite
scalarization gaps remained approximately
\(10^{-5}\). By family, 8/8 DTLZ5 rays in
each family received exact-decision proofs;
for DTLZ6, the Gaussian and Sobol family
were 8/8 each and the sparse-Gamma family
was 7/8.

**Research decision for the next gate.** The
mechanism-stratified sample showed unexpectedly
many \(g=0\) selections among fixed preference
rays, but has not examined the production
sampler's **full pool** or its **final
farthest-point selected** objective sample.
Before committing to \(n=2000\), compare
the radial distribution \(g\) and objective
coverage on the *actual final selected*
small-\(n\) PS/F reference, preserving
complete paired evidence. A second,
explicitly targeted positive-\(g\) ray study
may diagnose missing sufficient proofs,
but its targeted counts must not be
represented as unbiased GT-wide rates.
No existing baselines, reference data,
ADRs or public GT acceptance criteria
are changed by this observation.

## Source-bound audit of the actual final-selected 16-point original DTLZ5/6 GT

The stratified source-ray diagnostic above inspected 48 candidate
scalarizations **before** the production greedy maximin stage.
Its observed concentration of \(g=0\) cannot establish the
radial distribution, coverage or adequacy of the final GT.
The next bounded experiment therefore calls the **unchanged
public original `mop.ps(n_points=16)` exactly once**
for each of DTLZ5 and DTLZ6 at \(M=4,K=1\).
This exercise includes the real source preference pool,
the default `scalar_tol=1e-7` Chebyshev solves,
\(g=0\) anchors, and the actual objective-space
greedy maximin selection. The original MOP `evaluation()`
is then called on the final selected 16 decisions.

The separate opt-in research program
[`scripts/audit/dtlz56_final_selected_small_gt.py`](../scripts/audit/dtlz56_final_selected_small_gt.py)
uses [the immutable paired-evidence protocol above](#paired-original-dtlz56-gt-evidence-independent-alignment-preflight)
to retain **both PS and ordered F** in an independently
replayable NPZ file, with its SHA-256 in a separate JSON
diagnostic. It independently evaluates the published
original equations; reports exact numeric \(g=0\) counts,
positive-\(g\) counts and radial quantiles;
records objective-component spans and normalized
nearest-neighbor distances **within only the final
selected sample**; and uses the independent,
conditional exact-decision theorem ledgers.
For DTLZ6 it also reports optional irrational-radial
global-PF sufficiency and certified distance to
proven support strata. The source SHA, Python,
NumPy and SciPy versions, source seed, and
expected number of scalarizations are recorded.

The source-bound GitHub Actions
[`gt-dtlz56-final-small-selected-175.yml`](../.github/workflows/gt-dtlz56-final-small-selected-175.yml)
limits the job to **20 minutes** and one BLAS
thread, and archives all four files (two PS/F
bundles and two JSON reports) for 90 days.
Unlike the 48-ray preselection audit, this
experiment invokes the actual final-stage
sampler: with \(n=16\), its deterministic
source pool still has **256 Sobol, 128 Gaussian
and 64 Gamma rays, i.e. 448 scalarizations
per original problem**. No \(n=2000\) run
is launched. The unit tests mock `ps()`
to avoid this substantial cost in the
ordinary regression suite.

Reproduce manually from a pinned checkout:

```bash
python -m scripts.audit.dtlz56_final_selected_small_gt \
  --problem DTLZ5 --m 4 --k 1 --points 16 \
  --bundle gt175-final-DTLZ5-M4-K1-paired.npz \
  --report gt175-final-DTLZ5-M4-K1-report.json

python -m scripts.audit.dtlz56_final_selected_small_gt \
  --problem DTLZ6 --m 4 --k 1 --points 16 \
  --bundle gt175-final-DTLZ6-M4-K1-paired.npz \
  --report gt175-final-DTLZ6-M4-K1-report.json
```

Both outputs use exclusive creation and never replace
a production calibration sidecar, baseline or
historical reference. The verification step
must independently replay the archived PS/F
bundle digest and original equations. The
spherical norm residual and objective-space
distance statistics are **observational**:
they cannot prove exact membership of an
approximate finite-precision objective row,
continuous-front coverage, reference
regularity, unbiased source-selection
probabilities or indicator adequacy.
All global GT, finite-coverage, indicator
and ADR 0059 scientific acceptance statuses
remain `unverified` regardless of a
successful 16-point source-bound experiment.

The actionable next decision is based on
**the radial \(g\) values after maximin
selection**, not on the earlier pool-only
candidate counts. Positive-\(g\) components
that are absent or sparse in this small sample
would justify an explicit larger source-bound
geometry audit, not automatically altering
the production sampler or its regression
tests. Conversely, a healthy radial spread
among just 16 points does not itself prove
that a 2,000-point GT will cover the front.

### Observed final-selected 16-point DTLZ5/6 results and acceptance blocker (2026-11-24)

The source-bound original production final-selection
[GitHub Actions run #45485829134](https://github.com/monacofj/moeabench/actions/runs/45485829134)
passed its 10 independently scoped tests and
executed **448 actual scalarizations per problem**,
including production objective-space greedy
maximin selection, with Python 3.12.16, NumPy
2.5.5, SciPy 1.18.1 and PR checkout source SHA
`93f75b35a00b8678cf3b2f1b0787437773f68eac`.
The immutable raw paired decision/objective
matrices and JSON reports were archived as
[`issue175-original-final-selected-16-point-paired-gt`](https://github.com/monacofj/moeabench/actions/runs/45485829134/artifacts/14962532983).

| Actual final-selected \(M=4,K=1\) | DTLZ5 | DTLZ6 |
|---|---:|---:|
| Total selected | 16 | 16 |
| Numerically exact \(g=0\) | 8 | 6 |
| Positive \(g\) | 8 | 10 |
| Exact-rational-\(g\) conditional global-PF decision proofs | 12 | 8 |
| Exact-rational-\(g\) conditional **strict domination** proofs | **1** | 0 |
| Unverified under that exact-rational-\(g\) classifier | 3 | 8 |
| Additional DTLZ6 irrational-\(g\) support proofs | — | 5 |
| Independent equation maximum residual | \(1.11\cdot10^{-16}\) | \(2.22\cdot10^{-16}\) |
| Sample-normalized nearest-neighbor min / median / max | 0.1752 / 0.2036 / 0.3144 | 0.2719 / 0.2814 / 0.3757 |

The DTLZ6 irrational-\(g\) proofs overlap some
exact-rational proofs. They **must not** be
added to the 8/16 total until deduplicated by
original row index. These selected-sample
nearest-neighbor observations are not a
Hausdorff bound or a certified measure of
coverage of the unknown continuous front.

**Confirmed experimental failure: original DTLZ5
selected row 10 (zero-based).** The archived binary
decision (decimal display) is
\(x_1=0.1671198950208142\),
\(x_2=0.999999658561122\),
\(x_3=0.9999999999999996\) and
\(x_4=0.6805481014263987\), with
\(g\approx0.03259761692867714\).
Both inner positions are **strictly interior** in
their exact IEEE-754 dyadic interpretation.
The independently verified exact same-ray theorem
from Section 3.6.3 produces a valid decision
with strictly smaller \(g\) and the same
objective direction, and hence an **exact
strict componentwise dominator** of this
candidate's original exact-real image.
This is a rigorously detected defect in the
small final-selected *candidate reference*,
independently of the numerical magnitude
of its dominance gap. It is tracked as
[issue #209](https://github.com/monacofj/moeabench/issues/209)
under the open GT certification work #175/#176.

The new research-only report includes a distinct
**experimental reference gate**:
`blocked_proven_dominated_decision`
with exact row indices if any such sufficient
mathematical dominance witness exists; otherwise
it reports `unverified_no_known_dominator`,
never an inferred whole-GT `pass`.
This gate is outside the public calibration
contract and does **not** silently change
`assess_rf()`, an accepted ADR or a
historical numerical baseline.

**Scientific decision:** the source-ray \(g=0\)
concentration from the previous pilot is
strongly altered by final maximin selection;
there are 8 positive-\(g\) DTLZ5 and 10
positive-\(g\) DTLZ6 selected rows.
That is useful observational geometry evidence,
but cannot vindicate the reference given the
positive strict domination witness.
The next work item is to **replay and diagnose
the exact witness** and locate whether the
problem arises during original scalarization,
inverse decision reconstruction and/or
final candidate selection. A production fix
must first be checked against the governing
ADRs and existing regression barriers; no
existing test or baseline should be rewritten
to hide the witness. Full \(n=2000\) generation
remains deferred until this source-bound
quality gate is addressed.

### Reconstruction repair candidate — preserve exact active angular faces (#209)

The actual final-selected sixteen-point DTLZ5
reference exposed an exact-representational
domination witness at selected row 10:
the weighted Chebyshev solver correctly
restricts angular coordinates to its original
admissible interval
\([a(g),b(g)]\), but the original
`decision_vector()` regenerated position
variables from rounded trigonometric
*objective values* using `atan2` and an
inverse scaling with a divisor proportional
to \(g\). A mathematically active angular
bound can consequently emerge as an
IEEE-754 position *slightly inside*
\((0,1)\), losing its exact endpoint
constraint. The original exact same-ray
criterion then finds a strictly
smaller-\(g\) dominator, even when the
objective improvement is smaller than
routine floating-point resolution.

The proposed implementation change
**preserves the solver's discrete active
angular face state** (lower \(0\),
upper \(1\), or interior `None`) in the
research `ScalarizedCandidate` output.
The decision reconstruction emits
*exactly* \(0\) or \(1\) for active faces
and retains the original analytical
inverse for interior angles and
historical candidates without metadata.
This is not a tolerance-driven blanket
snap: only faces known active by the
actual branch-and-bound scalarizer
are reconstructed as exact endpoints.
The original MOP evaluation equations,
objective-space weighted Chebyshev solver,
candidate ordering, final greedy maximin
policy and public calibration contracts
remain unchanged.

**Scientific acceptance requires independent
replay** on the actual final selected
source-bound n=16 paired reference. The
research-only gate should report no
mathematically proven strictly dominated
exact decision images. That necessary
condition alone remains insufficient
to certify arbitrary remaining positive-g
points, continuous-front coverage,
indicator fitness, the identity of
stored floating-point objective rows
with their exact-real images, or full
ADR 0059 acceptance. No regression
test or frozen numerical baseline may
be modified to make this check pass.

### Source-bound validation of the angular active-face repair (#209)

The real production sampler was rerun in
[PR #210](https://github.com/monacofj/moeabench/pull/210)
with the original \(M=4,K=1,n=16\)
parameters and all **448 scalarizations per
problem**, followed by the unchanged greedy
maximin selection. On the first complete
experimental job, 12 new scoped tests
passed, with the following results:

| Original final-selected sampler | Before active-face repair (#208) | After active-face repair (#210) |
|---|---:|---:|
| DTLZ5 exact globally-PF decision-image proofs | 12 | **13** |
| DTLZ5 provably dominated exact decision images | **1** | **0** |
| DTLZ5 unverified exact decision images | 3 | 3 |
| DTLZ6 exact-rational decision-image proofs | 8 | 8 |
| DTLZ6 provably dominated decision images | 0 | 0 |

The fixed-source comparison reveals that the
previously dominated DTLZ5 row is now
reconstructed exactly on the face known active
to the original scalarizer, eliminating its
strict same-ray witness **without changing the
weighted scalar objective optimization or
farthest-point selection**. These are
conditional *exact-decision-image* certificates,
not an exact statement about equality of
transcendental objective coordinates to
stored IEEE-754 values. The remaining
unverified rows must not be silently
promoted to membership or rejection.

The research-only n16 CI gate is now **strict**
for known mathematically proved dominated
rows: a candidate with any exact strict
same-ray dominator makes that source-bound
experiment fail. Passing that negative
guard means only *no such witness detected
among these sixteen decisions*, never
complete GT scientific acceptance. Existing
historical regression tests, numerical
baselines, public `assess_rf()` semantics,
MOP equations, and governing ADR 0059 are
unchanged. Full GT and coverage certification
remains `unverified`.

### Rigorous Taylor refinement of the nonzero-first-angle support theorem (#175)

The original global membership proof in Section 3.6.3c
requires the exact-real last objective
\(c=(1+g)\sin(\pi x_1/2)\) to satisfy

\[
c^2<1-\frac{4}{p\pi},\qquad p\ge2,
\tag{DTLZ56-PF16}
\]

at an exact supporting inner-angle stratum.
The first independent rational checker used the
conservative inequality \(\sin t\le t\).
That overestimate is **too coarse** for
two actual DTLZ5 M=4 K=1 final-selected n16
positive-\(g\) decision images: rows 7 and 11.

No new global membership assumption is necessary.
For \(0\le t\le\pi/2\), the alternating
Taylor series gives a mathematically rigorous
upper bound

\[
\sin t\le T_5(t)
:=t-\frac{t^3}{6}+\frac{t^5}{120}.
\tag{DTLZ56-PF17}
\]

With exact Machin \(\pi_{\rm lo}<\pi<\pi_{\rm hi}\),
put \(t_{\rm hi}=\pi_{\rm hi}x_1/2<2\).
Since sine is increasing on its original
first-angle domain,
\(\sin(\pi x_1/2)\le\sin(t_{\rm hi})
\le T_5(t_{\rm hi})\).
The entire following check is made using exact
fractions (IEEE-754 inputs are read as their
precise dyadic rational declarations):

\[
\boxed{\quad
((1+g)T_5(t_{\rm hi}))^2
<
1-\frac{4}{p\pi_{\rm lo}}.
\quad}
\tag{DTLZ56-PF18}
\]

When this inequality is strictly verified,
the earlier all-\(g'\in[0,g)\) global Pareto
non-dominance theorem applies with no
numerical tolerance or open-endpoint gap.

A separate opt-in
[`dtlz56_tight_sine_global_pf.py`](../scripts/audit/dtlz56_tight_sine_global_pf.py)
implements the exact-rational proof, lossless
replayable inputs and proof margin. It
does **not** alter the previous conservative
checker or its regression contracts.

For the preserved original DTLZ5 M=4 K=1
source decisions from the fixed n16
post-#209 final selected PS/F:
- Row 7: \(x_1\approx0.3108514266364233\),
  \(x_2=1,x_3=0,g=1/4\), with
  actual \(c^2\approx0.34385229\).
- Row 11: \(x_1\approx0.3104519947719909\),
  \(x_2=x_3=1,g=1/4\), with
  actual \(c^2\approx0.34304034\).

Both are strictly below the exact required
threshold \(1-2/\pi\approx0.36338023\),
and the tighter rational inequality
(DTLZ56-PF18) has independently
positive rational margins for both.
The previous \(\sin t\le t\) helper
correctly abstained because its bound
was looser. The new separate theorem
expands exact-decision-image membership
coverage from **13/16 to 15/16** for
that source-bound sample, without changing
the historical decision-image ledger.

Row 10, with \(x_2\) strictly interior
near 1 and \(x_3=1\), does not
satisfy the **exact** support pattern
of this theorem and remains
`unverified`; no arbitrary angular
rounding is applied.

These are conditional theorems about
the original exact-real images of
given feasible **decision vectors**,
not certificates for the identity of
stored finite-precision objective rows,
arbitrary positive-\(g\) points,
finite-reference coverage or ADR 0059
environment/result acceptance. The
source-bound small selected-reference
audit reports original and new theorem
ledgers separately and also their
**deduplicated row-index union**;
unknown rows remain unknown.



### Exact off-support strict dominance of the post-repair DTLZ5 selected row 10 (#175)

**New negative mathematical certificate (research gate, pending source-bound CI).**
The remaining previously `unverified` DTLZ5 original
`M=4,K=1,n=16` final-selected decision (zero-based row 10) from
the post-PR #210 source-bound sample has a constructive **strict global
dominance witness**. This defeats an assumption that improving the
positive-`g` support proofs alone will eventually establish validity
of this sampled reference. The complete exact-IEEE-754 declaration is

```python
source = (0.1671198950208142, 0.999999658561122,
          1.0, 0.6805481014263987)
witness = (source[0] - 2**-31, source[1] + 2**-23,
           source[2], source[3] - 2**-26)
```

The `witness` expression above denotes **rational** binary
displacements of the exact source coordinates (not rounded Python
floating-point subtraction). Both decisions lie strictly within their
original variable bounds, and the witness has smaller radial
`g=(x4-1/2)^2`. The witness's second position remains strictly **below
one**: neither decision is snapped to an angular endpoint.

For the original four-objective DTLZ5 equations, put
`t1=pi*x1/2`,
`ti=pi*(1+2*g*xi)/(4*(1+g))` for `i=2,3`, and `r=1+g`.
The four objective values are exactly
`r*(cos(t1)*cos(t2)*cos(t3), cos(t1)*cos(t2)*sin(t3),
cos(t1)*sin(t2), sin(t1))`.

The independent opt-in
[`scripts/audit/dtlz5_row10_exact_dominance.py`](../scripts/audit/dtlz5_row10_exact_dominance.py)
uses Machin rational enclosures of pi and outward **exact rational**
alternating Taylor bounds: for `0<=t<=pi/2`,
`S17(t)-t^19/19! <= sin(t) <= S17(t)` and
`C20(t)-t^22/22! <= cos(t) <= C20(t)`.
Sine monotonicity and cosine antitonicity transfer the pi interval
to the angular intervals; all factors are nonnegative and their
products are enclosed with exact Fraction arithmetic. For each
objective, the exact lower bound of the source **exceeds** the exact
upper bound of the witness. With 16 Machin terms, the rigorously
positive lower differences are approximately
`(1.3725e-9, 5.3947e-9, 2.2833e-9, 2.1258e-9)`.
These decimal displays are *descriptive only*: the certificate stores
lossless rational hex numerators and denominators, and its replay
recomputes all four strict inequalities without trusting stored
margins, the production evaluator, a scalarizer or hardware trig.

Thus, **conditional on independently replaying the original row
identity from the immutable paired PS/F sample**, the post-repair
DTLZ5 final-selected reference is mathematically **blocked**, despite
the previously deduplicated 15/16 positive global membership proofs.
The remaining row is *not merely inconclusive*: its exact-real image
is strictly dominated. The reference cannot be promoted to an
accepted GT. The source-bound strict negative guard must reject it
when integrated/replayed. This research proof by itself does not
verify exact identity of the archived finite-precision F row, broader
component coverage, any platform/environment gate, or scientific
certification under ADR 0059. Do not change the historical sampler,
accepted ADR, frozen baseline or regression test merely to make
the new guard pass. Diagnose why the final greedy/maximin source
includes a dominated decision, and repair the generation mechanism
only after independent acceptance tests.


### Diagnostic: Chebyshev source objective versus reconstructed PS objective (#209)

To distinguish possible mechanisms of the remaining exact off-ray
strict dominator, the opt-in
[`dtlz5_final_selection_trace.py`](../scripts/audit/dtlz5_final_selection_trace.py)
instruments a **single unchanged public** original DTLZ5
`mop.ps(16)` call (`M=4,K=1`, all 448 original scalarizations).
It captures each candidate's solver objective vector, bound
`abs_gap`, active angular faces, numerical scalar `g`, original
preference weights and reconstructed decision. Independently
implemented original equations evaluate every reconstructed
decision. The trace reports the differences, links selected
decisions to source candidate indices and identifies whether the
exact archived post-#210 row-10 decision is reproduced.

The separate
[`gt-dtlz5-selection-trace-175.yml`](../.github/workflows/gt-dtlz5-selection-trace-175.yml)
archives an immutable JSON research report from the bounded source
run. Its new unit tests mock the source and verify restoration of
temporary instrumentation. No generator, scalarizer, calibration
sidecar or historical regression is modified.

The experiment is **numerical diagnosis**, not another exact global
Pareto membership test: a discrepancy alone cannot prove causality,
and a finite scalarization gap is insufficient for zero-gap Pareto
membership. Even if solver and reconstructed objectives agree within
floating-point resolution, the strict rational off-ray witness
continues to block the sampled DTLZ5 GT. The source identity and
negative scientific gate remain separate mandatory checks.


### Observed source trace for exact dominated DTLZ5 row 10 (2026-11-26)

The bounded source workflow
[run #45872188991](https://github.com/monacofj/moeabench/actions/runs/45872188991)
completed **successfully** with a single unchanged DTLZ5 M4 K1
`ps(16)` invocation and all 448 original scalarizations.
Its trace independently matched all 16 selected decisions against the
source scalarizer/reconstruction calls, and the archived dominated
zero-based row 10 was matched **exactly once** to Sobol candidate
index **157**. For that candidate the original solver reported
`abs_gap=1.00004e-7`, `nodes=60`,
`g=0.032597616928677145`, active inner faces
`[None,1]` and objective values approximately
`(0.4738962191839601, 0.4979981983889374,
0.722407265038879, 0.26796594886356484)`.

Independent evaluation of the reconstructed exact output decision
differed from the scalarizer objective array by
`(5.55e-17,1.11e-16,1.11e-16,5.55e-17)`,
and the **maximum among all 448 candidate objective discrepancies**
was `2.78e-16`. Hence the earlier hypothesis that objective
reconstruction discrepancy is the significant source of the
proven positive off-ray dominance gap (~`1e-9`) is not supported
by this experiment. The finite scalarization gap is a plausible
root cause, but its actual causal role has **not** been proved:
a certified absolute scalarization value gap does not imply exact
Pareto membership, even if it is made smaller. A focused tolerance
sensitivity probe and a mathematically sound positive-PF generation
criterion are still required before changing production policy.

The source-bound trace JSON was preserved as
[artifact #15142679220](https://github.com/monacofj/moeabench/actions/runs/45872188991/artifacts/15142679220).
The scientific negative acceptance remains failed on the original
sampler, by design; this trace neither changes ADR 0059 nor
certifies an entire GT.


### Measured candidate-157 scalarization tolerance sensitivity (2026-11-26)

A second bounded source-bound
[CI run #45872476443](https://github.com/monacofj/moeabench/actions/runs/45872476443)
reconstructed exactly the original seeded Sobol candidate **157**
preference weights from source (all four weights matched bit-for-bit),
then evaluated **only that** original Chebyshev scalarizer at three
declared absolute tolerances; no 448-solve GT rerun or change to
production. The source-bound output was saved in
[artifact #15142169556](https://github.com/monacofj/moeabench/actions/runs/45872476443/artifacts/15142169556).

| `abs_tol` | B&B nodes | returned `g` | exact support-face geometry |
| --- | ---: | ---: | --- |
| `1e-7` | 60 | 0.032597616928677145 | `x2<1, x3=1`; exact archived strictly dominated decision |
| `1e-9` | 87 | 0.032597601473098994 | **`x2=x3=1`** exactly |
| `1e-11` | 114 | 0.032597601854404384 | `x2<1, x3=1` exactly |

For the original exact-real *decision image* in the middle
`1e-9` case, the existing independent strict Taylor-sine
support theorem proves **global Pareto membership**, replayed
from the lossless binary decision declarations in new additive
[scientific tests](../tests/scientific/test_gt_dtlz5_candidate157_exact_tolerance_proofs_issue175.py)
and passed in
[focused source-bound CI #45872718128](https://github.com/monacofj/moeabench/actions/runs/45872718128).
The `1e-11` decision's off-face support pattern is ineligible
for that sufficient theorem, and exact same-ray reduction does not
apply because `x3=1`. It remains **unverified**; absence of either
proof is not a valid positive or negative classification. The
`1e-7` original remains **rigorously dominated** by the
independent arbitrary-ray rational witness.

These observations demonstrate nonmonotonic *mathematical
certifiability of selected decision coordinates* under changing
finite scalarization tolerance, despite monotonic declared
absolute solver-error budgets. They do **not** establish that
`1e-11` is dominated or that `1e-9` makes the entire 16-point
selected reference adequate. A production remedy should
use independent **pointwise Pareto validity acceptance** rather
than treating any particular finite Chebyshev tolerance as an
exact-Pareto-membership certificate. It must separately retain
component coverage, feasible positive-g geometry and reproducible
bounded cost. No historical baseline, existing regression test,
public GT sampler or accepted ADR has been modified during
these diagnostics.


### Research-only exact proof-gated candidate selection prototype (#209)

The first bounded candidate-level corrective protocol is implemented
*outside production* as
[`dtlz5_source157_proof_gated_refinement.py`](../scripts/audit/dtlz5_source157_proof_gated_refinement.py).
For the original DTLZ5 M4 K1 Sobol preference candidate 157, it runs
the unchanged source scalarizer at declared bounded tolerances and
computes the **exact rational** radial `g` and all support conditions
from the returned binary decision. The existing independent
Taylor-sine global-membership theorem must return a strict positive
exact proof margin, and its stored rational proof must independently
replay. Only then is that specific *decision image* accepted into
the prototype's candidate pool.

The earlier exact off-ray dominator and general exact same-ray theorem
are separate **negative** checks; any conflicting positive/negative
proof raises an error rather than choosing a convenient status.
Unproved or dominated candidates are not accepted, and an exhausted
bounded attempt list returns `unverified_no_accepted_candidate`.
No conclusion is inferred merely because Chebyshev's numerical
absolute gap has become smaller.

A dedicated [bounded CI workflow](../.github/workflows/gt-dtlz5-source157-proof-gate-175.yml)
independently replays the accepted original equations on the genuine
source ray and tests the fail-closed cases without full original
GT sampling. This experiment is a **feasibility proof for a
research-only acceptance protocol**, not a universal oracle:
the current sufficient supporting-stratum theorem does not recognize
all mathematically genuine positive-`g` Pareto regions, and
an arbitrary finite number of lower tolerances cannot guarantee
one will land exactly on a recognized boundary stratum.
Consequently **the production generator, maximin selection, default
tolerance and accepted ADR 0059 remain unchanged**, while final
GT membership, reference coverage and indicator fitness remain
`unverified`. A production repair needs general component-preserving
accept/reject/abstain semantics with a scientifically justified
oracle, demonstrated success rate and bounded cost before approval.


### CI validation of research-only proof gate (2026-11-26)

[GitHub Actions #45876374564](https://github.com/monacofj/moeabench/actions/runs/45876374564)
completed the new bounded source-157 proof-gated workflow with **all
scoped unit tests and proof-replay assertions passing**. The original
production scalarizer with `abs_tol=1e-7` used 60 nodes and returned
the already independently proven **strictly dominated** exact source
decision. The research acceptance gate correctly **rejected** it.
On its second attempt, `abs_tol=1e-9` used 87 nodes and returned
a different decision whose exact-real objective image has a positive
rational Taylor-sine global-Pareto support certificate. A separate
CI process independently recomputed the exact `g` from the lossless
hex decision coordinates and replayed every certificate field;
the accepted attempt index was **1**. No further tolerance attempts
were needed. The immutable JSON research output is available as
[artifact #15144938582](https://github.com/monacofj/moeabench/actions/runs/45876374564/artifacts/15144938582).

This **demonstrates that a proof-gated refinement can reject a
known dominated candidate and accept an independently proved
replacement for one fixed original source direction**. It does not
demonstrate that the present supporting-stratum theorem will
certify enough of the complete original DTLZ5/6 candidate pool,
or establish GT coverage and indicator fitness. The existing
production GT and source-bound final-sample scientific acceptance
remain blocked. A general production remedy must preserve all
true Pareto branches, handle mathematically valid but unproved
points conservatively, and quantify both computational cost and
coverage for realistic sampling budgets.


### Original DTLZ5 M4 K1 source pool: exact proof reach (2026-11-26)

The independent opt-in
[`dtlz5_pool_proof_reach.py`](../scripts/audit/dtlz5_pool_proof_reach.py)
executed the unchanged `ps(16)` exactly once, captured all 448 source
candidate decisions and classified each **exact IEEE-754 dyadic
decision image** using the existing symbolic support theorems,
global tight-sine bounds, rational same-ray strict dominance, and
the separate arbitrary-ray counterexample. Its new additive
classifier/grouping tests and the entire bounded source-bound
[CI run #45879534486](https://github.com/monacofj/moeabench/actions/runs/45879534486)
passed. The exact-row source and classification JSON was retained
as [artifact #15145777855](https://github.com/monacofj/moeabench/actions/runs/45879534486/artifacts/15145777855).

**Across the full 448-source pool:** 430 mathematically global-PF
decision images **proved** (95.98%), 1 mathematically **dominated**
(the already identified original Sobol 157 source), and 17
**unverified**. Source-family breakdown is Sobol (242 proved,
1 dominated, 13 unverified), Gaussian (124 proved, 0 dominated,
4 unverified), gamma (64 proved, 0 dominated, 0 unverified).
By distance: exact `g=0` has 375 proved, while positive `g`
has 55 proved, 1 dominated and 17 unverified. Thus this specific
finite candidate pool contains genuine positive-`g` points with
independent global-membership proofs. The current 16-point
original final maximin selection has **15 proved PF, 1 dominated,
0 unverified**. These results are theorem classifications of
exact source decision images, conditional on independent
evaluation/archival identity, not claims of entire GT adequacy.

The 17 abstentions concentrate among small nonzero `g` candidates
(14 for `0<g<=1/16` and 3 for `g>1/8`) and principally
`x3=1` angular faces (14). A proof-only filter must not silently
equate these 17 abstentions with dominated points; mathematical
validity outside the present sufficient theorems is unresolved.
The 430/448 source proof rate is encouraging for a research
candidate pool, not a quantified statement of continuous-front
component coverage, finite IGD/HV accuracy, or original DTLZ6
behavior. No production sampler, accepted ADR, frozen baseline
or historical regression test has been altered.

An additional **observational** same-budget experiment in the
same research module greedily selects 12 points only from the
proved original source candidates while preserving the four
original `g=0` anchors. It uses identical source-pool
normalization for comparisons, records normalized nearest-neighbor
geometry, objective spans and positive-`g` occupancy, and makes
no claim that a finite maximin diversity score is a continuous
front-covering proof. This selection remains strictly outside
production until source-bound results and component adequacy
are reviewed.


### Proved-only maximin and explicitly stratified small-g source comparison

[GitHub Actions #45879726840](https://github.com/monacofj/moeabench/actions/runs/45879726840)
passed new additive research tests and an unchanged original
DTLZ5 `ps(16)` source run. In an observational counterfactual,
only candidates with independently replayable exact global-PF
decision-image proofs were eligible for the 12 non-anchor places;
the four original `g=0` anchors were fixed, and the same
full-source objective range scales and greedy maximin distance
objective were used for comparison. The source selected reference
had 8 `g=0` and 8 positive-`g` rows, including one proved
dominated row; the proof-gated counterfactual retained 8+8,
no proved dominator, all 16 source rows proven globally Pareto
members. Nearest-neighbor minimum changed
`0.1752192283 -> 0.1766101540`, median was unchanged
`0.2036436915`, and all four normalized spans remained `1`.
However the smallest **positive sampled** `g` rose from
`0.0325976169` (the dominated row) to `0.0930470228`.
This source sample therefore does not automatically establish
small-positive-`g` component representation.

A follow-up [CI run #45879973365](https://github.com/monacofj/moeabench/actions/runs/45879973365)
passed an additional **exploratory, explicitly stratified**
counterfactual: before ordinary maximin selection, choose one
independently proven candidate from the declared radial stratum
`0<g<=1/16` using the maximum distance to the four original
anchors; then fill the other 11 non-anchor places with unchanged
greedy distances over the proved candidate pool. This preserved
8 `g=0` + 8 positive-`g` rows, with the minimum positive
`g=0.0060629953`. Every non-anchor row has an individual
exact proof. The normalized nearest-neighbor minimum was
`0.1752192283`, median `0.1993838215`, and spans were
`(1, 0.9971492482, 1, 1)`. These are observational tradeoffs
on one deterministic finite source pool, not a certified
continuous-front coverage measure. The radial boundary `1/16`
was explicitly chosen for this *research probe*, not adopted as
a scientific acceptance threshold. Source results, candidate
indices and metrics were preserved as
[artifact #15147142356](https://github.com/monacofj/moeabench/actions/runs/45879973365/artifacts/15147142356).

Both proof-only selectors are strictly outside production.
The scientific acceptance of the unchanged original generator
continues to **fail correctly**. Future development must
justify a general component-sensitive coverage policy,
independently verify the selected original PS/F rows, measure
indicator fitness and reproduce results under governed
environments before acceptance under ADR 0059.


### Coverage gate: mathematical scope versus finite-source observational radius

The next source-bound DTLZ6 diagnostic
[`dtlz6_pool_proof_reach.py`](../scripts/audit/dtlz6_pool_proof_reach.py)
classifies all 448 unchanged original M4/K1 `ps(16)`
scalarization-source decisions by independent exact-real proof
and compares the original 16-point selection with a counterfactual
proved-only 16-point maximin selection. The four original g=0 anchors
are retained, positive-g support is reported, and the experimental
distance is the directed **finite pool** normalized covering radius

```text
R(P,S) = max_{p in P} min_{s in S} ||(p-s)/scale(P)||_2
```

where `P` consists only of source candidate objective vectors
whose decision-image Pareto membership has been independently
proved, and `S` is the tested 16-point objective reference.
Using the SAME `P` and scales for both selectors makes this
finite-source comparison reproducible; it does not measure,
bound or certify coverage of the **continuous** original PF.

In general, a genuine upper bound on continuous-front covering
radius requires an independently proved continuous-covering bound
`epsilon` for `P`: by the triangle inequality the tested
selection would then have coverage at most `epsilon + R(P,S)`
in the same geometry. Neither `epsilon` nor an accepted
component-appropriate tolerance exists for this source pool.
A small empirical `R(P,S)` is therefore not an ADR 0059
quality pass. A radial interval such as `0<g<=1/16`
is only an exploratory selection stratum, not a substitute
for an analytic continuous-front component description.
Do not compare experimental DTLZ5 and DTLZ6 normalized
radii as though their underlying front measures were identical.

DTLZ6's tenth-root radial `g` may be irrational even when
all saved decision coordinates are exact dyadic floats. The
positive-membership test must use rigorous outward rational
tenth-root bounds, not the production floating-point radial
value. Missing an exact supporting certificate leaves the
row `unverified`; a numerical source-covering score never
converts that status into a positive proof.


### Exact source-pool proof reach and finite-source covering diagnostics: original DTLZ6 M4/K1

The research-only source audit
[`dtlz6_pool_proof_reach.py`](../scripts/audit/dtlz6_pool_proof_reach.py)
ran one unchanged original DTLZ6 `ps(16)` source invocation
(448 Chebyshev candidates), captured all reconstructed decisions,
then classified each **exact binary decision image** conservatively.
The `g=0` global-unit-radius theorem, rational-`g`
support and the independent outward **integer tenth-root interval**
global-PF theorem provide positive certificates; absence of any
applicable theorem is always `unverified`, never an implicit
negative dominance result or an approximate membership pass.

The new independent, source-bound
[CI #45883665074](https://github.com/monacofj/moeabench/actions/runs/45883665074)
passed all additive unit tests, the actual 448-source capture,
classification, counterfactual observations and result retention
([artifact #15147319426](https://github.com/monacofj/moeabench/actions/runs/45883665074/artifacts/15147319426)).
The observed full pool contained **413 exact mathematical
PF-member proofs**, **0 proved dominated decisions** and
**35 unverified** candidates. Its original final selection
contained **11 proved PF members** and **5 unverified**
(zero-based selected indices `[6,7,10,11,12]`).
The source-family counts were Sobol 240 proved/16 unverified,
Gaussian 113 proved/15 unverified, and gamma 60 proved/4
unverified. Unverified does **not** imply dominated.

A counterfactual research selector preserved the four original
`g=0` anchors, selected twelve additional source candidates with
individual exact positive PF proofs using the same normalized
greedy maximin objective, and compared both 16-point
references **against exactly the same finite set of 413 proved
source objectives**. The empirical directed normalized pool
covering radius was `0.2202018665534744` for the unchanged
selection versus `0.15132096602167847` for the proved-only
counterfactual (~31.3% smaller). The counterfactual selected
ten positive-`g` source candidates in addition to the anchors.
The counterfactual sample has a sound *pointwise* mathematical
membership basis but these numbers are **not** a continuous
front Hausdorff/covering bound, certified indicator fitness,
or a claim that all nondegenerate original DTLZ6 components
are represented adequately.

This evidence complements the original DTLZ5 source-pool
430-proved/1-dominated/17-unverified research result.
Both comparisons are for original `M=4,K=1,n=16`,
not arbitrary M/K/n or an accepted production change.
The existing public samplers, baseline/regression guards and
ADR 0059 remain untouched. Full scientific GT acceptance
still requires exact source/finite-F alignment, continuous
component bounds, reference quality/indicator suitability,
and approved environment/provenance replay.


### Exact continuous coverage bound for the degenerate g=0 component (DTLZ5/DTLZ6)

For the **original M=4, K=1** DTLZ5 and DTLZ6 problems, every
decision with exact `g=0` maps to the same one-dimensional
unit-sphere curve. The last objective is `sin(theta)` and the
first three objectives are `cos(theta) v`, where
`theta=pi*x1/2`, `v` is the fixed nonnegative unit vector
determined by the original inner angles `pi/4`, and
`v` is orthogonal to the last-axis basis vector. At exact
`g=0`, the original inner-position variables do not affect `v`.

Given any subset of reference decisions whose **exact** binary
tail coordinates imply `g=0`, sort their exact dyadic first
coordinates `0=a0<a1<...<ar=1`, and let
`Delta=max(a[i+1]-a[i])`. Every point on the complete
continuous `g=0` curve is at most a half-gap from an
anchor in `x1`. The Euclidean chord between unit vectors
is at most their angular separation. Thus

```text
sup_(f in PF_g=0) min_(s in reference) ||f-s||_2
    <= (pi/4) * Delta
    <  (pi_upper/4) * Delta,
```

where the upper bound on `pi` is an **exact rational Machin
enclosure** and `Delta` is computed from the exact IEEE-754
dyadic anchor values. The bound is **raw objective-space
Euclidean distance**, not an observed source-pool covering
radius. For the four original `x1=(0,1/3,2/3,1)` float
anchors, the resulting upper bound is approximately
`0.2617994`; exact dyadic spacing, rather than idealized
rational thirds, is used in the actual certificate.

The opt-in
[`dtlz56_gzero_continuous_cover.py`](../scripts/audit/dtlz56_gzero_continuous_cover.py)
recomputes the rational bound and has an independently replayable
strict proof record, using only exact Fraction operations.
A missing endpoint, invalid decision, forged bound, wrong
problem, or missing mathematical precondition fails closed.
This theorem is an actual **continuous one-component
covering upper bound**; it is independent of finite candidate-pool
density and does **not** extend to the genuine positive-`g`
Pareto strata or claim that the full PF is covered, that the
archived finite-precision F equals the mathematical image
exactly, or that any IGD/HV quality threshold is met.
Any normalized-objective-space version additionally needs
independently controlled coordinate scaling.


#### Uniform-parameter mean distance on the same exact g=0 curve

A second *component-only* mathematical consequence concerns the declared
uniform `x1` parameter measure on the exact `g=0` curve. On each
anchor interval of exact dyadic width `Delta_i`, the integral
of the distance to the nearest angular anchor is bounded by
`(pi/2) * Delta_i^2/4`. Therefore the mean raw Euclidean
distance of the entire continuous curve to the reference obeys

```text
integral_(x1=0)^1 min_(s in reference) ||F_g=0(x1)-s||_2 dx1
    <= (pi_upper/8) * sum_i (a[i+1]-a[i])^2.
```

The same independent exact-rational certificate now records this
`uniform_x1_mean_raw_distance_upper` and rejects a tampered
record on replay. For four evenly distributed nominal source anchors,
the value is approximately `pi/24 = 0.130900`
(with exact binary anchor coordinates and a rigorous upper bound
in the implementation). This is **not** an IGD certificate for
the entire DTLZ5/6 Pareto front: a global IGD-like mean requires
a separately specified and justified probability measure on the
full mixed-dimensional PF, while the present result assumes
uniform `x1` only on the degenerate component.


### Certified nondegenerate continuous Pareto patch for original DTLZ5 M4/K1

An independently checkable **continuous positive-g subset** is now
specified without inferring membership from finite scalarization gaps.
For original DTLZ5 with `M=4,K=1`, consider the rectangle

```text
0 <= x1 <= 1/8,  x2 = x3 = 1,  1/2 <= t=x4 <= 3/4,
g=(t-1/2)^2,  0 <= g <= 1/16.
```

This subset contains strictly positive-`g` interior decisions. The
original sine-power supporting theorem with `p=2` proves **every
point** of the entire rectangle's exact-real objective image belongs
to the global original Pareto front, including the boundary `g=0`
(by the unit-radius theorem). Indeed, write `r=1+g`,
`c=r*sin(pi*x1/2)`. Uniformly on the rectangle,

```text
c² <= ((17/16) * pi_upper/16)² < 1 - 2/pi_lower.
```

Both strict sides are compared using EXACT rational Machin bounds,
not sampled or floating-point approximations. This is a sufficient
global-PF supporting inequality uniformly valid on the whole
two-parameter patch.

For a grid of exact dyadic coordinates along `x1` and `t`,
let `dx` and `dt` denote the maximum successive gaps. The original
spherical equations give conservative parameter-Lipschitz bounds
`||dF/dx1|| <= (17/16)*pi/2` and
`||dF/dt|| <= 1+pi/2`. The latter accounts for the radial
term `g=(t-1/2)^2` and the two changing inner angles.
Therefore the **continuous patch-to-synthetic-grid raw Euclidean
covering** satisfies the rigorous inequality

```text
sup_(q in this patch) min_(s in exact grid) ||F(q)-F(s)||_2
 <= ((17/16)*pi_upper/2)*(dx/2)
    + (1+pi_upper/2)*(dt/2).
```

For the opt-in 3×3 dyadic grid
`x1=(0,1/16,1/8)`,
`t=(1/2,5/8,3/4)`, the right-hand side is about `0.213`
under the raw objective Euclidean metric. Each of the six
positive-`g` grid decision images is **separately** certified by
the previously independent exact Taylor-sine theorem and replay,
while the three `g=0` nodes follow from the global norm theorem.
The result is recomputed by
[`dtlz5_positive_g_patch_cover.py`](../scripts/audit/dtlz5_positive_g_patch_cover.py);
independent additive unit tests check exact replay, grid refinement,
forged records and invalid parameters.

This is a **real continuous-front subset certificate**, unlike
empirical nearest-source sampling, but it is deliberately **not**
coverage of the full positive-`g` component or the actual
production GT. The grid is synthetic; its exact-real mathematical
objective images are not claimed to be identical to stored float
`F` entries. Remaining work includes complete positive-`g`
component classification, a finite reference projection strategy,
indicator quality, numerical execution provenance and acceptance
thresholds under ADR 0059. No accepted ADR, regression baseline or
production sampler is changed by this opt-in proof.


### Certified nondegenerate continuous Pareto patch for original DTLZ6 M4/K1

The DTLZ5 patch argument also yields an independently certified
**continuous positive-g subset** of original DTLZ6, using radial
parameter `u=g` instead of direct decision-tail changes:
`x4=u^10`, so the original tenth-root function has exactly
`g=(u^10)^(1/10)=u` for nonnegative real `u`.
On the rectangle
`0<=x1<=1/8`, `x2=x3=1`, `0<=u<=1/4`,
the supporting sine-power theorem with `p=2` proves
global Pareto membership **uniformly** because

```text
((5/4)*pi_upper/16)^2 < 1 - 2/pi_lower.
```

The exact `g=0` boundary is a proven unit-radius PF curve;
every positive-`u` interior point is a genuine positive-`g`
global Pareto member. The original spherical objectives have
uniform derivative bounds `||dF/dx1|| <= (5/4)*pi/2` and
`||dF/du||<=1+pi/2` along this rectangle. Therefore a synthetic
dyadic grid with maximum radial/angular gaps `du,dx` has
a rigorous **continuous patch-to-grid raw Euclidean** upper bound

```text
((5/4)*pi_upper/2)*dx/2 + (1+pi_upper/2)*du/2.
```

The default 3×3 synthetic grid has
`x1=(0,1/16,1/8)`, `u=(0,1/8,1/4)`, and
each exact decision-tail coordinate is `u^10`.
Six positive-`g` grid points are independently replayed
using the integer tenth-root enclosure support certificate,
while the three zero-radius points invoke the unit-radius theorem.
The whole-patch theorem, Lipschitz bounds and replay record are
implemented *outside production* in
[`dtlz6_positive_g_patch_cover.py`](../scripts/audit/dtlz6_positive_g_patch_cover.py)
with new additive tests. The continuous image is proven globally
Pareto optimal, but the patch is only a *subset* of the full
original DTLZ6 positive-`g` PF. The synthetic grid and derived
covering bound are not the actual selected reference and do not
constitute an IGD/IGD+/HV or full GT certificate.


### Bridging a continuous positive-g patch to the actual original selected GT

The independent opt-in
[`dtlz5_patch_actual_source_cover.py`](../scripts/audit/dtlz5_patch_actual_source_cover.py)
now replaces the **synthetic reference** in the patch coverage claim
with the *actual sixteen decisions* obtained from the original
source-bound paired DTLZ5 M4/K1 PS/F artifact. It does not alter that
source, assume those sixteen decisions are all Pareto optimal, or
require that any synthetic grid node be selected.

For each of the nine exact decision-image patch-grid nodes `q_i`
and each actual selected binary decision `s_j`, the independent
original four-objective equations are enclosed with **outward
exact-rational** Machin-pi and alternating sine/cosine Taylor bounds.
These yield certified per-objective intervals for both nodes.
For each pair, the sum of maximal interval-coordinate separations
bounds `||F(q_i)-F(s_j)||_1`, and hence also the Euclidean distance.
Taking the minimum such upper bound over all 16 actual reference rows
at each grid node gives `D_i`, and the rigorous triangle inequality
establishes the **restricted continuous patch-to-actual-selected-GT
decision-image** coverage bound:

```text
sup_(q in certified continuous patch) min_(s in actual selected PS)
       ||F(q)-F(s)||_2
 <= Lx * dx/2 + Lt * dt/2 + max_(grid node i) D_i.
```

The first term is the previously certified *continuous patch to
synthetic grid* bound, while the new second term accounts for the
measured-but-certified **gap from every grid node to the actual
sampled reference**. This is a genuine one-sided mathematically
rigorous statement about *one continuous subset* and *one actual
reference*, and does not rely on finite sampled source-pool density,
ordinary floating-point distance or an arbitrary error margin.
The JSON records all exact binary source decisions, digest,
independent per-grid chosen row and exact rational bounds, and
full replay recomputes the entire statement from source.

The source-bound workflow computes this certificate **before**
the unchanged correct negative acceptance gate rejects the
known dominated DTLZ5 selected row 10. Thus a scientifically
invalid global GT can still possess valid local continuous
component coverage bounds. This result in no way asserts
whole-PF coverage, global GT membership, exact saved finite F
identity, full indicator adequacy, or ADR 0059 final acceptance.


### Actual sampled DTLZ5 continuous patch: first source-bound exact result (2026-11-26)

The source-bound workflow
[CI #45889631355](https://github.com/monacofj/moeabench/actions/runs/45889631355)
replayed a new independent, rigorous positive-`g` **continuous
patch-to-actual-PS** bound for the original DTLZ5 M4/K1 n16
sample. Its actual paired PS/F artifact has SHA256
`603155b6782c12def81e0279b7b8a476e3e70eef588722bd3d5ec6e053d39fc7`.
The exact rational bound on raw Euclidean distance of each
point on the *previously defined continuous positive-`g` patch*
to its closest objective image among the real sixteen selected
source decisions is **0.43780881073152883** (decimal rendering
of a rigorous rational upper). The independently replayed
certificate uses exact binary source decisions, Machin/Taylor
outward objective enclosures, an endpoint-safe nonnegative cosine
interval, per-grid nearest actual-selected row and the continuous
patch Lipschitz bridge. The scoped additive unit tests passed.
The correctly failing DTLZ5 scientific acceptance guard still
identified the rigorously dominated row 10, and the JSON proof
and paired PS/F artifacts were preserved.

The formal distinction is intentional: these sixteen selected
points cover this **one** continuous region to the stated bound,
yet one selected row is still mathematically dominated. **Neither
this local component coverage nor a small numerical covering
distance establishes whole GT validity or indicator fitness.**
The separately selected positive-PF candidate references have
not inherited this particular source-bound number.

### DTLZ6 original selected source: exact irrational-radius patch bridge

The companion
[`dtlz6_patch_actual_source_cover.py`](../scripts/audit/dtlz6_patch_actual_source_cover.py)
applies the same continuous patch-to-actual-selected-reference
triangle inequality to original DTLZ6 M4/K1. The crucial
difference is that each actual selected IEEE-754 tail coordinate
may have an **irrational exact tenth root**. An independent
exact-integer `rational_tenth_root_enclosure(bits=56)` gives
rational `[g_low,g_high]`. For every inner original angle,
the rational coefficient `c(g,x)=(1+2gx)/(4(1+g))`
is monotone in `g`, since its derivative has sign `2x-1`.
Therefore its extrema on the certified radial enclosure occur
at the endpoints. Monotonic sine/cosine and outward Machin/Taylor
rational bounds yield **exact objective-coordinate intervals**
for every actual selected decision, including `x1=1` where
a Taylor lower cosine bound is legitimately clamped to zero.

The maximum of per-grid minimum rigorously upper-bounded L1
source distances, plus the previously proved continuous patch
Lipschitz bound, is a one-sided **mathematical Euclidean**
upper bound for the complete declared continuous positive-`g`
patch relative to the actual selected PS. It does not require
source decisions to lie on that specific patch or depend on
numerical alignment tolerances. New additive exact replay,
forgery, tenth-root and endpoint tests and source-bound CI have
been added. The result is *not* whole positive-`g` component
coverage, an assertion about archived rounded F bytes, or
whole GT scientific acceptance.


### Validated actual original DTLZ6 positive-g patch coverage (2026-11-26)

The new irrational-tenth-root interval bridge was independently
executed against the **actual original M4/K1 n16 selected PS/F**
in [source-bound CI #45889917080](https://github.com/monacofj/moeabench/actions/runs/45889917080).
The dedicated additive DTLZ6 source-bridge unit tests passed,
including distinct irrational radial enclosures, exact endpoint
handling, invalid inputs, forged certificate replay and exact grid
nodes. Its actual paired artifact digest was

```text
e8298e5f348275df6fe5ba58dbce2b7234b32a5a85f12ec15766ec0e008b0795
```

For the **previously declared continuous DTLZ6 M4/K1 patch**
`0<=x1<=1/8, x2=x3=1, 0<=u=g<=1/4, x4=u^10`,
the exact rational analysis proves the entire patch is
covered by the objective images of the **actual sixteen selected
source decisions** with raw Euclidean distance at most
**0.5036501758766639** (decimal rendering of a rigorous rational
upper). The bound includes the exact patch-to-grid Lipschitz term
and all nine grid-to-actual-reference rational interval L1 terms.
It does not assume the 16 selected decisions are all Pareto
members; five remain unverified under the available theorems.

The same run reverified the DTLZ5 actual-source positive-g patch
upper **0.43780881073152883** and the unchanged rigorously dominated
source decision row 10. Both paired PS/F bundles, JSON
source-bound result reports and the two newly replayed exact
patch-to-actual-source certificates were preserved together in
[artifact #15149984539](https://github.com/monacofj/moeabench/actions/runs/45889917080/artifacts/15149984539).
The final scientific negative acceptance assertion deliberately
failed **after** both positive subset checks had passed.
No archived F exactness, full positive-g component coverage,
whole-PF Hausdorff/IGD/IGD+/HV quality or final GT acceptance
is implied. Research-only changes have not modified production,
accepted ADRs, historic regression tests or frozen baselines.


### Nested-grid exact covering sensitivity on actual selected original PS (2026-11-26)

The independent opt-in
[`dtlz56_patch_actual_multiresolution.py`](../scripts/audit/dtlz56_patch_actual_multiresolution.py)
holds each unchanged original DTLZ5/DTLZ6 `M=4,K=1,n=16`
paired PS fixed and independently replays the previously proved
restricted continuous positive-`g` patch-to-actual-reference
certificates using nested **3×3** and **5×5** exact dyadic
auxiliary grids. Each resulting upper bound is a rational
inequality about the *same* continuous subset and *same*
actual selected decision images. Taking the **minimum** of
the two rigorous bounds remains a rigorous upper bound;
the method does not assume monotonic bounds under mesh
refinement.

[Source-bound CI #45891263978](https://github.com/monacofj/moeabench/actions/runs/45891263978)
passed all newly added focused tests, independently recomputed
and replayed both mesh resolutions for each original problem,
and preserved both PS/F pairs and all exact JSON certificates
in [artifact #15151333105](https://github.com/monacofj/moeabench/actions/runs/45891263978/artifacts/15151333105)
(ZIP SHA256
`a8bcbe00f6f5713bd6206a34b60c39203fd511a65a2a5bd5e05aa6cda1537668`).

| Original M4/K1 n16 | 3×3 continuum-to-grid | 3×3 grid-to-actual | 3×3 total | 5×5 continuum-to-grid | 5×5 grid-to-actual | 5×5 total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DTLZ5 | 0.2128301172 | 0.2249786935 | 0.4378088107 | 0.1064150586 | 0.2249786935 | **0.3313937521** |
| DTLZ6 | 0.2220340019 | 0.2816161739 | 0.5036501759 | 0.1110170010 | 0.3499557024 | **0.4609727034** |

Each decimal in the table is a descriptive rendering of an
**exactly recorded rational upper bound**; the on-disk
certificate contains its original integer numerator and
denominator. DTLZ5's finer grid lowers the upper bound by
about 24.3%. DTLZ6's finer grid lowers it by about 8.5%:
although its interpolation term halves, its *largest
grid-to-source distance upper* increases. This is expected
when a refined grid samples a less-well-represented region;
a finer auxiliary mesh alone does not certify tighter
actual-source geometry monotonically.

The DTLZ5 paired source bundle SHA256 is
`603155b6782c12def81e0279b7b8a476e3e70eef588722bd3d5ec6e053d39fc7`;
the DTLZ6 bundle SHA256 in this source-bound rerun is
`d4dd6e5da6f9e9c1b9dda3fc0788d75382a56ed8f54adde1ca60ff8615cc6c78`.
A differing compressed NPZ byte digest across runs does
not by itself establish a decision-matrix difference;
compare lossless decision rows or a canonical member digest
before making any such claim.

The unchanged original DTLZ5 sampled GT remains
**scientifically rejected**, with the independently proved
strictly dominated selected row 10. Both nested-grid bounds
cover *only the declared continuous positive-`g` patches*;
none establishes the entire original PF, pointwise
membership of all source-selected reference decisions,
an accepted IGD/IGD+/HV error or scientific acceptance
under ADR 0059. No production code, accepted ADR, frozen
baseline or existing regression test is modified.


### Complete radial-range global PF support faces for original DTLZ5 and DTLZ6 M4/K1

The previous positive-`g` rectangles had deliberately limited
radial extents. An independent stronger exact theorem now covers
**the full original feasible radial parameter range** on
the same boundary angular face `x2=x3=1`, while retaining a
nontrivial continuous `x1` interval. It is implemented in the
research-only
[`dtlz56_full_radial_support_face.py`](../scripts/audit/dtlz56_full_radial_support_face.py):

* **DTLZ5:** `0<=x1<=1/4`, `x2=x3=1`, `0<=x4=t<=1`,
  `g=(t-1/2)^2`. Both distinct decision-tail branches
  `t<1/2` and `t>1/2` are included, and
  **every** admissible original radial value `0<=g<=1/4`
  is represented.
* **DTLZ6:** `0<=x1<=3/16`, `x2=x3=1`,
  `0<=u=g<=1`, `x4=u^10`. Every original radial
  value `0<=g<=1` is represented exactly, with no
  approximate real tenth-root evaluation in the uniform proof.

For either problem let `rmax=5/4` (DTLZ5) or `2`
(DTLZ6), and `xmax=1/4` or `3/16` respectively.
At every **real** point of each two-dimensional patch,
`c=(1+g)sin(pi*x1/2)` satisfies

```text
c² <= (rmax*pi_upper*xmax/2)² < 1-2/pi_lower.
```

The strict second inequality is checked with **exact rational**
Machin enclosures. It directly invokes the independent
global-Pareto sufficient sine-power support theorem (`p=2`)
uniformly over the *entire* continuous surface.
The original norm/spherical geometry also yields
`||dF/dx1||<=rmax*pi/2` and
`||dF/dradial||<=1+pi/2`, using `t` for DTLZ5 and
`u=g` for DTLZ6. Therefore for exact rational tensor-grid
parameter gaps `dx,dr`, the raw objective Euclidean
distance from every point of the **whole supported surface**
to the nearest exact grid decision image is at most

```text
rmax*pi_upper*dx/4 + (1+pi_upper/2)*dr/2.
```

An independent strict certificate/replayer records the exact
support margin, grid endpoints, all 25 default 5×5 rational
decision images, exact radial values, and the covering bound.
Every nonzero-`g` grid node also receives a separately
replayed exact rational DTLZ5 support proof or outward
integer tenth-root DTLZ6 proof. The zero-radius nodes use
the unit-radius theorem. The default decision grid is
**synthetic** and its objective images are the exact real
original equations, not rounded stored F.

This is a substantial enlargement of mathematically characterized
positive-`g` geometry, yet it covers only one angular
support **face**; it does **not** prove that no other
positive-`g` branches exist, their relative weights in
indicator reference measures, entire continuous PF coverage
by the existing source-selected GT, or scientific release
acceptance. No production algorithm, accepted ADR, existing
regression test or frozen baseline is modified.


### Bridging the complete radial support face to original selected PS

The separate opt-in
[`dtlz56_full_radial_face_actual_source.py`](../scripts/audit/dtlz56_full_radial_face_actual_source.py)
combines the new full-radial angular support-face theorem with
the **actual original DTLZ5/6 M4/K1 n16 selected PS**. The
complete DTLZ5 radial face includes `t=x4 in [0,1]`,
`x1 in [0,1/4]`; the DTLZ6 radial face uses
`x4=u^10`, `u=g in [0,1]` and `x1 in [0,3/16]`.
Every point of these two continuous two-dimensional subsets
is already independently proved globally Pareto optimal.

For each of the 25 **exact rational** nodes on the declared
full-radial 5×5 support-face grid, use the independent
original-equation interval evaluators to compute strictly
outward rational four-objective bounds for each grid node
and each **actual source decision image**. The DTLZ6
evaluator derives exact integer tenth-root bounds before
propagating them through monotone angular coefficients and
trigonometric Taylor/Machin intervals. For each grid node
`q_i`, let `D_i` be the minimum over the 16 actual
selected source decisions of the resulting *rigorous L1*
upper bounds on `||F(q_i)-F(s_j)||_2`. Then the continuous
full-radial support-face to actual selected-reference
distance satisfies the exact rational bound

```text
sup_(q in certified complete-radial face)
  min_(s in actual source PS) ||F(q)-F(s)||_2
 <= certified_continuum_to_grid_L2
    + max_i D_i.
```

The JSON proof records the actual selected decision bits,
source digest, full mathematical face certificate, all per-grid
nearest source row indices and rational margins. An independent
replay reconstructs the complete statement and rejects
different/forged source decisions. A source-bound CI step
runs these certificates **before** the original DTLZ5
negative scientific acceptance, which still must reject
the mathematically dominated selected row 10.

The intended improvement is **coverage of the complete radial
range on one certified angular face**, rather than
arbitrarily extending a local numerical observation to the
whole original continuous front. The remaining angular
support strata, objective F roundoff alignment, individual
membership of all original selected rows, indicator suitability
and ADR0059 GT certification are **not** proved. The module
changes no production sampler, existing regressions or
numerical stability baselines.


### Source-bound results for complete radial-range support faces (2026-11-26)

The independent source-bound
[CI run #45892410392](https://github.com/monacofj/moeabench/actions/runs/45892410392)
successfully regenerated both original DTLZ5/DTLZ6
`M=4,K=1,n=16` selected PS/F references, passed every
new additive full-radial-face proof unit test and **successfully
replayed** complete rigorous rational continuous-support-face
coverage certificates against the actual selected decision
images. The original DTLZ5 strict dominated-row negative
scientific acceptance **still failed intentionally afterward**.
The original paired PS/F artifacts, source audit reports,
prior local patch proofs and both new complete-radial-face
proof records were preserved in
[artifact #15152302187](https://github.com/monacofj/moeabench/actions/runs/45892410392/artifacts/15152302187),
ZIP SHA256
`91d83c974010d0f542e86df21c91ae4ff7b6bd18b744da6ce1665586b5487560`.

| Complete-radial original M4/K1 support face | Continuous face-to-5×5 exact grid upper (raw L2) | Worst grid-node-to-actual PS upper (rational L1) | **Rigorous full face-to-original selected PS upper (raw L2)** |
| --- | ---: | ---: | ---: |
| DTLZ5: `0<=x1<=1/4, x2=x3=1, 0<=x4<=1` | 0.38270877236478773 | 0.22497869351873598 | **0.6076874658835237** |
| DTLZ6: `0<=x1<=3/16, x2=x3=1, 0<=g=u<=1, x4=u^10` | 0.3949806186678729 | 0.5671665175563947 | **0.9621471362242676** |

All displayed decimal quantities render exact recorded rational
**upper** bounds, not floating acceptance thresholds. The
DTLZ5 paired bundle digest was
`603155b6782c12def81e0279b7b8a476e3e70eef588722bd3d5ec6e053d39fc7`;
the DTLZ6 paired bundle digest was
`e8298e5f348275df6fe5ba58dbce2b7234b32a5a85f12ec15766ec0e008b0795`.
The DTLZ6 certificate uses integer-derived rational
outward tenth-root bounds on actual selected tail decisions.
Both results include the **entire admissible original g-range
on one angular support face**. Their raw upper bounds are
larger than the earlier restricted-rectangle bounds because
the present continuous domains are substantially larger.
They do not establish remaining angular support-face or
whole-PF coverage, positive membership of all selected
decisions, aligned finite stored F, or IGD/IGD+/HV fitness.
The DTLZ5 selected reference remains rigorously invalid
because of its previously proved dominated row.

The new exact-rational source-bound procedure is
[`dtlz56_full_radial_face_actual_source.py`](../scripts/audit/dtlz56_full_radial_face_actual_source.py).
No production sampler, accepted ADR, frozen baseline or
preexisting regression test was changed.


### A second independent full-radial positive-PF supporting curve (M4/K1)

The already established exact
[`dtlz56_generalized_positive_g_pf.py`](../scripts/audit/dtlz56_generalized_positive_g_pf.py)
global-PF theorem covers an angular support stratum **distinct
from** the previously examined `x2=x3=1` surface:
`(x1,x2,x3)=(0,1,0)`. Its supporting objective is the
**second**, rather than the first, and its sine power is
`p=2`. The global norm and supporting-objective argument
holds for **every** original admissible radial value:

* DTLZ5: `0<=x4=t<=1`, `g=(t-1/2)^2`;
  both branches and every `0<=g<=1/4`.
* DTLZ6: `0<=u=g<=1`, `x4=u^10`;
  every `0<=g<=1`.

This is a complete-radial **one-dimensional** continuous
global-PF decision-image curve, not a proof of all angular
positive-`g` PF strata. The independent opt-in
[`dtlz56_second_support_full_radial.py`](../scripts/audit/dtlz56_second_support_full_radial.py)
replays the exact generalized supporting-objective proof for
every exact-rational grid node (including zero radius) and
certifies a continuous curve-to-grid raw Euclidean upper bound
of `(1+pi_upper/2)*max_radial_grid_gap/2`, from original
spherical derivative and `|dg/dt|<=1` (DTLZ5) or `g=u`
(DTLZ6). An adversarial test verifies a forged or incomplete
proof fails closed. The nine-node default radial grid
`(0,1/8,...,1)` has continuous upper approximately `0.160675`.
This is a *separate PF supporting stratum* from the surface
certified in previous source-bound experiments.

The research-only
[`dtlz56_second_support_actual_source.py`](../scripts/audit/dtlz56_second_support_actual_source.py)
then connects this **entire** continuous curve to the actual
16-point original selected PS: each grid node and selected
source decision is evaluated with rigorous outward exact
rational original-equation intervals (DTLZ6 uses exact
integer tenth-root enclosures); the worst nearest-selected
L1 interval distance upper plus the continuum-to-grid L2
upper gives a **mathematically rigorous** raw Euclidean
curve-to-actual-source upper. It records all exact decisions,
the paired source digest and independently replayable
per-node rational bounds. New additive tests and a
source-bound CI step verify the assertions **before** the
unchanged negative scientific DTLZ5 acceptance check.
Neither the curve nor its covering upper certifies whole
GT coverage or indicator fitness; other PF strata are
still unverified, and preexisting regression tests, accepted
ADRs, numerical baselines and production samplers remain
untouched.


### Validated actual-source covering of second full-radial support curve (2026-11-26)

The new source-bound
[CI run #45906521686](https://github.com/monacofj/moeabench/actions/runs/45906521686)
successfully executed and independently replayed **both** rigorous
continuous second-support curve-to-original-selected-PS bounds for
the unchanged original `M=4,K=1,n=16` references. The fixed
angular stratum is `(x1,x2,x3)=(0,1,0)` and the supporting
objective is 2, independently proved globally Pareto optimal for
the full admissible radial range by the generalized exact theorem.
The result differs geometrically from the earlier full-radial
two-dimensional support face `x2=x3=1`.

| Actual original selected 16-point reference | Rigorous full second-support curve-to-original PS upper (raw Euclidean) | Original source paired PS/F SHA256 |
| --- | ---: | --- |
| DTLZ5 | **0.3702598693766107** | `603155b6782c12def81e0279b7b8a476e3e70eef588722bd3d5ec6e053d39fc7` |
| DTLZ6 | **0.6162505890616926** | `e8298e5f348275df6fe5ba58dbce2b7234b32a5a85f12ec15766ec0e008b0795` |

Each displayed decimal renders an independently replayed exact
rational upper, combining continuous curve-to-exact-grid
spherical-Lipschitz geometry and exact interval grid-to-nearest
**actual selected source** decision images. For DTLZ6 the
latter uses rigorous integer tenth-root enclosures, not
rounded estimates of the radial function.

Both paired PS/F files, the new second-support rational proof
records, and the earlier source audits were preserved in
[artifact #15158049343](https://github.com/monacofj/moeabench/actions/runs/45906521686/artifacts/15158049343),
ZIP SHA256
`58d5e672dd2e2fd6118f4120c103882d2a82e62025f0e7a6f0e867b0d28e3ac0`.
The dedicated original-source step **passed**; the workflow
then correctly **failed** on the unchanged independent strict
DTLZ5 row-10-dominance scientific acceptance check, as required.
The other 5 DTLZ6 original-selected source row memberships
remain unverified, not proved dominated.

These are rigorous **one-sided** bounds for a particular second
continuous support stratum. They do not establish all
remaining positive-g angular strata, a common full-front
measure, normalized indicator quality, mathematically exact
archived F alignment or whole-GT scientific acceptance.
No accepted ADR, production generator, frozen baseline or
preexisting regression test was modified.


### Verified-source union theorem for three continuous original PF subsets

The research-only
[`dtlz56_three_subset_union_cover.py`](../scripts/audit/dtlz56_three_subset_union_cover.py)
combines three **independently proved continuous Pareto subsets**
of each original DTLZ5/DTLZ6 `M=4,K=1` objective image,
using **exactly the same unchanged n16 selected PS**:

1. The complete `g=0` continuous unit-radius curve,
   whose source-bound raw Euclidean covering upper is
   `pi_upper*max_x1_anchor_gap/4`.
2. The first `x2=x3=1` global support **surface**
   over its complete original feasible radial parameter
   range and the previously proved `x1` interval.
3. The second `(x1,x2,x3)=(0,1,0)` global support
   **curve** over its complete original radial range,
   whose supporting objective differs from the first.

Let the three supported continuous objective subsets be
`A0,A1,A2`, the *actual original selected decision-image*
reference be `S`, and let `B_i` be the independently
replayed exact-rational upper bound for
`sup_{y in A_i} min_{s in S} ||y-s||_2`.
Then the union obeys the **exact** bound

```text
sup_{y in A0 union A1 union A2}
    min_{s in S} ||y-s||_2
 <= max(B0,B1,B2).
```

The result is a genuine **continuous union** certificate,
not a statistical coverage estimate. Before computing the
maximum, the script independently replays the source-bound
first-support-surface and second-support-curve certificates
against the **same paired original PS**, checks canonical
decision sequence SHA256 agreement, and independently
constructs/replays the complete `g=0` curve proof from
those exact source decision bits. The source CLI additionally
requires identical immutable **paired PS/F archive SHA256**
in both input reports. It preserves exact rational
component and maximum bounds in a write-once research JSON
record, with an explicit `unverified` global status.
New additive adversarial tests reject altered source,
forged upper and cross-problem certificates.

**Scope:** the three certified subsets may intersect and
do not constitute a proven decomposition or complete
cover of the original global Pareto front. Therefore no
whole-GT Hausdorff, IGD, IGD+, HV, reference component
completeness or scientific release acceptance follows.
The already known DTLZ5 dominated source decision remains
a definitive whole-GT rejection. No approved ADR,
production sampler, existing regression or frozen numerical
baseline was changed.


### Source-bound CI validation of three-component continuous PF union (2026-11-27)

The new proof-carrying exact-rational **union** certificate
successfully executed on the **original unchanged DTLZ5/DTLZ6
M=4,K=1,n=16 paired PS/F** in
[CI run #46013316457](https://github.com/monacofj/moeabench/actions/runs/46013316457).
The additive tests, original source regeneration, each prior
source-bound continuous-component certificate, and the **new
union validation/replay step all passed** before the
original scientific DTLZ5 negative gate correctly failed
on the already independently proved dominated selected row 10.
The earlier failed first union CI attempt was a source-code
**syntax error during test collection**, corrected in the
new research module only; it did not produce or invalidate
scientific evidence.

| Original selected PS (M4/K1 n16) | Continuous `g=0` curve raw L2 upper | Complete radial first-support face upper | Complete radial second-support curve upper | **Rigorous upper for the UNION of these three continuous subsets** |
| --- | ---: | ---: | ---: | ---: |
| DTLZ5 | 0.2617993877991494 | 0.6076874658835237 | 0.3702598693766107 | **0.6076874658835237** |
| DTLZ6 | 0.2617993877991494 | 0.9621471362242676 | 0.6162505890616926 | **0.9621471362242676** |

These decimals are descriptive only; the source-bound JSON
contains the **exact rational** numerators and denominators,
the canonical selected decision digest, independent complete
component replay evidence and matching original paired
artifact SHA256 records. Original source paired SHA256:
DTLZ5 `603155b6782c12def81e0279b7b8a476e3e70eef588722bd3d5ec6e053d39fc7`;
DTLZ6 `e8298e5f348275df6fe5ba58dbce2b7234b32a5a85f12ec15766ec0e008b0795`.
The immutable paired source and proof outputs are retained in
[artifact #15206175231](https://github.com/monacofj/moeabench/actions/runs/46013316457/artifacts/15206175231),
ZIP SHA256
`5b23aa36b3c8cc692d04ef34a876388168772f2508c84a20e6dabc3f044c305f`.

**Scope limitation:** no mathematical result yet establishes that
this three-subset union exhausts the entire original Pareto
front. In particular, the missing angular strata and global
indicator measure/quality obligations remain unresolved;
the union coverage figure is not the global GT covering
radius. Original DTLZ5 remains scientifically invalid because
a selected decision has a strict exact off-ray dominator;
the five original DTLZ6 unproved rows remain **unverified**.
No accepted ADR, production generator, frozen baseline or
preexisting regression test was modified.


### From second-support radial curve to a complete-radial 2D surface (2026-11-27)

A stronger result for the original `M=4,K=1` problems
extends the separately certified second-support
`(x1,x2,x3)=(0,1,0)` **curve** to a genuine continuous
**surface** with `x1` varying. Its angular support face is
`x2=1,x3=0`, distinct from the previous `x2=x3=1`
first-support surface.

For **DTLZ5**, the surface uses `0<=x1<=1/4`,
`0<=t=x4<=1`, `g=(t-1/2)^2` (both tail branches and
the complete original `0<=g<=1/4`). For **DTLZ6**, it uses
`0<=x1<=3/16`, `0<=u=g<=1`, `x4=u^10`
(the entire original `0<=g<=1`).

The independent sine-power global support theorem for
**objective 2** has exponent `p=2`. Because the sufficient
strict inequality depends only on `rmax`, `x1` and
this exponent, the previously exact-rationally proved
uniform margin
`1-2/pi_lower-(rmax*pi_upper*xmax/2)^2 > 0`
applies to this second angular support face as well.
The original spherical derivative bound is also uniform
in the choice of these inner boundary angles. Therefore
an exact rational tensor grid with maximum parameter
gaps `dx,dr` has the rigorous raw Euclidean
continuous surface-to-grid upper

```text
rmax*pi_upper*dx/4 + (1+pi_upper/2)*dr/2.
```

Research-only
[`dtlz56_second_support_full_radial_surface.py`](../scripts/audit/dtlz56_second_support_full_radial_surface.py)
recomputes the first-face *geometric* upper bound but
**independently replays the second-support objective 2**
global-PF certificate at each exact synthetic grid node,
using rational DTLZ5 support or DTLZ6 integer tenth-root
intervals. The proof applies uniformly to **every**
point in each continuous second-support surface, not
only its 25 grid nodes. At `g=0`, the original unit-radius
Pareto theorem applies. Missing or forged proof records
fail closed.

A further research-only
[`dtlz56_second_support_surface_actual_source.py`](../scripts/audit/dtlz56_second_support_surface_actual_source.py)
then combines the continuum-to-grid L2 upper with rigorous
per-node nearest-**actual original selected PS** interval
L1 uppers. It verifies the original paired source PS/F
identity and independently replays the entire certificate.
Unlike the previously certified second-support radial
curve, this is a **two-dimensional** positive-`g`
surface over the full original feasible radial range.

The only accepted scientific conclusion is the exact
Pareto membership and covering upper for this **declared
surface**. No theorem says the union of the existing
first- and second-support surfaces, the g=0 curve and
their intersections exhausts the full original PF;
whole-reference validity, the rigorously known dominated
DTLZ5 source decision, five unverified DTLZ6 rows,
archived finite F alignment, indicator quality and ADR0059
final acceptance remain separate open obligations.
No existing regression, production implementation,
approved ADR or frozen baseline was modified.


### Two full-radial continuous support surfaces: exact union acceptance boundary

For original `M=4,K=1` DTLZ5 and DTLZ6, the source-bound
mathematical proof now studies **two distinct two-dimensional
continuous positive-g supporting surfaces** (and the full
`g=0` curve), instead of a surface and only a second
one-dimensional radial curve:

- First-support surface `x2=x3=1`, supporting objective 1.
- Second-support surface `x2=1,x3=0`, supporting
  objective 2, including an entire previously certified
  `x1=0` second-support radial curve.

Each surface has `0<=x1<=1/4` for DTLZ5 or
`0<=x1<=3/16` for DTLZ6 and covers the **entire**
original feasible radial range (`0<=g<=1/4` or `0<=g<=1`
respectively). The second support surface is proved
uniformly by the original p=2 exact global sine-power
criterion for objective 2, independently replayed at
all synthetic grid decisions. Its conservative spherical
Lipschitz bound is the same as that of the first
surface because it is uniform over these inner boundary
angle choices. New research-only modules
[`dtlz56_second_support_full_radial_surface.py`](../scripts/audit/dtlz56_second_support_full_radial_surface.py)
and
[`dtlz56_second_support_surface_actual_source.py`](../scripts/audit/dtlz56_second_support_surface_actual_source.py)
connect this **second continuous surface** to the
unchanged original source-selected PS using exact-rational
outward trigonometric intervals, including tenth-root
enclosures for the actual DTLZ6 decision-tail values.

A new
[`dtlz56_two_surface_union_cover.py`](../scripts/audit/dtlz56_two_surface_union_cover.py)
takes the rigorous maximum of the complete g=0 curve,
first surface and second surface **to the identical
original selected PS**. It independently replays
the previous source-bound three-subset proof, the
new second-surface proof, the exact decision sequence
SHA256 and original paired artifact SHA256; records
all exact rational component bounds and does not replace
the original sampler or proof ledger. The earlier
one-dimensional second-support curve is a strict subset
of the new second-support surface and is no longer
an independent top-level union member.

The union remains a **declared subset** of the
unknown full original Pareto front. This work does
not assert that these surfaces exhaust all active
angular support patterns, or that source-selected
decision images are all Pareto-valid (DTLZ5 row 10
is rigorously dominated), or claim a certified
IGD/IGD+/HV reference measure, threshold or
full-GT acceptance. No accepted ADR, production
sampler, frozen baseline or existing regression
test was changed.


#### Exhaustiveness of the *currently available sufficient support patterns* at M=4

The existing generalized sine-power support predicate has
exactly **two** objective-support patterns at `M=4`:
objective 1 with `x1=0,x2=x3=1), and objective 2 with
`x1=0,x2=1,x3=0). The tight-sine theorem extends each
pattern to a certified nonzero interval of `x1` with
uniform radial restrictions derived above. These two
patterns exhaust **only this particular sufficient
global-support theorem**. They do **not** exhaust the
entire unknown Pareto front: points not satisfying the
patterns may be globally Pareto optimal, dominated, or
unverified. An exhaustive *front* decomposition would
require additional independently proved necessity or
dominance exclusions across all remaining angular
decisions, and is a separate scientific obligation.


### Source-bound validation of TWO full-radial continuous support surfaces (2026-11-27)

The source-bound
[CI #46023262888](https://github.com/monacofj/moeabench/actions/runs/46023262888)
successfully executed the new additive mathematical/unit tests,
reproduced the unchanged original DTLZ5/DTLZ6
`M=4,K=1,n=16` source PS/F, independently replayed the
new **continuous second-support 2D full-radial surface**
proof against each original selected PS, and independently
replayed the newer **union of the complete g=0 curve and TWO
different full-radial positive-PF surfaces** before the
unchanged scientific GT acceptance correctly rejected
the rigorously dominated DTLZ5 source row 10.
The focused mathematical
[CI #46023366574](https://github.com/monacofj/moeabench/actions/runs/46023366574)
also passed **12 new tests** including forged-proof and
changed-source rejection, with uniform exact second-support
margins `0.12242308893394799` (DTLZ5) and
`0.016401947906620893` (DTLZ6).

The bounds, all derived with exact rational outward original
objective enclosures, are:

| Original `M=4,K=1,n=16` selected PS | Complete radial **first** support surface (raw L2 upper) | Complete radial **second** support surface (raw L2 upper) | Complete `g=0` curve (raw L2 upper) | **Union of both surfaces and g=0** (raw L2 upper) |
| --- | ---: | ---: | ---: | ---: |
| DTLZ5 | 0.6076874658835237 | **0.6076874658835237** | 0.2617993877991494 | **0.6076874658835237** |
| DTLZ6 | 0.9621471362242676 | **0.895105839761027** | 0.2617993877991494 | **0.9621471362242676** |

The first support surface and second support surface have
distinct angular boundary choices, `x2=x3=1` (objective 1)
versus `x2=1,x3=0` (objective 2). The latter strictly
extends the previously certified one-dimensional
second-support radial curve. Thus the *covered continuous
region* has expanded although the maximum numerical
upper bound for the union did not decrease: the previous
first-support surface remains the limiting bound.
This is a genuine continuous-subset improvement,
not an increased confidence in whole-PF completeness.

The complete PS/F, first and second surface exact proof
JSON records, previous continuous curve and union proofs,
and both new two-surface union records were preserved in
[artifact #15210212911](https://github.com/monacofj/moeabench/actions/runs/46023262888/artifacts/15210212911),
ZIP SHA256
`6cc8dda5d5f35f8e0c73ff828d780901a0268d7ea1dcce35c1d09e579fda5c75`.
DTLZ5 paired PS/F SHA256
`603155b6782c12def81e0279b7b8a476e3e70eef588722bd3d5ec6e053d39fc7`;
the DTLZ6 paired **ZIP/NPZ byte** SHA256 in this
run was
`d4dd6e5da6f9e9c1b9dda3fc0788d75382a56ed8f54adde1ca60ff8615cc6c78`,
which should **not** be taken as evidence of different
canonical decision rows compared with earlier runs.

The first- and second-surface theorem cover the full
original admissible radial interval but only two
**sufficiently supported angular faces**. No proof
establishes their union is the entire Pareto front.
Finite source pointwise membership, exact stored F,
full indicator suitability, continuous component
necessity and ADR0059 final scientific approval remain
independent unresolved obligations; DTLZ5's dominated
selected row keeps the whole source reference rejected.
No existing regression, production code, ADR or frozen
baseline was modified.


### Necessary angular-boundary condition for ALL original positive-g Pareto decisions

A new **global negative result** substantially reduces the
unresolved angular geometry. For any original DTLZ5 or
DTLZ6 with `M>=3,K>=1`, every feasible decision
`u=(x1,...,x_(M-1))` with `g>0` and **all**
inner angular positions `0<x_i<1` for
`i=2,...,M-1` is **rigorously dominated** by an
independently constructed feasible decision. The original
same-ray inversion lemma yields the proof directly, without
a numerical search or a global optimizer:

```text
d_i = g*(2*x_i-1)/(1+g)
q   = max_i |d_i|
all 0<x_i<1 => q < g/(1+g)
g_min = q/(1-q) < g
g' = (g+g_min)/2
x'_1=x_1
x'_i = 1/2 + d_i*(1+g')/(2*g')  in [0,1]
F(x',g') = ((1+g')/(1+g))*F(x,g)
              with 0 < (1+g')/(1+g) < 1.
```

Because the objective vector has strictly positive norm
`1+g` and all components are nonnegative, this is
Pareto dominance with at least one strict improvement,
not merely a change in an angular coordinate. Feasible
original DTLZ5 tails realizing `g'` exist by the original
radial range `[0,K/4]`; DTLZ6 tails similarly realize
`g'` in `[0,K]`.

Thus a **necessary** condition for a positive-`g`
global Pareto decision is that **at least one inner
position lies exactly at 0 or 1**. In original `M=4`,
every positive-`g` Pareto decision must lie on at least
one of the four angular boundary faces
`x2=0`, `x2=1`, `x3=0`, `x3=1`.
This excludes the entire positive-`g` open inner-angle
region, including rational and irrational decision
coordinates. It is a statement about the original
continuous decision/objective geometry, not a finite
sampling observation.

The research-only
[`dtlz56_open_inner_angle_exclusion.py`](../scripts/audit/dtlz56_open_inner_angle_exclusion.py)
replays the existing independent exact-rational same-ray
proof, records the strictly smaller radial witness and
exact objective scale, and **fails closed** outside
the open-inner domain (including `g=0` and boundary
points). A new additive suite tests DTLZ5/DTLZ6,
higher `M,K`, near-boundary cases and forged records;
a separate focused CI workflow runs the theorem
without regenerating source GTs.

**Scientific limit:** being on one of the boundary faces
is *necessary*, not *sufficient*. The newly proved
first/second-support positive-`g` continuous surfaces
are known global-PF subsets, but additional points on
the four boundary faces may be Pareto, dominated or
unverified. Further work must characterize these faces,
their intersections and x1 extent before asserting
whole-front completeness, indicator suitability or GT
certification. The original DTLZ5 row-10 off-ray
dominance result remains a separate mandatory
scientific failure. No production, accepted ADR,
frozen baseline or preexisting regression test changed.


#### Applying the necessary angular-boundary theorem to original selected PS

The additive research-only
[`dtlz56_original_ps_open_inner_exclusion.py`](../scripts/audit/dtlz56_original_ps_open_inner_exclusion.py)
applies the new **universal strict same-ray exclusion**
to every original source-selected decision in the immutable
paired `M=4,K=1,n=16` PS/F evidence. It uses the
**exact IEEE-754 decision bits**, not approximate objective
comparisons. Original DTLZ5 has `g>0` exactly iff
`x4!=1/2`; original DTLZ6 has `g>0` exactly iff
`x4>0`. Therefore the condition
`0<x2<1 and 0<x3<1 and g>0`
**rigorously proves that selected row strictly dominated**
without a nonlinear solver. For DTLZ5, the exact rational
same-ray witness is also fully constructed and replayed.
For DTLZ6, the proof uses the *exact real* positive
`g=x4^(1/10)`, which may be irrational: the symbolic
witness with `g'=(g+gmin)/2`, exact
`x4'=(g')^10` and the same unchanged-angle ratio
`(1+g')/(1+g)<1` needs no unproved floating root.

The new source-bound CI step regenerates both
original n16 paired source PS/F bundles, writes a
**write-once** source-digest-linked exclusion ledger,
independently replays its exact decisions, and stores
any proved dominated row indices. Other rows are
**unverified**, never accepted merely because they
lie on an angular boundary. The old strict off-ray
DTLZ5 row-10 negative acceptance check is retained:
the new necessary-condition screen is **additive**
and cannot replace it. This may reveal additional
known-bad source rows without requiring heavy
numerical optimization. No old regression, accepted
ADR, production sampler or historical baseline is
changed.


### Independent necessary last-objective cap for positive-g Pareto membership (2026-11-28)

A second global **negative theorem** constrains the
remaining original DTLZ5/DTLZ6 angular boundary regions.
In the original nonnegative hyperspherical objectives,
the **last** objective is exactly

```text
F_M=(1+g)*sin(pi*x1/2).
```

The original feasible `g=0,x1=1` axial decision,
with arbitrary inner angular coordinates, has the
exact-real objective image `(0,...,0,1)`.
Consequently, ANY feasible original positive-`g`
decision with
`(1+g)*sin(pi*x1/2)>1` is **strictly globally
dominated**, irrespective of **all** its inner
angular positions. The exact endpoint `x1=1,g>0`
is also strictly dominated, because
`sin(pi/2)=1`, even when finite rational Taylor
intervals cannot separate tiny `g>0`.

This exclusion complements the earlier exact
same-ray result: every original positive-`g`
Pareto decision must simultaneously (i) have
**at least one inner position at 0 or 1** and
(ii) satisfy the **last-axis cap**
`(1+g)*sin(pi*x1/2)<=1` (with `x1=1,g>0`
excluded). The latter is **necessary, not
sufficient**. For example, `x1>=3/4,g>=1/8`
is a strictly dominated continuous angular wedge,
since the exact rational bound
`(1+1/8)*sin(3*pi/8)>1` has a positive margin.
Both inequalities apply to any original `M>=2`
and `K>=1` within the original feasible `g`
ranges.

The research-only module
[`dtlz56_last_objective_cap_exclusion.py`](../scripts/audit/dtlz56_last_objective_cap_exclusion.py)
uses outward rational Machin pi and alternating
Taylor sine enclosures to prove strict positive
separation from 1, with a separate symbolic
`x1=1` endpoint proof. A declared exact
rational `g_lower<=g` is sufficient, including
a separately rigorous integer tenth-root lower
bound for DTLZ6's possibly irrational radial
function; the method does not approximate a
real number and call it exact. Cases without
strict proof **abstain**.

An additive source-bound module
[`dtlz56_original_ps_last_objective_cap.py`](../scripts/audit/dtlz56_original_ps_last_objective_cap.py)
recomputes all **original selected binary PS
decisions** (M4 K1 n16), derives DTLZ5
`g=(tail-1/2)^2` exactly or DTLZ6
`g_lower` by exact integer root enclosure,
records any provably dominated rows, and
independently replays a source-digest-linked
write-once JSON ledger in the existing
scientific original-source workflow. New additive
theorem and source unit tests, a fast standalone
CI workflow and the source-bound step reject
forged records or wrong references. The
earlier full off-ray DTLZ5 row-10 dominance
gate remains independent, unchanged and
mandatory: the last-axis cap must **not**
replace a more complete scientific audit.

**Scope:** these two exclusions shrink the
possible complete positive-`g` frontier
without claiming coverage or membership of
the remaining boundary faces. Indicator
fitness, exact stored finite F, unverified
DTLZ6 source decisions and final ADR0059
acceptance remain separate. No production
sampler, accepted ADR, frozen baseline
or preexisting regression test was modified.


### CI validation: both independent necessary angular exclusions on original selected PS (2026-11-28)

The focused last-objective unit/analytic [CI #46170730180](https://github.com/monacofj/moeabench/actions/runs/46170730180) passed **27 additive tests** and independently reproduced positive rational exclusion margin `0.0393644740751976` for `x1=3/4,g_lower=1/8`, in original DTLZ5/DTLZ6.

The unchanged original selected `M=4,K=1,n=16` source-bound [CI #46170730211](https://github.com/monacofj/moeabench/actions/runs/46170730211) passed **100** scientific/additive tests, regenerated original paired PS/F, and independently executed the **two** new exact source screens before the correctly failing old strict DTLZ5 off-ray scientific acceptance:

| Exclusion applied to original 16 selected decisions | DTLZ5 rigorously dominated selected indices | DTLZ6 rigorously dominated selected indices |
| --- | --- | --- |
| Positive-`g` all-inner-angles-open same-ray necessary condition | `[]` | `[]` |
| Positive-`g` last-objective exceeding unit-axis cap | `[]` | `[]` |
| Independent original off-ray strict dominance theorem | **`[10]`** | No corresponding dominated result from this source gate |

The absence of exclusion from either necessary-condition screen
means **only that the particular criterion did not prove
dominance**, not that a selected row is globally Pareto
optimal. DTLZ5's known row 10 remains **proven dominated** by
a different *off-ray* feasible decision and the original
selected GT remains scientifically rejected. DTLZ6 original
selected source rows with unresolved global membership
remain unverified.

The proof JSON ledgers, original paired PS/F evidence,
full-radial surface proofs and union certificates were
archived in
[artifact #15273816716](https://github.com/monacofj/moeabench/actions/runs/46170730211/artifacts/15273816716),
ZIP SHA256
`5b781d8b926088dd36827a69a6a13c29d3d636d10731dc0957b3320c36e4fc8e`.
The source-bound workflow's final RED status is intentional,
caused by the **preexisting scientifically correct
acceptance gate**, after both new screens and source-bound
proofs passed.

**Next scientific obligation:** develop boundary-specific
*necessary-and-sufficient* Pareto conditions (or a rigorous
general off-ray dominance classifier) for configurations
satisfying both coarse necessary conditions, then use that
to decide complete GT membership and coverage. The two
exclusion conditions should not be mistaken for a global
Pareto oracle. No production changes, ADR changes,
existing regression modifications or baseline updates
were made in this research work.


### A rigorous OFF-RAY dominator from the entire original g=0 Pareto curve

The two previously established global negative conditions
(open inner angles and last-axis cap) did not identify any
additional **original selected** M4/K1 n16 source rows.
Neither condition addresses the general off-ray domination
which was independently proved for DTLZ5 original row 10.

A new exact global negative theorem uses the **entire**
continuous original DTLZ5/DTLZ6 `g=0` PF curve, without
sampling or a numerical optimization oracle. For original
`M=4,K=1`, its objective image is exactly

```text
F_zero(a)=(cos(a)/2, cos(a)/2, cos(a)/sqrt(2), sin(a)),
a in [0,pi/2].
```

For any feasible original candidate with exact-real
objective vector `y=(y1,y2,y3,c)`, `0<=c<=1`,
choose the **feasible** point on that continuous curve
whose last objective equals `c`. Its image is exactly

```text
z=(sqrt(1-c²)/2, sqrt(1-c²)/2,
   sqrt((1-c²)/2), c).
```

Therefore `z_i<=y_i` for all four objectives is
**equivalent** to the three purely algebraic inequalities

```text
4*y1² >= 1-c²,
4*y2² >= 1-c²,
2*y3² >= 1-c².
```

For original `g>0`, `||y||_2=1+g>1=||z||_2`,
so at least one inequality is strict. Hence this
criterion proves true **global, off-ray, strict**
domination by a genuine original feasible g=0
decision, for **any** angular boundary configuration.
It is a sufficient strict-dominance theorem, not a
sufficient Pareto-membership theorem.

The research-only
[`dtlz56_gzero_offray_dominance.py`](../scripts/audit/dtlz56_gzero_offray_dominance.py)
proves the three inequalities using **outward exact-rational
intervals of the original objective equations**, with
Machin/Taylor sine and cosine enclosures, and
integer tenth-root rational enclosures of potentially
irrational original DTLZ6 radial `g`.
For interval lower bounds `L_i` of the first three
objective coordinates, and lower/upper `L_c,U_c`
of the last coordinate, a **sound sufficient**
certificate requires `U_c<=1`,
`g>0` exactly, and

```text
4*L1² >= 1-Lc²,
4*L2² >= 1-Lc²,
2*L3² >= 1-Lc².
```

The same independent verifier deliberately **abstains**
if the strict conclusion cannot be proved (including
`g=0`, missing angular precision, last-objective cap
violations and other cases). It never promotes an
unexcluded decision to a proved Pareto member.

An additive original-selected PS ledger
[`dtlz56_original_ps_gzero_offray.py`](../scripts/audit/dtlz56_original_ps_gzero_offray.py)
replays the inequality on all unchanged original
selected M4/K1 n16 exact IEEE-754 decision rows,
writes the original paired PS/F artifact SHA256,
records any rigorously dominated indices and keeps
all other rows `unverified`. New independent tests
and a standalone fast CI check the mathematical
criterion and fail-closed behavior. The source-bound
CI uses this new theorem **before** the unchanged
mandatory independent DTLZ5 row-10 scientific
rejection. The actual source result should only
be reported once CI has completed; the new theorem
does not replace that independent rejection gate.
No production sampler, accepted ADR, frozen
baseline or preexisting regression test changed.


### Validated exact g=0 continuous-curve off-ray source screen (2026-11-28)

The independent focused
[CI #46172599820](https://github.com/monacofj/moeabench/actions/runs/46172599820)
**passed 16 new tests**, demonstrating strict
global off-ray dominance by a feasible exact
`g=0` curve point for independently constructed
positive-`g` candidates and fail-closed abstention
for proved globally Pareto-optimal positive-`g`
angular stratum members. The test replayed the
exact original rational squared-coordinate
inequalities for both DTLZ5 and DTLZ6.

Original unchanged selected
`M=4,K=1,n=16` source-bound
[CI #46172600009](https://github.com/monacofj/moeabench/actions/runs/46172600009)
passed **116 mathematical/additive tests**
and independently regenerated/replayed the
source-bound off-ray curve ledgers.
Its outcome for each selected source reference
was:

| Exact g=0 continuous-curve off-ray domination screen | Proved dominated selected indices |
| --- | --- |
| Original DTLZ5 n16 | `[]` |
| Original DTLZ6 n16 | `[]` |

This does **not** disprove the rigorously certified
off-ray dominance of original DTLZ5 selected row 10.
That separate exact witness decreases its objectives
in a way not realized by a `g=0` point;
indeed, this g=0 criterion's
`4*y1² >= 1-c²` condition is false for
that original row. As expected, the workflow
correctly **failed its unchanged mandatory
final DTLZ5 row-10 negative scientific acceptance**
after every new source-bound strict screening
step passed. The original PS/F and exact proof
ledgers were preserved in
[artifact #15274552687](https://github.com/monacofj/moeabench/actions/runs/46172600009/artifacts/15274552687),
ZIP SHA256
`cf5f233630324c5a6b67ddbb78721cff7641799a88c1ccf08b31d9f0ab9d5dd2`.

**Research direction:** general necessary exclusions
are useful to characterize continuous regions, but
none of the new open-inner, last-axis and
g=0 curve criteria has eliminated an additional
selected source row for these exact original
n16 test cases. The demonstrated DTLZ5
defect requires off-ray domination by
**positive-`g` feasible points**. Proceed with a
sound global off-ray classifier for supported
positive-`g` strata and assess a proof-gated
replacement reference, without claiming that
either constitutes a complete original PF
or an accepted GT until ADR0059's conditions
are met. The five still-unverified DTLZ6
selected rows also need individual decisive
classification. No accepted ADR, production
sampler, frozen baseline or preexisting
regression test has been modified.


### Sharper original DTLZ6 irrational-radial membership proof (2026-11-28)

The original DTLZ6 `M=4,K=1,n16` selected
PS still contains rows whose positive-`g` global
Pareto membership is **unverified**. The original
integer tenth-root interval theorem was already
rigorous, but conservatively used
`sin(theta)<=theta` as its only sine upper
bound. A new **research-only, opt-in** proof
[`dtlz6_tight_irrational_pf.py`](../scripts/audit/dtlz6_tight_irrational_pf.py)
combines the independently proven exact integer
tenth-root enclosure `g<=g_upper` with the
alternating Taylor upper bound

```text
sin(theta) <= theta-theta³/6+theta⁵/120
  for theta in [0,pi/2], with
theta_upper = pi_upper*x1/2.
```

The right-hand polynomial is increasing over
the relevant interval, so it remains a valid
upper when `theta` is replaced by
`theta_upper`. For any established original
inner-angle supporting-objective pattern of
sine power `p>=2`, define

```text
c_upper = (1+g_upper) *
  (theta_upper-theta_upper³/6+theta_upper⁵/120)
strict_margin = 1-4/(p*pi_lower)-c_upper².
```

A **strictly positive exact rational margin**
proves global Pareto membership of the
exact-real original candidate decision image
by the previously proved supporting-objective
monotonicity theorem, including candidates
whose radial tenth root is irrational.
Using the same `g_upper` and `pi` enclosure,
this cannot reject any case proved by the
coarser `sin(theta)<=theta` inequality.
Absence of proof is **unverified** and
does not imply domination or PF acceptance.

The companion
[`dtlz6_tight_selected_source.py`](../scripts/audit/dtlz6_tight_selected_source.py)
replays both old and new certificates against
the **same exact IEEE-754 decision bits** of
all originally selected PS rows, compares
their independently proved membership,
records newly proved indices and remaining
unverified indices, and writes an immutable
source-bound JSON evidence record.
A newly added focused CI workflow runs
this exact comparison after regenerating
the **unchanged original** DTLZ6
`M=4,K=1,n16` source PS/F; a separate fast
CI checks adversarial tests and the analytical
proof. The existing final source-bound workflow
also records the result *before* the unchanged
DTLZ5 dominated-row negative gate.

This is explicitly **not** a production
sampler change, a modification of previously
accepted mathematical conclusions, a repair
of a dominated DTLZ5 row, proof of the
complete original PF, finite stored objective
equality or ADR0059 GT indicator acceptance.
No accepted ADR, frozen baseline or
preexisting regression test was changed.


#### Audit fidelity to the preexisting five DTLZ6 inconclusive rows

The exact source ledger now **also independently invokes the
existing historical DTLZ6 mathematical source classifier**
(`classify_dtlz6_decision`, without changing it) on
each unchanged original selected decision, retaining
its status and basis. Alongside the new exact
Taylor/radial support proof, the report records
`historical_unverified_indices`,
`resolved_historical_unverified_indices`, and
`still_unverified_historical_indices`.
The ledger verifies that a row historically proved
globally PF-optimal is **never downgraded** by the
new method and that each newly resolved row carries a
replayed positive exact-rational membership proof.
This prevents falsely reporting a changed approximation
precision as an independently resolved case, and ties
the improvement to precisely the originally inconclusive
selected indices, previously `[6,7,10,11,12]`.
The new tests verify exact partition of that historical
unverified set. A new source-bound CI run must still
prove how many of those indices the stronger theorem
resolves on the actual originally selected PS.


#### Exact failure-mode diagnosis of original DTLZ6 inconclusive selected rows

The stronger rational tenth-root plus Taylor-sine theorem
**passed** its focused mathematical
[CI #46178006172](https://github.com/monacofj/moeabench/actions/runs/46178006172)
with 11 new tests. The source-bound
[CI #46178006290](https://github.com/monacofj/moeabench/actions/runs/46178006290)
replayed its decision-image proof over the unchanged
original DTLZ6 M4/K1 n16 selected PS with 127
passing mathematical/source tests: newly proved
historical selected indices `[]`, still
unverified indices `[6,7,10,11,12]`.
The old mandatory original DTLZ5 dominated row-10
acceptance remained correctly RED after those
independent positive checks. **Tightening the
existing sufficient support inequality did not
certify any of the historical five.**

To direct further mathematics, the research-only
[`dtlz6_selected_support_obstruction.py`](../scripts/audit/dtlz6_selected_support_obstruction.py)
replays the original historical source classifier
and new Taylor/root certificates on the exact
same original selected PS. For each historically
inconclusive row it records exact original binary
decision bits, the rigorous g lower/upper interval,
inner angular boundary identities, available
supporting objective/exponent, and the exact
rational strict support margin. The classification
separates an absent **currently sufficient**
angular support pattern from a supported pattern
with **nonpositive proven margin**. In either
case, the mathematically correct conclusion
remains `unverified`: a failed sufficient theorem
never implies Pareto domination. A new focused
source-bound workflow independently regenerates
the original DTLZ6 PS/F and archives a write-once
per-row report after verifying the five expected
historical indices; its actual results must not
be cited before CI approval.

This diagnostic is research evidence only; neither
the original sampler, the current accepted ADR,
the regression tests nor numerical baselines
are modified. It does not create an alternative
whole-front oracle, and DTLZ5's proved dominated
original selected row stays a separate rejection
of that GT.


### Exact five-row DTLZ6 obstruction split and positive-g off-ray verification (2026-11-28)

A new focused immutable original-source
[CI #46179984030](https://github.com/monacofj/moeabench/actions/runs/46179984030)
**PASSED** five additive diagnostic tests, independently
regenerated the original `M=4,K=1,n=16` selected DTLZ6
PS/F with byte-identical SHA256
`e8298e5f348275df6fe5ba58dbce2b7234b32a5a85f12ec15766ec0e008b0795`,
replayed the old and new exact mathematical source
certificates and characterized **all five remaining
unverified selected rows**:

| Selected row | Exact original angular boundary | Feasible radial regime | Exact proof obstruction |
| --- | --- | --- | --- |
| 6 | `x2=x3=1`, first-support objective 1 | `g=1` | **Nonpositive** strict sine-power support margin |
| 7 | `x2=1`, `0<x3<1` (near zero) | `0<g<1` | No currently proved sufficient angular support pattern |
| 10 | `x2=1,x3=0`, second-support objective 2 | `g=1` | **Nonpositive** strict sine-power support margin |
| 11 | `0<x2<1` (near 1), `x3=1` | `0<g<1` | No currently proved sufficient angular support pattern |
| 12 | `x2=x3=1`, first-support objective 1 | `0<g<1` | **Nonpositive** strict sine-power support margin |

The source-selected original binary decision coordinates,
independent exact integer tenth-root outward intervals,
all available supporting objective/power/margin statements
and explicit `unverified` scientific status were saved in
[artifact #15277251018](https://github.com/monacofj/moeabench/actions/runs/46179984030/artifacts/15277251018),
ZIP SHA256
`86299f0300c4c2a852519daf2cb8b172a0848a194ff959e39312d8465f16be6f`.

The result shows why another round of floating precision
or a tighter version of this *same* sufficient inequality
is unlikely to resolve all five cases. The two distinct
obstructions require different mathematical approaches:
necessary-and-sufficient support analysis (or strict
off-ray dominance) for the three rows with a nonpositive
margin, and genuinely new angular boundary support
arguments (or strict off-ray dominance) for the two
near-boundary rows. **Neither an absent supporting
pattern nor a nonpositive sufficient margin establishes
domination or Pareto membership**.

A further research-only
[`dtlz6_exact_offray_witness.py`](../scripts/audit/dtlz6_exact_offray_witness.py)
introduces a general DTLZ6 strict mathematical
domination checker for any proposed original
`M=4,K=1` feasible witness using outward
Machin/Taylor objective intervals and **integer
tenth-root enclosures** for both source and
witness original decision bits. It requires
strictly positive source-lower minus witness-upper
for **every** objective coordinate, and otherwise
abstains. The bounded and deterministic exploratory
[`dtlz6_selected_offray_search.py`](../scripts/audit/dtlz6_selected_offray_search.py)
uses numerical SLSQP *only to propose feasible
candidate witnesses*, and independently replays
the exact rational proof before allowing any
dominated-source conclusion. The source-bound
CI archives all proposed rigorous certificates,
distinguishes proven dominated from unverified
original row indices and never claims that a
numerical optimizer exhausts the feasible Pareto
front. Pending CI results may not be asserted
as scientific evidence.

No production sampler, approved ADR, regression
test or frozen baseline was modified; the
original DTLZ5 row 10 strictly dominated
selected GT gate is retained unchanged.


### NEW CONFIRMED DTLZ6 original selected strict off-ray dominators (2026-11-28)

The **unchanged original DTLZ6 `M=4,K=1,n_points=16`**
selected production PS **is scientifically INVALID**:
two original selected decisions, **indices 7 and 11**,
have **independently replayed exact-real feasible
strict off-ray dominators**.

The dedicated source-bound
[CI #46180246011](https://github.com/monacofj/moeabench/actions/runs/46180246011)
**PASSED** eight new additive verifier/search tests,
regenerated the unchanged original selected
PS/F (original paired SHA256
`e8298e5f348275df6fe5ba58dbce2b7234b32a5a85f12ec15766ec0e008b0795`),
and mathematically certified **all four source objective
lower minus witness objective upper margins strictly
positive** for **each** of rows **7** and **11**.
All decision coordinates are interpreted as their
exact original binary IEEE-754 rationals; the proof
evaluates the **original DTLZ6 analytical equations**
using outward exact rational Machin/Taylor trigonometric
bounds and **rigorous integer tenth-root enclosures**
for both potentially irrational source and feasible
witness radial values.

A deterministic bounded SLSQP numerical solver
was used solely to **discover** candidate feasible
witnesses. Its success/status and floating objective
values have **no role whatsoever** in the
mathematical acceptance. Each candidate must pass
the separately recomputed
[`dtlz6_exact_offray_witness.py`](../scripts/audit/dtlz6_exact_offray_witness.py)
strict rational four-coordinate proof and replay,
otherwise the report abstains. The original-source
audit
[`dtlz6_selected_offray_search.py`](../scripts/audit/dtlz6_selected_offray_search.py)
recorded precisely:

| Original DTLZ6 selected row | Independent strict off-ray membership result |
| --- | --- |
| **7** | **Rigorously strictly dominated** |
| **11** | **Rigorously strictly dominated** |
| 6, 10, 12 | **Unverified** (bounded numerical search is not a global dominance or membership oracle) |

The original PS/F and source report, exact binary
feasible dominator decisions and full independent
outward rational proof records are preserved in
[artifact #15276859964](https://github.com/monacofj/moeabench/actions/runs/46180246011/artifacts/15276859964),
ZIP SHA256
`291eba2f74bbd617ad0e39ccd49475ede93f3ed31f1d7b0167fc783c2a79c8f3`.

**Scientific implication:** both original test reference
samples are now **known invalid**: DTLZ5 original
selected row 10 has its established independent
strict off-ray dominator, and DTLZ6 original
selected rows 7 and 11 have the two new independently
verified strict off-ray dominators. This is a
failure of individual required GT membership,
regardless of continuous front coverage,
IGD/IGD+/HV, finite stored F precision or the
three still-unverified DTLZ6 selected rows.

The original source-bound CI now includes a
new additive DTLZ6 strict off-ray proof step
*before* the unchanged mandatory DTLZ5
negative scientific gate. A separate **additional**
DTLZ6 scientific rejection step runs even after
the expected DTLZ5 negative failure, independently
requiring the DTLZ6 strict dominated selected
indices to be **empty** for acceptance. The old
DTLZ5 negative scientific check is **untouched**.
Both fail-closed results and the source PS/F,
all proof records and environment are archived
before a research PR can claim the original GT
was accepted. The new scientific bug is tracked
separately as
[issue #213](https://github.com/monacofj/moeabench/issues/213)
and linked to the larger #175 and #176 efforts.

**Repair remains outstanding**. Before changing
production selection, ADR decisions or preexisting
regression tests, review applicable accepted ADRs
and explicitly seek authorization if an existing
decision or regression needs modification.
The previous proof-gated n16 counterfactual
selection is exploratory and does not by itself
constitute a validated original continuous PF,
full GT or indicator suitability certificate.
No production code, accepted ADR, existing
regression tests or frozen numerical baseline
was changed by this research discovery.


#### Reproduced source scalarizer provenance of dominated DTLZ6 rows

The independent research-only
[`dtlz6_original_selected_scalarization_trace.py`](../scripts/audit/dtlz6_original_selected_scalarization_trace.py)
wraps the **unchanged** original production
`scalarized_candidate()` and
`decision_vector()` for one original
DTLZ6 M4/K1 n16 PS call, restores both
functions in a `finally` block and traces
every original scalarizer result, angular
active-set flag, reconstructed decision and
selected reference row. The focused
[CI #46180704288](https://github.com/monacofj/moeabench/actions/runs/46180704288)
**PASSED**, reproducing 448 candidates and
the 16 selected rows. The two previously
independently **proved strictly dominated**
selected source rows have this precise original
provenance:

| Selected index | Original scalarizer pool index | Weight family | Original `angular_active_faces` (x2,x3) | Original selected decision near bound |
| --- | ---: | --- | --- | --- |
| **7** | **397** | Gamma | `[1,None]` | `x2=1`, `x3=0x1.48e188b289f83p-29` (interior extremely close to 0) |
| **11** | **282** | Gaussian | `[None,1]` | `x2=0x1.fffffed018db9p-1` (interior extremely close to 1), `x3=1` |

For each, the unchanged bounded scalarizer recorded
`abs_gap=0x1.ad838f922b400p-24`.
The original selected **decision sequence** SHA256
is `2d651d3cf2b16bf38cab21a7c3b8643f645c515d675be4ae063b4a1917334fb0`
(distinct from the original paired ZIP/NPZ byte
SHA256). All original 448 reconstructed source
provenance and the full 16-row selection map
are archived in
[artifact #15277122323](https://github.com/monacofj/moeabench/actions/runs/46180704288/artifacts/15277122323),
ZIP SHA256
`98335a5bd840648ecdb63f20e2f33ac9075b2bcc724cdcee7686cbbff409a869`.

**Interpretation:** both invalid selected decisions
are numerically very close to an angular boundary
yet have `None` recorded for the corresponding
active-set position. This is actionable original
scalarization/reconstruction/selection provenance.
It does **not** independently establish that
the scalarization `abs_gap` itself caused
the global domination, nor approve post-hoc
rounding or snapping of near-boundary positions.
The strict mathematical invalidity was already
proved independently by feasible original
off-ray witness certificates. Any production
repair must be justified against ADR0059 and
existing implementation/GT regression contracts
before changing the accepted behavior.


#### CI integration: independent mandatory DTLZ5 AND DTLZ6 negative scientific gates

[Full source-bound CI #46180571473](https://github.com/monacofj/moeabench/actions/runs/46180571473)
has independently confirmed the two known scientifically
invalid original selected M4/K1 n16 references:

* **135** research/additive mathematical/unit tests **PASSED**,
  including the new exact DTLZ6 interval strict
  witness/replay tests. Reproduction of original DTLZ5
  and DTLZ6 source PS/F and source-bound continuous
  coverage proofs **PASSED**.
* The **old, unchanged mandatory DTLZ5 scientific gate**
  correctly **FAILED** with `('DTLZ5',[10])`.
* The **new independent mandatory DTLZ6 scientific gate**
  correctly **FAILED** with `('DTLZ6',[7,11])`.
* The new DTLZ6 exact off-ray mathematical proof step
  executed **successfully before both scientific gates**.
  The remaining selected DTLZ6 rows `[6,10,12]`
  are still **unverified**, never approved simply because
  the bounded witness search found no dominator.
* The workflow archives the unchanged original
  PS/F, original reports, supporting continuous
  certificates and exact DTLZ6 off-ray feasible
  witness decisions and rational proof records under
  [artifact #15277227441](https://github.com/monacofj/moeabench/actions/runs/46180571473/artifacts/15277227441),
  ZIP SHA256
  `89660922399456a5482c6da4b4daf077ebde9760f12e9a9b63257559c751d5b4`.

The overall CI result is intentionally **RED** because
there are two **independently proved scientific defects**,
not because the new source-bound research checks failed.
The general unit-contract and stability-separation
workflows for the same research changes **PASSED**.
The original DTLZ5 gate was not edited; DTLZ6's
acceptance condition was added as a distinct
fail-closed check. No production generator, existing
regression test, accepted ADR or historical numerical
baseline was changed.

Remaining scientific work is **production GT repair**,
replay against the independently verified exact negative
witnesses, full continuous PF/component coverage and
finite IGD/IGD+/HV suitability. Until then **neither
original DTLZ5 nor DTLZ6 n16 selected reference is
acceptable**.


### Joint proof-gated original DTLZ5/DTLZ6 n16 replacement review (2026-11-28)

The two original `M=4,K=1,n=16` production
reference selections are now **rigorously proved
invalid**: original DTLZ5 selected index 10
and original DTLZ6 selected indices 7 and 11
are each globally strictly dominated by independently
verified original feasible off-ray decisions.
Their negative scientific acceptance gates must
remain active until a real production repair
passes fresh exact source-bound proof.

The research-only
[`dtlz56_paired_proof_gated_replacement.py`](../scripts/audit/dtlz56_paired_proof_gated_replacement.py)
reuses the earlier **independently proved** exact
original 448-candidate source-pool membership
audits (DTLZ5 and DTLZ6), without modifying the
sampler. It compares the **same sixteen-point
budget**, retaining four original `g=0` anchors
and selecting the remaining twelve decisions
only from a subset already carrying rigorous
*individual* Pareto-membership certificates.
All candidate indices are recorded for independent
source replay. For DTLZ5, both ordinary maximin
and a low-positive-`g` stratified alternative
are retained. For DTLZ6, normalized objective
distance is evaluated on exactly the same
independently proved 448-source subset for
original and proposed references.

An additive focused CI, new regression-free unit
contract and an archived paired JSON report
compare original selected known defects,
exact source proof eligibility, source-pool
normalized nearest-reference distance, radial
stratum coverage and original anchor preservation.
These reports explicitly distinguish:

* **Individual membership**: every proposed selected
  original decision must have a separately replayed
  global PF certificate, including any positive-g
  component; no merely optimized candidate qualifies.
* **Finite-source coverage**: a maximin/covering
  number on the original 448-source proved-PF
  candidate subset is **observational**; it does
  **not** bound the complete continuous Pareto
  front, establish component completeness or prove
  finite IGD/IGD+/HV adequacy.
* **Scientific acceptance**: whole-PF/component
  membership, source-bound environment/result
  verification and indicator-specific tolerances
  prescribed by ADR0059 remain **unverified**.
  Therefore none of these alternatives is approved
  as a new canonical GT or a repair to production
  `mop.ps()` by this comparison alone.

The original production generators, ADR0059 and
other accepted ADRs, old regression tests and
historical numerical baselines are **unchanged**.
Any production correction must be separately
reviewed against accepted ADR0006/0018/0056/0057/
0059 and the known exact off-ray failures.


#### CI result: paired original proof-gated finite-source alternatives

The research-only paired
[CI #46181475846](https://github.com/monacofj/moeabench/actions/runs/46181475846)
**PASSED** the new additive test and independently
regenerated both original `M=4,K=1`, n16/448
source-pool proof-reach analyses. It constructed
research-only alternatives retaining the four
original g=0 anchors and choosing the other twelve
decisions solely from **individually globally
Pareto-proved original source candidates**.
The entire alternative budgets therefore have
individual membership certificates, including
positive-g decisions, **without modifying** either
original production sampler.

Original 448-source pool proof reach remained:
DTLZ5 **430 proved globally PF, 1 proved
dominated, 17 unverified**; DTLZ6 **413 proved
globally PF, 0 dominated under the historical
coarse pool classifier, 35 unverified**.
The newer independently certified off-ray
dominators in DTLZ6 *selected* indices
7 and 11 are additional negative evidence
not automatically reflected in those older
historical whole-pool status counts: a point
that the original coarse classifier labelled
`unverified` must not be read as Pareto-valid.

Selected candidate-pool indices of the
proof-gated alternatives (each preceded by the
four original g=0 anchors) were:

| Problem | Twelve original proved-PF source indices |
| --- | --- |
| DTLZ5 | `334,337,95,443,388,238,370,130,400,397,401,148` |
| DTLZ6 | `288,415,396,379,382,410,116,157,388,158,362,339` |

For original DTLZ6, normalized Euclidean
finite-source covering radius **over the same
independently proved source-PF subset**:
original selected PS `0.2202018665534744`,
proof-gated alternative PS
`0.15132096602167844`;
alternative/original ratio
`0.6871920224387892` (~31.3% smaller).
This is a controlled observational
**finite 448-source subset comparison only**,
not a continuous-front Hausdorff/IGD/IGD+/HV
acceptance certificate. The DTLZ5 script
also records both ordinary and explicit
low-positive-g-stratified maximin selections
and their original/alternative objective
spacing observations. Full data and original
configurations are archived in
[artifact #15277452642](https://github.com/monacofj/moeabench/actions/runs/46181475846/artifacts/15277452642),
ZIP SHA256
`98a4cf2a3d4c7b73418691e2160f9ba2dc55c9f841a892d224f56289b209630e`.

The paired result is an **actionable bounded
replacement candidate** and demonstrates that
individual GT membership can be repaired
without simply deleting nondegenerate g>0
components. It does **not** establish
representation of every original PF component,
quantitative coverage suitability for original
2000/10000 calibration defaults, stable
cross-platform generation or fitness for
IGD/IGD+/HV. ADR0059's environment, result
and finite-indicator thresholds remain
unverified. Therefore neither original
GT is repaired in production and no new
canonical GT is scientifically accepted.
The original DTLZ5 and DTLZ6 negative
scientific gates remain mandatory.


### Independent continuous-subset bounds for both proof-gated selected alternatives (2026-11-28)

A research-only
[`dtlz56_proof_gated_continuous_coverage.py`](../scripts/audit/dtlz56_proof_gated_continuous_coverage.py)
now reconstructs the **unchanged original** DTLZ5/DTLZ6
`M=4,K=1,n_points=16` source selections and their
448 candidate decisions. It separately constructs
the already documented same-budget, individually
global-Pareto-proved alternatives from the original
candidate pool, retaining the four original exact
`g=0` anchors. For DTLZ5, the explicit
low-positive-`g` stratified candidate is used;
for DTLZ6, the source-normalized maximin selection
must reproduce the earlier counterfactual indices
exactly before any covering claim.

To avoid conflating finite-source nearest-neighbor
observations with continuous geometry, the new
source-bound checker independently recomputes the
preexisting **outward rational, one-sided raw Euclidean
upper** from each of three **rigorously global-PF**
continuous subsets to **each** selected reference:

1. The complete original `g=0` Pareto curve.
2. The first `x2=x3=1` full-admissible-radial
   globally proved Pareto support surface.
3. The second `x2=1,x3=0` full-admissible-radial
   globally proved Pareto support surface.

Each continuous-to-grid geometric Lipschitz bound
is added to interval-arithmetic worst
grid-to-nearest-actual-reference upper; the union
of those three declared subsets inherits the
maximum of the corresponding rigorous uppers.
Original and alternative PS decisions, proofs,
and immutable exact decision digests are retained
separately; the original known negative membership
indices `DTLZ5=[10]` and `DTLZ6=[7,11]`
are not waived. An additive test and an independent
CI workflow replay the calculation and persist
the complete original/alternative mathematical
proof JSON evidence without editing the original
sampler or previously accepted regression tests.

**Interpretation limitations:** a smaller
*upper bound* need not imply a smaller actual
covering radius (the upper may be conservative).
Nor are these three declared continuous surfaces
proved to exhaust the original full Pareto front;
other positive-`g` angular configurations are
unverified. Even a favorable three-subset
comparison does **not** qualify the full
GT, verify stored finite objective values or
establish IGD/IGD+/HV scientific acceptance
under ADR0059. A production change would require
separate architecture, environment and regression
review. The outcome of the new CI must be
measured before claiming numerical bounds.


#### Source-bound validation of continuous-subset coverage of proof-gated alternatives

The independent
[CI #46182104930](https://github.com/monacofj/moeabench/actions/runs/46182104930)
**PASSED** the new additive mathematical test,
independently rebuilt the unchanged original 448
candidate pools and all four original/alternative
selected n16 decision lists, and replayed outward
**exact-rational one-sided raw Euclidean coverage
uppers** for the three rigorously globally Pareto
continuous subsets described above:

| Problem and 16-point selected reference | Complete g=0 curve upper | First full-radial surface upper | Second full-radial surface upper | Union upper (max) |
| --- | ---: | ---: | ---: | ---: |
| Original DTLZ5, **scientifically invalid** | 0.2617993877991494 | 0.6076874658835237 | 0.6076874658835237 | **0.6076874658835237** |
| Individually proved-only DTLZ5 counterfactual | 0.2617993877991494 | 0.6076874658835237 | 0.6076874658835237 | **0.6076874658835237** |
| Original DTLZ6, **scientifically invalid** | 0.2617993877991494 | 0.9621471362242676 | 0.895105839761027 | **0.9621471362242676** |
| Individually proved-only DTLZ6 counterfactual | 0.2617993877991494 | **0.7690892931746114** | **0.9645018150046094** | **0.9645018150046094** |

All numbers are **certified upper bounds**, not
measurements of exact minimal distances and not
estimates of the entire mixed-angular original PF.
In DTLZ6 the alternative has a better **first**
surface upper, but a worse **second** surface
upper; the union maximum is therefore slightly
larger. This does **not** prove that its actual
continuous-subset coverage became worse. It
does mean that a global source-normalized maximin
selection should not be accepted as uniformly
better on the two distinct certified positive-g
surfaces. In DTLZ5 the coarse rigorous bounds
remain unchanged, despite removing the known
dominated original selected point 10.

The complete source traces, exact decision SHA256
records, per-node original-equation rational
interval certificates and both alternatives are
archived in
[artifact #15277894631](https://github.com/monacofj/moeabench/actions/runs/46182104930/artifacts/15277894631),
ZIP SHA256
`0d75df188015b1e90a214f6bc85f04c119cd88963fb25a018d12cab900694b35`.

**Scientific implication:** the earlier source-pool
finite observational 31.3% DTLZ6 covering-radius
improvement does **not** transfer automatically
to the rigorous declared continuous PF subsets.
A geometry-aware selection that explicitly
balances independent support faces is a potential
research improvement, but **even that** would
still require mathematical full original PF
decomposition, indicator-specific tolerances,
certified result/environment provenance and
review under ADR0059 prior to any production GT
replacement. Both original DTLZ5/DTLZ6
scientific negative membership gates must remain
red. No existing regression, accepted ADR,
production sampler or baseline changed.


### Research experiment: proof-gated geometry-balanced selection across both continuous radial PF surfaces (2026-11-28)

The preceding independently replayed comparison
established that global 448-source normalized maximin
can improve **finite-source** coverage yet worsen
one of the conservative **continuous-subset** rigorous
upper bounds. A new **research-only** selector
[`dtlz56_geometry_balanced_proof_gated_selection.py`](../scripts/audit/dtlz56_geometry_balanced_proof_gated_selection.py)
tests an alternative objective explicitly aware of
the two *different* rigorously certified full-radial
positive-`g` support surfaces. It retains the
four original exact `g=0` anchors, the same
16-point reference budget, the same 448 unchanged
source pool and the same previously replayed
per-decision exact Pareto-membership gate.

It uses 25 already globally-PF-certified rational
grid nodes on each support surface. Normalizing
objective-space distances by spans in the same
original source pool, a deterministic greedy
candidate selection chooses twelve eligible source
decisions by minimizing the maximum nearest-grid
squared distance across **both** surfaces at each
step. All potential selected candidate indices must
have independently proved global original-PF
membership *before* this observational numerical
objective-space heuristic is permitted to select
them. Once selected, the script independently
recomputes and preserves source-bound **exact
outward rational continuous one-sided raw L2
upper bounds** for the complete g0 curve and both
radial surfaces, comparing original GT, prior
proved-only maximin and new geometry-balanced
proved-only choice **side by side**. A bounded
standalone CI and additive research test preserve
the selection indices, distances and proofs.
The exact CI comparison results must not be
asserted until the workflow succeeds.

This is a **hypothesis test, not an assumed
improvement**: lower sampled-grid distance
need not lower the rigorous continuous upper,
the two surfaces are not proven to exhaust the
original global PF, and exact per-point membership
does not establish indicator suitability,
cross-platform numerical reproducibility or
release scientific acceptance under ADR0059.
The existing original DTLZ5 and DTLZ6 strict
dominated-member rejection gates are retained.
No production sampler, accepted ADR, old
regression or frozen baseline was modified.


#### Observed outcome of geometry-balanced proof-gated two-surface selection

The independent
[CI #46182997203](https://github.com/monacofj/moeabench/actions/runs/46182997203)
**PASSED** its additive test, independently
rebuilt both original 448-source candidate pools
and rechecked each proposed selected candidate's
already independently established original
global-Pareto membership. It replayed the
exact outward rational continuous-to-selected
source bounds for the original reference,
the previous proved-only global maximin
counterfactual, and the new **geometry-balanced
25+25-node objective-grid greedy** counterfactual.

| Problem / n16 reference | g0 curve | First full-radial surface | Second full-radial surface | Three-subset union upper |
| --- | ---: | ---: | ---: | ---: |
| Original DTLZ5 (dominated row 10) | 0.261799388 | 0.607687466 | 0.607687466 | **0.607687466** |
| Proof-gated DTLZ5 maximin/low-g alternative | 0.261799388 | 0.607687466 | 0.607687466 | **0.607687466** |
| **Proof-gated DTLZ5 geometry-balanced** | 0.261799388 | **0.530175881** | **0.556603834** | **0.556603834** |
| Original DTLZ6 (dominated rows 7,11) | 0.261799388 | 0.962147136 | 0.895105840 | **0.962147136** |
| Proof-gated DTLZ6 global maximin alternative | 0.261799388 | **0.769089293** | 0.964501815 | **0.964501815** |
| **Proof-gated DTLZ6 geometry-balanced** | **0.192512332** | 0.964573773 | **0.877471865** | **0.964573773** |

These numbers are mathematically **rigorous
conservative upper bounds for the three declared
continuous globally-PF-certified subsets**, not
measurements of exact covering radii, and the
union of those subsets is NOT proved equal to the
entire original PF.

The balanced selected original 448-source indices
(after four original g0 anchors) were:

* DTLZ5: `[308,377,337,282,274,342,2,334,9,339,13,382]`.
* DTLZ6: `[253,274,339,382,181,334,396,388,410,0,1,2]`.

**Scientific assessment:** the geometry-aware
candidate selector generates a strict improvement
in the **certified upper bound** for both known
positive-g surfaces of DTLZ5 relative to the
previous source counterfactual. For DTLZ6,
balancing the sampled 25+25 objective grid
redistributes the tradeoff: the second-surface
upper improves versus maximin (0.964502 to
0.877472), but the first-surface upper worsens
(0.769089 to 0.964574); the conservative union
upper remains slightly larger than maximin
and larger than the scientifically invalid
original. This means a **sampled-grid minimax
heuristic cannot be used as a substitute for
the rigorous continuous-bound objective**.
No claim is made about actual continuous
distance worsening when upper bounds increase.

The complete write-once original/maximin/
balanced exact source decision hashes, 12
selected proof-gated source indices per
problem, 25+25-node numerical selection
history, 3×3 exact rational source-bound
certificates and 3-subset union proof records
are preserved in
[artifact #15277869233](https://github.com/monacofj/moeabench/actions/runs/46182997203/artifacts/15277869233),
ZIP SHA256
`69806baf6d943611bceb1fdd1c682477ff50b6b3ce3273d883a437e42008dc46`.

**Next mathematical selection work:** test
stronger explicit allocations across both
positive-g surfaces, or optimize the conservative
continuous-bound grid-to-source component
directly under an independent exact proof gate.
Do not silently accept a 16-point replacement
without full original PF decomposition and
indicator/environment acceptance under ADR0059.
Production, accepted ADRs, original regression
tests and frozen baselines were unchanged,
and the original strict dominated-member
negative gates remain mandatory.


#### Second two-surface selection experiment: raw objective L1 nearest-grid criterion

The previous **proved-only geometry-balanced**
source selector used the maximum of
**source-normalized squared Euclidean**
25+25-node nearest distances. Its independently
replayed CI proved a better DTLZ5 three-subset
upper but failed to reduce the conservative
DTLZ6 continuous-subset union upper:
in DTLZ6 it moved the bottleneck from the
second to the first positive-g radial support
surface.

An independent second research-only selector
[`dtlz56_raw_l1_minimax_proof_gated.py`](../scripts/audit/dtlz56_raw_l1_minimax_proof_gated.py)
therefore tests a metric closer to the actual
mathematical proof: **unnormalized raw
objective-space L1 nearest-grid distance**,
matching the norm used in the rigorous
original-equation grid-node interval
upper certificates. On the same two
independently globally PF-certified 5×5
continuous-surface grids, it greedily
selects among **only independently
Pareto-proved original source candidates**
using lexicographic (i) smallest worst
nearest-node raw L1 distance over *both*
surfaces, (ii) smallest total nearest-node
raw L1 distance to prevent arbitrary
equal-maximum stagnation, and (iii)
stable source candidate index.
The same original 16-point budget and
four exact g0 anchors are mandatory.

The chosen reference is again subject to
independent **outward rational** continuous
g0/first/second surface coverage certificates,
side by side with original and previously
proved-only maximin references. The new
separate CI and additive research test
report the actual result without assuming
any improvement; neither numerical
greedy distances nor surviving proof-gated
candidate status establish full original
Pareto front completeness, finite IGD/IGD+/HV
fitness, or ADR0059 scientific approval.
Original dominated-member rejection
gates remain active. No production,
accepted ADR, previous regression
test or frozen baseline changed.


#### Validated raw-L1 geometry-aware proved-only alternative for BOTH original problems

The dedicated
[CI #46183418274](https://github.com/monacofj/moeabench/actions/runs/46183418274)
**PASSED** the new additive source-bound mathematical
comparison, independently regenerated the unchanged
original 448-candidate sources and all source-eligible
original globally PF-proved decisions, reconstructed
the same four g0 anchor prefix and 16-point budget,
and recomputed exact outward rational one-sided
raw Euclidean upper bounds on **each of the three
independently proven continuous PF subsets**:

| Problem and reference | g0 continuous curve upper | First full-radial support surface upper | Second full-radial support surface upper | Three-subset union upper |
| --- | ---: | ---: | ---: | ---: |
| Original DTLZ5, **dominated selected row 10** | 0.2617993877991494 | 0.6076874658835237 | 0.6076874658835237 | **0.6076874658835237** |
| DTLZ5 previous proof-gated global maximin | 0.2617993877991494 | 0.6076874658835237 | 0.6076874658835237 | **0.6076874658835237** |
| **DTLZ5 proof-gated raw-L1 two-surface choice** | 0.26179938779914946 | **0.5236136309410238** | **0.5210057191037912** | **0.5236136309410238** |
| Original DTLZ6, **dominated selected rows 7,11** | 0.2617993877991494 | 0.9621471362242676 | 0.895105839761027 | **0.9621471362242676** |
| DTLZ6 previous proof-gated global maximin | 0.2617993877991494 | **0.7690892931746114** | 0.9645018150046093 | **0.9645018150046093** |
| **DTLZ6 proof-gated raw-L1 two-surface choice** | 0.26179938779914946 | **0.7690892931746114** | **0.8774718649125421** | **0.8774718649125421** |

Unlike the earlier source-normalized
squared Euclidean minimax experiment,
this **raw-L1** nearest-grid criterion,
whose numerical objective is closer to the
rigorous original-equation interval
grid-to-reference L1 upper, produced
**smaller rigorous union uppers for both
DTLZ5 and DTLZ6** while retaining
individual original global PF membership
for all proposed selected decisions.

The twelve individually proved original
source-candidate indices (after the four
unchanged g0 anchors) were:

* DTLZ5: `[337,334,282,378,93,397,362,379,82,288,377,349]`.
* DTLZ6: `[415,274,388,396,379,382,339,61,410,109,443,292]`.

The full independent original-versus-maximin-versus-
raw-L1 source-bound proof records, selected
original binary decisions and proof SHA256
records, the numerical 25+25 grid greedy
history, and rational continuous surface
certificates are archived in
[artifact #15278552756](https://github.com/monacofj/moeabench/actions/runs/46183418274/artifacts/15278552756),
ZIP SHA256
`767130b443b9e8a7e74243908e1a239f2928c001e6f07a834e4bec4a2569f879`.

**Critical limitations remain**: the
numbers are independently verified
**conservative one-sided upper bounds
only**; they do not establish the exact
actual continuous distances, nor do the
g0 curve and two angular support surfaces
exhaust the unknown whole original
Pareto front. Individual membership
of all 16 points, even with these improved
subset bounds, is **not** a complete
GT or proof of IGD/IGD+/HV sensitivity,
density, unbiasedness or numerical
performance. ADR0059 environment,
numerical result and indicator-specific
acceptance obligations remain
`unverified`. The raw-L1 candidate
is a concrete *scientifically motivated
replacement direction*, not an authorized
production fix. Both original mandatory
strict dominated-member rejection gates
remain red, and no production sampler,
approved ADR, preexisting regression test
or frozen baseline was changed.
