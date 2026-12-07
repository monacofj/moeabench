<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Multi-Objective Problems (MOPs): DTLZ and DPF in moeabench

In the world of Multi-Objective Evolutionary Algorithms (MOEAs), benchmarks are not just sets of equations—they are the proving grounds where performance distributions are mapped and algorithmic limits are tested.

moeabench provides native, high-performance implementations of two critical benchmark families: **DTLZ** and **DPF**. Below, we document our journey in implementing these methods, from their theoretical foundations to our optimized, vectorized codebase.

---

## 1. The DTLZ Family: The Scalability Gold Standard

The **DTLZ** (Deb-Thiele-Laumanns-Zitzler) problem set is arguably the most influential benchmark family in the MOEA community. Introduced in 2002, these problems were designed to be scalable in both the number of objectives ($M$) and decision variables ($N$).

### The Technical Challenge
In many legacy implementations, DTLZ problems were coded using nested loops to evaluate one individual at a time. While this approach is functional, it fails as we scale to many-objective optimization (10+ objectives).

### Our Narrative: The Shift to Vectorization
When we refactored the DTLZ engine for moeabench, we prioritized "matrix thinking." We realized that the standard DTLZ evaluation functions (spherical, linear, etc.) could be entirely expressed through linear algebra and broadcasting.

For example, in `DTLZ1`, the $g$ factor calculation:
$$g = 100 \left[ K + \sum_{i \in M} (x_i - 0.5)^2 - \cos(20\pi(x_i - 0.5)) \right]$$

In our `DTLZ1.py`, this is calculated for the entire population in a single NumPy call, bypassing Python's slow iteration layer. This optimization allows researchers to run 30+ repetitions of massive experiments without their hardware grinding to a halt.


**The DTLZ8 Constraint Challenge (v0.7.6)**: 
Unlike its siblings, DTLZ8 is a constrained problem where the Pareto optimal solutions are governed by objective-based inequalities. Finding these theoretical points dynamically for any $M$ is non-trivial. In v0.7.6, we implemented a **Guided Analytical Solver** that samples both the symmetric central curve and the branching arms where constraints become active. This ensures that researchers have a strictly feasible, high-fidelity reference front for auditing, moving beyond static data files.

**Reference:**
*   K. Deb, L. Thiele, M. Laumanns, and E. Zitzler. "[Scalable multi-objective optimization test problems](https://doi.org/10.1109/CEC.2002.1007032)." *Proc. IEEE Congress on Evolutionary Computation (CEC)*, 2002.

### Original DTLZ5/DTLZ6 complete-front reference sampling

For **M >= 4**, the original DTLZ5/DTLZ6 fronts include Pareto-optimal regions with **g > 0**. The former deterministic **g=0-only** sampler was incomplete. The current `ps()/pf()` implementation uses bounded positive-weight Chebyshev scalarization, including globally explored `g>0` regions, while anchoring the exact original `g=0` curve. For strictly positive objective vectors, the full continuum of positive Chebyshev weights parameterizes the original Pareto front; each individual scalarization is globally bounded by one-dimensional interval branch-and-bound over `g` with an exact angular-patch capacity formula.

The output has the requested finite cardinality, deterministic seeds and objective-space maximin selection. Finite sampling is **not** a proof of exact uniformity or zero geometric covering error, and scalarization tolerance bounds numerical approximation. The original `evaluation()` equations remain unchanged. The independent validation protocol and results are tracked in [issue #65](https://github.com/monacofj/moeabench/issues/65).

---

## 2. The DPF Family: Conquering Degeneracy

While DTLZ problems are excellent for testing search capability, real-world problems often exhibit **Degenerate Pareto Fronts**. A front is degenerate when its dimensionality is lower than $M-1$.

### The Zhen et al. (2018) Approach
The **DPF** (Degenerate Pareto Front) benchmarks, introduced by Zhen et al., address this by projecting a lower-dimensional Pareto front into a higher-dimensional objective space.

### Our Narrative: Implementing the Chaotic Projection
Implementing DPF was significantly more complex than DTLZ. The core logic involves a "Projector" that uses chaotic weights (based on the Logistic Map) to ensure the degenerate front is distributed in a complex, non-trivial way across the $M$-dimensional space.


> [!IMPORTANT]
> **Mathematical Restoration (v0.4.1 - v0.7.6)**: 
> We identified and fixed a critical discrepancy in the DPF implementations. The chaotic weights are now **static and unsorted**, restoring the characteristic "stepped" geometry. 
> 
> Furthermore, in **v0.7.6**, we transitioned from random Monte Carlo sampling to **Structured Analytical Sampling** in `ps()`. This provides structured finite samples of the model geometry, rather than treating a numerical point cloud as mathematical truth. Coverage and membership remain separate properties; consult the RF diagnostics and the independent scientific evidence.

We implemented this logic in `moeabench/mops/base_dpf.py`, ensuring that even these complex projections are vectorized for performance.

**Reference:**
*   L. Zhen, M. Li, R. Cheng, D. Peng, and X. Yao. "[Multiobjective test problems with degenerate Pareto fronts](https://doi.org/10.48550/arXiv.1806.02706)." *IEEE Transactions on Evolutionary Computation*, vol. 22, no. 5, 2018.

---

## 3. The Implementation Journey: From Legacy to Clean API

moeabench was born from the need to move away from fragmented script-based benchmarks. In early iterations, we had multiple `I_*.py` files with conflicting evaluation logics. 

We consolidated everything into a clean, object-oriented structure:
1.  **Base Classes**: All problems now inherit from `BaseMop`, ensuring consistent metadata handling.
2.  **Analytical Optimals**: We implemented `.optimal()`, `.optimal_front()`, and `.optimal_set()` across DTLZ and DPF problems. These methods expose reference samples subject to each problem's documented mathematical and sampling limitations; they should not automatically be interpreted as complete analytical ground truth. For example, you can visualize a reference beside an experiment with: `mb.view.spaceplot(exp.optimal(), exp)`.
3.  **Independence & Seeds**: We ensured that every run is mathematically unique by tying the problem's random states to the Experiment's seed logic.

This documentation serves not just as a manual, but as a record of our commitment to technical rigor and high-performance analysis.


## Custom MOP reference-generation contract

## Current RF/RS contract (ADR 0061)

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
decision witnesses exist, RS is explicitly unavailable. The original
`source_gt`, `calibrated_gt`, and `assess_gt()` remain compatibility interfaces
for the existing sidecar and regression contracts. Ordinary `assess_rf()` uses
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

