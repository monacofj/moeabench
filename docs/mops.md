<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Multi-Objective Problems (MOPs): DTLZ and DPF in MoeaBench

Benchmark problems allow researchers to evaluate different aspects of multiobjective optimization under controlled conditions. The shape of the Pareto front, the difficulty of approaching it, the distribution of solutions along it, and the presence of constraints or redundant objectives can each affect the behavior of an algorithm.

MoeaBench provides native implementations of DTLZ1–DTLZ9 and DPF1–DPF5. The families are scalable: the number of objectives and decision variables can be configured subject to each problem's mathematical structure. This document describes what distinguishes the problems and how to select and configure them. Mathematical derivations, reference-generation methods and their limitations are developed in [rf.md](rf.md).

## 1. The DTLZ family

The Deb–Thiele–Laumanns–Zitzler (DTLZ) family separates several characteristics of an optimization problem. For example, two problems can have the same optimal objective-space geometry but very different search landscapes. Comparing an algorithm on DTLZ2 and DTLZ3 helps distinguish its ability to cover a spherical front from its ability to escape local fronts.

Let $M$ be the number of objectives and $N$ the number of decision variables. In DTLZ1–DTLZ7, the first $M-1$ variables determine the position parameters and the remaining $K=N-M+1$ variables enter the distance function. DTLZ8 and DTLZ9 instead use blocks of decision variables and impose constraints in objective space.

| Problem | Distinguishing properties | Experimental purpose |
| --- | --- | --- |
| DTLZ1 | Linear simplex front; multimodal distance function | Convergence in the presence of local fronts |
| DTLZ2 | Positive unit hypersphere front; quadratic distance function | Convergence and coverage of a curved front |
| DTLZ3 | DTLZ2 front geometry with a multimodal distance function | Separating search difficulty from front geometry |
| DTLZ4 | DTLZ2 geometry with a power-100 position transformation | Diversity under strongly biased decision-to-objective mapping |
| DTLZ5 | Angle transformation dependent on distance; degenerate curve for $M\leq3$, additional Pareto regions for $M\geq4$ | Search and representation when the front geometry differs from a full hypersphere |
| DTLZ6 | DTLZ5 angular structure with a different, power-based distance function | Effects of the modified search landscape and complex Pareto geometry |
| DTLZ7 | Disconnected Pareto regions | Discovery and preservation of separated trade-offs |
| DTLZ8 | Objective-based constraints; central curve and additional branches | Feasibility and coverage of constrained trade-offs |
| DTLZ9 | Objective-based curved constraints; one-dimensional front | Convergence and diversity along a constrained degenerate front |

For DTLZ1–DTLZ7 choose $N\geq M$; when configuring DTLZ7 with an explicit decision count, set its `K` parameter consistently to $N-M+1$. For DTLZ8 and DTLZ9, $M\geq2$ and $N\geq M$; choose $N$ as a multiple of $M$ so that every variable belongs to an equal-sized block. The implementation warns about a nonmultiple and ignores the remaining tail variables.

### Vectorized evaluation

MoeaBench evaluates populations as matrices with one decision vector per row. For instance, the DTLZ1 distance term for a decision vector is

$$g(\mathbf{x})=100\left[K+\sum_{i=M}^{N}\left((x_i-0.5)^2-\cos(20\pi(x_i-0.5))\right)\right],$$

where $K=N-M+1$. The native implementation uses NumPy to evaluate this expression across the population without a Python loop over individuals. Evaluation and the generation of Pareto reference samples are separate operations.

### Original DTLZ5 and DTLZ6

The original equations are retained. For $M=2,3$ the complete mathematical Pareto front is the $g=0$ curve. For $M=4$ it also contains two positive-$g$ surfaces, which the native reference generator constructs directly. For $M>4$ the generator uses sufficient-condition proposals and deterministic maximin selection, including positive-$g$ regions and bounded steering for DTLZ6 at $M=10$.

The higher-dimensional generator is approved for provisional production integration; its sufficient condition is not a complete characterization of the front. The mathematical membership of particular samples, finite coverage, regularity, numerical portability and suitability for indicators are different questions. The [scientific foundations](rf.md) and [release acceptance matrix](audits/release-100-acceptance-matrix.md) describe the evidence and its configuration and budget limits.

### Constrained DTLZ problems

DTLZ8 uses block averages and objective-based linear inequalities. Its native reference generator samples the published geometry, including the central curve and branching regions, and obtains corresponding decision vectors by inversion of constant blocks.

DTLZ9 uses block means of power-transformed decisions and curved objective-space constraints. Its reference generator discretizes the front by equal objective-space arc length and inverts the block transformation to obtain decisions.

The reference-generation methods do not imply that an arbitrary finite sample is sufficient for every indicator or experimental purpose.

**Source:** K. Deb, L. Thiele, M. Laumanns, and E. Zitzler, [Scalable multi-objective optimization test problems](https://doi.org/10.1109/CEC.2002.1007032), IEEE CEC, 2002.

## 2. The DPF family

A Pareto front is degenerate when its intrinsic dimension is smaller than the $M-1$ dimensions ordinarily associated with an unconstrained $M$-objective trade-off surface. For example, a curve embedded in three-dimensional objective space exhibits only one intrinsic degree of freedom.

The Degenerate Pareto Front (DPF) problems introduced by Zhen et al. use $D$ essential objectives and $M-D$ additional objectives to study this phenomenon. Choose $2\leq D<M$ for the intended degenerate configuration. The essential objective geometry has $D-1$ intrinsic dimensions, and DPF5 also includes a component with $M-1$ dimensions.

| Problem | Distinguishing properties | Experimental purpose |
| --- | --- | --- |
| DPF1 | Simplex-like essential front; linear redundant projection; multimodal distance term | Redundant objectives and convergence on a degenerate front |
| DPF2 | Disconnected DTLZ7-like essential front; squared redundant projection | Coverage of disconnected degenerate regions |
| DPF3 | Inverted hyperspherical essentials; biased angular mapping; ordered piecewise projections | Diversity on biased and nonlinearly projected degeneracy |
| DPF4 | Inverted hyperspherical essentials; linear angular mapping; ordered squared piecewise projections; multimodal distance term | Effects of a different projection and search landscape |
| DPF5 | Full-dimensional and degenerate components in the same mathematical front | Detecting and covering mixed-dimensional trade-offs |

The default decision count in DPF1–DPF4 is $N=D+K-1$ with $K=5$. DPF5 additionally requires $N\geq M$ because its distance function depends explicitly on $x_M$; the default is adjusted accordingly. DPF1–DPF4 can accommodate configurations with more objectives than decision variables.

The redundant projections use a fixed chaotic sequence (logistic map with initial value 0.1 and parameter 3.8). DPF1 and DPF2 use its weights in their generated order; DPF3 and DPF4 sort the thresholds required by their respective piecewise projections. DPF5 uses its own two-component construction. These distinctions are part of the mathematical models, not interchangeable sampling choices.

Native reference generation uses problem-specific structured and parametric samplers. In particular, DPF3 and DPF5 have dedicated geometry-aware sampling policies. The proofs, numerical precautions and limitations of these finite representations are developed in [rf.md](rf.md).

**Source:** L. Zhen, M. Li, R. Cheng, D. Peng, and X. Yao, [Multiobjective test problems with degenerate Pareto fronts](https://doi.org/10.48550/arXiv.1806.02706), IEEE Transactions on Evolutionary Computation, vol. 22, no. 5, 2018.

## 3. Selecting and using a problem

For example, the following creates a three-objective spherical benchmark and a five-objective degenerate benchmark with two essential objectives:

```python
import moeabench as mb

sphere = mb.mops.DTLZ2(M=3)
degenerate = mb.mops.DPF1(M=5, D=2)

F = sphere.pf(n_points=128)
X = degenerate.ps(n_points=128)
```

Both methods generate finite samples without calibrating or persisting a reference. The mathematical Pareto front (PF) and set (PS) must be distinguished from finite objective and decision references (RF and RS).

When an experiment requires an explicitly calibrated reference, use the MOP's calibration interface:

```python
sphere.calibrate(source_baseline="reference.json", n_points=128)
F = sphere.rf.points
X = sphere.rs.points  # None if no aligned decision rows are available
audit = sphere.assess_rf()
```

An existing sidecar restores its stored reference rather than silently creating a new one. RF and RS are owned by the MOP; a finite sample generated for visualization is not automatically the reference used for scientific comparison.

## 4. Custom problems

All native MOPs derive from the public `BaseMop` abstraction. A custom MOP must implement `evaluation(X)`; implementing `ps(n_points)` is optional but strongly recommended. The inherited `pf(n_points)` evaluates the decision sample. An objective-only `pf()` override is supported when no decision witnesses are available, and an unimplemented `ps()` raises an explanatory `NotImplementedError`.

The [reference guide](reference.md) documents the public API, including custom MOPs, calibration and adaptive calibration. The [scientific reference document](rf.md) explains why alignment, global Pareto membership, feasibility, component representation and finite coverage must be assessed separately.
