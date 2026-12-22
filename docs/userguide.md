<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# MoeaBench User Guide

Comparative studies of multi-objective evolutionary algorithms (MOEAs) rely on stochastic experiments whose evaluation reliability depends on methodological and computational choices extending beyond the algorithms themselves. These include random seed management, reference fronts and points, normalization scales, performance indicators, statistical procedures, and computing environments.

When implemented through separate, experiment-specific scripts, these procedures introduce opportunities for programming errors, inconsistent conventions, and undocumented assumptions, hindering reproducibility and independent reanalysis.

MoeaBench is an **extensible analytical toolkit** for multi-objective evolutionary optimization research that provides an experiment-centric abstraction layer over established benchmarking engines, orchestrating their use within a unified experimental workflow. Through intuitive high-level operations, it makes sophisticated quantitative analyses and visualizations readily accessible without requiring researchers to manually implement the underlying procedures, allowing them to concentrate on experimental design and the interpretation of results.

MoeaBench complements raw performance metrics with descriptive and interpretative summaries that facilitate the understanding of experimental results. It also supports scientific reproducibility by preserving artifact provenance and addressing numerical variations that may arise across different execution environments.

Alongside classical benchmarks and performance indicators, MoeaBench provides original analytical methods for characterizing population structure, as well as explicit plugin contracts that allow researchers to incorporate their own problems and algorithms without modifying the framework.

This document is a tutorial-style user guide for MoeaBench.

For more in-depth coverage of technical details, implementation internals, and scientific foundations, please refer to the [documentation index](https://github.com/monacofj/moeabench/blob/main/docs/index.md).


## Overview and Key Features

MoeaBench is an extensible analytical toolkit for multi-objective evolutionary optimization research, built on established scientific Python libraries and optimization engines, including pymoo, DEAP, moocore, NumPy, SciPy, pandas, Plotly, and Matplotlib. It provides native implementations of the DTLZ and DPF benchmark families, together with ready-to-use implementations of established multi-objective evolutionary algorithms (MOEAs), such as NSGA-III, MOEA/D, and SPEA2. Its **extensible plugin architecture** allows researchers to incorporate their own multi-objective problems (MOPs) and MOEAs into the same experimental and analytical workflow through explicit programming contracts, without modifying the core library. For example, an objective-only MOP can provide its own `evaluation()` and `pf()` implementations without implementing `ps()`.

At the core of MoeaBench is an **experiment-centric architecture**. An experiment object carries its problem, algorithm, configuration, runs, random seeds, and provenance throughout execution and analysis. A consistent analytical API allows functions to operate directly on experiments, individual runs, populations, or analytical result objects. For example, Hypervolume can be computed using `mb.metrics.hv(exp)`, `mb.metrics.hv(exp[0])`, or `mb.metrics.hv(exp[0].pop())`. Experiments and analytical results also provide descriptive textual reports that combine numerical summaries with configuration, provenance, and diagnostic information to guide interpretation, through methods such as `exp.report()`, `metric_matrix.report()`, and `stats_result.report()`.

MoeaBench supports classical performance indicators for assessing convergence and approximation quality, including Hypervolume (HV), GD, GD+, IGD, and IGD+. The framework imposes no hard-coded limits on the number of objectives (M) or decision variables (N), allowing, for example, many-objective DTLZ experiments with ten objectives. Practical feasibility depends on the selected problem, algorithm, and computational resources. To support **scalable indicator computation** in high-dimensional problems, MoeaBench employs vectorized computations and specialized exact or reproducible Monte Carlo backends, including Monte Carlo Hypervolume estimation.

An important aspect of performance assessment is the quality of the reference against which solutions are evaluated. MoeaBench provides facilities for the **generation, calibration, and assessment of Reference Fronts (RFs)**, typically dense objective-space samples of the mathematical Pareto Front (PF), and aligned Reference Sets (RSs) when decision-space witnesses are available. Reference assessment includes diagnostics for membership, feasibility, coverage, density, and regularity. These properties affect indicator values and their comparability across studies: GD and IGD, for instance, are computed against the selected RF, while absolute Hypervolume uses a calibrated reference basis.

For the statistical analysis of stochastic experiments, MoeaBench supports independent replications, summarizing mean performance and dispersion and providing hypothesis tests, effect sizes, and distribution-based comparisons to assess variability and robustness. Researchers can, for example, compare run-wise Hypervolume distributions using the Mann–Whitney U test and the Vargha–Delaney A12 effect size. Classical indicators are complemented by original analytical methods, such as Ordinal Hypervolume (OHV), and distribution-based methods, including Empirical Attainment Functions (EAF) and Earth Mover's Distance (EMD), for comparing stochastic performance and solution distributions.

MoeaBench also provides methods for **population structure and dominance analysis**, examining populations beyond the first Pareto front through non-dominated sorting to reveal rank distributions and selection-pressure patterns. These analytical capabilities are complemented by interactive and multidimensional scientific visualization, combining objective-space, temporal, distributional, and structural views. Researchers can explore solution geometry and search dynamics through interactive three-dimensional Pareto fronts, per-generation Hypervolume histories, and rank and strata visualizations, among other resources.

To support **scientific reproducibility**, MoeaBench tracks run seeds and deterministically derives independent seeds for registered stochastic components, avoiding unintended coupling between random streams. For instance, NSGA-III reference-direction generation receives a separately derived component seed recorded in the run metadata. The framework also addresses numerical and performance consistency across execution environments by checking runtime identity and selected numerical behavior against qualified references, recording experiment-specific environment provenance, and supporting versioned performance comparisons against frozen baselines. These assessments include numerical signatures and seed-wise solver performance, with conclusions limited to the tested execution profiles and cases.

Finally, MoeaBench supports experiment persistence and portability through ZIP archives that preserve experiment configurations, run results, population histories, calibrated RF and RS references, and scientific metadata. Experiments can be saved and restored using `exp.save()` and `exp.load()`, with selective restoration options. In support of open-science practices, the framework also records authorship, year, and SPDX license metadata in saved artifacts, adopting `Public domain` and `CC0-1.0` as explicit defaults that researchers can override, for example, through `exp.author` and `exp.license`.


## Verifying the execution environment

For reproducible scientific comparisons, distinguish a matching software
version set from demonstrated numerical behavior and from the environment
where a saved experiment was originally run:

```python
import moeabench as mb

versions = mb.system.verify_version()        # compare certified package versions
stability = mb.system.verify_stability()     # run explicit numerical smoke checks
```

The `versions["status"]` value is `MATCH`, `MISMATCH`, or
`UNCONFIGURED`. The `stability["status"]` value is `PASSED` or
`FAILED`; `stability["checks"]` identifies individual PRNG and solver
tests. Neither outcome proves that *every* possible experiment is
bit-for-bit reproducible.

After executing or loading an experiment, inspect its execution provenance:

```python
comparison = mb.system.verify_experiment(exp)
# comparison["status"]: MATCH, MISMATCH or UNKNOWN
```

The first `exp.run()` automatically checks certified versions and issues a
nonrepeating advisory for an unverified environment; it does not perform
the expensive numerical check. Archive loading compares recorded provenance
when present, and `exp.report()` displays the cached state without silently
running additional tests. An old archive with no provenance yields `UNKNOWN`.

For practical interpretation, developer certification, and limitations of
cross-platform NSGA-III reference directions, see
[Environment verification](reproducibility.md#environment-verification) and
[Scientific reproducibility](reproducibility.md).

## **Summary**
1.  **[Introduction: Design Philosophy](#1-introduction-design-philosophy)**
2.  **[Getting Started: Minimal Working Example](#2-getting-started-minimal-working-example)**
3.  **[Statistical Rigor: Stochastic Experimentation](#3-statistical-rigor-stochastic-experimentation)**
    - [Repeated Executions](#repeated-executions)
    - [Multi-Run Aggregation](#multi-run-aggregation)
    - [Joint Universe (`ref`)](#the-ref-argument-defining-the-universe)
4.  **[Data Architecture and Access Patterns](#4-data-architecture-and-access-patterns)**
    - [Selection Patterns](#example)
    - [Ergonomic Aliases](#ergonomic-aliases-layer-4)
5.  **[Data Filtering and Extraction](#5-data-filtering-and-extraction)**
6.  **[Data Access Convenience Methods](#6-data-access-convenience-methods)**
7.  **[Analytical Domains](#7-analytical-domains)**
    - [7.1. Topography (Metric Space Analysis)](#71-topography-metric-space-analysis)
    - [7.2. Performance (Scalar Metrics)](#72-performance-scalar-metrics)
    - [7.3. Stratification (Population Structure)](#73-stratification-population-structure)
8.  **[Extensibility: Custom Plugins](#9-extensibility-plugging-your-algorithm)**
    - [Custom MOP & MOEA Plugins](#custom-mop-plugin)
    10. **[Persistence](#10-persistence-save-and-load)**
11. **[Data Export (CSV)](#11-data-export-csv)**
12. **[References](#12-references)**
13. **[Architectural Decisions](#13-architectural-decisions-and-engineering-values)**
---

## **1. Introduction: Design Philosophy**

MoeaBench operates on a **Plugin Architecture**. Its purpose is to provide the infrastructure—metrics, statistics, and plots—so you can focus on the core logic of your algorithm.

### **Key Features**
*   **Built-in Benchmark Suite**: Includes state-of-the-art implementations of foundational benchmarks (**DTLZ** and **DPF**), with independent mathematical and numerical audits against the original literature; finite reference quality and remaining uncertainty are documented.
*   **Built-in Algorithms**: Provides built-in implementations of well-known, literature-referenced MOEAs (e.g., **NSGA-III**, **MOEA/D**, **SPEA2**).
*   **Plugin Architecture**: Seamlessly plug in your own algorithms (MOEAs) and problems (MOPs) without modifying the core library. The framework employs a host-guest plugin architecture where custom extensions integrate seamlessly with the core logic.
*   **Many-Objective Readiness**: Full support for Many-Objective Optimization (MaOO) with no artificial limits on the number of objectives ($M$) or variables ($N$).
*   **Performance & Scalability**: Built-in specialized evaluators that automatically switch between exact metrics and efficient approximations (e.g., Monte Carlo) to ensure computability of costly calculations as complexity increases.
*   **Rigor & Reproducibility**: Transparent handling of execution provenance and statistical validation to ensure robust and reproducible results.
*   **Interpretative Summaries**: Automatically generates interpretative summaries that complement numerical metrics with narrative insights.
*   **Rich Visualizations**: Produces rich spatial (3D fronts), temporal (convergence performance), and stratification (ranking) visualizations.
*   **Smart Arguments**: All functions are polymorphic and "Smart"—they understand experiments, runs, and populations directly, handling data extraction and temporal slicing (`gens`) transparently.
*   **Cloud-centric Delegation**: The experiment object aggregates results across multiple runs automatically, providing a statistical "Cloud" perspective of the search.
*   **Scientific Common Goods (CC0)**: A new experiment is public-domain by default, with `author="Public domain"` and SPDX license **CC0-1.0**. Assigning `exp.author` or `exp.license` replaces those defaults explicitly.
*   **Zero-Config Reporting**: Reporting functions (`.report()`) employ introspection to discover variable names and display comprehensive metadata automatically.

---

## **2. Getting Started: Minimal Working Example**

The smallest meaningful unit in MoeaBench is the **Experiment**. An experiment establishes the link between a problem (MOP) and an algorithm (MOEA).

### **Hello MoeaBench!**
Let's solve the DTLZ2 benchmark (3 objectives) using the NSGA-III algorithm:

```python
import moeabench as mb

# Optional: print current library version
mb.system.version()                # same as mb.system.version(show=True)

# 1. Configure an experiment
exp = mb.experiment()              # Instantiate an experiment
exp.mop = mb.mops.DTLZ2()          # Choose a benchmark problem
exp.moea = mb.moeas.NSGA3()        # Choose an optimization algorithm

# 2. Run the experiment
exp.run()

# 3. Visualization of Results
mb.view.topology(exp)              # View the resulting Pareto front
mb.view.history(exp)               # View the hypervolume convergence
```
In the code snipped  above

- the `mb.view.topology` function produces a plot showing the topography of the resulting Pareto front;
- the `view.history` function will produce a plot showing the hypervolume convergence along generations.

#### Topology: Objective and Decision Space Visualization

For example, the topology plot will show:

![Pareto Front](images/hello_space.png)
*Figure 1: Spatial Perspective: Final Population snapshot projected in 3D.*

**Legend Naming**: By default, the visualization layer tries to identify each experiment in the legend using the variable name or the experiment name inferred from context. This helps distinguish multiple experiments when they are shown together in the same figure. If you want full control, set the experiment metadata explicitly:

*   `exp.name = "My Experiment"` $\to$ names the experiment; 
*   `exp.author = "Dr. Doe J."` $\to$ Assigns authorship (default: `"Public domain"`).
*   `exp.license = "GPL-3.0-or-later"` $\to$ Assigns SPDX license (default: **CC0-1.0**).
*   `exp.year = 2026` $\to$ Sets the publication year for copyright claim.

**Open-Science Metadata**: MoeaBench persists authorship and licensing metadata together with the experimental payload when you export results. A newly created experiment stores `author="Public domain"` and `license="CC0-1.0"` as its actual metadata, not merely as report-time labels. If you assign either field explicitly, that value is persisted instead. This keeps the archive scientifically traceable and ready for redistribution. See **[Persistence (`save` and `load`)](#11-persistence-save-and-load)** for the full persistence contract.

**Rich Objects**: MoeaBench is organized around rich analytical objects rather than raw arrays alone. Their metadata can be inspected and assigned programmatically, as with `exp.name` above, and the main canonical objects also expose a human-readable `.report()` narrative. This includes `Experiment` as well as the rich result objects returned by metrics and statistics.

```python
exp.report()
```

Typical output:

```text
--- Experiment Report: exp ---
  Status:    Executed
  Problem:   DTLZ2 (M=3, N=12)
  Algorithm: NSGA3 (Pop=100, Gens=300)
  Stop:      Default
  Metadata:
    - Authors: Public domain
    - License: CC0-1.0
    - Year:    2026
    - Runs:    1 of 1
```

**Objective and Decision Space**: The same visualization grammar can be used for either objective space or decision space, depending on what you pass to the view and which space you choose to inspect. In other words, MoeaBench is not limited to plotting only the final Pareto front in objective coordinates; the same analytical workflow can also expose the corresponding decision-space geometry when that is the scientifically relevant perspective, as in `mb.view.topology(exp.set())` (more about `topology()` arguments below).

![Pareto Set](images/hello_decision.png)
*Figure 2: Decision-space perspective: the same experiment projected in variable coordinates through `mb.view.topology(exp.set())`.*

**Reference Front (RF)**: In the figure above, MoeaBench overlays a finite reference sampling of the Pareto front, obtained analytically for supported built-in problems. The resulting reference is treated as a scientific artifact: it is generated with high numerical precision, checked against the problem definition and literature expectations, and then reused consistently across visualization and performance metrics that compare the solver output against the true Pareto front.

#### **Performance: Convergence trajectories**

The second plot in the code snippet above shows the experiment's convergence.

![Convergence](images/hello_time.png)
*Figure 3: Temporal Perspective: Hypervolume evolution showcasing convergence.*

MoeaBench offers several viz perspectives for performance:
- `mb.view.history`: Evolution of Hypervolume (default), IGD, GD, etc.
- `mb.view.spread`: Comparative performance distributions at specific generations.
- `mb.view.density`: Statistical density of attainment.



*Note: In this example, `mb.view.topology(exp)` automatically identifies and projects the resulting Pareto front, i.e. the final population snapshot in the objective space. To project the Pareto set (decision space), or to inspect the intermediate solution at some point of the optimization process, please refer to **[Section 4: Data Architecture and Access Patterns](#4-data-architecture-and-access-patterns)**. Likewise, `mb.view.history(exp)` will plot the hypervolume convergence along all generations. To plot another performance metric (e.g. IGD) or to limit the number of generations to plot, please refer to **[Section 4: Data Architecture and Access Patterns](#4-data-architecture-and-access-patterns)**.*

---

## **3. Statistical Rigor: Stochastic Experimentation**

In evolutionary optimization, a single run is rarely representative. Stochastic algorithms require multiple independent trials to provide statistically significant conclusions.

### **Repeated Executions**
To execute multiple trials (repeating the experiment with different seeds), you can specify the `repeat` argument directly in `run()`, or set the default `repeat` property:

```python
# Option A: Explicit argument
exp.run(repeat=10)

# Option B: Set default property
exp.repeat = 10
exp.run()

# Option C: Silent execution (batch scripts / CI)
exp.run(repeat=10, silent=True)
```

### **Reproducibility & Seeds**
Rigorous benchmarking necessitates distinct control over stochastic processes. MoeaBench treats random seeds as fundamental metadata to ensure experiments are perfectly replicable.

*   **Determinism**: You can set a base seed in the algorithm: `mb.moeas.NSGA3(seed=42)`.
*   **Multi-Run Sequence**: When running `repeat=N`, MoeaBench uses a deterministic increment sequence: `Run i` uses `base_seed + i`.
*   **Stable Base Seed**: `exp.moea.seed` always remains the base seed configured by the user; execution never replaces it with the current or final run seed.
*   **Seed Inspection**: `exp[i].seed` is the exact seed of one run, while `exp.seed` lists the seeds of every stored run. After a fresh execution, `exp[0].seed == exp.moea.seed`.
*   **Appending Runs**: With `append=True`, seed allocation continues after the stored runs, so appended runs do not repeat earlier seeds.
*   **Component Seeds**: `run.component_seeds` records independently allocated seeds used by internal stochastic components.

```python
exp.moea = mb.moeas.NSGA3(seed=42)
exp.run(repeat=3)

exp.moea.seed  # 42
exp.seed       # [42, 43, 44]
exp[0].seed    # 42
exp[0].component_seeds  # {'nsga3.reference_directions': 286848756}
```

NSGA-III and U-NSGA-III automatically derive a distinct, reproducible
reference-direction seed for every run. To vary only the evolutionary run seed
while reusing the same reference directions, configure the algorithm with a
fixed wrapper-specific seed:

```python
exp.moea = mb.moeas.NSGA3(seed=42, ref_dirs_seed=7)
# The same contract is available through mb.moeas.U_NSGA3(...).
exp.run(repeat=3)

exp.seed  # [42, 43, 44]
[run.component_seeds for run in exp]
# [{'nsga3.reference_directions': 7}, ...]
```

`ref_dirs_seed=None` is equivalent to omitting it. This option belongs only to
the NSGA-III-family constructors; it is not a universal `Experiment.run()` parameter.
Changing it does not change the seed passed to the evolutionary process, but the
different reference directions can change the resulting trajectory.

> [!TIP]
> **Global Defaults**: You can define default values for population, generations, seeds, and statistical thresholds globally using `mb.defaults`. This allows you to set a baseline for your entire project in a single place. See the **[API Reference](reference.md#defaults)** for the complete list of parameters.
*   **Traceability**: Every `Run` object stores the exact seed used for its execution.
*   **Automatic Seed Generation**: If you do not provide a seed, MoeaBench automatically generates a random one for you. This seed is then fixed and stored in the experiment metadata, ensuring that even "random" executions can be traced and reproduced later.

---

### **Multi-Run Aggregation**
When handling multiple runs, MoeaBench performs **Multi-Run Aggregation**. This means that high-level analysis tools automatically process the statistical distribution of all runs collectively.

For instance, visualizing a multi-run experiment showing the mean performance and variance:
```python
mb.view.history(exp)
```

![Convergence History](images/timeplot.png)
*Figure 3: Temporal Perspective: Mean Hypervolume trajectory with shaded Variance Cloud across multiple runs.*

To plot a specific stochastic trajectory (e.g., the 5th run) instead of the multi-run aggregate, simply index the experiment:
```python
mb.view.history(exp[4])   # Run number is 0-indexed
```

For finer control over specific runs or access to individual trajectories, see **[Section 4: Data Architecture and Access Patterns](#4-data-architecture-and-access-patterns)**.

### **Normalization and Fairness**

When comparing algorithms, a critical (and often overlooked) detail is **Normalization**. Objectives usually vary wildly in scale (e.g., $f_1 \in [0, 1]$ vs $f_2 \in [0, 1000]$). Without normalization, metrics like Hypervolume would be completely dominated by the objective with the largest magnitude.

MoeaBench makes the normalization source explicit through the metric's `ref` argument.

#### **The `ref` Argument: Defining the Universe**

For Hypervolume, `ref` defines the external Ideal and Nadir points (the bounding box) used to scale objective values. The evaluated experiment never expands or redefines an explicit reference. Your choice depends on the analytical goal:

**1. Self-Reference (Default)**
If you are analyzing a single experiment in isolation, you might not strictly need `ref`.
*   `mb.metrics.hv(exp1)`: Calculates HV based on `exp1`'s own min/max values. Valid for checking convergence *of that specific run*, but the value is dimensionless and isolated.

**2. Comparative Reference (Explicit Pool)**
When comparing two algorithms ($A$ and $B$), they must be judged against the same ruler.
*   Construct the pooled reference once: `R = [expA, expB]`.
*   Pass that same `R` to both calls. Each call then derives bounds from the identical external source.

**3. External Reference (Fixed Benchmark)**
Sometimes, you want to compare $A$ and $B$, but scale them against a third, absolute baseline $C$ (e.g., a "State of the Art" result that isn't being plotted, or the True Pareto Front).
*   Pass that same external context to each metric call. This forces $A$ and $B$ to be normalized against the ranges of $C$, ensuring consistency across different studies.

```python
# Scenario A: Isolation (Internal consistency only)
hv = mb.metrics.hv(exp1)

# Scenario B: Direct Comparison (Fairness between A and B)
R = [expA, expB]
hv_a = mb.metrics.hv(expA, ref=R, scale='rel')
hv_b = mb.metrics.hv(expB, ref=R, scale='rel')

# Scenario C: Absolute Validation (Proximity to RF)
# Calibrated MOP RF is required. An exact continuous denominator is used
# only for analytically certified built-in MOPs in proven reference geometry.
hv_abs = mb.metrics.hv(expA, ref=exp_truth, scale='abs')

# Scenario D: Absolute consistency (Global Standard)
# Compare A and B, but keep the scale fixed to the "Reference Front" (exp_truth)
# Useful so that HV values don't change if you add/remove algorithms later.
hv_a = mb.metrics.hv(expA, ref=exp_truth)
hv_b = mb.metrics.hv(expB, ref=exp_truth)
```

> [!TIP]
> **Best Practice**: For academic studies, use one fixed external reference such as `exp.optimal_front()` or an explicitly frozen pool of all algorithms. Reuse that same object for every comparison so values do not fluctuate with the evaluated experiment.

#### Absolute Hypervolume reference: exact when proven, sampled otherwise

`scale="abs"` always returns one scalar Hypervolume ratio and requires a
previously calibrated MOP (`mop.calibrate()`). Its interpretation depends
on the **mathematical basis of the denominator** under the *selected*
normalization context:

- **`continuous_exact`**: for the original built-in DTLZ1–DTLZ4 problems
  with any supported objective count, and DPF1 with `M=3,D=2`, when
  analytical RF provenance and the exact continuous-front ideal/nadir
  bounds are verified, the denominator is the proven continuous-front
  Hypervolume. For exact numerators from feasible fronts, its mathematical
  maximum is 1.
- **`sampled_gt`**: for any external/empirical RF, user-defined or
  unsupported MOP, missing calibration provenance, or a normalization
  geometry that does not match the analytical proof, the denominator
  remains the Hypervolume of the *finite calibrated RF*. That ratio may
  exceed 1 without implying better-than-optimal solutions. It is
  **not** clipped, and 1 means matching that sampled reference.

Inspect the reference basis and actual denominator in the result:

```python
result = mb.metrics.hv(exp, ref=reference, scale="abs")
print(result.diagnostics["hv_abs_reference_basis"])
print(result.diagnostics["hv_abs_denominator"])
```

An explicit `ref` fixes the normalization ideal/nadir; it does **not**
replace the MOP's calibrated RF or implicitly guarantee exact reference
geometry. `scale="raw"` and `scale="rel"` are unchanged; competitive
`rel` may exceed 1 legitimately (ADR 0047). In `mode="fast"`, Monte
Carlo still approximates the numerator, so a proved exact denominator
does not eliminate numerical approximation errors. All results retain
the standard scalar `MetricMatrix` interface; no special
`HV ± uncertainty` output is introduced. See
[ADR 0058](adr/0058-scalar-absolute-hv-certified-reference.md).

#### Diagnosing the fixed Hypervolume geometry

The **nbox** is the normalization box between `ideal` and `nadir`. The Hypervolume **bbox** extends from `ideal` to the normalized reference point 1.1; in original coordinates its endpoint is `ideal + 1.1 * (nadir - ideal)`.

For an external reference, `hv_result.diagnostics` exposes the nbox and bbox geometry, reference domination, range inflation, final-front fractions outside each box, and raw `HV / V_bbox`. A global non-dominated reference front is computed only as a counterfactual diagnostic for detecting whether dominated reference points stretch the supplied bounds. It never replaces the supplied reference or changes the metric.

MoeaBench deliberately does not remove outliers, clip fronts, adjust the bbox automatically, or apply a threshold for deciding that two HV values are “too close.” Warnings are limited to structurally identifiable cases: dominated reference points that actually expand a bound, and complete floor saturation where all final-front points of a run lie beyond the bbox. Partial fractions remain objective diagnostic quantities for the researcher to interpret. If HV is compressed or saturated, inspect complementary convergence metrics such as GD+ and IGD+ instead of modifying the bbox to manufacture discrimination.

### 3.1 Reproducibility & Seeds

In scientific research, bit-for-bit reproducibility is non-negotiable. MoeaBench enforces **RNG Localization** and **Environment DNA Tracking**:
- **Localized State**: Algorithms do not use the global Python `random` seed. Each instance has its own `self.rng` to prevent interference.
- **Environment provenance**: The library records dependency versions associated with experiments and reports compatibility status.

For a detailed protocol, see the [Reproducibility Guide](reproducibility.md).

MoeaBench allows you to inject custom logic to halt the search process based on dynamic conditions (e.g., convergence, time limits, or specific targets). This can be set globally for the experiment or per execution.

The stop function receives a reference to the **Active Solver** as its context, allowing access to the current state of the optimization, including the generation count (`solver.n_gen`), the current population (`solver.pop`), and the problem definition (`solver.problem`). For an exhaustive list of accessible properties, consult the **[API Reference](reference.md#solver-state)**.

```python
# 1. Define a global criteria (applies to all future runs)
# Stop if we reach generation 50 (ignoring the default max)
exp.stop = lambda solver: solver.n_gen >= 50
exp.run()

# 2. Override for a specific run (e.g., debug mode)
# Check if the first objective of the best solution is negative
exp.run(stop=lambda solver: solver.pop.best_obj[0] < 0.0)

# 3. Disable custom criteria (revert to standard generations)
exp.stop = None
```

The `stop` callback is invoked by the solver at the end of every generation. If the function returns `True`, the search process is immediately terminated.

> [!TIP]
> **Efficiency and Periodicity**: Computing complex stop conditions (such as convergence metrics or hypervolume stability) at every iteration can be computationally expensive. It is often advisable to perform the actual evaluation within a periodic conditional block to minimize overhead.

```python
# Evaluate the stop condition only every 10 generations
def periodic_stop(solver):
    if solver.n_gen % 10 == 0:
        # Perform expensive analysis here
        return check_convergence(solver)
    return False

exp.stop = periodic_stop
exp.run()
```


## **4. Data Architecture and Access Patterns**

moeabench implements a structured data hierarchy designed to facilitate granular access to simulation results. This architecture defines four abstraction layers, ranging from the high-level experiment container down to the raw numerical arrays.

### **The Data Abstraction Layers**
Data access follows a strictly defined path from the management context to the low-level data structures:

```text
  LAYER:     Experiment  -->     Run     -->     Filter     -->    Space
  OBJECT:    [exp]       -->     [run]    -->    [.pop()]   -->    [.objectives]
  ROLE:      Manager             Trajectory      Snapshot          Numbers
```

Using standard indexing and methods, you can navigate these layers:

*   **Layer 1: Experiment (`exp`)**: The root container holding all executions.
*   **Layer 2: Run (`exp[i]`)**: A specific stochastic trajectory (a run) identified by its seed.
*   **Layer 3: Population (`exp.pop(n)`)**: A snapshot of the search at a generation `n`.
*   **Layer 4: Data Space (`exp.pop(n).objs` or `.vars`)**: The raw numerical performance matrix (NumPy arrays).

#### **Canonical Polymorphism: What "Smart" Really Means**
The "Smart Argument" contract is not accidental convenience; it is part of the architecture. In practical terms, most analytical functions accept the highest-level object that still preserves the scientific context needed for the calculation.

The most common canonical inputs are:

*   **`Experiment`**: Cloud perspective over multiple stochastic runs. This is the default choice when the question is statistical or comparative.
*   **`Run`**: A single trajectory with full temporal context. This is ideal when you want per-seed inspection or history-aware diagnostics.
*   **`Population`**: A single snapshot of solutions. This is the right level for static, generation-specific structure or geometry.
*   **Raw arrays**: Accepted in selected low-level contexts, especially in diagnostics and export workflows, when the user already manages external numerical pipelines.

This leads to a stable usage pattern across the library:

```python
# 1. Pass a canonical scientific object
res = mb.stats.strata(exp)

# 2. Inspect the rich result
res.report()

# 3. Plot that exact result
mb.view.strata(res)
```

The same logic appears in other domains:

```python
# Metrics -> result object
mm = mb.metrics.hv(exp)
mm.report()
mb.view.history(mm)

# Topology -> result object
att = mb.stats.attainment(exp)
mb.view.bands(att)

```

In short: pass `Experiment`, `Run`, or `Population` when you want MoeaBench to infer context for you; pass a precomputed result object when you want to preserve and reuse an already-defined analytical state.

#### **Example:**


```python
# 1. Layer 1: The experiment itself
# (assuming 'exp' is already configured and executed)

# 2. Layer 2: Select specific runs (Trajectory)
run_0 = exp[0]          # First run, with all generations.
run_1 = exp[1]          # Second run

# 3. Layer 3: Extract Population
pop   = exp.pop()       # The last generation across all runs (Cloud)
pop_a = exp[0].pop()    # Last generation of 1st run (Local)
pop_b = exp[1].pop(9)   # 10th generation of 2nd run

# 4. Layer 4: Access raw numerical matrices (Space)
obj = exp[2].pop().objs # The objectives in the final generation of the 3rd run 
var = exp[2].pop().vars # The variables in the final generation of the 3rd run
```

#### **Single-run access Example**
moeabench uses **standard 0-based** indexing for generations in `.pop()`, where `0` refers to the first recorded generation (or initial population) and `-1` refers to the final generation.

```python
# A. Get objectives at generation 100 of the first trial
objs_100 = exp[0].pop(100).objs

# B. Get final decision variables (explicit index -1)
vars_final = exp[0].pop(-1).vars

# C. Deep extraction: ND variables from final gen of the third run
# [Run 2] -> [Last Pop] -> [ND Filter] -> [Space]
nd_vars = exp[2].pop().non_dominated().vars
```

---

## **5. Data Filtering and Extraction**

To simplify data extraction, moeabench implements **Solution Filters**. These methods automatically adjust their scope based on the calling context: when invoked from an **`Experiment`**, they aggregate results from all runs (Cloud context); when invoked from a **`Run`**, they target that specific trajectory (Local context).

```python
# --- Manager Context (Aggregation Cloud) ---
nd   = exp.non_dominated()    # Elite among ALL runs (Superfront)
dom  = exp.dominated()        # Solutions surpassed by at least one in the cloud
ref  = exp.optimal()          # Analytical reference (Truth)

# --- Single-run access (Specific Trajectory) ---
nd_1 = exp[0].non_dominated()      # Elite of the first run only
nd_n = exp.non_dominated(50) # Elite of generation 50 across all runs
first_obj = nd_n.objectives[0] # Objective vector of the first elite individual
# --- Visualization (Extracting Space) ---
mb.view.topology(nd.objs, ref.objs)
```

*Note: In the methods above, you can pass an optional generation index `n` (e.g., `exp.non_dominated(50)`); leave it empty to retrieve the **final** state by default.*

---

## **6. Data Access Convenience Methods**
 
moeabench employs a delegation mechanism to streamline access to nested data. Attributes accessed at the `Experiment` level are automatically resolved to their logical aggregates (e.g., the superfront of all runs) or to the most recent instance.

| Command | Perspective | Technical Equivalent (Structural Access) |
| :--- | :--- | :--- |
| **`exp.last_run`** | The most recent trajectory. | `exp.runs[-1]` |
| **`exp.last_pop`** | Final population of the last run. | `exp.last_run.pop(-1)` |
| **`exp.front()`**  | **Superfront**: ND objectives across *all* runs. | `exp.non_dominated().objs` |
| **`exp.set()`**    | **Superset**: ND variables across *all* runs. | `exp.non_dominated().vars` |
| **`exp.non_front()`**| **Dominance Cloud**: Concatenated dominated objectives. | `exp.dominated().objs` |
| **`exp.non_set()`**  | **Inverse Cloud**: Concatenated dominated variables. | `exp.dominated().vars` |
| **`exp.objectives`**| Raw cloud objectives (all final runs combined). | `exp.pop().objs` |
| **`exp.variables`** | Raw cloud variables (all final runs combined).| `exp.pop().vars` |
| **`exp.optimal_front()`**| The True (Analytical) Pareto Front. | `exp.optimal().objs` |
| **`exp.optimal_set()`**  | The True (Analytical) Pareto Set. | `exp.optimal().vars` |

### **Single-run access**
To access the same metrics for a specific trial, simply navigate to the run level:
*   `exp.last_run.front()` $\to$ Front of the last run only.
*   `exp[i].non_dominated()` $\to$ Elite of the $i$-th run only.

### **Ergonomic Aliases (Layer 4)**
Regardless of the delegation level, you can always use short aliases to access the raw NumPy data:
*   **`.objs`** $\to$ `.objectives`
*   **`.vars`** $\to$ `.variables`

---

## **7. Analytical Domains**

MoeaBench organizes analysis into three scientific domains—topography, performance, and stratification—according to the kind of question being asked.

The corresponding public API is organized across:

- `mb.metrics`, for scalar metric trajectories and reductions;
- `mb.stats`, for comparison, attainment, and structural analysis;
- `mb.view`, for chart-oriented visualization that dispatches according to the analytical object it receives.

### **7.1. Topography (Metric Space Analysis)**
Topography is the spatial lens of MoeaBench. It asks how solutions occupy the search manifold in objective or decision space: where they lie, how reliably they cover the front, whether two methods reach the same regions, and where structural gaps remain.

In the canonical API, topography is no longer a standalone namespace. Instead, it is expressed through a combination of:

- `mb.view.topology`, `mb.view.bands`, `mb.view.gap`, and topological uses of `mb.view.density`;
- `mb.stats.attainment(...)` and `mb.stats.attainment_gap(...)`;
- `mb.stats.topo_match`, `mb.stats.topo_shift`, `mb.stats.topo_tail`, and `mb.stats.topo_compare(...)`.

*   **`bands`**: Visualizes **Search Corridors**. It uses Empirical Attainment Functions (EAF) to show the reliability bands (e.g., the region reached by 50% or 90% of the runs).
*   **`attainment_gap`**: Highlights the **Topologic Gap**. Identifies exactly which regions of the objective space one algorithm covers that the other does not.
*   **`density`**: Employs Kernel Density Estimation (KDE) to show the spatial probability of solutions along each axis.

```python
# The "Research Standard" View
mb.view.topology(exp.front(), show_rf=True, rf=exp.optimal_front())

# Analyzing Search Reliability (50% and 90% bands)
mb.view.bands(exp, levels=[0.5, 0.9])

# Analyzing Spatial Density and Gaps
# 1. Verification of Convergence (Match)
# Do they cover the same Objective Space?
mb.view.density(exp1, exp2, space='objs', domain='topo', title="Pareto Front Topology (Match)")

# 2. Verification of Strategy (Mismatch)
# Do they use the same variables to get there?
mb.view.density(exp1, exp2, space='vars', domain='topo', title="Search Strategy (Mismatch)")
mb.view.gap(exp1, exp2)
```
For topological density, defaults are `space='objs'` and `axes=None` (auto axis selection).

When the topological object itself is needed programmatically, the canonical statistical surface is:

```python
# Reliability surface (EAF-style object)
att = mb.stats.attainment(exp)
mb.view.bands(att, levels=[0.5, 0.9])

# Pairwise spatial difference
gap = mb.stats.attainment_gap(exp1, exp2)
mb.view.gap(gap)
```

This keeps the same architectural pattern used throughout the library: compute a result object first when you want to inspect, store, or reuse the analytical state; call the view directly when you only need the figure.

> [!TIP]
> For many-objective cases (`M > 3`), explicitly project the axes when plotting fronts and RF together:
> `mb.view.topology(exp1, exp2, show_rf=True, rf=mop.pf(n_points=3000))`.


![Reliability Bands](images/topo_bands.png)
*Figure 4: Search Reliability Corridor showing 50% and 90% attainment bands.*
*Interpretation: In this plot, the narrow dark band represents the median attainment behavior (50%), while the lighter band shows the 90% empirical attainment corridor. These attainment levels describe how frequently regions are reached across stochastic runs; they are not, by themselves, statistical confidence intervals for an estimated parameter. A narrow high-attainment corridor indicates strong run-to-run spatial consistency.*


![Spatial Density](images/topo_density.png)
*Figure 5: Topological Equivalence Analysis (Generated by `examples/example_10.py`). LEFT: A "Match" in objective space indicates similar convergence. RIGHT: A "Mismatch" in decision space reveals distinct search strategies.*
*Interpretation: Left: The blue and orange points overlap perfectly in objective space, meaning both algorithms achieved the same performance. Right: In decision space, however, they form distinct clusters, revealing that they arrived at similar solutions using completely different variable configurations. This is a classic example of "functional redundancy" or multimodal convergence.*


![Topologic Gap](images/topo_gap.png)
*Figure 6: Topologic Gap visualizing the spatial coverage difference between two solvers.*
*Interpretation: The highlighted red regions indicate areas of the Pareto front that Algo A found but Algo B missed completely. This reveals a "blind spot" in Algo B's search strategy despite exhibiting similar overall hypervolume values.*



#### Statistical comparison of spatial distributions

To assess whether two experiments exhibit similar distributions in the objective or decision space, use the topological comparators. These compare per-axis distributions, not a proof of identical multidimensional fronts:

```python
# Check if spatial distributions match (Kolmogorov-Smirnov test per axis)
topo_res = mb.stats.topo_compare(exp_baseline, exp_optimized, method='ks')

# Hybrid Output: renders Markdown in notebooks, prints in terminal
topo_res.report()
```

Topological semantic aliases:
- `mb.stats.topo_match(...)` == `topo_compare(..., method='ks')`
- `mb.stats.topo_tail(...)` == `topo_compare(..., method='anderson')`
- `mb.stats.topo_shift(...)` == `topo_compare(..., method='emd')`

`mb.stats.topo_shift(...)` uses `threshold=mb.defaults.displacement_threshold` when not provided (current default: `0.1`).

> [!NOTE]
> **Further Reading**: moeabench supports a wide array of statistical tests, including Anderson-Darling, Earth Mover's Distance (EMD), and Kolmogorov-Smirnov for distribution shapes. For a complete list of available tests and their mathematical definitions, consult the **[API Reference](reference.md#stats)**.

---

### **7.2. Performance (Scalar Metrics)**
Performance is the reduction lens of MoeaBench. It compresses high-dimensional search outcomes into scalar trajectories or distributions such as Hypervolume, IGD, GD, EMD, or front ratio, making statistical comparison and longitudinal convergence analysis possible.

In the canonical API, this domain is mainly expressed through:

- `mb.metrics.*`, which produces `MetricMatrix` result objects;
- `mb.stats.perf_compare(...)` and its semantic aliases (`perf_shift`, `perf_match`, `perf_win`);
- `mb.view.history`, `mb.view.spread`, and performance uses of `mb.view.density`.

*   **`mb.view.history`**: Plots the evolution of a metric over generations, showing the mean trajectory and standard deviation cloud.
*   **`mb.view.spread`**: Visualizes **Performance Contrast**. It uses Boxplots to compare distributions and automatically annotates them with the **A12 Win Probability** and P-values (respecting `defaults.alpha`).
*   **`mb.view.density`**: Shows the "Stochastic Distribution Analysis"—the probability distribution of metric values, identifying if an algorithm is stable or outlier-prone.

#### **Metric Rigor and Interpretation**
MoeaBench prioritizes mathematical honesty. When evaluating performance against a finite **Reference Front (RF)**, the following protocols apply:

*   **Triple-Mode Hypervolume Reporting**: Starting with v0.11, Hypervolume is reported using three standardized measures:
    1.  **H_raw**: The physical dominated volume ($Physical$).
    2.  **H_rel**: Competitive efficiency under the selected reference context. Without an explicit `ref`, the denominator is the best final HV among the evaluated runs/data. With an explicit `ref`, the denominator is the greatest final HV among the individual reference fronts evaluated under the same common geometry. Relative HV is not clipped: `1.0` matches the chosen denominator, and values above `1.0` are possible when evaluated data outperform an external reference.
    3.  **H_abs**: Theoretical optimality (Normalized to $Ground\_Truth$).
*   **Performance Saturation (H_abs > 100%)**: `H_abs > 1` means that the evaluated front has a larger measured HV than the discrete or calibrated RF denominator under the common geometry. This can arise from RF discretization, sampling density, or reference geometry and must not be interpreted automatically as the solver having exceeded the mathematical optimum. Inspect the Hypervolume diagnostics before drawing a causal interpretation.
*   **The EMD Diagnostic**: Proximity metrics like IGD can be deceptive on degenerate fronts (e.g., DPF family). We use **Earth Mover's Distance (EMD)** as our primary indicator of **Topological Integrity**. A high EMD signal takes precedence over IGD, as it identifies clumping and loss of manifold extents that distance-based metrics might overlook.

```python
# Statistical contrast between two methods
mb.view.spread(exp1, exp2)

# Metric evolution over time
mb.view.history(exp, metric=mb.metrics.hv)

# Probability Distribution (Luck Stability)
mb.view.density(exp1, exp2)
```

> [!NOTE]
> **Canonical Surface**: Performance plotters are exposed through the `mb.view` namespace (e.g., `mb.view.history`, `mb.view.spread`, `mb.view.density`). The plotting functions remain polymorphic, but the public canonical location is `mb.view.*`.

![Performance Contrast](images/perf_spread.png)
*Figure 7: Performance Contrast using Boxplots with automated A12 and Significance annotations.*
*Interpretation: The boxplot shows strong evidence that NSGA-III (Blue) outperforms MOEA/D (Orange) in the observed runs. `A12=1.00` means complete empirical pairwise dominance in the sampled outcomes, while a very small p-value provides strong evidence against the tested null hypothesis. Neither statistic is a mathematical proof of universal algorithmic superiority beyond the sampled experiment.*


![Performance Density](images/perf_density.png)
*Figure 8: Performance Distribution (KDE) identifying algorithm stability and outlier sensitivity.*
*Interpretation: The sharp peak of Algorithm B (Orange) indicates highly stable, predictable performance centered around 0.65. Algorithm A (Blue), despite having a similar mean, shows a "fat tail" distribution extending to 0.45, indicating a higher risk of occasional poor quality runs.*


#### **Programmatic Access**
You can access the raw metric data displayed in these plots using the `mb.metrics` module. Every metric calculation returns a **Rich Result** (`MetricMatrix`) that supports narrative reporting.

```python
# 1. Quick Performance Diagnosis
res = mb.metrics.hypervolume(exp)
res.report()
```

> [!NOTE]
> **Metric Aliases**: `mb.metrics.hv` is the permanent alias of `mb.metrics.hypervolume`; `mb.metrics.ohv` is the permanent alias of the separate `mb.metrics.ordinal_hypervolume` metric.

The public metric family is broader than Hypervolume alone. The canonical performance metrics exposed by MoeaBench are:

*   **`mb.metrics.hypervolume` / `mb.metrics.hv`**: Dominated-volume performance.
*   **`mb.metrics.ordinal_hypervolume` / `mb.metrics.ohv`**: Dominated volume after replacing objective distances with ordinal unit steps.
*   **`mb.metrics.gd`**: Generational Distance.
*   **`mb.metrics.gdplus`**: GD+ (dominance-aware GD variant).
*   **`mb.metrics.igd`**: Inverted Generational Distance.
*   **`mb.metrics.igdplus`**: IGD+.
*   **`mb.metrics.emd`**: Earth Mover's Distance over front distributions.
*   **`mb.metrics.front_ratio`**: Proportion of non-dominated individuals in the active population.

For every metric that accepts it, `ref` denotes the external reference used by that metric. GD-family and IGD-family metrics use it as a reference front, EMD uses it as a reference distribution/front, and Hypervolume uses it exclusively for normalization bounds. Specifically, `hypervolume(exp)` derives one shared bounding box from all runs in `exp`, while `hypervolume(exp, ref=R)` derives bounds only from `R`. Use the same explicit `R` whenever results must be comparable across separate calls. The `raw`, `rel`, and `abs` scales are post-processing perspectives over that already selected context.

Every item in an explicit Hypervolume reference must already contain an evaluated front. For example, `ref=[exp3, exp4]` requires both experiments to have completed `run()`; otherwise MoeaBench raises a clear `ValueError` instead of silently calculating with only the non-empty item.

The default `mode='auto'` uses the exact pymoo backend for up to 8 objectives. Above 8 objectives it switches to the Monte Carlo backend; `mode='fast'` forces that approximation at any dimensionality. Monte Carlo accepts `n_samples` and `mc_seed`, defaults the seed to `mb.defaults.seed`, reuses common random samples across generations, and reports progress after each generation. The selected backend and sampling parameters are recorded in `res.diagnostics` and shown by `res.report()`.

#### Ordinal Hypervolume: convergence without metric distances

Conventional Hypervolume answers a geometric question and is sensitive to the
size of gaps in objective space. Ordinal Hypervolume (OHV) answers a different
question: how much dominated volume is obtained when only the ordering of the
reference levels matters? For every objective, it replaces the sorted distinct
reference values by `0, 1, 2, ...`, giving every consecutive pair exactly one
unit of separation. Thus:

```text
HV  -> sensitive to objective-space distances
OHV -> sensitive to objective ordering, not the magnitude of those distances
```

For example, the levels `10, 10.1, 37, 1000` become `0, 1, 2, 3`.
Historical values between levels are placed by insertion rank. Duplicate
reference values do not add distance, and a constant objective remains valid
with one ordinal level. OHV v1 assumes minimization in every objective.

```python
ohv = mb.metrics.ohv(exp)
ohv.report()

raw = mb.metrics.ohv(exp, scale="raw")  # default
relative = mb.metrics.ohv(exp, scale="rel")

# Conventional HV remains the default; OHV is selected explicitly.
mb.view.history(exp, metric=mb.metrics.ohv)
```

The ordinal ruler is built **once**, from final fronts, and reused for every
generation and run. It is never recomputed generation by generation. This is
why limiting the displayed history does not rescale earlier results:

```python
full = mb.metrics.ohv(exp)
prefix = mb.metrics.ohv(exp, gens=100)
# prefix.values equals full.values[:100] in exact mode
```

Comparison requires the same ruler for all algorithms. Passing multiple raw
experiments to the performance view automatically supplies all of them as the
common `ref`, pooling their final fronts before the ordinal levels are built:

```python
mb.view.history(exp1, exp2, metric=mb.metrics.ohv)
mb.view.history(exp1, exp2, metric=mb.metrics.ohv, scale="rel")
```

For separate programmatic calls, provide the same context yourself:

```python
context = [exp1, exp2]
ohv1 = mb.metrics.ohv(exp1, ref=context)
ohv2 = mb.metrics.ohv(exp2, ref=context)

rel1 = mb.metrics.ohv(exp1, ref=context, scale="rel")
rel2 = mb.metrics.ohv(exp2, ref=context, scale="rel")
```

Raw OHV is measured in ordinal unit cells. Relative OHV divides that raw value
by the greatest raw OHV among the individual final reference fronts. It uses one
denominator for the complete trajectory; `1.0` matches the best final reference
performance but is not a ceiling, so historical values may exceed it. The
compared experiments above share both their ordinal ruler and denominator.

The report separately shows `Raw OHV/OBox`, the final raw value divided by the
complete ordinal box volume. This is an ordinal-box coverage diagnostic, not
relative performance:

```text
OHV_rel      = OHV_raw / best individual final reference OHV
Raw OHV/OBox = OHV_raw / total ordinal box volume
```

The diagnostics retain both the level counts and actual sorted levels, so the
exact ruler can be audited. `scale="abs"` is unsupported because defining an
absolute OHV relative to an RF requires a separate decision about how sampling
constructs the ordinal lattice. OHV does not use the conventional HV nbox,

You do not need a separate tutorial example for each one because the usage contract is the same:

```python
mm = mb.metrics.igd(exp)
mm.report()
mb.view.history(mm)
```

Likewise, anywhere you see `metric=mb.metrics.hv`, the same slot may often be filled by other compatible metric callables such as `mb.metrics.igd`, `mb.metrics.gd`, or `mb.metrics.emd`, depending on the scientific question being asked. For the full list of accepted metrics and their arguments, consult the **[API Reference](reference.md#metrics)**.

```python
# 2. Raw Access
matrix = res.values      # Generations x runs matrix
mean = res.mean()        # Mean value of the final generation
mean_100 = res.mean(100) # Mean value at generation 100
last = res.last          # Same final-generation mean shortcut
dist = res.gen()         # Distribution across runs at the final generation
traj = res.run(0)        # Full trajectory of run 0
```

`MetricMatrix.mean(n)` is a scalar reduction for one generation, not the complete trajectory. Use `.values` for the full generation-by-run matrix, `.run(i)` for one run's trajectory, and `.gen(n)` for the cross-run distribution at one generation.

**The output is something like:**

```text
### Metric Report: Hypervolume (Raw) (My Experiment)

#### Final Performance (Last Gen)

- Mean    : 0.8204
- StdDev  : 0.0125
- Best    : 0.8410
- HV/BBox : 0.6780

#### Search Dynamics

- Runs        : 30
- Generations : 500
- HV backend  : exact
- Stability   : High

#### Reference

- References                   : My Experiment
- Reference points             : 3000
- Global-ND reference points   : 2840
- Dominated reference fraction : 0.0533
- Global/local ND coverage     : 1.0000 in all objectives
- Reference expansion          : None

#### Reference Boundary

All evaluated final-front points lie within both the nbox and bbox.
```

The `Reference` section is present for both implicit self-reference and explicit `ref`. Global/local ND coverage compares the objective-wise extent retained after the locally non-dominated reference sources are merged and filtered globally. Reference expansion compares the selected reference extent with the fronts represented by the final reported row. Both are descriptive diagnostics: they neither repair the reference nor change Hypervolume. Full vectors remain available through `res.diagnostics`.


#### Statistical comparison of performance

The `mb.stats` performance comparators complement trajectories and summary statistics with non-parametric hypothesis tests and effect-size estimates. Each returns a rich result with `.report()`, allowing the researcher to inspect and reuse the same analysis. Statistical significance provides evidence against a null hypothesis; it does not prove universal algorithmic superiority.

To compare two experimental performance distributions using a metric (e.g., Hypervolume):

```python
# Compare final run-wise Hypervolume samples (Mann-Whitney U)
res = mb.stats.perf_compare(exp1, exp2, method='mannwhitney', metric=mb.metrics.hv)

# Inspect the result and its statistical interpretation
res.report() 
```

An illustrative report may look like:

```text
--- Mann-Whitney U (Win Evidence) Test Report ---
  Comparison: exp1 vs exp2
  Alternative: two-sided
  Statistic: 1450.0000
  P-Value:   0.001204 (Significant at alpha=0.05)
  A12 Effect Size: 0.8200 (Large)

Conclusion: Sampled outcomes show evidence of a difference favoring exp1.
```

#### Inspecting statistical results

Most result objects also allow programmatic access to the underlying metrics. `perf_compare()` returns a `PerfCompareResult` whose canonical fields include `method`, `statistic`, `p_value`, `effect_size`, and `decision`:

```python
if res.p_value is not None and res.p_value < mb.defaults.alpha:
    # Measure Effect Size (Vargha-Delaney A12)
    # Answers: "How often does it win?"
    prob = mb.stats.perf_compare(exp1, exp2, method='a12', metric=mb.metrics.hv)

print(res.decision)
print(res.effect_size)
```

`decision` is the comparator's interpreted outcome. A `p_value` is available only for methods that perform a significance test; the A12 comparator instead reports its empirical win probability through `effect_size`/`statistic`.

The semantic aliases below are exact shortcuts:
- `mb.stats.perf_shift(...)` == `perf_compare(..., method='mannwhitney')`
- `mb.stats.perf_match(...)` == `perf_compare(..., method='ks')`
- `mb.stats.perf_win(...)` == `perf_compare(..., method='a12')`

### **7.3. Stratification (Population Structure)**

For constrained problems, use the same population interface:

```python
p = exp.last_run.pop()
p.feasible()       # all feasible individuals
p.infeasible()     # all infeasible individuals
p.non_dominated()  # feasible Pareto-non-dominated individuals
p.dominated()      # feasible Pareto-dominated individuals
```

These are independent filters; no preliminary feasibility call is needed.
The full snapshot contains true objectives, not engine penalty values.
The framework reconstructs scientific histories from recorded decisions
using deterministic MOP evaluation. A constrained plugin must implement
`get_n_ieq_constr()` and `evaluation(X, n_ieq_constr)`, returning row-aligned
finite matrices F and G (feasible if every G component is nonpositive).
For DEAP NSGA-II, also return a row-aligned boolean `feasible` array.
Stochastic or stateful constrained evaluators are not supported by this
reconstruction contract.

Native DTLZ8 and DTLZ9 expose inequality constraints. NSGA2deap uses a fixed
internal penalty; MOEAD uses a violation-proportional penalty rather than
native constrained decomposition. NSGA3, U_NSGA3, SPEA2 and RVEA forward G
to pymoo; forwarding alone does not establish support by every engine.
No algorithm is guaranteed to find feasible solutions. The following combinations passed the bounded native adapter qualification
(M=3, population=40, generations=4, seed=7):

| MOEA | DTLZ8 | DTLZ9 | Constraint handling |
| --- | --- | --- | --- |
| NSGA2deap | Passed | Passed | Fixed penalty |
| NSGA3 | Passed | Passed | Pymoo constraints |
| U_NSGA3 | Passed | Passed | Pymoo constraints |
| SPEA2 | Passed | Passed | Pymoo constraints |
| RVEA | Passed | Passed | Pymoo constraints |
| MOEAD | Passed | Passed | Violation-proportional penalty |

Evidence: [CI run 48144816901](https://github.com/monacofj/moeabench/actions/runs/48144816901),
candidate `ddef92f`, 814/814 BASIC checks. All twelve cases verify aligned
true objectives, feasibility partitions and paired feasible fronts/sets.
This is adapter qualification, not convergence certification or coverage
of arbitrary configurations. Other constrained plugins are unqualified;
stochastic or stateful constrained evaluators are unsupported. Existing
scientific certificates are not renewed by these checks.

An empty feasible approximation gives undefined (NaN) distance indicators;
it must not be interpreted as perfect convergence. Hypervolume requires a
valid normalization reference. Front Ratio counts feasible non-dominated
individuals relative to the complete population. Structural Pareto layers
exclude infeasible individuals.

Stratification is the structural lens of MoeaBench. It examines how the population is internally organized across non-domination layers, how quality is distributed across those layers, and how two methods compete when their populations are merged into a shared rank structure.

This domain became more precise over time and is now canonically framed through the ontology:

- `mb.stats.ranks(...)`
- `mb.stats.strata(...)`
- `mb.stats.tiers(...)`

with the corresponding visual grammar:

- `mb.view.ranks(...)`
- `mb.view.strata(...)`
- `mb.view.tiers(...)`

The underlying ontology is **layer**: the population is decomposed into dominance layers, and the public analytical views over that structure are `ranks`, `strata`, and `tiers`.

*   **`ranks`**: Shows the distribution of individuals across non-domination layers (Ranks).
*   **`strata`**: Maps the relationship between quality and layer membership, revealing how the elite differs from the rest of the population.
*   **`tiers`**: A "Duel of Proportions" that merges two algorithms into global tiers to see who dominates whom in direct competition.

```python
tiers = mb.stats.tiers(exp1, exp2)
tiers.report()
mb.view.tiers(tiers)
```


![Rank Distribution](images/rankplot.png)
*Figure 9: Global Rank Distribution showing population density across non-domination layers.*
*Interpretation: This plot reveals a scenario where the population is stratified into multiple layers (5 ranks). While the majority (~50%) are in Rank 1, a significant portion lags in deeper ranks, indicating that the algorithm (MOEA/D on DTLZ1) is struggling to push the entire population to the Pareto front at this stage (Gen 14).*

#### **Visualizing the Hierarchy (`strata`)**
The `strata` plot visualizes the trade-off between **Quantity** (Density) and **Quality** (Performance) across dominance layers.

```python
# 1. Individual Merit (Micro View): Diversity distribution within ranks
strata_ind = mb.stats.strata(exp, mode='individual')
strata_ind.report()
mb.view.strata(strata_ind, title="Population Merit")

# 2. Stochastic Stability (Macro View): Robustness across multiple runs
strata_coll = mb.stats.strata(exp, mode='collective')
strata_coll.report()
mb.view.strata(strata_coll, title="Stochastic Robustness")
```

![Strata Individual](images/caste_individual.png)
*Figure 10: Micro-view "Per Capita" (Individual Merit). This plot uses **Boxplots** to visualize the internal diversity within each dominance layer (Rank).*
*Interpretation: The Y-axis measures the quality (Crowding Distance) of individual citizens. The numbers on the box represent the **Quartiles** (Q1, Median, Q3). Rank 1 (The Elite) is the most populous (`n=94`, or 94%) and features a tall box. This indicates a "Healthy Elite": a highly diverse population ranging from specialized outliers (top whisker) to crowded averages (median), ensuring genetic richness.*

![Strata Collective](images/caste_collective.png)
*Figure 11: Macro-view "GDP" (Gross Domain Product). Unlike the previous plot, this visualizes the **Aggregate Power** of the population across 10 independent runs.*
*Interpretation: Here, the Y-axis represents the total quality sum per run. The extreme vertical stability of the Rank 1 box (very short whiskers) visually proves that the algorithm is deterministically reliable. It consistently delivers ~94% of its "GDP" into the elite rank across all repeats, with negligible variance due to random seeds.*


---

#### **Programmatic Access**
To inspect the population structure without plotting, use the canonical stratification results.

```python
# Analyze the rank structure
res = mb.stats.ranks(exp)

# 0. Quick Diagnosis
# Generates a narrative summary (Markdown in notebooks, print in console)
res.report()

# 1. Basic Properties
dist = res.results[0].frequencies()        # [0.5, 0.3, ...]: Proportion per rank
depth = res.results[0].max_rank            # Total number of layers found (e.g. 5)
press = res.results[0].selection_pressure  # Estimated selection pressure (slope)
```

The output is something like:

```text
Rank Structure Report

Data             | Depth | Pressure
--------------------------------------
Population       |     5 |   0.9612
```

#### **2. Strata Inspection**

To inspect the boxplot-equivalent summaries directly:

```python
strata = mb.stats.strata(exp)
strata.report()
n_elite = strata.summaries[0].n(rank=1)   # Headcount for Rank 1
q_median = strata.summaries[0].q(rank=1)  # Median quality for Rank 1

# 4. Competitive rank occupancy uses the dedicated tier-duel result.
tier_duel = mb.stats.tiers(exp1, exp2)
tier_duel.report()
```

This is the canonical contract for the layer-analysis family:
- `mb.stats.ranks(...)` -> `mb.view.ranks(...)`
- `mb.stats.strata(...)` -> `mb.view.strata(...)`
- `mb.stats.tiers(...)` -> `mb.view.tiers(...)`

The underlying layer computation is internal; the public analytical surface is `ranks`, `strata`, and `tiers`.

---

## **9. Extensibility: Plugging your Algorithm**

Extensibility is the core reason for MoeaBench's existence. You use the framework to evaluate **your** code.

### **Custom MOP Plugin**
To add a new problem, inherit from `mb.mops.BaseMop` and implement the `evaluation` method. 

> [!TIP]
> **See it in action**: A complete demonstration of a custom MOP is available in **`examples/example_05.py`**. For detailed technical requirements of the `evaluation` contract, see [Reference Guide: Section 9.1](reference.md#extensibility).

```python
class MyProblem(mb.mops.BaseMop):
    def __init__(self):
        super().__init__(M=2, N=10) # 2 objectives, 10 variables
        self.xl = np.zeros(10)      # Decision variable lower bounds
        self.xu = np.ones(10)       # Decision variable upper bounds

    def evaluation(self, X):
        # Must return a dictionary with the objectives matrix 'F'
        # Optional: include constraints matrix 'G'
        f1 = ...
        f2 = ...
        return {'F': np.column_stack([f1, f2])}
```

### **Custom MOEA Plugin**
To wrap your own algorithm, inherit from `mb.moeas.BaseMoea`. By implementing the `evaluation()` interface, your algorithm gains access to all of MoeaBench's infrastructure (automated runs, seeds, and persistence).

## **10. Persistence (`save` and `load`)**

MoeaBench allows you to persist experiments to disk as compressed ZIP files. 

```python
# 1. Save the complete state (Config + All Runs)
exp.save("full_study", mode="all")

# 2. Save only the 'Recipe' (No data)
exp.save("protocol", mode="config")

# 3. Load results into an existing setup
exp.load("results", mode="data")
```

The persistence contract follows the same object model used elsewhere in the library:

*   **`mode="all"`**: Archive and restore both the experimental recipe and the execution payload.
*   **`mode="config"`**: Preserve the protocol without carrying the heavy run histories.
*   **`mode="data"`**: Restore or merge execution traces into an existing configured object.

In practice, this means `save/load` can support two distinct scientific workflows:

*   **Protocol Preservation**: Store the exact benchmark recipe for later reproduction.
*   **Result Preservation**: Store the costly stochastic outcomes for later analysis without rerunning the solver.

#### **Persistence Modes**

*   **`all` (Default)**: Persists the entire state (Problem + Algorithm + Runs).
*   **`config`**: Records only the "experimental protocol" (MOP/MOEA settings).
*   **`data`**: Focuses on the results of the execution (Runs).

#### **Enhanced Scientific Metadata (v2)**
Starting with v0.10.1, the `save()` command generates a **Schema v2** archive. This ZIP file is self-documenting and contains:
- **`metadata.json`**: Machine-readable provenance (MoeaBench version, Python environment, execution context, and component seeds).
- **`README.md`**: Human-readable summary including **SPDX headers** (if authors and license are set in `exp`), configuration details, and execution timestamps.

A newly created experiment already has real public-domain metadata:

```python
exp = mb.experiment()
exp.author   # "Public domain"
exp.license  # "CC0-1.0"
```

These values are serialized as such in the experiment object and in `metadata.json`, and an ordinary `load(..., mode="all")` restores them. If the researcher assigns a different author or SPDX license before saving, persistence records those explicit values instead; no report-time or persistence-time license substitution is involved.

This is complementary to `mb.system.info(show=False)`: the archive records the environment inside the saved artifact, while `info()` lets you inspect that environment explicitly during interactive work.

---

## **11. Data Export (CSV)**

MoeaBench provides a dedicated **Export API** in the `mb.system` module for raw numerical results.

```python
# 1. Export results from a named experiment
exp.name = "my_study"
mb.system.export_objectives(exp) # Saves to "my_study_objectives.csv"

# 2. Export data from a specific population snapshot
pop = exp.last_pop
mb.system.export_objectives(pop, "final_pop_objs.csv")

# 3. Export decision variables (Pareto set / search coordinates)
mb.system.export_variables(pop, "final_pop_vars.csv")
```

If you need to capture reproducibility metadata together with these exports, use:

```python
env = mb.system.info(show=False)
```

Two additional utilities in `mb.system` are worth knowing:

*   **`mb.system.check_dependencies()`**: Prints an import-availability report of declared runtime dependencies, including the MOEA engines. This is not numerical certification.
*   **`mb.system.output(text, markdown=None)`**: Low-level helper for environment-aware text emission. Most users will rarely call it directly, but it is part of the public system namespace and is useful in custom reporting utilities or notebook-aware scripts.

---

## **12. References**

*   **[API Reference](reference.md)**: Total technical mapping of the library.
*   **[Pymoo](https://pymoo.org)**: The optimization engine powering built-in algorithms.
*   **[MOPs Manual](mops.md)**: Detailed history and mathematics of built-in benchmarks.

---

## **13. Architectural Decisions and Engineering Values**

MoeaBench is built on a set of core engineering values designed to balance scientific rigor with user experience. These decisions, documented in the [Architecture Decision Records](adr/README.md), ensure that the framework serves as an instrument of insight rather than just a calculation engine.

*   **Scientific Narrative (Technical Storytelling)**: The architecture prioritizes narrative clarity in data representation. The library avoids 'black boxes' by implementing a **Universal Reporting Contract**. Every analytical object (`Experiment`, `MetricMatrix`, `StatsResult`) inherits a standard `.report()` interface, augmenting raw numbers with descriptive insights to help researchers bridge the gap between calculation and interpretation.

*   **Performance & Scalability**: To support massive many-objective experiments, the framework enforces a **"Loop-Free" Vectorized Engine**. By leveraging NumPy broadcasting for all critical paths (benchmarks, metrics, and dominance checks), MoeaBench scales efficiently without the performance penalty of native Python iterations.

*   **Rigor & Reproducibility**: Reliability is supported through regression tests and numerical stability verification. Robustness is baked into the algorithms; for instance, the **MOEA/D** solver employs a **Hybrid Decomposition Strategy (ADR 003)** that automatically switches between PBI and Tchebycheff methods to prevent population collapse on degenerate manifolds.

*   **Reproducibility**: We enforce **Determinism by Design** through strict seed management, ensuring every run can be reconstructed exactly. Additionally, our **Mirror Parity** policy ensures that every production script in `examples/` has a corresponding interactive Notebook (`.ipynb`), making research both deployable and explorable.

*   **Usability & Aesthetics**: Visualization is a first-class citizen. Features like **Visual Micro-Jitter (ADR 004)** illustrate our commitment to clarity—by applying minute gaussian noise to plots, we ensure that overlapping algorithms remain visually distinguishable ("Comparative Isomorphism") without compromising the numerical exactness of the underlying statistical tests.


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

