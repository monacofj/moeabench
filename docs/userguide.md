<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# MoeaBench User Guide

## Contents

1. [Getting Started](#1-getting-started)
2. [Configuring Experiments](#2-configuring-experiments)
3. [Experimental Data Model](#3-experimental-data-model)
4. [Reference Fronts and Sets](#4-reference-fronts-and-sets)
5. [Scientific Analysis](#5-scientific-analysis)
6. [Experiment Persistence and Data Export](#6-experiment-persistence-and-data-export)
7. [Reproducible Experimentation](#7-reproducible-experimentation)
8. [Extensibility](#8-extensibility)
9. [References](#references)

---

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


## 1. Getting Started

### Installation

MoeaBench requires Python 3.12 or later. Until its publication on PyPI, install it directly from the GitHub repository (Git must be available):

```bash
python -m pip install "git+https://github.com/monacofj/moeabench.git"
```

For reproducible research, install a specific commit by appending `@<commit>`, with the full commit SHA, to the repository URL.

### Hello MoeaBench!

Suppose we want to find out how well an evolutionary algorithm can solve a problem with several conflicting objectives. A first experiment should let us see both the solutions found and how the search progressed. In MoeaBench, an experiment brings together a multi-objective problem (MOP), an optimization algorithm (MOEA), and the results of executing the algorithm. Let us solve the DTLZ2 benchmark ([Deb et al., 2002](#ref-deb2002)) with NSGA-III ([Deb and Jain, 2014](#ref-debjain2014)) and examine both perspectives:

```python
import moeabench as mb

exp = mb.experiment()
exp.mop = mb.mops.DTLZ2()
exp.moea = mb.moeas.NSGA3()
exp.run()

mb.view.topology(exp)
mb.view.history(exp)
```

The experiment is initially empty. We assign a problem and an algorithm and then call `run()` to execute the optimization. Since no parameters are specified, the problem and algorithm use their default configurations. The results are stored in the experiment object, which we can now use for analysis.

### Visualizing the results

Two complementary perspectives help us understand the outcome of the optimization: the distribution of the solutions found and the evolution of their quality during the search.

The first visualization, produced by `mb.view.topology(exp)`, shows the final non-dominated solutions in objective space. These are solutions for which no other solution in the final population improves one objective without worsening another. With the default three-objective DTLZ2 configuration, we can visualize them in three dimensions. The grey points represent a finite sample of the mathematical Pareto front, while the blue points represent the algorithm's approximation. Their proximity gives us a first indication of the quality of the approximation; their distribution helps us see which trade-offs the search has found. We will examine reference fronts more closely in [Section 4](#4-reference-fronts-and-sets).

![Objective-space visualization](images/hello_space.png)

The second visualization, produced by `mb.view.history(exp)`, shows how the quality of the solutions evolves over the generations. By default, it uses Hypervolume (HV), an indicator that measures the volume dominated by the solutions relative to a reference point ([Zitzler and Thiele, 1999](#ref-zitzler1999)). With the same measurement geometry throughout the search, larger HV values indicate better performance according to this indicator. A history plot helps us distinguish rapid initial improvement from later periods in which further improvements become small. In the example below, most of the increase occurs in the early generations, followed by a gradual leveling off. This suggests that extending the search may yield diminishing gains in HV, although the plot alone cannot establish that the entire Pareto front has been found. We will revisit Hypervolume and its interpretation in [Section 5](#5-scientific-analysis).

![Hypervolume history](images/hello_time.png)

### Inspecting the experiment

Besides visualizing results, we can inspect the experiment through its textual report:

```python
exp.report()
```

The report describes the experiment's configuration, execution status, and metadata. It provides a convenient way to check the conditions under which the results were obtained.

Throughout this guide, we will use the experiment object to access results, perform quantitative analyses, and visualize the outcomes of more elaborate experimental protocols.

## 2. Configuring Experiments

Our first experiment gives us a starting point. We may now want to investigate a harder problem, examine what happens with a larger population, or determine whether the result is typical of repeated executions. These questions require us to change different parts of the experimental configuration. MoeaBench provides defaults for common configurations, so we need only specify the parameters relevant to the question being investigated.

### Configuring the problem and algorithm

In the previous example, we used DTLZ2 with its default configuration. To investigate the same problem with five objectives and twenty decision variables, we can write:

```python
exp.mop = mb.mops.DTLZ2(M=5, N=20)
```

Here, `M` is the number of objectives and `N` is the number of decision variables. The available parameters and their meaning depend on the selected problem.

Similarly, we can configure the algorithm to use a population of 200 individuals and execute 500 generations:

```python
exp.moea = mb.moeas.NSGA3(population=200, generations=500)
exp.run()
```

A larger population can represent more trade-offs at once, while additional generations give the algorithm more opportunities to refine its solutions. Both can increase computational cost. If the question is whether one algorithm uses a given evaluation budget more effectively than another, the number of objective function evaluations matters: the same number of generations need not imply the same evaluation cost.

The [API Reference](reference.md) lists the available problems and algorithms and their supported parameters.

### Repeated executions

Evolutionary algorithms are stochastic: different executions of the same experimental configuration may produce different results. Repeating an experiment allows us to investigate the variability of the outcomes instead of drawing conclusions from a single trajectory.

```python
exp.run(repeat=10)
```

This executes the configured algorithm ten times, using a distinct run seed for each execution. Each execution (a *run*) retains its own results and search history.

We can use the same visualization functions introduced in the previous section:

```python
mb.view.history(exp)
```

When the experiment contains multiple runs, the history plot summarizes their performance trajectories, allowing us to inspect both the typical behavior of the algorithm and the variability across runs. To examine just the first run, we can write:

```python
mb.view.history(exp[0])
```

The notation `exp[0]` selects the first stored run. We will explore this access pattern in [Section 3](#3-experimental-data-model).

If we want subsequent calls to `run()` to perform ten repetitions by default, we can set:

```python
exp.repeat = 10
```

Ordinarily, a new call to `run()` replaces the previously stored runs. To extend an existing experiment with five additional runs while preserving its results and continuing the seed sequence, use:

```python
exp.run(repeat=5, append=True)
```

Keep the experimental configuration and base seed unchanged when extending the same set of replications.

### Controlling random seeds

Repeated executions tell us how sensitive the results are to stochastic variation. To revisit those same trials later, we need to identify the random sequences used in each run. MoeaBench schedules run seeds from the algorithm's configured base seed, which we can set explicitly:

```python
exp.moea = mb.moeas.NSGA3(seed=42)
exp.run(repeat=3)
```

MoeaBench assigns seeds 42, 43, and 44 to these runs. The configured base seed remains 42. The list of actual run seeds can be retrieved from the experiment:

```python
exp.seed
```

Some algorithms also have separately seeded stochastic components. By default, MoeaBench derives their seeds deterministically from the run seed and records them as part of the execution metadata. Seed control is one aspect of reproducibility; the execution environment is discussed in [Section 7](#7-reproducible-experimentation).

### Custom stopping criteria

A fixed number of generations is useful when we want to give each run a predetermined search length. For a different question, such as how long the algorithm takes to reach a specified objective target, it is useful to let the search end when that target is met. We can define a stopping function that the algorithm evaluates during execution.

For example, suppose we want to stop as soon as a solution achieves a value below 0.01 for the first objective of DTLZ2. With a pymoo-backed algorithm such as NSGA-III, we can write:

```python
def stop(solver):
    F = solver.pop.get("F")
    return F[:, 0].min() < 0.01

exp.stop = stop
exp.run()
```

The function receives the active solver and returns a boolean indicating whether the stopping condition has been reached. Here, `F` is the current matrix of objective values, and `F[:, 0]` selects its first column. The search can therefore terminate when the specified target is reached. This is an example of a user-defined target, not a criterion for convergence of the entire Pareto front.

To remove this experiment-level stopping condition, assign `exp.stop = None`. The algorithm then uses its own stopping policy, which is the configured generation limit in this example. For engine-specific solver properties and per-execution overrides, see the [API Reference](reference.md#solver-state).

### Default configuration

When several experiments should use the same standard settings, we can establish common defaults through `mb.defaults` rather than repeating parameters in each constructor.

For example, setting the default population size before constructing an algorithm:

```python
mb.defaults.population = 200
algorithm = mb.moeas.NSGA3()
```

This example illustrates setting defaults at the beginning of an experimental script, independently of the preceding execution examples. Explicit constructor arguments override the corresponding defaults. The same configuration mechanism also provides defaults for statistical analysis and visualization. See the [API Reference](reference.md#defaults) for the complete list.

## 3. Experimental Data Model

An evolutionary optimization experiment produces a sequence of populations over the course of the search. When an experiment is repeated, each execution produces its own sequence. MoeaBench provides a consistent interface for accessing these data, from the results of the entire experiment to the numerical representation of individual solutions.

### Data architecture and access patterns

The access model combines the following elements:

| Experiment | Run selection | Filter | Generation | Data space |
| --- | --- | --- | --- | --- |
| `exp` | `[i]` | `.pop` | `(g)` | `.objectives` |
| | | `.non_dominated` | | `.variables` |
| | | `.dominated` | | |

The experiment identifies the study. The run index selects an individual execution; the filter selects which solutions to retrieve; the generation identifies a snapshot in the search history; and the data space determines whether we access objective values or decision variables. The generation is an argument to the filter method, while the data space is a property of the resulting population.

For example, the following expression retrieves the objective values of the non-dominated solutions in generation 0 of the first run:

```python
exp[0].non_dominated(0).objectives
```

Changing any one element of the expression changes the corresponding perspective on the data without changing the overall access pattern.

### Data access convenience methods

The access model supports implicit selections and shortcuts that make common operations more concise.

| Omitted element | Default behavior |
| --- | --- |
| Run index | Aggregate the solutions across all stored runs |
| Generation argument | Select the last recorded generation |
| Data space | Return the population object itself; applicable analytical functions use objective space by default |

The population object retains the correspondence between objective values, decision variables and constraints. Selecting a data space explicitly returns the corresponding numerical matrix.

The following convenience methods and properties express common selections directly:

| Shortcut | Perspective | Structural access |
| --- | --- | --- |
| `exp.last_run` | Most recent run | `exp.runs[-1]` |
| `exp.last_pop` | Final population of the last run | `exp.last_run.pop()` |
| `exp.front()` | Non-dominated objectives across all runs | `exp.non_dominated().objectives` |
| `exp.set()` | Corresponding non-dominated decision variables | `exp.non_dominated().variables` |
| `exp.non_front()` | Dominated objectives across all runs | `exp.dominated().objectives` |
| `exp.non_set()` | Corresponding dominated decision variables | `exp.dominated().variables` |
| `exp.objectives` | Objectives of all final populations combined | `exp.pop().objectives` |
| `exp.variables` | Decision variables of all final populations combined | `exp.pop().variables` |
| `exp.optimal_front()` | Objectives of an on-demand reference sample | `exp.optimal().objectives` |
| `exp.optimal_set()` | Decision variables of an on-demand reference sample | `exp.optimal().variables` |

While `front()` and `set()` describe the solutions found by the algorithm, `optimal_front()` and `optimal_set()` obtain finite samples of the problem's optimal solutions where the problem provides such a reference. These samples can help us examine how the experimental results relate to the expected optimum in objective and decision space. We will explore how such references are generated in [Section 4](#4-reference-fronts-and-sets).

The aliases `.objs` and `.vars` can also be used in place of `.objectives` and `.variables` on population objects.

### Selecting runs and generations

Suppose that we have executed an experiment several times. To obtain the objective values of the final non-dominated solutions across the entire experiment:

```python
F = exp.non_dominated().objectives
```

To obtain the corresponding approximation from the first run only:

```python
F = exp[0].non_dominated().objectives
```

The run index starts at zero. In the second expression, only the run selection has changed; the filter and data space remain the same.

At the experiment level, non-dominance is determined over the combined populations of the selected generation. A solution that is non-dominated within one run may be dominated by a solution from another. To obtain the separate fronts of all runs, use `exp.all_fronts()`.

Pooling solutions and studying variability between executions answer different scientific questions. Retain the individual runs when their separate identities matter.

To inspect the first recorded generation instead of the final one, specify its index:

```python
F = exp[0].non_dominated(0).objectives
```

The generation argument follows the same convention for the other filters. Omitting it selects the last recorded population, regardless of how the run terminated.

### Filtering solutions

So far, we have mostly examined non-dominated solutions because they represent the trade-offs currently offered by the search. Dominated solutions are also useful, for example when studying how selection organizes the population or how its composition changes over time. The three principal filters select the following groups:

| Filter | Returned solutions |
| --- | --- |
| `pop()` | Entire population |
| `non_dominated()` | Feasible non-dominated solutions |
| `dominated()` | Feasible dominated solutions |

For example, we can obtain each subset of the aggregated final population:

```python
all_solutions = exp.pop()
nd = exp.non_dominated()
dom = exp.dominated()
```

The same filters are available on individual runs. In both cases, the result retains the paired objective and decision values of the selected solutions.

For constrained problems, the complete population may also contain infeasible solutions. The dominance filters classify feasible solutions only; infeasible solutions are not an additional dominance layer. The population interface provides separate `feasible()` and `infeasible()` filters, documented in the [API Reference](reference.md#smartarray-and-population).

### Accessing objective and decision spaces

Objective values tell us which trade-offs the search has achieved; decision variables tell us how to realize those trade-offs. For example, two solutions with similar objective values may entail very different choices of decision variables. Every solution therefore has a representation in both spaces. From the same selection of solutions, we can access either independently:

```python
F = exp.non_dominated().objectives
X = exp.non_dominated().variables
```

Equivalently, using the convenience methods:

```python
F = exp.front()
X = exp.set()
```

These are the empirical approximations of the Pareto front and Pareto set obtained by the experiment, respectively.

If the selection contains P solutions for a problem with M objectives and N decision variables, F is a P-by-M matrix and X is a P-by-N matrix. Their rows are aligned: row i of X represents the solution whose objective values appear in row i of F.

The matrices behave like NumPy arrays and retain contextual metadata. For example, `X[0]` retrieves the decision vector of the first solution. When we need to preserve its objective values, variables and constraints together, we can index the population object instead:

```python
solution = exp.non_dominated()[0]
```

The result is a one-row Population.

### Using experimental objects in scientific analysis

Many analytical functions accept experimental objects directly. Rather than extracting an objective matrix manually, we can pass the experiment, run or population that represents the data we want to analyze:

```python
mb.view.topology(exp)
mb.view.topology(exp[0])
```

The first call provides the experiment-level perspective, whereas the second considers only the first run. MoeaBench uses the context of these objects to select the appropriate data for the requested analysis. When a function supports alternative data spaces or selections, its own arguments determine how to access them.

This convention extends beyond visualization to metrics and statistical analyses, which we will examine in [Section 5](#5-scientific-analysis).

For additional access patterns and object interfaces, see the [API Reference](reference.md#smartarray-and-population).

## 4. Reference Fronts and Sets

In our first experiment, the grey points in the topology plot gave us a visual indication of where optimal solutions should lie. The non-dominated front obtained from an experiment alone cannot tell us how close those solutions are to the true optimum: a set of solutions can be mutually non-dominated and still be far from the Pareto front. To evaluate proximity and coverage numerically, we need a reference against which to assess the results.

The mathematical Pareto front and Pareto set describe optimality in objective and decision space, respectively. For computational analysis, MoeaBench distinguishes these mathematical entities from their finite representations:

| Entity | Space | Meaning |
| --- | --- | --- |
| Pareto Front (PF) | Objective | Objective vectors of Pareto-optimal solutions |
| Pareto Set (PS) | Decision | Pareto-optimal decision vectors |
| Reference Front (RF) | Objective | Finite set of objective vectors used as a reference |
| Reference Set (RS) | Decision | Finite set of decision vectors corresponding to the RF, when available |

A reference may be generated using known properties of the problem or obtained empirically through optimization. Its scientific usefulness depends on the quality of its points and how they represent the region of interest. Being non-dominated within a finite sample does not establish mathematical Pareto optimality.

### Generating reference samples

For problems with a known Pareto front, MoeaBench provides methods for generating finite samples of the front and, where supported, the Pareto set.

```python
mop = mb.mops.DTLZ2()

F = mop.pf()
X = mop.ps()
```

The first method generates a sample in objective space; the second generates a sample in decision space. Both return numerical arrays. To request a different sampling budget, specify the `n_points` argument. The actual number of generated points can depend on the problem and sampling method.

These calls generate samples on demand. Recall the `optimal_front()` and `optimal_set()` shortcuts from [Section 3](#3-experimental-data-model): they use the problem's `ps()` sampler to generate decision vectors, evaluate their objective values, and retain the non-dominated solutions of that sample. For an experiment on a problem such as DTLZ2, if we need both representations of the same sample, we can generate it once:

```python
sample = exp.optimal()
F = sample.objectives
X = sample.variables
```

A problem may provide `pf()` without implementing `ps()`. In that case, an objective-space reference can still be generated, but the corresponding decision-space sample is unavailable through these shortcuts. Separate on-demand samples do not necessarily correspond row by row. This is one reason to establish a retained and aligned reference when the same points are needed throughout a study.

### Calibrating a reference

Imagine comparing two algorithms by measuring the distances between their solutions and independently generated reference samples. If one sample has more points in a region than the other, the measured distances could differ partly because of the samples themselves. Using the same reference for both algorithms removes this source of variation. MoeaBench allows us to establish and retain that reference in the problem object through calibration:

```python
mop.calibrate()
```

This uses the problem's native reference generator and its default sampling budget. We can then access the calibrated reference data:

```python
F = mop.rf.points
X = mop.rs.points
```

When the RS is available, each decision vector corresponds to the objective vector in the same row of the RF. Evaluating X therefore reproduces the corresponding F values within the numerical alignment tolerance. If decision-space witnesses are unavailable, X is `None`.

The calibrated reference belongs to the MOP instance. To use it in an experiment, configure the experiment with that instance, or calibrate the problem already assigned to the experiment.

Calibration also supports externally supplied reference points (`source_rf`), optionally accompanied by aligned decisions (`source_rs`), and empirical references obtained from an optimization algorithm (`source_search`). A reference can be saved and subsequently loaded using a JSON sidecar specified by `source_baseline`. See the [API Reference](reference.md) for these options.

### Assessing reference quality

An RF influences the conclusions we can draw from an experiment. For example, a sparsely sampled region may affect a distance-based indicator, while a missing region may make the coverage of an approximation appear better than it actually is.

MoeaBench provides diagnostic tools to inspect reference quality:

```python
audit = mop.assess_rf()
```

The assessment examines the calibrated RF without replacing it. Diagnostic results characterize properties such as membership, feasibility, coverage, density and regularity, subject to the methods available for the problem.

We can also obtain a human-readable summary:

```python
mop.report()
```

A useful distinction is that a diagnostic may measure a property without establishing whether the measured value satisfies a scientifically justified acceptance criterion. Likewise, finite-probe coverage measurements do not establish coverage of the entire continuous Pareto front. The [reference-quality guide](rf.md) discusses the scientific basis and limitations of these assessments.

### Using references in an experiment

Let us revisit the original three-objective DTLZ2/NSGA-III experiment from Getting Started, recreating it here because Section 2 modified its configuration:

```python
exp = mb.experiment()
exp.mop = mb.mops.DTLZ2()
exp.moea = mb.moeas.NSGA3()
exp.run()

mb.view.topology(exp)
```

For this experiment, MoeaBench can infer an on-demand reference sample from the problem. To explicitly use a calibrated RF instead, we can write:

```python
exp.mop.calibrate()
mb.view.topology(exp, rf=exp.mop.rf.points)
```

Here, specifying the reference ensures that the visualization uses precisely the objective-space points selected during calibration.

References also play a role in the quantitative assessment of convergence and approximation quality. The following section explains how references are used by performance indicators and how to maintain consistent comparisons between experiments.

## 5. Scientific Analysis

Different algorithms may achieve similar performance according to an indicator and nevertheless produce solutions in quite different regions of the search space. Conversely, two algorithms may approximate similar fronts while behaving differently throughout the search. A scientific assessment benefits from examining several complementary aspects of the results.

MoeaBench organizes its analytical facilities into three domains:

| Domain | Scientific question |
| --- | --- |
| Topography | Where are the solutions distributed in objective or decision space, and how consistently are those regions attained? |
| Performance | How well does the algorithm perform according to selected indicators, and how does this performance evolve and vary between runs? |
| Stratification | How is the population organized into Pareto dominance layers, and how does solution quality vary across those layers? |

These perspectives complement one another: a scalar indicator can reveal that one algorithm performs better according to a particular criterion, whereas a spatial analysis helps identify where the differences arise and a structural analysis characterizes the populations that produced them. We will use `mb.metrics` to compute indicators, `mb.stats` to perform statistical and structural analyses, and `mb.view` to visualize results. The analysis objects retain their results, so we can inspect them through reports and pass them to visualizations.

To illustrate the comparison of experimental results, let us use NSGA-III and SPEA2 ([Zitzler et al., 2001](#ref-zitzler2001)) on the same problem:

```python
exp1 = mb.experiment()
exp1.name = "NSGA-III"
exp1.mop = mb.mops.DTLZ2()
exp1.moea = mb.moeas.NSGA3(seed=1)
exp1.run(repeat=10)

exp2 = mb.experiment()
exp2.name = "SPEA2"
exp2.mop = mb.mops.DTLZ2()
exp2.moea = mb.moeas.SPEA2(seed=101)
exp2.run(repeat=10)
```

The two distinct base seeds establish non-overlapping run-seed sequences for this illustrative unpaired comparison. Ten repetitions are used to demonstrate the analytical interface, not as a universal recommendation for sample size. A research study must establish its own experimental budget, number of replications and statistical design.

### 5.1. Topography

#### Visualizing solution geometry

The simplest way to compare the spatial distribution of results is to visualize the two experiments in the same objective space:

```python
mb.view.topology(exp1, exp2)
```

The points reveal which trade-offs each algorithm has found. If one approximation leaves a region empty while the other contains solutions there, we have identified a difference that an overall performance indicator might not explain. However, a plot of the combined solutions does not tell us whether each region was reached in most executions or only in a few of them.

Decision-space analysis is complementary: similar objective vectors need not correspond to similar decision vectors. Examining both spaces can reveal differences in the solutions found that would otherwise be obscured.

#### Attainment and spatial reliability

A single experiment-level front combines solutions obtained across multiple runs, but does not reveal how consistently a particular region was attained. Empirical Attainment Functions (EAFs) characterize this variability using the proportion of runs whose approximations attain a given objective-space point ([Grunert da Fonseca et al., 2001](#ref-fonseca2001)).

Imagine that five of our ten runs find solutions that dominate or equal a particular objective-space point. Its empirical attainment probability is then 0.5. An attainment surface summarizes the boundary of the region attained at a chosen probability; the default level of 0.5 gives a median attainment perspective.

```python
att = mb.stats.attainment(exp1)
mb.view.topology(att)
```

To visualize several attainment levels together:

```python
mb.view.bands(exp1)
```

![Attainment bands](images/topo_bands.png)

The plot shows attainment levels at 10%, 50% and 90%. With two objectives, each surface is drawn as a staircase line. With three or more objectives, MoeaBench approximates the boundary using only points from the observed fronts and plots them as markers. It can miss boundary points not present in any run. An empty set of markers at a given level does **not** mean no region was attained at that level. For example, two runs with points `(0, 1, 1)` and `(1, 0, 1)` both attain `(1, 1, 1)` in minimization, but neither observed point is attained by both runs, so the 100% result is empty.

To compare attainment between two experiments, we can use:

```python
mb.view.gap(exp1, exp2)
```

![Attainment difference](images/topo_gap.png)

The gap perspective helps localize differences between the two groups' attainment surfaces. With three or more objectives it compares the same approximations used by `bands`, so a missing marker is not evidence that a region was never attained. For programmatic access to the computed difference, use `mb.stats.attainment_gap(exp1, exp2)`.

#### Comparing solution distributions

Another way to study the spatial behavior of algorithms is to compare the distributions of their solutions along individual objective or decision axes.

```python
mb.view.density(exp1, exp2, domain="topo")
```

Here, `domain="topo"` explicitly selects spatial density rather than the distribution of scalar performance values. Objective space is selected by default.

![Marginal objective-space densities](images/topo_density.png)

To examine decision space instead:

```python
mb.view.density(exp1, exp2, domain="topo", space="vars")
```

In the objective-space plot, for example, the first algorithm has more density near the lower end of the first objective than the second. These are distributions along individual axes rather than complete descriptions of the three-dimensional fronts. Similar marginal distributions in objective space can also coexist with different distributions in decision space, revealing differences in the solutions behind comparable trade-offs.

We can complement the visualization with a quantitative comparison:

```python
res = mb.stats.topo_compare(exp1, exp2)
res.report()
```

By default, the comparison uses a two-sample Kolmogorov-Smirnov test along the selected objective axes. Other methods include Anderson-Darling tests and one-dimensional Wasserstein distances. They can be selected through the `method` argument.

These comparisons concern marginal distributions, not their joint multidimensional distribution. Non-rejection of a statistical test does not establish equivalence. Furthermore, solutions from the same evolving population may be statistically dependent, so pooled point-wise comparisons should be interpreted as spatial diagnostics unless the sampling design supports the intended inferential claims.

### 5.2. Performance

Performance indicators summarize particular properties of a set of solutions as scalar values. Their evolution over generations and variation across runs help us examine different aspects of convergence, approximation quality and stochastic variability.

#### Computing and inspecting indicators

We have already used the history visualization of Hypervolume (HV). To obtain the indicator values themselves, call:

```python
hv = mb.metrics.hv(exp1)
hv.report()
```

We can now investigate questions such as how quickly the indicator improves, how much it varies between trials, and what values are reached at the end. The result is a `MetricMatrix`, which retains the indicator trajectories of the experimental runs. As with experiments, we can select the perspective that corresponds to our question:

| Expression | Result |
| --- | --- |
| `hv.values` | Matrix of indicator values (generations by runs) |
| `hv[0]` | MetricMatrix containing the first run |
| `hv.run(0)` | Indicator trajectory of the first run |
| `hv.gen()` | Distribution of indicator values across runs at the final generation |
| `hv.mean()` | Mean indicator value across runs at the final generation |
| `hv.std()` | Standard deviation across runs at the final generation |

By passing the result to a visualization function, we can display the same calculated values without recomputing the indicator:

```python
mb.view.history(hv)
```

#### Making Hypervolume comparisons consistent

Recall that Hypervolume represents how much of the objective space an approximation dominates up to a reference point. For two objectives, we can think of it as the union of the areas between the solutions and that point; in higher dimensions, the same idea applies to volume. Improvements in proximity to the Pareto front or coverage can increase that volume, but its numerical value also depends on the units, bounds and reference point used to measure it. In MoeaBench, objective values are normalized using bounds obtained from a reference context, and the HV reference point is defined in those normalized coordinates.

When we calculate `mb.metrics.hv(exp1)` without an explicit reference, the bounds are derived from that experiment. This is useful for inspecting its behavior in isolation. However, if we calculate Hypervolume independently for two experiments with different bounds, their values may not be directly comparable.

To compare algorithms, we can establish a common reference context and use it for both calculations:

```python
ref = [exp1, exp2]

hv1 = mb.metrics.hv(exp1, ref=ref)
hv2 = mb.metrics.hv(exp2, ref=ref)
```

Both experiments are now evaluated using the same normalization bounds, established exclusively from the selected reference context. The measured volume differs according to the solutions obtained, rather than because a different scale was used for each experiment.

A common external reference (for example, a calibrated RF) can also be used to maintain the same geometry across separate studies. The reference must have a nonzero range along every objective. Evaluated points do not expand explicit bounds; points beyond the HV reference point cannot contribute dominated volume. The standard report provides diagnostics for interpreting the resulting geometry.

#### Hypervolume scales

After agreeing on how to measure the volume, we might still ask different questions about its magnitude. What volume has actually been attained? How does it compare with the best result observed in the study? How does it compare with the volume of a reference approximation of the optimum? These questions motivate the three Hypervolume scales:

| Scale | Interpretation |
| --- | --- |
| `raw` (default) | Dominated volume under the selected normalization geometry |
| `rel` | Ratio to the greatest final HV among the individual reference fronts (or evaluated runs in a self-reference) |
| `abs` | Ratio to the MOP's calibrated reference HV, using a proven continuous denominator only where its scientific conditions are met |

For example, to express the performance of the two experiments relative to their common best-final result:

```python
rel1 = mb.metrics.hv(exp1, ref=ref, scale="rel")
rel2 = mb.metrics.hv(exp2, ref=ref, scale="rel")
```

A relative value of one means that the selected denominator has been matched. Values are not clipped, so an approximation can exceed one when evaluated against an external denominator.

To compute absolute HV, the problem must first have a calibrated RF:

```python
exp1.mop.calibrate()
abs_hv = mb.metrics.hv(exp1, scale="abs")
abs_hv.report()
```

The report identifies whether the denominator is derived from a proven continuous front or a finite reference. With a finite RF denominator, a value above one is possible and does not mean that a mathematical optimum has been exceeded. A theoretical upper-bound interpretation also requires matching normalization geometry, feasible solutions and exact computation of the numerator.

MoeaBench automatically selects an exact HV backend for up to eight objectives and a reproducible Monte Carlo approximation above that threshold by default. The `mode` argument allows researchers to choose explicitly when needed. Approximation error remains relevant even when the computation is reproducible.

#### Distance and distribution indicators

Suppose that an algorithm finds only a small part of the Pareto front, but its solutions are very close to that part. We would like to distinguish proximity to the front from coverage of the front. Generational Distance (GD) measures proximity from the obtained solutions to the finite RF. Inverted Generational Distance (IGD) measures distances in the opposite direction, from the RF to the obtained solutions. The second calculation penalizes regions of the reference that are not well represented by the approximation, even when the obtained solutions are close to the front.

MoeaBench can infer an on-demand reference when none is supplied. For controlled comparisons, however, we can explicitly use a common calibrated RF:

```python
rf = exp1.mop.rf.points

igd1 = mb.metrics.igd(exp1, ref=rf)
igd2 = mb.metrics.igd(exp2, ref=rf)
```

Lower GD and IGD values generally indicate closer approximations under the selected reference and distance convention. GD+ and IGD+ use dominance-aware distance variants ([Ishibuchi et al., 2015](#ref-ishibuchi2015)). The choice of reference points, their distribution, and the scaling of the objectives all affect interpretation.

The library also includes EMD (an average of one-dimensional Wasserstein distances over the objective marginals) and Front Ratio (the proportion of the population that is feasible and non-dominated). EMD can reveal distributional differences not captured by proximity alone, but does not measure full joint multivariate transport. A high Front Ratio does not necessarily indicate proximity to the mathematical Pareto front.

#### Ordinal Hypervolume

Sometimes the numerical distances between objective values are not the aspect we want the indicator to emphasize. Ordinal Hypervolume (OHV), an original indicator introduced by MoeaBench, replaces the metric coordinates of each objective with ranks defined by the final reference fronts, and measures dominated volume in the resulting ordinal space.

```python
ohv = mb.metrics.ohv(exp1)
mb.view.history(ohv)
```

The ordinal coordinates remain fixed throughout the trajectory. For comparisons, establish a common context just as for conventional HV:

```python
ohv1 = mb.metrics.ohv(exp1, ref=ref)
ohv2 = mb.metrics.ohv(exp2, ref=ref)
```

OHV is a separate indicator, rather than another Hypervolume scale. It characterizes attainment in terms of the ordering of objective values rather than numerical distances. Results depend on the selected ordinal reference; raw OHV is not directly comparable across independently constructed ordinal coordinate systems.

#### Visualizing and comparing performance

We can visualize the trajectories and final distributions of the two Hypervolume results already computed under the common reference:

```python
mb.view.history(hv1, hv2)
mb.view.spread(hv1, hv2)
```

The history view helps compare the evolution of performance; the spread view focuses on the distribution across runs at the selected generation (the final one by default). In the example below, NSGA-III reaches a greater final Hypervolume than SPEA2 in all the sampled runs and shows less variation. This describes the observed trials under the common normalization geometry, rather than an unconditional ranking of the algorithms.

![Performance spread](images/perf_spread.png)

A box plot summarizes the median and spread. To examine the estimated shape of the distributions instead, we can use a density view:

```python
mb.view.density(hv1, hv2)
```

![Performance density](images/perf_density.png)

The density plot makes the separation between the two observed distributions clear. To investigate whether the run-wise evidence supports a difference beyond these particular samples, we can apply a statistical comparison:

```python
comparison = mb.stats.perf_compare(hv1, hv2)
comparison.report()
```

By default, this uses the Kolmogorov-Smirnov test on the final-generation indicator values. Passing the previously computed results retains the common normalization geometry. If the scientific question instead concerns probabilistic ordering of independent run outcomes, we can select `method="mannwhitney"`.

The performance comparison family offers different perspectives:

| Method | Question |
| --- | --- |
| Mann-Whitney U | Is there evidence of a difference in probabilistic ordering of the two samples? |
| Kolmogorov-Smirnov (default) | Is there evidence that the underlying distributions differ? |
| Vargha-Delaney A12 ([Vargha and Delaney, 2000](#ref-vargha2000)) | How often would an outcome from one group outperform an outcome from the other, counting ties as half a win? |

A Mann-Whitney result does not in general establish a difference in means or medians without additional assumptions. A12 is an effect size, not a significance test. Non-rejection of either hypothesis test does not establish equivalence. The chosen statistical procedure must be appropriate to the experimental design, including the independence or pairing of runs.

MoeaBench exposes numerical statistics such as the p-value (when applicable) and effect size through the result object, in addition to its report. Consult the [API Reference](reference.md#metrics) for other indicators, reduction methods and reference-selection options, and the [statistics reference](reference.md#stats) for the supported comparison methods.

### 5.3. Stratification

A population can contain several layers of solutions. The first layer consists of the non-dominated individuals; removing these and applying non-dominated sorting again produces the second layer, and so on.

Examining this structure helps us understand how the population is organized beyond its final non-dominated approximation. MoeaBench provides three complementary analyses:

| Analysis | Scientific question |
| --- | --- |
| Ranks | How are individuals distributed across dominance layers? |
| Strata | How is a selected measure of solution quality distributed within and across those layers? |
| Tiers | How do the solutions of two groups occupy the same dominance hierarchy when compared jointly? |

For constrained problems, structural Pareto layers contain feasible solutions only. Infeasible solutions are not an additional Pareto layer.

#### Rank distribution

We can analyze the rank structure at any recorded generation. For example, examining the first population is useful for observing several dominance layers before selection has concentrated the solutions in the first rank:

```python
ranks = mb.stats.ranks(exp1, gen=0)
ranks.report()
mb.view.ranks(ranks)
```

![Rank distribution](images/rankplot.png)

The first rank contains approximately 37% of the population in this example (a plotted fraction of 0.37 represents 37%), and the second rank contains approximately 30%. The remaining solutions occupy several deeper layers. Examining later generations in the same way can show how this structure changes as selection favors non-dominated solutions. A concentration in the first rank describes a relative dominance relationship among the population's solutions; it does not establish convergence to the mathematical Pareto front or a diverse approximation.

#### Strata distribution

Rank occupancy alone tells us how many individuals belong to each layer, but not how a selected quality measure is distributed among them.

```python
strata = mb.stats.strata(exp1, gen=0)
strata.report()
mb.view.strata(strata)
```

For the same generation used in the rank distribution, the default collective perspective summarizes rank-wise aggregate quality across runs. In the plot, the first dominance layers tend to achieve greater aggregate Hypervolume. We can examine not only where quality is concentrated, but also how the aggregate quality of each layer varies across executions.

![Collective strata](images/caste_collective.png)

For an individual-level perspective, we can explicitly select a different analysis mode:

```python
strata = mb.stats.strata(exp1, mode="individual", gen=0)
mb.view.strata(strata)
```

![Individual strata](images/caste_individual.png)

The individual perspective describes the distribution of the selected quality measure among individuals within a rank. The collective perspective describes aggregate rank-wise behavior across runs. They answer different questions, and the meaning of quality in either case depends on the selected measure. For example, a layer can attain a relatively consistent aggregate quality even when its members differ considerably in individual quality. This is why the two views are complementary; a stable aggregate distribution alone does not establish deterministic search behavior.

#### Joint dominance hierarchy

The previous analyses characterize the internal structure of each experimental population. To compare the relative dominance structure of two groups directly, we can instead organize their solutions into shared dominance layers:

```python
tiers = mb.stats.tiers(exp1, exp2)
tiers.report()
mb.view.tiers(tiers)
```

The resulting comparison shows how the two groups are represented across the joint hierarchy. Greater representation in the first layer suggests a stronger relative dominance position in that combined population, but does not by itself establish superior coverage, statistically significant performance, or general algorithm superiority.

As in the other analytical domains, the structural result objects expose numerical information for further analysis and support the corresponding visualizations. See the [API Reference](reference.md#stats) for additional options and result fields.

## 6. Experiment Persistence and Data Export

Suppose we have completed the two-algorithm study of the preceding section. We may want to try a new indicator tomorrow, send the experiment to a colleague, or examine the final solutions in another scientific tool. Repeating the optimization every time would be expensive and could complicate the comparison. MoeaBench offers two complementary ways to preserve results: an experiment archive retains the data and context for further analyses, while numerical export makes selected data available to external tools.

### Saving and restoring experiments

Let `exp` denote the completed experiment we want to preserve, for example one of the two experiments used in the preceding analysis. We can save its state:

```python
exp.save("study.zip")
```

The archive preserves the experimental configuration and its execution results, including population histories, run seeds, and calibrated references held by the problem. We can subsequently restore the experiment in a new session without having to execute the optimization again:

```python
import moeabench as mb

exp = mb.experiment()
exp.load("study.zip")

mb.view.history(exp)
```

The restored experiment can be inspected and analyzed through the same interface used for an experiment executed in the current session. Load serialized experiment archives only from sources you trust.

### Preserving protocols and results separately

If we want another researcher to repeat the procedure independently, the protocol may be more useful than the existing trajectory. We can distribute just the configuration:

```python
exp.save("protocol.zip", mode="config")
```

A researcher can restore this protocol and execute it independently:

```python
study = mb.experiment()
study.load("protocol.zip")
study.run()
```

Alternatively, we may already have a configured experiment and need to restore execution results from an archive without replacing its configuration. The `mode` argument controls these operations:

| Mode | Saving | Loading |
| --- | --- | --- |
| `all` (default) | Configuration and execution results | Restores the serialized experiment state |
| `config` | Configuration without stored runs | Restores the configuration, preserving any runs already present |
| `data` | Archive containing execution results and serialized experiment state | Restores execution results without replacing the receiving configuration |

When using selective restoration, ensure that the restored configuration and results are compatible. For a complete restoration, use the default mode. An unrecognized mode raises `ValueError` before any archive is opened or written.

### Scientific metadata

An archive can circulate independently of the paper or script that produced it. Attaching the study's name, authorship and license to the experiment helps recipients identify the artifact and understand how they may reuse it. By default, new experiments use the authorship value `Public domain` and the SPDX license identifier `CC0-1.0`.

Researchers can assign their own metadata before sharing the archive:

```python
exp.name = "My study"
exp.author = "Research Group"
exp.license = "CC-BY-4.0"
exp.year = 2026
```

These values are illustrative; use the authorship and license appropriate to the actual research artifact.

This information is stored together with the experiment and is also available in human-readable and machine-readable forms within the archive. Environment provenance and run seeds provide additional context for scientific reanalysis. See [Section 7](#7-reproducible-experimentation) for environment verification and the [API Reference](reference.md#persistence) for the archive format.

### Exporting numerical data

Recall the objective and decision matrices from Section 3. If we want to analyze these data in NumPy, another statistical environment, or a spreadsheet without transferring the entire experiment, we can export them directly to CSV files:

```python
mb.system.export_objectives(exp)
mb.system.export_variables(exp)
```

The first operation exports the objective vectors; the second exports the corresponding decision vectors. For an experiment with multiple runs, these operations concatenate the final non-dominated solutions of each run, preserving their row correspondence. A solution non-dominated in one run may still be dominated by a solution from another.

This distinction matters when, for example, we want to study the diversity of all individual run fronts rather than just the best trade-offs discovered across the study. To export the latter, we can use the access pattern introduced in Section 3 and select the non-dominated solutions of the combined final population explicitly:

```python
nd = exp.non_dominated()

mb.system.export_objectives(nd, "front.csv")
mb.system.export_variables(nd, "set.csv")
```

Here, both files are obtained from the same filtered population, so their rows correspond to the same solutions. The filename arguments are used to distinguish these exports from the earlier experiment-level exports.

CSV export functions also accept individual runs, population snapshots and numerical arrays. When working with constrained populations, select the feasible population explicitly before exporting paired objective and decision data, since the objective exporter filters infeasible rows whereas the decision exporter does not.

CSV files are useful for transferring numerical results, but they do not preserve the complete experimental configuration, trajectories, reference state and provenance. Use the experiment archive when these are needed for further analysis or independent reanalysis.

## 7. Reproducible Experimentation

Imagine that a colleague restores the experimental protocol we saved in Section 6 and repeats the study, but obtains a different Hypervolume trajectory. Is the difference caused by stochastic variation, by a different implementation of the algorithm, or by a change in the numerical environment? Reproducibility requires enough information to repeat the procedure and investigate such differences. For stochastic optimization, the relevant context extends beyond the problem, algorithm and random seed to include the implementations, numerical libraries, execution environment, reference data and analytical procedures.

MoeaBench helps preserve this information and provides tools to examine the compatibility of execution environments.

### Inspecting stochastic provenance

As discussed in [Section 2](#2-configuring-experiments), each run uses a recorded seed. We can inspect the effective seeds of a completed run:

```python
exp[0].seed
exp[0].component_seeds
```

The first value identifies the evolutionary run seed. The second provides the seeds of separately registered stochastic components, when applicable. NSGA-III, for example, has a stochastic component for generating reference directions whose seed is derived independently of the algorithm's evolutionary random stream.

A controlled study may need to vary the evolutionary seed while keeping such auxiliary components fixed. The [API Reference](reference.md#data-model) describes the corresponding NSGA-III configuration option.

The effective seeds are preserved in experiment archives. Nevertheless, the same seed does not by itself guarantee an identical numerical trajectory in different implementations or runtime environments.

### Verifying the execution environment

Our colleague may have installed different versions of the software dependencies. As a first step, we can find out whether the current versions agree with those qualified by the MoeaBench developers:

```python
mb.system.verify_version()
```

This compares the installed dependency versions with the developer-certified manifest. The first invocation of `exp.run()` also performs and caches this inexpensive verification, issuing an advisory when the environment is not verified.

Matching versions identifies an important part of the experimental context. It does not tell us by itself whether representative solvers and numerical routines produce the expected results on the current machine. To investigate numerical behavior directly, we can run selected stability checks:

```python
mb.system.verify_stability()
```

These checks compare pseudorandom number generator signatures and representative solver results against qualified numerical references. Numerical agreement is assessed according to the declared checks and tolerances. A successful outcome provides evidence for the tested cases, rather than a guarantee covering every possible experiment.

There is a third question when we restore an archive: does our current environment match the environment that actually produced those results? This is different from checking it against the developer-certified manifest, and is particularly relevant when investigating differences in a repeated study:

```python
mb.system.verify_experiment(exp)
```

These operations answer distinct questions:

| Operation | Possible status | Meaning |
| --- | --- | --- |
| `verify_version()` | MATCH, MISMATCH, UNCONFIGURED | Whether the current dependency versions agree with the certified manifest, or whether such a manifest is unavailable |
| `verify_stability()` | PASSED, FAILED | Whether the selected numerical stability checks succeed |
| `verify_experiment(exp)` | MATCH, MISMATCH, UNKNOWN | Whether the current environment matches that recorded for the experiment, or whether sufficient provenance is unavailable |

A version mismatch does not necessarily indicate a numerical discrepancy, and matching the original experiment's recorded environment does not establish that the environment is certified. Likewise, passing a numerical stability check does not change the recorded provenance of an experiment.

Review reported differences and failed checks before deciding whether results from different environments can legitimately be compared. The experiment report displays the available environment verification states without automatically running the more expensive numerical stability checks.

### Preparing a reproducible study

A useful way to plan a reproducible evaluation is to consider what a colleague would need to reconstruct the experiment and its published conclusions. The configuration, effective seeds and execution provenance allow the optimization study to be repeated; the reference data, indicators, normalization contexts and statistical procedures allow the analysis to be reproduced. Preserving only one of these two parts would leave important questions unanswered.

The experiment archives introduced in [Section 6](#6-experiment-persistence-and-data-export) preserve the experimental state and much of this provenance, including calibrated RF and RS data when available. The analysis scripts and any external implementations or inputs required to restore or repeat the experiment should accompany the archive.

For the scientific methodology underlying environment verification, numerical stability and performance consistency, including the scope and limitations of formal certification, consult the [Scientific Reproducibility Guide](reproducibility.md).

## 8. Extensibility

So far, we have evaluated algorithms and problems already available in MoeaBench. In a research study, we may instead wish to benchmark a new problem or compare a new search strategy against established algorithms. Implementing the problem or algorithm through a plugin interface allows us to reuse the same experimental data model, visualizations, indicators and persistence facilities. Custom plugins are Python classes that follow the corresponding interfaces.

### Implementing a custom problem

Suppose we want to study a simple problem with two decision variables, both bounded between zero and one. Its two objectives, to be minimized, are:

$$
f_1(x_1,x_2)=x_1,\qquad
f_2(x_1,x_2)=1-x_1+x_2.
$$

Increasing the first decision variable improves the second objective at the expense of the first, whereas increasing the second decision variable only worsens the second objective.

A custom problem inherits from `mb.mops.BaseMop` and defines its dimensions, bounds and objective evaluation:

```python
import numpy as np
import moeabench as mb

class MyProblem(mb.mops.BaseMop):
    def __init__(self):
        super().__init__(M=2, N=2, xl=0.0, xu=1.0)

    def evaluation(self, X, n_ieq_constr=0):
        f1 = X[:, 0]
        f2 = 1 - X[:, 0] + X[:, 1]
        return {"F": np.column_stack([f1, f2])}

exp = mb.experiment()
exp.mop = MyProblem()
exp.moea = mb.moeas.NSGA3()
exp.run()

mb.view.topology(exp, show_rf=False)
```

The evaluation method receives a matrix X containing the decision vectors of the candidate solutions. It returns a dictionary containing the corresponding objective matrix F. Evaluating all rows at once, using NumPy operations, avoids a separate Python call for each individual. The optional argument `n_ieq_constr` belongs to the evaluation interface for inequality constraints; this example has no constraints.

The custom problem is configured in an experiment in exactly the same way as a built-in problem. The topology plot can already reveal the trade-off between its two objectives. We explicitly disable the reference overlay because we have not yet provided the information needed to draw the expected optimum.

### Providing a reference for a custom problem

The evaluation function is sufficient to define an unconstrained problem, but it does not tell MoeaBench which solutions are optimal. Recall the distinction between evaluating an arbitrary solution and generating a reference sample (Section 4). If we know the Pareto set of our custom problem, we can supply that knowledge through `ps()`.

For the problem above, the Pareto set consists of the decision vectors with the second variable equal to zero and the first variable varying between zero and one. We can extend the problem accordingly:

```python
class MyProblemWithReference(MyProblem):
    def ps(self, n_points=100):
        x1 = np.linspace(0, 1, n_points)
        x2 = np.zeros(n_points)
        return np.column_stack([x1, x2])
```

The inherited implementation of `pf()` evaluates the decision sample returned by `ps()`. The resulting problem supports the reference-generation and calibration operations described in [Section 4](#4-reference-fronts-and-sets).

If only an objective-space reference sampler is available, a plugin can implement `pf()` directly without implementing `ps()`. Reference diagnostics are limited by the available scientific evidence and problem-specific assessment methods.

### Implementing a custom algorithm

To integrate a new optimization algorithm, inherit from `mb.moeas.BaseMoea` and implement its search entry point, `evaluation()`. Whereas a problem plugin evaluates candidate solutions, an algorithm plugin generates them, evaluates them through the problem interface, and returns the resulting population histories.

For a first plugin, consider a deliberately simple random sampling algorithm. It serves as a useful baseline for illustrating how solution generation, evaluation and recording of results fit together, without the additional complexity of an evolutionary search loop.

```python
import numpy as np
import moeabench as mb
from moeabench.core.run import Population

class RandomSearch(mb.moeas.BaseMoea):
    def evaluation(self, seed=None):
        mop = self.get_problem()
        rng = np.random.default_rng(seed)

        X = rng.uniform(mop.xl, mop.xu, (self.population, mop.N))
        F = self.evaluation_benchmark(X)["F"]

        pop = Population(F, X)
        nd = pop.non_dominated()
        dom = pop.dominated()

        return (
            [F], [X], F,
            [nd.objectives], [nd.variables],
            [dom.objectives], [dom.variables],
        )

exp = mb.experiment()
exp.mop = mb.mops.DTLZ2()
exp.moea = RandomSearch(problem=None, generations=1)
exp.run()

mb.view.topology(exp)
```

This is a one-generation random sampler, not an evolutionary optimizer. Its implementation illustrates the integration contract without requiring an evolutionary search loop. The generation count is specified explicitly because the plugin produces exactly one population. The experiment associates the algorithm with its selected problem, so the required constructor argument `problem` is initially set to `None`.

The `seed` argument receives the scheduled seed for the run. The algorithm uses the problem bounds to generate a population of candidate decision vectors and evaluates them through the benchmark interface. Inside the plugin, we construct a Population directly to separate its non-dominated and dominated solutions before returning the trajectory to the experiment. Once the run is stored, the experiment-level filters introduced in Section 3 provide the usual access to those results.

The returned tuple captures the numerical data necessary to reconstruct the search trajectory:

| Element | Meaning |
| --- | --- |
| `F_gens` | Objective matrices for each recorded generation |
| `X_gens` | Corresponding decision matrices |
| `F_final` | Final population's objective matrix |
| `F_nd_history` | Non-dominated objective matrices for each generation |
| `X_nd_history` | Corresponding non-dominated decision matrices |
| `F_dom_history` | Dominated objective matrices for each generation |
| `X_dom_history` | Corresponding dominated decision matrices |

A multi-generation algorithm follows the same interface, retaining the population history rather than only the final front. It must implement its own search logic and respect the configured execution conditions it claims to support. Constrained problems and algorithms have additional evaluation and history-reconstruction requirements.

For the complete plugin interfaces and implementation requirements, consult the [API Reference](reference.md#extensibility).

## References

For research using MoeaBench, the preferred citation for the framework is the master's thesis by [da Silva (2026)](#ref-silva2026), as specified in [CITATION.cff](../CITATION.cff).

- <a name="ref-silva2026"></a> F. F. da Silva. *An Extensible Analytical Framework for Benchmarking Multiobjective Evolutionary Algorithms*. Master's thesis, Instituto de Ciências Matemáticas e de Computação, Universidade de São Paulo, São Carlos, Brazil, 2026.
- <a name="ref-deb2002"></a> K. Deb, L. Thiele, M. Laumanns, and E. Zitzler. “[Scalable Multi-Objective Optimization Test Problems](https://doi.org/10.1109/CEC.2002.1007032).” Proceedings of the IEEE Congress on Evolutionary Computation (CEC), 2002.
- <a name="ref-debjain2014"></a> K. Deb and H. Jain. “[An Evolutionary Many-Objective Optimization Algorithm Using Reference-Point-Based Nondominated Sorting Approach, Part I: Solving Problems With Box Constraints](https://doi.org/10.1109/TEVC.2013.2281535).” *IEEE Transactions on Evolutionary Computation*, 18(4), 577–601, 2014.
- <a name="ref-fonseca2001"></a> V. Grunert da Fonseca, C. M. Fonseca, and A. O. Hall. “[Inferential Performance Assessment of Stochastic Optimisers and the Attainment Function](https://eden.dei.uc.pt/~cmfonsec/grunert-emo2001-reprint.pdf).” *Evolutionary Multi-Criterion Optimization (EMO)*, LNCS 1993, 213–225, 2001.
- <a name="ref-ishibuchi2015"></a> H. Ishibuchi, H. Masuda, Y. Tanigaki, and Y. Nojima. “[Modified Distance Calculation in Generational Distance and Inverted Generational Distance](https://doi.org/10.1007/978-3-319-15892-1_8).” *Evolutionary Multi-Criterion Optimization (EMO)*, 2015.
- <a name="ref-vargha2000"></a> A. Vargha and H. D. Delaney. “[A Critique and Improvement of the CL Common Language Effect Size Statistics of McGraw and Wong](https://doi.org/10.3102/10769986025002101).” *Journal of Educational and Behavioral Statistics*, 25(2), 101–132, 2000.
- <a name="ref-zitzler1999"></a> E. Zitzler and L. Thiele. “[Multiobjective Evolutionary Algorithms: A Comparative Case Study and the Strength Pareto Approach](https://doi.org/10.1109/4235.797969).” *IEEE Transactions on Evolutionary Computation*, 3(4), 257–271, 1999.
- <a name="ref-zitzler2001"></a> E. Zitzler, M. Laumanns, and L. Thiele. “[SPEA2: Improving the Strength Pareto Evolutionary Algorithm](https://doi.org/10.3929/ethz-a-004284029).” TIK Report 103, ETH Zurich, 2001.
