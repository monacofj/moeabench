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


## Contents

1. [Getting Started](#1-getting-started)
2. [Configuring Experiments](#2-configuring-experiments)
3. [Experimental Data Model](#3-experimental-data-model)
4. [Reference Fronts and Sets](#4-reference-fronts-and-sets)
5. [Scientific Analysis](#5-scientific-analysis)
6. [Experiment Persistence and Data Export](#6-experiment-persistence-and-data-export)
7. [Reproducible Experimentation](#7-reproducible-experimentation)
8. [Extensibility](#8-extensibility)

## 1. Getting Started

### Hello MoeaBench!

An experiment in MoeaBench brings together a multi-objective problem (MOP), an optimization algorithm (MOEA), and the data generated by executing the algorithm. Let us start by solving the DTLZ2 benchmark with NSGA-III:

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

The first visualization, produced by `mb.view.topology(exp)`, shows the final non-dominated solutions in objective space. For DTLZ2 with three objectives, the solutions can be visualized in three dimensions. MoeaBench can also display a finite reference sample of the mathematical Pareto front, allowing us to visually assess how closely the solutions approach it and how they are distributed. We will discuss reference fronts in [Section 4](#4-reference-fronts-and-sets).

![Objective-space visualization](images/hello_space.png)

The second visualization, produced by `mb.view.history(exp)`, shows how the quality of the solutions evolves over the generations. By default, it uses Hypervolume (HV), an indicator that measures the volume dominated by the solutions relative to a reference point. An increasing HV indicates an improvement according to this indicator under a fixed reference geometry. The interpretation of Hypervolume and other indicators is discussed in [Section 5](#5-scientific-analysis).

![Hypervolume history](images/hello_time.png)

### Inspecting the experiment

Besides visualizing results, we can inspect the experiment through its textual report:

```python
exp.report()
```

The report describes the experiment's configuration, execution status, and metadata. It provides a convenient way to check the conditions under which the results were obtained.

Throughout this guide, we will use the experiment object to access results, perform quantitative analyses, and visualize the outcomes of more elaborate experimental protocols.

## 2. Configuring Experiments

The configuration of an experiment defines the problem to be solved, the algorithm to be evaluated, and the conditions under which it will be executed. MoeaBench provides defaults for common configurations, so we need only specify the parameters relevant to our experimental protocol.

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

Population size and the number of generations are common algorithm parameters. When comparing algorithms, remember that the same number of generations does not necessarily correspond to the same number of objective function evaluations.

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

A base seed allows us to identify and repeat a sequence of stochastic executions. The algorithm's seed can be configured explicitly:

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

The number of generations establishes the usual stopping condition. We can also define a function that the algorithm evaluates during execution to decide whether the search should terminate.

For example, suppose we want to stop as soon as a solution achieves a value below 0.01 for the first objective of DTLZ2. With a pymoo-backed algorithm such as NSGA-III, we can write:

```python
def stop(solver):
    F = solver.pop.get("F")
    return F[:, 0].min() < 0.01

exp.stop = stop
exp.run()
```

The function receives the active solver and returns a boolean indicating whether the stopping condition has been reached. Here, `F` is the current matrix of objective values, and `F[:, 0]` selects its first column. The search can therefore terminate when the specified target is reached. This is an example of a user-defined target, not a criterion for convergence of the entire Pareto front.

To restore the standard stopping condition, assign `exp.stop = None`. For engine-specific solver properties and per-execution overrides, see the [API Reference](reference.md#solver-state).

### Default configuration

When several experiments should use the same standard settings, we can establish common defaults through `mb.defaults` rather than repeating parameters in each constructor.

For example, setting the default population size before constructing an algorithm:

```python
mb.defaults.population = 200
exp.moea = mb.moeas.NSGA3()
```

Explicit constructor arguments override the corresponding defaults. The same configuration mechanism also provides defaults for statistical analysis and visualization. See the [API Reference](reference.md#defaults) for the complete list.

## 3. Experimental Data Model

An evolutionary optimization experiment produces much more than a final approximation of the Pareto front. Every execution generates a sequence of populations, each containing the solutions found at a particular stage of the search. When we repeat an experiment, we obtain several such trajectories.

### Data architecture and access patterns

MoeaBench organizes experimental data into four levels of abstraction, from the experiment as a whole to the numerical representation of individual solutions:

```text
Level:   Experiment  -->  Run         -->  Population  -->  Data Space
Access:  exp              exp[0]           .pop()           .objectives / .variables
Role:    Study            Trajectory       Snapshot         Numerical matrices
```

| Level | Object | What it represents |
| --- | --- | --- |
| Experiment | `exp` | Experimental configuration and collection of runs |
| Run | `exp[0]` | One execution of the algorithm and its search history |
| Population | `exp[0].pop()` | Solutions at a recorded generation |
| Data space | `exp[0].pop().objectives` | Objective values or, through `.variables`, decision variables |

The experiment also provides direct access to aggregated data from its runs. This allows us to work with the whole experiment without navigating through every individual run and population.

### Data access convenience methods

The following shortcuts illustrate how the same data can be accessed at different levels. The structural access column shows the corresponding underlying numerical data or object.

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

The last two methods require a problem that supplies decision-space reference samples through `ps()`. They generate finite samples rather than the mathematical Pareto front or set, and do not necessarily return a calibrated reference. See [Section 4](#4-reference-fronts-and-sets).

The aliases `.objs` and `.vars` can be used in place of `.objectives` and `.variables`, respectively, on population objects.

Let us now examine how these access patterns work in practice.

### Experiments and runs

Suppose that we have executed an experiment several times. We can access each execution individually using ordinary Python indexing:

```python
run = exp[0]
```

This selects the first run. We can also iterate over the runs in an experiment or access the most recently stored run through `exp.last_run`. Each run retains the history of its own search process.

### Accessing populations

To inspect the final population of a run, we use:

```python
pop = run.pop()
```

To inspect its first recorded population instead:

```python
pop = run.pop(0)
```

The argument selects a generation by its zero-based index in the recorded history. Omitting it selects the final population.

A population can also be retrieved directly from an experiment:

```python
pop = exp.pop()
```

For a repeated experiment, this operation combines the final populations of all stored runs into one population. This is useful when we want to examine the solutions obtained throughout the experiment collectively. However, pooling solutions and analyzing the statistical variability between runs are different operations. We retain the experiment or its individual runs when we need to preserve the distinction between executions.

### Objective and decision spaces

Each solution consists of a vector of decision variables and its corresponding vector of objective values. A population provides access to both:

```python
F = pop.objectives
X = pop.variables
```

If the population contains P solutions for a problem with M objectives and N decision variables, F is a P-by-M matrix and X is a P-by-N matrix. Their rows are aligned: row i of X represents the solution whose objective values appear in row i of F.

These matrices can be manipulated like NumPy arrays. MoeaBench also preserves contextual metadata in the arrays returned by these properties.

For example, to obtain the decision vector of the first solution:

```python
X[0]
```

Alternatively, `pop[0]` retrieves that solution as a one-row Population, preserving its objective values, variables and any constraints together.

### Filtering solutions

A final population may contain both non-dominated and dominated solutions. To obtain only the non-dominated solutions, we use:

```python
nd = pop.non_dominated()
```

The result is another Population. We can access its objectives and variables through the same interface:

```python
F = nd.objectives
X = nd.variables
```

MoeaBench also provides shortcuts when we need only the objectives or decision variables of the non-dominated solutions:

```python
F = run.front()
X = run.set()
```

Here, `front()` and `set()` return the objective-space and decision-space approximations obtained by the run, respectively. Neither is necessarily the mathematical Pareto front or Pareto set.

The same methods can be applied at the experiment level:

```python
F = exp.front()
X = exp.set()
```

In this case, non-dominance is determined over the combined population of the runs. A solution that is non-dominated within one run may be dominated by a solution from another. To obtain the individual fronts instead, use `exp.all_fronts()`.

For constrained problems, feasibility must also be considered. The population interface provides `feasible()` and `infeasible()` filters, while `non_dominated()` and `dominated()` classify feasible solutions according to Pareto dominance. These filters can be used independently.

### Working with the data model

The data model makes the same experiment accessible from complementary perspectives. For instance, we can inspect the final non-dominated approximation of the whole experiment, the approximation of a single run, or a population from an intermediate generation.

Many analytical functions accept these objects directly. Rather than extracting the objective matrix manually, we can pass the object that represents the data we want to analyze:

```python
mb.view.topology(exp)
mb.view.topology(run)
```

The first call provides the experiment-level perspective, whereas the second considers only the selected run.

This convention extends beyond visualization. Metrics and statistical analyses also accept appropriate experimental objects, allowing MoeaBench to extract the required data while retaining the relevant context. We will use these operations throughout [Section 5](#5-scientific-analysis).

For further access patterns, population filters and object interfaces, see the [API Reference](reference.md#smartarray-and-population).

## 4. Reference Fronts and Sets

When evaluating a multi-objective optimization algorithm, we often want to know how closely its solutions approximate the Pareto front and how well they cover it. To answer such questions numerically, we need a reference against which the results can be assessed.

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

These calls generate samples on demand. They do not establish a calibrated RF or RS, and separate calls do not guarantee row-by-row correspondence between the returned arrays. Some problems, including custom MOPs, can provide an objective-space sample without providing decision-space witnesses.

### Calibrating a reference

For a comparative study, we generally want to use an explicitly selected reference rather than generate independent samples for each analysis. MoeaBench allows us to establish and retain that reference in the problem object through calibration:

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

Recall the objective-space visualization from the first example:

```python
mb.view.topology(exp)
```

For the original three-objective DTLZ2 experiment, MoeaBench can infer an on-demand reference sample from the problem. To explicitly use a calibrated RF instead, we can write:

```python
exp.mop.calibrate()
mb.view.topology(exp, rf=exp.mop.rf.points)
```

Here, specifying the reference ensures that the visualization uses precisely the objective-space points selected during calibration.

References also play a role in the quantitative assessment of convergence and approximation quality. The following section explains how references are used by performance indicators and how to maintain consistent comparisons between experiments.

## 5. Scientific Analysis

## 6. Experiment Persistence and Data Export

## 7. Reproducible Experimentation

## 8. Extensibility
