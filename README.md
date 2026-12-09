<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# MoeaBench - Multi-objective Evolutionary Algorithm Benchmark

[![REUSE status](https://api.reuse.software/badge/github.com/monacofj/moeabench)](https://api.reuse.software/info/github.com/monacofj/moeabench)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

> Copyright (c) 2025 Monaco F. J. <monaco@usp.br>  
> Copyright (c) 2025 Silva F. F. <fernandoferreira.silva42@usp.br>  
>
>This project is distributed under the GNU General Public License v3.0 or later. See the file COPYING for more information. Some third-party components or specific files may be licensed under different terms. Please consult the SPDX identifiers in each file's header and the LICENSES/ directory for precise details.


**MoeaBench is an extensible analytical framework for Multiobjective Optimization Evolutionary Algorithm research.**

## Introduction

Comparative studies of multi-objective evolutionary algorithms (MOEAs) rely on stochastic experiments whose evaluation reliability depends on methodological and computational choices extending beyond the algorithms themselves. These include random seed management, reference fronts and points, normalization scales, performance indicators, statistical procedures, and computing environments.

When implemented through separate, experiment-specific scripts, these procedures introduce opportunities for programming errors, inconsistent conventions, and undocumented assumptions, hindering reproducibility and independent reanalysis.

MoeaBench is an **extensible analytical toolkit** for multi-objective evolutionary optimization research that provides an experiment-centric abstraction layer over established benchmarking engines, orchestrating their use within a unified experimental workflow. Through intuitive high-level operations, it makes sophisticated quantitative analyses and visualizations readily accessible without requiring researchers to manually implement the underlying procedures, allowing them to concentrate on experimental design and the interpretation of results.

MoeaBench complements raw performance metrics with descriptive and interpretative summaries that facilitate the understanding of experimental results. It also supports scientific reproducibility by preserving artifact provenance and addressing numerical variations that may arise across different execution environments.

Alongside classical benchmarks and performance indicators, MoeaBench provides original analytical methods for characterizing population structure, as well as explicit plugin contracts that allow researchers to incorporate their own problems and algorithms without modifying the framework.

## Key Features

* **Built on Established Scientific Libraries** — Builds on established scientific Python libraries and optimization engines, including **pymoo**, **DEAP**, **moocore**, **NumPy**, **SciPy**, **pandas**, **Plotly**, and **Matplotlib**.

* **Built-in Benchmark Problems and Algorithms** — Includes native implementations of the **DTLZ** and **DPF** benchmark families, together with ready-to-use implementations of established MOEAs (e.g., **NSGA-III**, **MOEA/D**, and **SPEA2**).

* **Extensible Plugin Architecture** — Extends the same execution and analysis workflow to user-defined MOPs and MOEAs through explicit contracts, without modifying the core library (e.g., an objective-only MOP can provide its own `evaluation()` and `pf()` implementations without implementing `ps()`).

* **No Hard-Coded Dimensionality Limits** — Imposes no framework-level fixed caps on the number of objectives (M) or decision variables (N); practical feasibility depends on the selected problem, algorithm, and computational resources (e.g., many-objective DTLZ experiments with M=10).

* **Classical Performance Indicators** — Implements established indicators for assessing convergence and approximation quality (e.g., Hypervolume (HV), GD, GD+, IGD, and IGD+).

* **Scalable Computation for High-Dimensional Problems** — Uses vectorized computations and specialized exact or reproducible Monte Carlo backends to keep computationally costly indicators tractable as objective dimensionality grows (e.g., Monte Carlo Hypervolume estimation for many-objective problems).

* **Consistent Analytical API** — Treats the experiment as the central object, carrying its problem, algorithm, configuration, runs, seeds, and provenance throughout execution and analysis, while allowing analytical functions to operate directly on experiments, individual runs, populations, or result objects (e.g., `mb.metrics.hv(exp)`, `mb.metrics.hv(exp[0])`, and `mb.metrics.hv(exp[0].pop())`).

* **Descriptive Textual Reports and Interpretation Guide** — Produces human-readable reports for experiments and analytical results, combining numerical summaries with configuration, provenance, and diagnostic context to guide interpretation (e.g., `exp.report()`, `metric_matrix.report()`, and `stats_result.report()`).

* **Independent Replications for Statistical Confidence** — Supports independent repeated runs and summarizes mean performance and dispersion, with hypothesis tests, effect sizes, and distribution-based comparisons for assessing variability and robustness (e.g., comparing run-wise Hypervolume distributions with Mann–Whitney U and Vargha–Delaney A12).

* **Reproducibility of Stochastic Experiments** — Tracks run seeds and deterministically derives independent seeds for registered stochastic components, avoiding unintended coupling between random streams (e.g., NSGA-III reference-direction generation receives a separately derived component seed recorded in run metadata).

* **Reference Front and Set Generation, Calibration, and Assessment** — Generates, calibrates, and assesses finite Reference Fronts (RFs)—typically dense objective-space samples of the mathematical Pareto Front (PF)—and aligned Reference Sets (RSs) when decision-space witnesses are available, with diagnostics for membership, feasibility, coverage, density, and regularity; reference quality affects indicator values and cross-study comparability (e.g., GD and IGD are measured against the selected RF, while absolute HV uses a calibrated reference basis).

* **Population Structure and Dominance Analysis** — Examines population structure beyond the first Pareto front through non-dominated sorting, exposing rank distributions and selection-pressure patterns (e.g., stratifying a population into successive non-dominated ranks).

* **Interactive and Multidimensional Scientific Visualization** — Combines interactive objective-space plots with temporal, distributional, and structural views to inspect solution geometry and search dynamics (e.g., interactive 3D Pareto fronts, per-generation Hypervolume histories, and rank/strata visualizations).

* **Numerical and Performance Consistency Across Execution Environments** — Checks runtime identity and selected numerical behavior against qualified references, records experiment-specific environment provenance, and supports versioned performance comparisons against frozen baselines; conclusions remain limited to the tested profiles and cases (e.g., checking numerical signatures and seed-wise solver performance against preserved references).

* **Original Performance Metrics and Distribution-Based Analysis** — Extends classical assessment with original metrics and complementary distribution-based methods for comparing stochastic performance and solution distributions (e.g., the original Ordinal Hypervolume (OHV), Empirical Attainment Functions (EAF), and Earth Mover's Distance (EMD)).

* **Experiment Persistence and Portability** — Saves and restores experiment configuration, run results, population histories, calibrated RF/RS references, and scientific metadata in portable archives, with selective restoration options (e.g., `exp.save()` and `exp.load()` using ZIP archives).

* **Open-Science Metadata and Licensing** — Records experiment authorship, year, and SPDX license metadata and carries them into saved artifacts, with `Public domain` and `CC0-1.0` as explicit defaults that researchers can override (e.g., assigning `exp.author` and `exp.license` before saving).

## Installation

MoeaBench requires Python 3.12 or later. Until its publication on PyPI, install the latest version directly from the GitHub repository:

```bash
python -m pip install "git+https://github.com/monacofj/moeabench.git
```

This command installs MoeaBench and its dependencies directly from the repository. Git must be available on the system.

For reproducible research, a specific commit can be selected instead of the latest version on `main`.

## Quick Start

A minimalist MoeaBench "Hello World" program.

```python
import moeabench as mb        # Import MoeaBench.

exp = mb.experiment()         # Create an experiment.

exp.mop = mb.mops.DTLZ2()     # Select the benchmark (MOP).
exp.moea = mb.moeas.NSGA3()   # Select the algorigmh (MOEA).

exp.run()                     # Run the experiment.

mb.view.topology(exp)         # Visualize the obtained Pareto front (non dominated objectives).
mb.view.history(exp)          # Visualize the (hypervolume) convergence along the evolution.
```
Each of the methods in this example uses the default settings (population size, number of generations, random seed, hypervolume etc.).
You can change these parameters as illustrated in [User Guide](docs/userguide.md) and [API Reference](docs/reference.md).

## Documentation

The documentation is organized by task. For a complete catalog of guides, scientific reports, and architectural decisions, see the **[Documentation Index](docs/index.md)**.

### Getting started

* **[User Guide](docs/userguide.md)** — installation, first experiments, experiment configuration, repeated runs, analysis, and visualization.
* **[Examples](examples/)** — runnable Python scripts and notebooks, from basic usage to more advanced workflows.

### Problems, references, and scientific reliability

* **[Benchmark Problems (MOPs)](docs/mops.md)** — built-in DTLZ and DPF problems, their implementations, and the contract for user-defined problems.
* **[Reference Fronts and Sets](docs/rf.md)** — mathematical foundations, RF/RS generation and calibration, quality assessment, and limitations of finite references.
* **[Scientific Reproducibility](docs/reproducibility.md)** — random-number streams, seeds, provenance, environment metadata, and the limits of reproducibility guarantees.
* **[Environment Verification](docs/environment-verification.md)** — checking runtime identity, selected numerical behavior, and the provenance of executed or restored experiments.

### API

* **[API Map](docs/api_sheet.md)** — a concise guide to the canonical API, data hierarchy, analysis domains, visualization, and reportable results.
* **[API Reference](docs/reference.md)** — detailed public interfaces, classes, methods, parameters, return values, and programming contracts.

### Development and verification

* **[Design Constitution](docs/design.md)** — normative architectural principles, public API rules, data model, and extension constraints.
* **[Testing and Verification](docs/test.md)** — test scopes, commands, numerical and performance stability, and scientific certification workflows.
* **[Performance Stability and Baselines](docs/performance-stability.md)** — historical performance references and the protocol for evaluating performance changes.
* **[Architecture Decision Records](docs/adr/README.md)** — the rationale, status, and supersession history of architectural decisions.
* **[Contributing](docs/CONTRIBUTING.md)** — contribution workflow, coding conventions, and verification requirements.

## Research and Citation

If you use MoeaBench in your research, please cite the framework using the metadata in **[CITATION.cff](CITATION.cff)**.

## Contributing

MoeaBench authors welcome community contributions. For bug reports, suggestions, and contribution guidelines, see **[CONTRIBUTING.md](docs/CONTRIBUTING.md)**.

## Contact

For author contact information, see **[AUTHORS.md](AUTHORS.md)**.

## References

* **[DTLZ]** K. Deb, L. Thiele, M. Laumanns, and E. Zitzler. "[Scalable multi-objective optimization test problems](https://doi.org/10.1109/CEC.2002.1007032)." *Proceedings of the IEEE Congress on Evolutionary Computation (CEC)*, 2002.
* **[DPF]** L. Zhen, M. Li, R. Cheng, D. Peng, and X. Yao. "[Multiobjective test problems with degenerate Pareto fronts](https://doi.org/10.48550/arXiv.1806.02706)." *IEEE Transactions on Evolutionary Computation*, 22(5), 2018.
