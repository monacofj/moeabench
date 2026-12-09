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
>This project is distributed under the GNU General Public License v3.0 or later. See the file COPYING for more information. Some third-party components or specific files may be licensed under different terms. Please, consult the SPDX identifiers in each file's header and the LICENSES/ directory for precise details. 


## Introduction

> **Version 1.0.0 release candidate** (qualification pending; not a tagged release)

MoeaBench is an **extensible analytical toolkit** for Multi-objective Evolutionary Optimization research that adds a layer of data interpretation and visualization over standard benchmark engines. The framework establishes an intuitive abstraction layer for configuring and executing sophisticated quantitative analysis, transparently handling normalization, numerical reproducibility, and statistical validation. By transforming raw performance metrics into descriptive, narrative-driven results, it facilitates rigorous algorithmic auditing and promotes systematic, reproducible experimental comparisons.

To support this workflow, the package offers high-level facilities for programmatically establishing benchmark protocols and extracting standardized metrics. These features are augmented by advanced graphical capabilities that produce convergence time-series and interactive 3D Pareto front visualizations, bridging the gap between raw numerical data and actionable scientific insight.

## Key Features

*   **Built-in Benchmark Suite**: Provides native **DTLZ** and **DPF** benchmark implementations, together with documented analytical-reference sampling and scientific audits. For original **DTLZ5/DTLZ6 with M >= 4**, the current reference generators include positive-radius Pareto regions: exact-real constructive geometry for M=4 and a provisionally qualified sufficient-condition construction for M>4 (see [PR #212](https://github.com/monacofj/moeabench/pull/212) and the [release acceptance matrix](docs/release-100-acceptance-matrix.md)). Finite samples do not establish complete component coverage or uniformity; the original `evaluation()` equations are unchanged.
*   **Built-in Algorithms**: Provides built-in implementations of well-known, literature-referenced MOEAs (e.g., **NSGA-III**, **MOEA/D**, **SPEA2**).
*   **Plugin Architecture**: Seamlessly plug in your own algorithms (MOEAs) and problems (MOPs) without modifying the core library. Your custom code is the guest, MoeaBench is the host.
*   **Many-Objective Readiness**: Full support for Many-Objective Optimization (MaOO) with no artificial limits on the number of objectives ($M$) or variables ($N$).
*   **Performance & Scalability**: Built-in specialized evaluators that automatically switch between exact metrics and efficient approximations (e.g., Monte Carlo) to ensure computability of costly calculations as complexity increases.
*   **Rigor & Reproducibility**: Transparent handling of numerical verification and statistical validation to ensure robust and reproducible results.
*   **Replication & Statistical Confidence**: Natively aggregates repeated runs and supports formal comparison through hypothesis tests, effect sizes, and distribution-aware analysis.
*   **Interpretative Summaries**: Automatically generates interpretative summaries that complement numerical metrics with narrative insights.
*   **Smart Arguments**: Core functions accept experiments, runs, populations, and compatible result objects directly, handling data extraction and generation slicing for you.
*   **Cloud-Centric Aggregation**: Multi-run experiments are treated as unified analytical clouds, enabling collective structural and temporal analysis without manual merging.
*   **Open-Science Metadata**: Experiments carry authorship, licensing, and reproducibility metadata, with **CC0-1.0** fallback when author metadata is unspecified.
*   **Zero-Config Reporting**: Reporting interfaces use metadata introspection to surface context automatically with minimal user setup.
*   **Rich Visualizations**: Produces rich spatial (3D fronts), temporal (convergence performance), and stratification (ranking) visualizations.
*   **Persistence & Portability**: Native `save()` and `load()` support preserves full experiment state and scientific metadata in portable archives.
*   **Comparability & Normalization**: Performance indicators can be evaluated in raw or normalized form against contextual references and analytical ideals.

## Quick Start

For this unreleased candidate, install a qualified local wheel or sdist with `python -m pip install <artifact>`. Python 3.12 or later is required. A public package installation command will be confirmed at publication.

```python
import moeabench as mb                         # Canonical import

exp = mb.experiment()                           # Create an instance of an experiment

exp.mop  = mb.mops.DTLZ2()                      # Select which MOP to run
exp.moea = mb.moeas.NSGA3()                     # Select which MOEA to run

exp.run()                                       # Run the optimization process

mb.view.topology(exp)                          # Plot the 3D pareto front
mb.view.history(exp)                           # Plot Hypervolume convergence
```

## Documentation

*   **[Documentation Index](docs/index.md)**: A navigable catalog of guides, API references, scientific documentation, ADRs, and research reports.
*   **[Reference fronts and sets](docs/rf.md)**: Mathematical foundations, MOP-specific Pareto reference generation, numerical fidelity, and validated DPF3/DPF5 findings.

*   **[User Guide](docs/userguide.md)**: A comprehensive "How-to" guide covering installation, basic usage, advanced configuration, and custom extensions.
*   **[API Reference](docs/reference.md)**: Exhaustive technical specification of the Data Model, Classes, and Functions.
*   **[API Sheet](docs/api_sheet.md)**: A concise thematic map of the canonical API and common workflows.
*   **[Examples Directory](examples/)**: Access all `.py` and `.ipynb` files. `example_01.py` to `example_10.py` cover the essential analytical and diagnostic journey.

## Research & Citation

If you use MoeaBench in your research, please cite the framework using the following metadata:

*   **[Citation File (CITATION.cff)](CITATION.cff)**: Modern machine-readable citation format.


## Contributing

MoeaBench authors warmly welcome community contributions to the project. If you find any bugs or have suggestions for new features, please refer to the **[CONTRIBUTING.md](docs/CONTRIBUTING.md)** file for more information.


## Contact

For contacting the authors, see file **[AUTHORS.md](AUTHORS.md)**.

## References

*   **[DTLZ]** K. Deb, L. Thiele, M. Laumanns, and E. Zitzler. "[Scalable multi-objective optimization test problems](https://doi.org/10.1109/CEC.2002.1007032)." *Proc. IEEE Congress on Evolutionary Computation (CEC)*, 2002.
*   **[DPF]** L. Zhen, M. Li, R. Cheng, D. Peng, and X. Yao. "[Multiobjective test problems with degenerate Pareto fronts](https://doi.org/10.48550/arXiv.1806.02706)." *IEEE Transactions on Evolutionary Computation*, vol. 22, no. 5, 2018.
