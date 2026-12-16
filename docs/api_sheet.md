<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2026 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# MoeaBench API Map

This map shows how to navigate the public API, from constructing an experiment to accessing its results, computing indicators, performing statistical analyses and visualizing them. See [userguide.md](userguide.md) for worked examples and [reference.md](reference.md) for detailed operation contracts.

The canonical usage style is:

```python
import moeabench as mb
```

---

## **Summary**
1.  **[1. Core API](#1-core-api)**
2.  **[2. Data Hierarchy and Access](#2-data-hierarchy-and-access)**
3.  **[3. Analysis Domains](#3-analysis-domains)**
4.  **[4. View Grammar](#4-view-grammar)**
5.  **[5. Reportable Results](#5-reportable-results)**
6.  **[6. Namespace Roles](#6-namespace-roles)**

---

## **1. Core API**

The **Core API** is the operational backbone of the library. It covers experiment construction, execution, persistence, export, environment inspection, and global configuration.

| Namespace | Method / Object | Role | Input | Output / Effect |
| :--- | :--- | :--- | :--- | :--- |
| `mb` | `experiment(...)` | Canonical experiment constructor | Optional `mop`, `moea`; metadata via attributes | `Experiment` object |
| `mb` | `Run` | Public trajectory type | Returned by `exp[i]` | `Run` object |
| `mb` | `defaults` | Global configuration registry | Attribute assignment | Global execution / stats / plotting defaults |
| `exp` | `run(...)` | Executes the protocol | `repeat`, `append`, `silent`, MOEA kwargs; stopping criterion via `exp.stop` | Populates runs/history |
| `exp` | `save(path, mode=...)` | Persists experiments | Path, mode | ZIP archive |
| `exp` | `load(path, mode=...)` | Restores experiments | Path, mode | Restores experiment state in place (`None`) |
| `mop` | `pf(n_points)`, `ps(n_points)` | Generate finite samples | Point budget | Objective / decision arrays (no calibration) |
| `mop` | `rf`, `rs` | Calibrated objective and decision snapshots | Explicit calibration | RF / RS views |
| `mop` | `calibrate(...)`, `calibrate_adaptive(...)` | Explicit reference calibration | Sources or quality targets | `calibrate`: success flag; adaptive: status and diagnostics |
| `mop` | `assess_rf(...)` | Read-only quality assessment | Reference or budget | Structured diagnostics |
| `mb.system` | `version(show=True)` | Version inspection | `show` flag | Version string |
| `mb.system` | `check_dependencies()` | Environment dependency audit | None | Dependency report |
| `mb.system` | `info(show=True)` | Reproducibility metadata | `show` flag | `dict` |
| `mb.system` | `output(text, markdown=None)` | Environment-aware text emission | Text / optional rendering override | Emitted text string |
| `mb.system` | `export_objectives(...)` | CSV export of objective values | Experiment, Run, Population, array | CSV file |
| `mb.system` | `export_variables(...)` | CSV export of decision variables | Experiment, Run, Population, array | CSV file |

> [!NOTE]
> The canonical experiment constructor is `mb.experiment(...)`. `mb.Experiment` is not part of the canonical public API.

---

## **2. Data Hierarchy and Access**

MoeaBench is organized around a data hierarchy. This hierarchy is not just an implementation detail: it explains the polymorphism of almost every analytical call in the library.

| Level | Object | Access Pattern | Semantic Role | Typical Return |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `Experiment` | `exp` | Global manager of all runs | Multi-run container |
| 2 | `Run` | `exp[i]`, `exp.last_run` | One stochastic trajectory | Run-level history |
| 3 | `Population` / `JoinedPopulation` | `run.pop(gen)`, `exp.pop(gen)` | Snapshot of one run / aggregate across runs at a generation | Population of solutions |
| 4 | Objective / Variable Space | `pop.objs`, `pop.vars` | Raw numerical space | `SmartArray` / `np.ndarray`-like |
| 1 -> 3 | Cloud front | `exp.front()` | Non-dominated aggregate across runs | Objective-space front |
| 1 -> 3 | Cloud set | `exp.set()` | Non-dominated variables across runs | Decision-space set |
| 1 -> 3 | Cloud filter | `exp.non_dominated()`, `exp.dominated()` | Aggregate dominance filters | `Population` |
| 2 -> 3 | Local filter | `run.non_dominated()`, `run.dominated()` | Run-local dominance filters | `Population` |
| MOP | On-demand reference samples | `exp.mop.pf(n_points)`, `exp.mop.ps(n_points)` | Finite objective / decision samples | Arrays |
| MOP | Calibrated reference | `exp.mop.rf.points`, `exp.mop.rs.points` | Reference used for comparisons, with aligned decisions when available | Arrays; RS may be unavailable |
| Experiment | Analytical sample convenience methods | `exp.pf(n_points)`, `exp.optimal()`, `exp.optimal_front()`, `exp.optimal_set()` | On-demand MOP samples; `optimal*` require decisions and filter the paired sample by nondominance | Array / `Population` / `SmartArray` |

A generated sample is not necessarily the calibrated RF or RS, and nondominance within an isolated sample does not prove global Pareto membership. See [rf.md](rf.md) for the scientific distinction.

This hierarchy underlies the library-wide "Smart Argument" behavior:

```python
import moeabench as mb

exp = mb.experiment(mop=mb.mops.DTLZ2(M=3), moea=mb.moeas.NSGA3())
exp.run()
run = exp[0]
pop = run.pop(-1)

# The same indicator accepts different levels of the data hierarchy.
mm = mb.metrics.hv(exp)
last = mb.metrics.hv(pop)
```

---

## **3. Analysis Domains**

This is the central analytical table of the API. It correlates **analysis namespaces** (`metrics`, `stats`) with their canonical result objects and the views that consume them.

| Domain | Analysis API | Canonical Result | Correlated Views |
| :--- | :--- | :--- | :--- |
| Performance | `mb.metrics.hypervolume` / `mb.metrics.hv` | `MetricMatrix` | `view.history`, `view.spread`, `view.density` |
| Performance | `mb.metrics.ordinal_hypervolume` / `mb.metrics.ohv` | `MetricMatrix` | `view.history`, `view.spread`, `view.density` |
| Performance | `mb.metrics.gd`, `mb.metrics.gdplus`, `mb.metrics.igd`, `mb.metrics.igdplus`, `mb.metrics.emd`, `mb.metrics.front_ratio` | `MetricMatrix` | `view.history`, `view.spread`, `view.density` |
| Performance Compare | `mb.stats.perf_compare(...)` | `PerfCompareResult` | `view.spread`, `view.density` |
| Performance Compare | `mb.stats.perf_shift`, `mb.stats.perf_match`, `mb.stats.perf_win` | `PerfCompareResult` | `view.spread`, `view.density` |
| Topography Compare | `mb.stats.topo_compare(...)` | `DistMatchResult` | `view.density` |
| Topography Compare | `mb.stats.topo_match`, `mb.stats.topo_shift`, `mb.stats.topo_tail` | `DistMatchResult` | `view.density` |
| Attainment | `mb.stats.attainment(...)` | `AttainmentSurface` | `view.bands`, `view.topology` |
| Attainment Gap | `mb.stats.attainment_gap(...)` | `AttainmentDiff` | `view.gap` |
| Stratification | `mb.stats.ranks(...)` | `RankCompareResult` | `view.ranks` |
| Stratification | `mb.stats.strata(...)` | `StrataCompareResult` | `view.strata` |
| Stratification | `mb.stats.tiers(...)` | `TierResult` | `view.tiers` |

Ordinal Hypervolume uses `scale="raw"` by default and accepts the keyword-only
`scale="rel"` for division by the best individual final raw OHV in the shared
reference context. `scale="abs"` is unsupported for ordinal HV. Conventional HV supports `scale="abs"` with a calibrated MOP-owned RF. The exact continuous denominator is used only for certified built-in geometry with analytical RF provenance and matching axis bounds; otherwise the finite RF denominator is used. See the [API reference](reference.md) and [scientific foundations](rf.md). The `ref` argument defines the normalization context, not a replacement for the calibrated denominator.

This table defines the canonical workflow pattern:

```python
# Continuing the executed experiment above:
res = mb.stats.strata(exp, metric=mb.metrics.hv)
res.report()
mb.view.strata(res)
```

The same pattern applies across domains:

- compute in `metrics` or `stats`
- inspect the rich result
- visualize through `mb.view`

---

## **4. View Grammar**

The `view` namespace is organized by **chart type**, not by the semantics of the analytical phenomenon.

| View | Visual Form | Typical Inputs | Produces | Domain Notes |
| :--- | :--- | :--- | :--- | :--- |
| `mb.view.history(...)` | Evolution over generations | `MetricMatrix`, experiments and other supported inputs | Trajectory figure | Domain-dispatched |
| `mb.view.spread(...)` | Boxplot / comparative spread | `PerfCompareResult`, `MetricMatrix`, experiment-like inputs | Comparative distribution figure | Performance-oriented |
| `mb.view.density(...)` | KDE / histogram / density morphology | Performance or topology inputs/results | Density figure | Domain-dispatched |
| `mb.view.topology(...)` | Scatter / spatial geometry | `Population`, `Experiment`, `Run`, `AttainmentSurface` | Spatial figure | Objective-space geometry |
| `mb.view.bands(...)` | Attainment corridor | `AttainmentSurface` or experiment-like inputs | Corridor / EAF band figure | Reliability view |
| `mb.view.gap(...)` | Surface difference | `AttainmentDiff` or two experiment-like inputs | Gap figure | Comparative coverage |
| `mb.view.ranks(...)` | Rank occupancy bars | `RankCompareResult` or compatible structure | Rank frequency figure | Layer occupancy |
| `mb.view.strata(...)` | Rank-wise quality distribution | `StrataCompareResult` | Hierarchical boxplot figure | Layer-quality relationship |
| `mb.view.tiers(...)` | Comparative tier duel | `TierResult` | Duel / proportion figure | Joint competition |

Two principles govern the `view` namespace:

1.  **Views visualize**. They do not define independent scientific semantics.
2.  **Views accept rich results directly** whenever a canonical result object already exists.

---

## **5. Reportable Results**

MoeaBench is not organized around raw arrays alone. Its public API is strongly centered on **rich result objects** that implement `.report()`.

| Result Type | Produced By | Meaning | Supports `.report()` | Typical View |
| :--- | :--- | :--- | :--- | :--- |
| `MetricMatrix` | `mb.metrics.*` | Metric trajectories over runs and generations | Yes | `history`, `spread`, `density` |
| `PerfCompareResult` | `mb.stats.perf_compare(...)` and semantic aliases | Statistical comparison of performance metrics | Yes | `spread`, `density` |
| `DistMatchResult` | `mb.stats.topo_compare(...)` and semantic aliases | Topological distribution comparison | Yes | `density` |
| `AttainmentSurface` | `mb.stats.attainment(...)` | EAF-style attainment surface | Limited structural reporting | `bands`, `topology` |
| `AttainmentDiff` | `mb.stats.attainment_gap(...)` | Gap between two attainment surfaces | Yes | `gap` |
| `RankCompareResult` | `mb.stats.ranks(...)` | Rank occupancy structure | Yes | `ranks` |
| `StrataCompareResult` | `mb.stats.strata(...)` | Rank-wise quality distribution | Yes | `strata` |
| `TierResult` | `mb.stats.tiers(...)` | Shared-rank duel between methods | Yes | `tiers` |

This result-oriented design is one of the main architectural signatures of MoeaBench.

---

## **6. Namespace Roles**

The public API is intentionally segmented by namespace role.

| Namespace | Responsibility | Canonical or Support | Examples |
| :--- | :--- | :--- | :--- |
| `mb` | Top-level facade | Canonical | `mb.experiment`, `mb.metrics`, `mb.stats`, `mb.view` |
| `mb.metrics` | Scalar metric computation | Canonical | `hv`, `igd`, `emd`, `front_ratio` |
| `mb.stats` | Statistical comparison and structural analysis | Canonical | `perf_compare`, `attainment`, `strata`, `tiers` |
| `mb.system` | Runtime environment, export, and reproducibility helpers | Canonical support | `info`, `version`, `export_objectives` |
| `mb.mops` | Native benchmarks and custom problem interfaces | Scientific model | `DTLZ2`, `DPF1`, custom MOP base classes |
| `mb.moeas` | Native solvers and custom algorithm interfaces | Optimization engine | `NSGA3`, `MOEAD`, custom MOEA base classes |
| `mb.defaults` | Global configuration | Canonical support | `population`, `generations`, `alpha`, `backend` |

In architectural terms:

- `metrics` and `stats` name **what is being analyzed**
- `view` names **how it is visualized**
- `system` names **operational support**
- `mops` and `moeas` provide the scientific content that the rest of the API operates on

---

## **See Also**

- **[userguide.md](userguide.md)**: tutorial and didactic walkthrough
- **[reference.md](reference.md)**: exhaustive contracts, arguments, and returns
- **[mops.md](mops.md)**: benchmark families and experimental properties
- **[rf.md](rf.md)**: scientific foundations and quality of reference fronts and sets
