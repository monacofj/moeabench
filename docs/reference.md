<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# MoeaBench API Reference Guide

This document describes the public MoeaBench API: accepted arguments, return values and behavioral contracts. See [api_sheet.md](api_sheet.md) for the organization of the API, [userguide.md](userguide.md) for worked examples, and [rf.md](rf.md) for the mathematical foundations and limitations of reference data.

## **Summary**
1.  **[Nomenclature & Abbreviations](#nomenclature)**
2.  **[1. Data Model](#data-model)**
3.  **[2. Architectural Patterns](#architectural-patterns)**
4.  **[3. Visualization Perspectives](#view)**
5.  **[4. MOPs](#mops)**
6.  **[5. Algorithms](#moeas)**
7.  **[6. Metrics](#metrics)**
8.  **[7. Statistics](#stats)**
9.  **[8. Reporting](#reportable)**
10. **[9. System Utilities](#system)**
11. **[10. Persistence & Data Format](#persistence)**
12. **[11. Extensibility](#extensibility)**
13. **[12. References](#references)**
14. **[13. API Status](#13-api-status)**

---

<a name="nomenclature"></a>
## **Nomenclature & Abbreviations**

| Abbreviation | Full Term | Description |
| :--- | :--- | :--- |
| **MOP** | Multi-objective Optimization Problem | The benchmark or real-world problem being solved. |
| **MOEA** | Multi-objective Evolutionary Algorithm | The solver or stochastic search engine. |
| **GT** | Ground Truth | Mathematical truth about the problem. |
| **RF** | Reference Front | Finite objective-space reference. |
| **RS** | Reference Set | Finite decision-space reference, aligned with RF when available. |
| **PF** | Pareto Front | The image of the globally Pareto-optimal feasible decisions in objective space. |
| **PS** | Pareto Set | The mathematical set of globally Pareto-optimal feasible decisions. |
| **H** | Hypervolume | The volume of the objective space dominated by a solution set. |
| **H_raw** | Raw Hypervolume | Dominated volume in the selected self-derived or external-reference normalization context. |
| **H_rel** | Relative Hypervolume | Normalized by the best final HV in the selected reference context: the best evaluated run under self-reference, or the best individual final reference front under explicit `ref`. Values are not clipped and may exceed `1.0` with an external reference. (Pre-v0.11.2: `H_ratio`). |
| **H_abs** | Absolute Hypervolume | Requires MOP-owned calibrated RF; uses a proven continuous-front denominator only in certified original MOP geometry, otherwise finite sampled RF HV. Optional `ref` sets the normalization geometry, not RF ownership. |
| **OHV** | Ordinal Hypervolume | Hypervolume computed in an ordinal objective space whose consecutive distinct reference levels are separated by one unit. |
| **IGD** | Inverted Generational Distance | Mean distance from the finite RF to the approximation. |
| **GD** | Generational Distance | Mean distance from the approximation to the finite RF. |
| **ND-Ratio** | Front Ratio | Proportion of non-dominated individuals (0.0 to 1.0). See `front_ratio`. |
| **EMD** | Earth Mover's Distance | The metric API averages one-dimensional Wasserstein distances over objective marginals. |
| **EAF** | Empirical Attainment Function | Statistical description of the outcomes of stochastic solvers. |


<a name="data-model"></a>
## **1. Data Model**

MoeaBench uses a hierarchical data model: `experiment` $\to$ `Run` $\to$ `Population` $\to$ `SmartArray`. All components are designed to be intuitive and chainable.

### **1.1. Experiment (`mb.experiment`)**
The top-level container for multi-objective optimization research.

**Constructor:** `mb.experiment(mop=None, moea=None)`. Configure both components before running; they can be assigned after construction. Metadata is set through properties, not constructor keyword arguments.

**Properties:**
*   `mop` (*Any*): The problem instance.
*   `moea` (*Any*): The algorithm instance.
*   `stop` (*callable*, optional): Global custom stop criteria function.
*   `repeat` (*int*): Default number of repetitions (default: 1).
*   `runs` (*List[Run]*): Access to all execution results.
*   `seed` (*List[int]*): Seeds scheduled and recorded for the stored runs, in execution order. It is empty before execution.
*   `author` (*str*): Scientific authorship metadata. Defaults to `"Public domain"`.
*   `license` (*str*): SPDX license identifier. Defaults to `"CC0-1.0"`.

The author and license defaults are real properties of a newly created experiment, not report-time substitutions. Assigning `exp.author` or `exp.license` replaces them, and the stored values are carried through reporting and persistence.

The algorithm's `exp.moea.seed` is the configured base seed, which is not incremented by the run scheduler. For run index `i`, `exp[i].seed` records the run seed, and `exp.seed` provides the complete sequence. Built-in wrappers, including DEAP NSGA-II, receive the scheduled seed for each execution. Thus, after a fresh execution, `exp[0].seed == exp.moea.seed`. Historical DEAP NSGA-II experiments created before the repeated-run seed correction may have reused the base seed; their recorded distinct seeds alone cannot establish independent trials.

The experiment report displays these concepts separately as `Base seed` and `Run seeds`.

Each `Run` also exposes a read-only copy of `run.component_seeds`. It records
seeds allocated to internal stochastic components, when an algorithm has any;
`run.seed` remains the evolutionary run seed.

**Methods:**

#### **`.run(repeat=None, append=False, diagnose=False, silent=False, **kwargs)`**
*   **Description**: Executes the optimization process.
*   **Arguments**:
    *   `repeat` (*int*): Positive number of independent runs performed by this call. Defaults to `exp.repeat`. Invalid values raise `ValueError` without discarding existing runs.
    *   `append` (*bool*): If `False` (default), clears previously stored runs before execution. If `True`, appends new runs and continues the seed schedule after the stored runs.
    *   `diagnose` (*bool*): Reserved for research; requesting `True` raises `NotImplementedError` before execution.
    *   `silent` (*bool*): If `True`, suppresses runtime output (`Running {exp.name}` banner, progress bars, and run-triggered diagnostic prints). Defaults to `False`.
    *   `**kwargs`: Runtime overrides for supported MOEA properties (e.g., `population`, `generations`, `seed`). Unknown overrides raise `TypeError`. `stop=callback` overrides the stop policy for this call only; `stop=None` disables the callback for this call. `exp.stop = callback` sets the experiment-level policy, and `exp.stop = None` removes it, leaving any algorithm-level policy in effect. Algorithm-specific constructor keywords may instead be consumed by a MoeaBench wrapper before pymoo is called.
*   **Returns**: `None`.
*   **Runtime Behavior**: Runs execute serially; `workers` is not accepted. By default, the method prints `Running {exp.name}` at the beginning of execution. An append from a different recorded runtime environment raises `RuntimeError`. A `seed` override changes the configured MOEA seed; preserve the original base seed when extending a run sequence.
*   **Seed Behavior**: A fresh execution schedules `exp.moea.seed + i` for run index `i` without changing `exp.moea.seed`. With `append=True` and an unchanged base seed, the sequence continues after the runs already stored.

#### NSGA-III family reference-direction seeds

NSGA-III and U-NSGA-III have a separate stochastic component that generates
energy reference directions. By default, MoeaBench deterministically derives
its seed from each run seed, without consuming the evolutionary random stream:

```python
algorithm = mb.moeas.NSGA3(seed=42)
unified = mb.moeas.U_NSGA3(seed=42)
```

Controlled experiments can keep the reference directions fixed while run seeds
vary by supplying the wrapper-specific constructor keyword:

```python
algorithm = mb.moeas.NSGA3(seed=42, ref_dirs_seed=7)
unified = mb.moeas.U_NSGA3(seed=42, ref_dirs_seed=7)
```

Omitting `ref_dirs_seed` or setting it to `None` selects automatic derivation.
An integer from `0` through `2**32 - 1` uses that value literally for every run;
booleans, strings, floats, negative values, and larger integers are rejected.
Invalid types raise `TypeError`, while out-of-range integers raise `ValueError`.
The override does not alter
`run.seed` or the seed passed to pymoo's evolutionary process, although changing
the reference directions can naturally change optimization results. The effective
value is available as `run.component_seeds["nsga3.reference_directions"]` for
NSGA-III or `run.component_seeds["unsga3.reference_directions"]` for U-NSGA-III.

When present, component seeds appear per run in both experiment report formats
and in `metadata.json` under `context.runs[].component_seeds`. The serialized
experiment preserves the same mappings. Archives created before component-seed
metadata was introduced remain compatible and expose an empty mapping.

#### **`.pop(gen=-1)`**
*   **Description**: Accesses the multi-run aggregate (`JoinedPopulation`) at generation `gen`.
*   **Arguments**:
    *   `gen` (*int*): Generation index. Defaults to `-1` (final).
*   **Returns**: `JoinedPopulation`.

#### **`.front(gen=-1)`** / **`.set(gen=-1)`**
*   **Description**: Retrieves non-dominated objectives or their aligned variables from the multi-run aggregate.
*   **Arguments**:
    *   `gen` (*int*): Generation index. Defaults to `-1`.
*   **Returns**: `SmartArray` (objectives or variables).

`all_fronts(gen=-1)` and `all_sets(gen=-1)` return the corresponding per-run arrays as lists; `non_dominated(gen=-1)` and `dominated(gen=-1)` return filtered populations. `last_run` and `last_pop` access the last run and its final population; `clear()` discards stored runs.

#### **`.pf(n_points=100)`**
*   **Description**: Shortcut for `exp.mop.pf(n_points)`, generating a finite objective-space sample without calibration.
*   **Returns**: Objective matrix.

#### **`.optimal(n_points=500)`**
*   **Description**: Generates decision samples with `exp.mop.ps(n_points)`, evaluates them and filters the resulting paired population by nondominance within the sample. Requires an implemented `ps()`; the requested count is not a guarantee of the returned cardinality or global optimality.
*   **Returns**: `Population`.

#### **`.optimal_front(n_points=500)`** / **`.optimal_set(n_points=500)`**
*   **Description**: Objective or decision arrays extracted from `.optimal(n_points)`. These are on-demand samples, not the MOP's calibrated reference.
*   **Returns**: `SmartArray`.

Access the calibrated reference through `exp.mop.rf.points` and, when available, `exp.mop.rs.points`.

#### **`.report(show=True, **kwargs)`**
*   **Description**: Narrative report of the experiment configuration and metadata.
*   **Arguments**:
    - `show` (*bool*): If `True` (default), displays the report and still returns its string. If `False`, returns it silently.
    - `markdown` (*bool*, optional): Rendering override accepted through `**kwargs`; otherwise presentation is selected from the environment.
*   **Returns**: `str`.
*   **Scientific Metadata**: A new experiment stores `author="Public domain"` and `license="CC0-1.0"` by default. The report displays the actual stored metadata.

#### **`.save(path, mode='all')`** / **`.load(path, mode='all')`**
*   **Description**: Persists/Restores the experiment state.
*   **Arguments**:
    *   `path` (*str*): Filename or folder.
    *   `mode` (*str*): `'all'`, `'config'`, or `'data'`.
*   **Returns**: `save` returns the archive path; `load` restores in place and returns `None`. See [persistence](#persistence).

### **1.2. Run (`mb.core.run.Run`)**
Represents a single optimization trajectory.

**Methods:**

#### **`.history(type='nd')`**
*   **Description**: Retrieves the full temporal evolution of the run.
*   **Arguments**:
    *   `type` (*str*): The data type to extract.
        *   `'f'`: All objectives history (Generations x Populations).
        *   `'x'`: All variables history.
        *   `'nd'`: Non-dominated objective approximations over time.
        *   `'nd_x'`: Corresponding non-dominated decision approximations over time.
        *   `'dom'`: Dominated objectives evolution.
        *   `'dom_x'`: Variables corresponding to dominated solutions evolution.
*   **Returns**: `List[np.ndarray]`.

#### **`.pop(gen=-1)`**
*   **Description**: Returns a snapshot of the population at a specific generation.
*   **Arguments**:
    *   `gen` (*int*): Generation index. Defaults to `-1` (final).
*   **Returns**: `Population`.

#### **`.front(gen=-1)`** / **`.set(gen=-1)`**
*   **Description**: Shortcut for non-dominated objectives/variables.
*   **Arguments**:
    *   `gen` (*int*): Generation index. Defaults to `-1`.
*   **Returns**: `SmartArray`.

<a name="smartarray-and-population"></a>
### **1.3. Population (`mb.core.run.Population`)**

Integer indexing returns a population of one row with aligned objectives, decisions and constraints. Negative indices select from the end; out-of-range integers raise `IndexError`. Slices and Boolean masks preserve row alignment.

For constrained MOPs, population snapshots retain aligned decision variables,
true objective values and inequality constraints (`G <= 0`). The following
independent filters return a Population, including on aggregated snapshots:

| Method | Returned individuals |
| --- | --- |
| `feasible()` | All feasible individuals |
| `infeasible()` | All infeasible individuals |
| `non_dominated()` | Feasible individuals not Pareto-dominated by another feasible individual |
| `dominated()` | Feasible individuals Pareto-dominated by another feasible individual |

The full population is retained by `pop()`. For constrained runs,
`run.front()` and `run.set()` correspond to the objectives and decisions of
`run.pop().non_dominated()`. Empty feasible fronts retain their matrix
dimensions. `stratify()` assigns positive Pareto ranks to feasible rows
and zero to infeasible rows; zero is not a Pareto layer. Rank distributions
are conditional on feasibility. Objective-only arrays have no constraint
information and are treated as unconstrained.

The internal constraint history is included in experiment serialization.
Legacy constrained trajectories without verified constraint history must be
rerun before scientific analysis. No automatic reinterpretation of historical
penalized objectives is performed.

A container for a set of solutions.

**Properties:**
*   `.objectives` (*SmartArray*): Matrix ($N \times M$) of objective values.
*   `.variables` (*SmartArray*): Matrix ($N \times D$) of decision variables.

**Methods:**

#### **`.non_dominated()`** / **`.dominated()`**
*   **Description**: Filters individuals based on Pareto dominance.
*   **Returns**: `Population` (new instance).

#### **`.stratify()`**
*   **Description**: Performs Non-Dominated Sorting (NDS).
*   **Returns**: `np.ndarray` (1-based integer ranks).

### **1.4. SmartArray**
An annotated NumPy array subclass (`np.ndarray`) that encapsulates lineage and usage metadata.
*   **Metadata**: `.name`, `.label`, `.gen`, `.source`.
*   **Behavior**: Supports NumPy array operations; metadata is supplied by MoeaBench.

---

<a name="defaults"></a>
### **1.5. Global Configuration (`mb.defaults`)**
The `mb.defaults` object allows centralized control over the library's behavior. These values act as fallback "Standard Configuration"—they are used whenever an explicit value is not provided to a method or constructor.

**Execution Parameters:**
*   `population`: Default population size (default: `100`).
*   `generations`: Default generation count (default: `300`).
*   `seed`: Default base random seed (default: `1`).

**Statistics & Rigor:**
*   `alpha`: Significance level for hypothesis tests (default: `0.05`).
*   `cv_tolerance`: Coef. of Variation threshold for "High" stability (default: `0.05`).
*   `cv_moderate`: Coef. of Variation threshold for "Low" stability (default: `0.15`).
*   `displacement_threshold`: Relative frequency threshold for rank displacement (default: `0.1`, i.e., 10%).
*   `large_gap_threshold`: Number of rank levels considered a "Large Gap" (default: `2`).

**Narrative & Presentation:**
*   `precision`: Float precision in reports (default: `4`).
*   `theme`: Visual identity template (default: `'moeabench'`).
*   `backend`: Graphical backend (default: `'auto'`). Supports `'plotly'` or `'matplotlib'`.
*   `save_format`: Automatic export format for plots (default: `None`). Supports `'pdf'`, `'png'`, `'svg'`.
*   `figsize`: Default dimensions for static plots (default: `(10, 8)`).
*   `plot_width`: Default width for interactive plots (default: `900`).
*   `plot_height`: Default height for interactive plots (default: `800`).

**Usage Example:**
```python
import moeabench as mb

mb.defaults.population = 500
exp = mb.experiment(mop=mb.mops.DTLZ2(M=3), moea=mb.moeas.NSGA3())
exp.run()
```


---

<a name="architectural-patterns"></a>
## **2. Architectural Patterns**

MoeaBench is built on two core patterns designed to minimize friction and maximize scientific insight.

### **2.1. Smart Arguments**
The "Smart Argument" pattern allows functions to be polymorphic and context-aware. Instead of requiring the user to manually extract raw values (e.g., `exp[0].pop().objs`), many analytical and visual functions accept high-level MoeaBench objects (`experiment`, `Run`, `Population`) directly.
*   **Automatic Extraction**: If a metric is requested, the function automatically identifies and extracts the required space (Pareto front for experiments, population objectives for snapshots).
*   **Temporal Slicing (`gens`)**: Metric functions interpret `gens=100` as a prefix and `gens=-1` as the final generation; slices select their specified range.

### **2.2. Cloud-centric Delegation**
The experiment object aggregates results across multiple runs automatically, providing a statistical "Cloud" perspective of the search.
*   **Scientific Metadata & CC0**: Integrated support for SPDX licenses. New experiments store `author="Public domain"` and `license="CC0-1.0"` by default; these values may be explicitly replaced by the user.
*   **Introspective Naming**: Unnamed experiments automatically resolve `exp.name` from the caller's variable identifier (e.g., `exp1`), improving reporting and runtime banners without mandatory manual naming.

---

<a name="view"></a>
## **3. Visualization Perspectives (`mb.view`)**

MoeaBench organizes visualization into **Perspectives**. Plotters accept experiment, run, population or precomputed result objects, depending on the operation.
All canonical `mb.view.*` functions support `title=None` with a semantic auto-title fallback; pass `title="..."` only for custom labels.

### **3.1. Topographic Analysis (`mb.view`)**

#### **`mb.view.topology(*args, mode='auto', markers=False, show_rf=True, rf=None, ...)`**
*   **Description**: Visualizes solutions in Objective Space (2D or 3D). 
    *   **RF display (`show_rf` and `rf` arguments)**:
        *   `show_rf=True` and `rf=<array>`: uses the explicit objective-space RF.
        *   `show_rf=True` and no `rf`: tries to infer an on-demand finite sample from experiment-like inputs or sourced results such as `AttainmentSurface`; it does not automatically select the calibrated RF.
        *   `show_rf=False`: does not show the RF (and ignores `rf` if provided).
    *   **RF density**: For dense RF rendering, explicitly pass `rf`: `mb.view.topology(exp, show_rf=True, rf=exp.mop.pf(n_points=5000))`.
    *   **Headless Matplotlib**: On non-interactive backends (for example `Agg`), MoeaBench renders figures off-screen and closes internally-created Matplotlib figures automatically after display to avoid figure accumulation during long walkthroughs.
*   **Arguments**:
    *   `*args`: One or more `experiment`, `Run`, or `Population` objects.
    *   `mode` (*str*): `'auto'` (detects environment), `'interactive'` (Plotly), or `'static'` (Matplotlib).
    *   `markers` (*bool*): `True` raises `NotImplementedError` (experimental quality markers are unavailable).
    *   To display a calibrated reference, pass `rf=exp.mop.rf.points` explicitly.
    *   `show_rf` (*bool*): Controls RF visualization/inference. Defaults to `True`.
    *   `rf` (*np.ndarray*): Optional explicit RF array used when `show_rf=True`.
*   **Returns**: `Figure` (Plotly or Matplotlib).

#### **`mb.view.bands(*args, levels=[0.1, 0.5, 0.9], ...)`**
*   **Description**: Visualizes reliability bands using Empirical Attainment Functions (EAF).
*   **Arguments**:
    *   `*args`: `experiment` objects to compare.
    *   `levels` (*List[float]*): Attainment levels (probability thresholds) to plot.
*   **Returns**: `Figure`.

#### **`mb.view.gap(exp1, exp2=None, level=0.5, ...)`**
*   **Description**: Highlights the Topologic Gap (coverage difference) between two experiments.
*   **Arguments**:
    *   `exp1`, `exp2`: The two `experiment` objects to compare.
    *   `level` (*float*): The attainment level to visualize. Defaults to `0.5` (median).
*   **Returns**: `Figure`.

### **3.2. Performance Analysis (`mb.view`)**

#### **`mb.view.history(*args, domain='auto', metric=hv, gens=None, title=None, ...)`**
*   **Description**: History view for scalar performance trajectories.
*   **Arguments**:
    *   `*args`: Datasets to compare.
    *   `domain` (*str*): `'auto'` or `'perf'`.
    *   `metric` (*callable* or *str*): Performance metric callable or name.
    *   `gens` (*int* or *slice*): Specific generations to plot.
    *   `title` (*str*): Optional explicit title override.
*   **Returns**: `Figure`.

#### **`mb.view.spread(*args, metric=None, gen=-1, title=None, alpha=None, ...)`**
*   **Description**: Comparative boxplot perspective for performance metrics or a precomputed `PerfCompareResult`.
*   **Arguments**:
    *   `*args`: Datasets to compare, or a single `PerfCompareResult`.
    *   `metric` (*callable*): Metric to analyze. Defaults to `hv`.
    *   `gen` (*int*): Specific generation index. Defaults to `-1` (final).
    *   `alpha` (*float*): Significance level used for annotations.
    *   `title` (*str*): Optional explicit title override.
*   **Returns**: `Figure`.

#### **`mb.view.density(*args, domain='auto', metric=None, gen=-1, title=None, ...)`**
*   **Description**: Domain-dispatched density view for performance or topology; accepts canonical result objects directly.
*   **Arguments**:
    *   `*args`: Datasets to compare or precomputed result objects (`PerfCompareResult` or `DistMatchResult`).
    *   `domain` (*str*): `'auto'`, `'perf'`, or `'topo'`.
    *   `metric` (*callable* or *str*): Performance metric callable or name.
    *   `gen` (*int*): Specific generation index. Defaults to `-1`.
    *   `title` (*str*): Optional explicit title override.
*   **Returns**: `Figure`.
*   **Topological dispatch defaults** (when `domain='topo'` or inferred as topological):
    *   `space='objs'`
    *   `axes=None` (auto-selects available dimensions, up to 4 for grid display)

### **3.3. Stratification Analysis (`mb.view`)**

The underlying structural ontology is **layer**. The public chart-oriented views over that internal layer decomposition are `ranks`, `strata`, and `tiers`.

*   **`mb.view.ranks(*args, title=None, show=True, ...)`**:
    *   Shows frequency distribution across dominance ranks.
*   **`mb.view.strata(*args, metric=None, mode='collective', show_quartiles=True, title=None, show=True, ...)`**:
    *   Maps Quality vs Density using parametric modes ('collective' vs 'individual').
*   **`mb.view.tiers(exp1, exp2=None, title=None, show=True, ...)`**:
    *   Competitive Duel: joint dominance proportion per global tier.

### **3.4. Aesthetic & Styling System**

MoeaBench maintains a high-precision visual identity designed for academic publications. The system handles colors and sizing consistently across Plotly and Matplotlib backends.

#### **Global Theme Configuration**
Use `mb.view.apply_style()` to configure the global visual environment.

*   **`apply_style(theme='moeabench')`**: 
    - Applies the official **MoeaBench Ocean Palette**.
    - Sets Matplotlib's color cycle and grid defaults.
    - Creates and activates the `moeabench` Plotly template.
    - This is the default behavior at library import.

#### **Per-Trace Customization (`marker_styles`)**
For granular control, plotters accept a `marker_styles` list (one dictionary per dataset).

*   **`color`**: Explicit hex or CSS color (e.g., `{'color': '#FF5733'}`).
*   **`symbol`**: Overrides the marker shape (e.g., `'circle'`, `'diamond'`).
*   **`size`**: Overrides the standard sizing logic.

---

<a name="mops"></a>
## **4. MOPs (`mb.mops.*`)**

### **DTLZ Family**
`DTLZ1` - `DTLZ9`.
*   **DTLZ1–7**: `M` (objectives), `K` (distance variables), optional `N`; the default `N` is `M + K - 1`. Use `N >= M`; for DTLZ7 specify `K=N-M+1` when setting `N` explicitly.
*   **DTLZ8–9**: `M` and `N`; the default `N` is `10*M`. Use `M >= 2`, `N >= M`, preferably an exact multiple of `M` (otherwise tail variables are ignored). See [mops.md](mops.md) for benchmark properties.

**Usage Example:**
```python
# Standard 3-obj
prob = mb.mops.DTLZ2(M=3)

# Scalable many-obj
prob_many = mb.mops.DTLZ2(M=10, K=20)
```

### **Reference generation, calibration and assessment**

GT denotes mathematical truth; PF and PS are the mathematical Pareto front
and set. RF and RS are finite objective and decision references, respectively.
A finite reference may be incomplete or empirical. The mathematical assumptions and limits are explained in [rf.md](rf.md).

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

**`mop.calibrate(source_baseline=None, source_rf=None, source_search=None, force=False, *, n_points=None, source_rs=None)`** returns `True` when a reference is newly created and `False` when an existing sidecar is loaded. Unless `force=True`, an existing sidecar takes precedence over generation arguments. Without an explicit source, the native sampler is used (default budget 2,000; DPF 10,000). `source_rf` and `source_rs` accept arrays or CSV paths. Use `source_rf=F` for an external objective reference, optionally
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



Every `BaseMop` provides a **read-only** diagnostic API:

```python
mop = mb.mops.DTLZ2(M=3)
candidate = mop.assess_rf(n_points=128, probes=128, seed=42)
print(candidate.validity.status)   # 'pass' for proved unit sphere
print(candidate.coverage.value)    # observed finite-probe distance, not a bound

mop.calibrate(source_baseline="dtlz2-rf.json", n_points=2000)
audit = mop.assess_rf()            # actual calibrated in-memory RF
print(audit.to_dict())
mop.report()                       # includes the same assessment
mop.report(assess=False)           # MOP and calibration state only
```

`assess_rf(reference=None, *, n_points=None, probes=128, seed=0,
tolerance=1e-9, dominance_margin=None,
dominance_max_intervals=4096, dominance_g_gap=None,
dominance_g_max_intervals=8192, decision_reference=None,
local_descent=False, objective_only_local_descent=False)` accepts either an explicit objective
matrix or an on-demand analytical sample budget, but not both. By default, it
inspects the calibrated RF already held by the MOP instance; it does
not create calibration or sidecar files. `GTAssessment` provides
`validity`, `feasibility`, `components`, `coverage`,
`regularity`, `cardinality`, `uniqueness`, `replay`,
`dominance`, `global_dominance`, `curve_dominance`, `local_descent`, and `provenance`, along with `summary()` and
`to_dict()`. The `dominance` property is `not_applicable` unless
a positive `dominance_margin` is requested explicitly for original
DTLZ5/6. Such an audit uses independent optimistic feasibility
bounds over all continuous `g` intervals to numerically exclude
coordinatewise improvements of at least the requested margin.
It remains `unverified` as a scientific pass/fail judgment:
finite-margin exclusion is not exact Pareto optimality and floating-
point outward slack is not directed-rounded formal interval proof.
`mop.report(dominance_margin=0.01)` runs this optional diagnostic
on the calibrated RF without modifying it; routine `report()`
avoids the cost.

A second, separate **global radial** diagnostic is available for
original DTLZ5/6 with `dominance_g_gap=1e-4` (and optional
`dominance_g_max_intervals`). It exploits the exact theorem that
a feasible `y` is Pareto-optimal iff no feasible
`z <= y` has `g(z) < g(y)`. The numerical check only
excludes improvements in radial `g` of at least the
requested gap, or reports a reconstructed witness or an
unresolved interval. The `global_dominance` property
**remains `unverified`** because a finite-gap
floating-point exclusion is not an exact global proof.
`mop.report(dominance_g_gap=1e-4)` exposes it explicitly;
routine `report()` does not pay this cost.

An additional opt-in diagnostic, `objective_only_local_descent=True`,
uses independent inverse geometry for the **original DTLZ5/6**
to reconstruct a feasible decision from each existing objective row.
The reconstruction is checked against the supplied row before
the independent first-order descent search. Its findings are
reported in `local_descent` with
`mode=independent_objective_reconstruction`. It is mutually
exclusive with `local_descent=True` and with an explicit
`decision_reference`. The result is **always `unverified` at the
scientific-certification level**: numerical dominance witnesses
are provisional; no found witness does not establish global
Pareto membership. This mode is off by default and works in
`mop.report(objective_only_local_descent=True)` for an existing
calibrated RF, without regenerating or writing reference files.

An optional aligned `decision_reference` matrix provides
**decision-to-objective witnesses** for original DTLZ5/6.
`mop.assess_rf(reference=F, decision_reference=X)` independently
reconstructs the original distance function, angular equations
and all objectives from each decision row, without calling the
production evaluator. It returns `feasibility=pass`
only when the decisions are within declared bounds
and match the corresponding objective rows within tolerance.
This does **not** certify global Pareto membership. The
same optional witness can be supplied to
`mop.report(decision_reference=X)` for an already
calibrated RF. A witness cannot be combined with
`n_points`, because the method will not silently
invent PS/PF row correspondence. Other built-in/custom
MOPs without an independent equation oracle retain
`unverified` for otherwise bounded decisions.

For original DTLZ5/6, `curve_dominance` reports an
independent analytical comparison with the **entire continuous
g=0 Pareto curve** (no finite curve sampling).
It reports numerical `witness_count`, independently
constructed objective witnesses with reference-row indices,
`no_curve_dominator` and ambiguous boundary counts.
A witnessed strict dominating point is evidence against
global efficiency; absence of a curve dominator does
**not** rule out dominators with positive `g`.
Its status remains `unverified` for portable
scientific certification until independent method, environment and result acceptance requirements are satisfied.

For original DTLZ5/6, the additional **opt-in**
`local_descent=True` diagnostic requires the
`decision_reference` matrix aligned with objective
`reference`. It searches for feasible one-sided
position-variable directions with strictly positive
derivatives of **all** objectives as `g` increases.
Such a direction implies a strictly dominating
feasible point at an arbitrarily small **reduction**
of `g` (Theorem 8, [RF specification](rf.md)).
The independent audit constructs a numerical
decision-and-objective witness with smaller `g`;
its `local_descent` property records witness
coordinates, derivative margins and original row
indices. An absent witness is **not** evidence
of positive global Pareto membership. The
property status stays `unverified` until the
independent numerical and platform acceptance requirements
have been satisfied; the mathematical sufficiency
theorem by itself is exact.

`mop.report(local_descent=True, decision_reference=X)`
provides the same read-only opt-in audit for a
calibrated RF. Routine reports do not run
additional LP calculations.

Individual property results have `status`, `value`, `basis`,
`threshold`, `unit`. `unverified` explicitly means that a
property was measured without an accepted pass/fail threshold or
cannot be scientifically certified by the available oracle.
Independent global membership oracles cover original DTLZ1–4,
DTLZ7–9 and DPF1–5. DTLZ5/6 additionally have independent
feasible-image, minimum radial-`g` and same-ray dominance checks;
positive-`g` global Pareto membership remains `unverified`,
rather than receiving a false full-front certificate.
Custom MOPs without a proved oracle retain structural measurements.
The `mop.report(show=False, markdown=True)` output follows the
standard report convention. See [RF specification](rf.md#94-read-only-gt-quality-assessment-adr-0059) for the scientific basis and scope of these diagnostics.

### **DPF Family**
`DPF1` - `DPF5` (Degenerate Pareto Fronts).
*   **Args**: `M` (Objectives), `D` (Base dims), `K` (Distance vars), `**kwargs`.
*   **Derived**: `N = D + K - 1` by default (DPF5 also requires `N >= M`, so its default is adjusted if needed). Use `2 <= D < M` for the intended degenerate configuration.

**Usage Example:**
```python
# Degenerate front in 3D based on 2D manifold
prob = mb.mops.DPF1(M=3, D=2)
```

---

<a name="moeas"></a>
## **5. Algorithms (`mb.moeas.*`)**

Supported: `NSGA2` (alias for `NSGA2deap`, DEAP), `NSGA3`, `U_NSGA3`, `MOEAD`, `SPEA2`, `RVEA` (pymoo).

**Constructor:**
```python
Algorithm(population=None, generations=None, seed=None)
```
Omitted values use `mb.defaults`. Supported wrapper-specific options and forwarded engine options depend on the algorithm; `NSGA2deap` does not accept arbitrary keyword arguments. See the NSGA-III reference-direction seed contract above.

**Usage Example:**
```python
# Standard Usage
algo = mb.moeas.NSGA3(population=200, generations=500)

# Advanced Tuning (using kwargs)
algo_tuned = mb.moeas.NSGA3(population=200, generations=500,
                            ref_dirs_seed=7)
```

<a name="solver-state"></a>
### **5.1. Solver Runtime State (Stop Criteria Context)**

When a custom `stop` function is executed, it receives a reference to the active solver instance. The callback interface depends on the engine; for pymoo-based wrappers the following properties are available:

*   **`solver.n_gen`** (*int*): The current generation index (starts at 1).
*   **`solver.pop`** (*Pymoo Population*): The current population of the search. Use `.get("F")` for objectives and `.get("X")` for variables.
*   **`solver.problem`**: Active pymoo problem adapter, not the stored experiment.

**Usage in Stop Criteria:**
For pymoo-backed algorithms, a Python or NumPy boolean determines whether to stop. A numeric callback result is treated as progress and requests termination at `1.0` or above. Hiding the progress bar with `silent=True` does not change this behavior.

```python
# Example for a pymoo-backed solver: stop at generation 50.
def custom_stop(solver):
    return solver.n_gen >= 50

exp.stop = custom_stop
exp.run()
```

---


<a name="metrics"></a>
## **6. Metrics (`mb.metrics`)**

Standard multi-objective performance metrics. Functions accept `Experiment`, `Run`, or `Population` objects as input.

### **6.1. Metric Calculation**

#### **`mb.metrics.front_ratio(exp, mode='run', gens=None)`**
*   **Description**: Calculates the proportion of non-dominated individuals (Front Size) relative to the total population size (0.0 to 1.0).
*   **Arguments**:
    *   `exp`: `experiment`, `Run`, or `Population`.
    *   `mode` (*str*):
        - `'run'` (Default): Returns ratio per individual run ($G \times R$).
        - `'consensus'`: Returns the **Consensus Ratio** ($G \times 1$).
    *   `gens`: Temporal limit.
*   **Returns**: `MetricMatrix`.

#### Consensus ratio interpretation

For a generation, the consensus ratio is the count of globally nondominated feasible individuals in the aggregate across runs, divided by the total number of individuals, including infeasible ones. In per-run mode the analogous ratio is computed within each run. Duplicate nondominated individuals can count separately. The ratio measures nondominance, not convergence, coverage, reliability or agreement by itself: identical optimal populations and distinct mutually nondominated populations can both have a ratio of one.

### `mb.metrics.hv(exp, ref=None, mode='auto', scale='raw', n_samples=100000, mc_seed=None, gens=None, progress=True)`

Calculates Hypervolume for an experiment, run, or population. Across the metric API, `ref` denotes the external reference used by the metric; its exact mathematical role depends on the metric. GD, GD+, IGD, IGD+, and EMD use it as their reference front or distribution. Hypervolume uses it exclusively to establish normalization bounds.

*   **Public alias**: `mb.metrics.hypervolume(...)`

**Parameters:**
*   `exp`: The `Experiment`, `Run`, or `Population` object to evaluate.
*   `ref` (optional): External reference used exclusively to define ideal/nadir normalization bounds. Without `ref`, bounds come collectively from all runs in `exp`. With `ref`, evaluated data never alters the bounds. A pooled empirical context can be supplied explicitly, for example `ref=[exp_a, exp_b]`. Every supplied item must contain an evaluated front; an unexecuted experiment raises `ValueError`.
*   `mode` (str): Algorithmic choice. `'auto'` uses the exact backend for up to 8 objectives and Monte Carlo above 8. `'exact'` always requests the exact backend and warns above 8. `'fast'` always uses Monte Carlo.
*   `n_samples` (int): Positive Monte Carlo sample count used by `'fast'`, or by `'auto'` above 8 objectives.
*   `mc_seed` (optional int): Monte Carlo seed. It defaults to `mb.defaults.seed`; equal inputs and seeds produce equal estimates.
*   `scale` (str): Narrative perspective for normalization:
    *   `'raw'` (Default): Returns dominated volume in the selected normalization context. Without `ref`, it is self-referenced and not directly comparable with separately normalized experiments. With `ref`, it is comparable to results using that same fixed reference.
    *   `'rel'`: Divides the complete trajectory by one fixed best-final denominator. Without explicit `ref`, the candidates are the evaluated runs and the denominator is their greatest final HV. With explicit `ref`, each individual final reference front is evaluated under bounds derived only from that common reference context and the greatest of those HVs is used. The denominator is not the HV of the pooled union, values are not clipped, `1.0` means equality with the chosen denominator, and values above `1.0` are possible when evaluated data outperform an external reference.
    *   `'abs'`: Requires the MOP's own calibrated RF (`mop.calibrate()`). Uses a proven continuous-front denominator only for certified original built-in MOP geometry, analytical RF provenance and matching axis bounds; otherwise uses the calibrated finite-RF denominator. Optional `ref` selects normalization bounds only. Neither variant clips the scalar ratio.
*   `gens` (optional): Slice or integer to limit the generation scope.
*   `progress` (bool): Displays calculation progress, updated after each generation.

`scale` is post-processing and never selects or changes normalization bounds. Evaluated points outside external ideal/nadir bounds do not expand them. Points beyond the normalized Hypervolume reference point contribute no volume; points better than the external ideal may contribute beyond the nominal unit cube. A reference with zero range in any objective is rejected. `H_rel` is therefore a relative comparison scale, not a claim of theoretical optimality.

The `scale="abs"` result records `hv_abs_reference_basis`
(`continuous_exact` or `sampled_gt`), `hv_abs_denominator`, and
`hv_abs_gt_points` in `MetricMatrix.diagnostics`. A value of 1.0
means a theoretical upper bound **only** for a proven continuous
denominator and an exact numerator from a feasible population; the
finite-RF ratio may exceed one because of discretization. The
`fast` Monte Carlo backend still approximates the numerator.
See [rf.md](rf.md) for the conditions underlying the continuous-front denominator.

#### Hypervolume reference diagnostics

MoeaBench distinguishes the **nbox**, spanning `ideal` to `nadir`, from the Hypervolume **bbox**, spanning `ideal` to the HV reference point. In normalized coordinates, the nbox spans 0 to 1 and the bbox reference point is 1.1. In original coordinates, objective `j` uses `ideal[j] + 1.1 * (nadir[j] - ideal[j])`.

For both self- and external-reference calls, the report identifies the concrete reference sources and includes two scale-independent diagnostics. Global/local ND coverage is $C_j=range(G_j)/range(L_j)$, where $L$ is the union of the non-dominated envelope calculated within each reference source and $G=ND(L)$. Reference expansion is $E_j=range(F_{reference,j})/range(F_{reported,j})$, using the fronts represented by the final reported row; a zero reported span with a positive reference span produces infinity. Neither diagnostic classifies the result as valid or invalid.

The returned `MetricMatrix.diagnostics` adds `reference_names`, `local_nd_reference_points`, `local_nd_ideal`, `local_nd_nadir`, `global_local_nd_coverage`, `local_ideal`, `local_nadir`, and `reference_expansion`. Backend provenance is available as `hv_backend`, `hv_mode_requested`, `hv_n_samples`, and `hv_mc_seed`; the standard report also shows the selected backend and, for Monte Carlo, its sample count and seed. The existing keys `nbox_ideal`, `nbox_nadir`, `bbox_reference_point`, `nominal_bbox_volume`, `reference_points`, `reference_nd_points`, `reference_dominated_fraction`, `nd_ideal`, `nd_nadir`, `range_inflation`, `max_range_inflation`, `bbox_expanded_by_dominated_points`, `outside_nbox_fraction`, `outside_bbox_fraction`, `better_than_ideal_fraction`, `all_points_outside_bbox`, and `raw_hv_fraction_of_nominal_bbox` remain available for compatibility. Full bound and per-objective vectors are intentionally omitted from the standard report for many-objective scalability.

MoeaBench does not remove outliers, clip evaluated points, repair a problematic bbox, or infer that two HV values are “too close” using an arbitrary threshold. Coverage, expansion, and dominated-reference fractions do not emit warnings. A warning is emitted only when every final-front point of a valid run lies beyond the bbox and therefore cannot contribute. When HV is saturated or geometrically uninformative, complement it with convergence metrics such as GD+/IGD+ rather than deforming its reference geometry.

### `mb.metrics.ordinal_hypervolume(exp, ref=None, mode='auto', n_samples=100000, mc_seed=None, gens=None, progress=True, *, scale='raw')`

Calculates **Ordinal Hypervolume (OHV)**. Its exact public alias is
`mb.metrics.ohv`; both names refer to the same callable. OHV is a distinct
metric, not a `hypervolume()` scale or mode.

OHV first constructs one fixed ordinal coordinate system for the complete
trajectory. For objective $j$, the pooled final reference fronts supply the
sorted distinct levels

$$L_j=\operatorname{sort}(\operatorname{unique}(f_j)),\qquad K_j=|L_j|.$$

A value $x$ is mapped to its left-insertion rank

$$\rho_j(x)=|\{v\in L_j:v<x\}|.$$

Consequently, reference levels occupy coordinates $0,\ldots,K_j-1$ and the
OHV reference point is $(K_1,\ldots,K_M)$. A value better than the best
reference level maps to 0; a value worse than the worst level maps to $K_j$
and lies on the volume boundary. Equal values share a rank. Values between
two reference levels map to the upper insertion position without interpolation.
The resulting ordinary dominated volume is the raw OHV. No ideal/nadir
normalization, zero-to-one transform, or 1.1 endpoint is applied. Optional
relative scaling is performed only after this raw matrix has been calculated.

**Parameters:**

* `exp`: An `Experiment`, `Run`, `Population`, NumPy front, or compatible
  iterable accepted by the existing metric extraction layer. OHV does not
  introduce a special interpretation for generic iterables.
* `ref` (optional): Source or list of sources whose **final fronts** exclusively
  establish the ordinal levels. Without it, the final fronts of `exp` form a
  self-reference. With multiple sources, all final fronts are pooled. Recording
  extra intermediate generations therefore never changes the lattice.
* `mode`: `'exact'`, `'fast'`, or `'auto'`. The shared Hypervolume policy is
  used: `auto` selects exact evaluation through 8 objectives and Monte Carlo
  above 8; `fast` forces Monte Carlo.
* `n_samples`: Positive integer used only when Monte Carlo is selected. It is
  ignored in exact mode.
* `mc_seed`: Integer Monte Carlo seed, or `None` to use `mb.defaults.seed`.
  The resolved seed is reused across generations. It is ignored in exact mode.
* `gens`: Integer prefix or slice selecting returned generations. It never
  restricts or reconstructs the ordinal reference space; `ohv(exp, gens=n)` is
  the prefix of `ohv(exp)` in exact mode.
* `progress`: Whether to display progress, advanced once per evaluated
  generation.
* `scale`: Keyword-only, case-insensitive `"raw"` (default) or `"rel"`.
  `raw` returns dominated ordinal-cell volume. `rel` divides the entire raw
  trajectory by one fixed best-final-reference denominator. `"abs"` and
  unknown values raise `ValueError`.

OHV v1 assumes minimization in every objective. Mixed or maximization-specific
direction semantics, `scale='abs'`, calibration baselines,
adaptive generation-wise ranks, weighted ordinal distances, and alternative
ranking schemes are intentionally outside this API.

Reference and selected evaluated fronts must be finite two-dimensional arrays
with matching objective counts. `NaN` and infinite values raise `ValueError`
with reference/evaluated context. At least one reference front must be non-empty.
Unlike normalized HV, an objective with one distinct reference value is valid
and has $K_j=1$. An empty evaluated generation has OHV 0.0. Selecting no
generations returns a `(0, R)` `MetricMatrix`. Relative scaling still resolves
and records its reference denominator in that case.

For `scale="rel"`, every final front of every reference run is transformed in
the same lattice and evaluated separately. The denominator is their greatest
raw OHV—not the OHV of their pooled union. Without external `ref`, the evaluated
runs supply these candidates. The same scalar is used for every generation, and
values are not clipped: an earlier generation may exceed `1.0`. A non-positive
denominator raises `ValueError`. Monte Carlo denominator evaluation uses the
same backend, `n_samples`, and `mc_seed` as the trajectory, without advancing
the progress bar.

#### OHV results and diagnostics

The return value has shape `Generations × Runs`, metric name
`"Ordinal Hypervolume (Raw)"` or `"Ordinal Hypervolume (Relative)"`, and
higher-is-better semantics. Its diagnostics are:

| Key | Meaning |
|---|---|
| `metric_kind` | Stable identifier `ordinal_hypervolume`, used to select the OHV-specific report. |
| `ohv_backend` | `exact` or `monte_carlo`. |
| `ohv_mode_requested` | Public mode requested by the caller. |
| `ohv_n_samples`, `ohv_mc_seed` | Effective sampling settings, or `None` in exact mode. |
| `ohv_scale` | Effective scale: `raw` or `rel`. |
| `ohv_scale_denominator` | `None` for raw OHV; best individual final raw reference OHV for relative scaling. |
| `reference_names` | Disambiguated names of the sources defining the lattice. |
| `reference_points` | Number of pooled reference points, including duplicates. |
| `ordinal_level_counts` | Integer vector $[K_1,\ldots,K_M]$. |
| `ordinal_levels` | Copies of the actual sorted distinct values in every objective, making the ruler auditable. |
| `ordinal_reference_point` | Integer vector $[K_1,\ldots,K_M]$. |
| `ordinal_box_volume` | Product $\prod_j K_j$. |
| `raw_ohv_fraction_of_ordinal_box` | Per-run final valid OHV divided by the ordinal box volume; `NaN` where no generation was evaluated. This is diagnostic only and does not replace raw OHV. |

For directly comparable algorithms, use one common context explicitly:

```python
left = mb.metrics.ohv(exp1, ref=[exp1, exp2])
right = mb.metrics.ohv(exp2, ref=[exp1, exp2])

left_rel = mb.metrics.ohv(exp1, ref=[exp1, exp2], scale="rel")
right_rel = mb.metrics.ohv(exp2, ref=[exp1, exp2], scale="rel")
```

The public performance view establishes that shared reference automatically:

```python
mb.view.history(exp1, exp2, metric=mb.metrics.ohv, scale="rel")
```

The view supplies the same reference list to both calls, so they share the
ordinal lattice and relative denominator. Relative scaling and ordinal-box
coverage are distinct:

```text
OHV_rel      = OHV_raw / best individual final reference OHV
Raw OHV/OBox = OHV_raw / total ordinal box volume
```

Conventional HV remains the default of `mb.view.history()`.

#### Reference selection for distance metrics

GD, GD+, IGD, IGD+ and EMD compare against a finite reference, not the mathematical PF itself. With `ref=None`, these methods try an on-demand `optimal_front()` from the experiment or its source; if that is unavailable they can use the nondominated union of the evaluated final fronts. Raw arrays passed to GD, GD+, IGD or IGD+ without `ref` return NaN. Explicit reference sources are combined into a nondominated reference for trajectory inputs. Pass `ref=mop.rf.points` explicitly to use a calibrated RF and keep it common across compared experiments. `progress` controls the progress display.

#### **`mb.metrics.igd(exp, ref=None, gens=None, progress=True)`**
*   **Description**: Calculates Inverted Generational Distance.
*   **Arguments**:
    *   `exp`: Input data.
    *   `ref`: Optional finite reference (objective array or supported source). See the reference-selection convention below.
    *   `gens` (*int* or *slice*): Limit calculation to specific generation(s).
*   **Returns**: `MetricMatrix`.

#### **`mb.metrics.gd(exp, ref=None, gens=None, progress=True)`**
*   **Description**: Calculates Generational Distance.
*   **Arguments**:
    *   `exp`: Input data.
    *   `ref`: Optional finite reference (objective array or supported source). See the reference-selection convention below.
    *   `gens` (*int* or *slice*): Limit calculation to specific generation(s).
*   **Returns**: `MetricMatrix`.

#### **`mb.metrics.igdplus(exp, ref=None, gens=None, progress=True)`**
*   **Description**: Calculates Inverted Generational Distance Plus.
*   **Arguments**:
    *   `exp`: Input data.
    *   `ref`: Optional finite reference (objective array or supported source). See the reference-selection convention below.
    *   `gens` (*int* or *slice*): Limit calculation to specific generation(s).
*   **Returns**: `MetricMatrix`.

#### **`mb.metrics.gdplus(exp, ref=None, gens=None, progress=True)`**
*   **Description**: Calculates Generational Distance Plus.
*   **Arguments**:
    *   `exp`: Input data.
    *   `ref`: Optional finite reference (objective array or supported source). See the reference-selection convention below.
    *   `gens` (*int* or *slice*): Limit calculation to specific generation(s).
*   **Returns**: `MetricMatrix`.

#### **`mb.metrics.emd(exp, ref=None, gens=None, progress=True)`**
*   **Description**: Average of one-dimensional Wasserstein distances between corresponding objective marginals (a distributional proxy, not joint multivariate transport).
*   **Arguments**:
    *   `exp`: Input data.
    *   `ref`: Optional finite objective-space reference.
    *   `gens` (*int* or *slice*): Range of generations.
*   **Returns**: `MetricMatrix`.

### **6.2. Unified Metric Analysis API (`MetricMatrix`)**

Performance functions return a `MetricMatrix`, a multi-dimensional diagnostic object that encapsulates the generational trajectories across all experimental runs. It provides a formal, high-level interface for statistical analysis and temporal navigation.

#### **Indexing and Hierarchy**
The `MetricMatrix` indexing logic is strictly aligned with the `Experiment` hierarchy to preserve conceptual consistency. Every `MetricMatrix` follows a **Run-centric** indexing scheme:
*   **`mm[i]`**: Selects the temporal trajectory of **Run $i$** (consistent with `exp[i]`), including negative indices such as `mm[-1]`. Out-of-range integer indices raise `IndexError`. This operation returns a new `MetricMatrix` containing all generations for that specific run, preserving the object-oriented diagnostic capabilities.
*   **`len(mm)`**: Returns the number of **Runs** present in the dataset (consistent with `len(exp)`).

#### **Temporal vs. Cross-Sectional Selectors**
To distinguish between temporal trajectories and cross-sectional distributions, the following explicit selectors are provided:
*   **`.gen(n)`**: Returns a NumPy vector representing the distribution of all runs at generation $n$. By default, $n=-1$ selects the final experimental state.
*   **`.run(i=-1)`** (Selects the same run index as `mm[i]`, but returns a vector): Returns the complete trajectory (all generations) for run $i$ as a NumPy vector.

#### **Statistical Selectors (Academic Reductions)**
These methods reduce the multi-run distribution at a specific generation to a single representative scalar ($float$):
*   **`.mean(n=-1)`**: Computes the arithmetic mean across all runs at generation $n$.
*   **`.std(n=-1)`**: Computes the standard deviation at generation $n$, serving as a measure of algorithmic stability and reliability.
*   **`.best(n=-1)`**: Identifies the optimal performance value at generation $n$. This method is context-aware and selects the minimum for GD, GD+, IGD, IGD+, EMD (and names containing `spacing`) and the maximum otherwise, using finite values only. Reports use this same reduction.
*   **`.last`**: A property shortcut representing the mean performance at the final generation. The appropriate statistic for a scientific comparison depends on the research question.

#### **Advanced Numerical Access**
*   **`.values`**: Provides direct access to the underlying NumPy matrix of shape $(Generations, Runs)$.
*   **Polymorphic Casting**: If the `MetricMatrix` contains a single numerical value (e.g., after a reduction), it can be cast directly to a primitive float using `float(mm)` or formatted using standard numeric specifications (e.g., `f"{mm:.4f}"`).

**Example:**
```python
hv = mb.metrics.hv(exp)
final_gen_dist = hv.gen() # Distribution at final generation
first_run_traj = hv.run(0) # Trajectory of first run

# Single value case
val = mb.metrics.hv(exp.last_pop)
print(f"Final HV: {val:.4f}") 

# Plotting Metrics
mb.view.history(hv, mode='auto', show_bounds=True)
```

---

<a name="stats"></a>
## **7. Statistics (`mb.stats`)**

Utilities for robust non-parametric statistical analysis. Fully supports **Context-Aware Statistics** (takes `Experiment` objects, functions, or arrays).

### **The Rich Result Interface (`StatsResult`)**
The comparator and rank-analysis functions return rich results inheriting from `StatsResult`. `attainment()` returns an `AttainmentSurface` array, and `stats.emd()` returns a scalar. Reportable statistical results provide:
*   **`.report()` $\to$ `str`**: Returns a detailed narrative string. By default, it also displays the report appropriately for the environment.

---

### **7.1. Statistical Contrast**

#### **`mb.stats.perf_compare(data1, data2, method='ks', metric=None, gen=-1, alternative='two-sided', **kwargs)`**
*   **Description**: Unified performance comparator.
*   **Methods**:
    *   `method='mannwhitney'`: Mann-Whitney U (location shift).
    *   `method='ks'`: Kolmogorov-Smirnov (distribution match).
    *   `method='a12'`: Vargha-Delaney $\hat{A}_{12}$ (win probability/effect).
*   **Arguments**:
    *   `data1`, `data2`: Datasets to compare.
    *   `metric` (*callable*): Target performance metric.
    *   `gen` (*int*): Specific generation to snapshot.
*   **Returns**: `PerfCompareResult`.
*   **Interpretation of KS vs Mann–Whitney (issue #58)**: These are not interchangeable tests. Two-sample KS tests equality of the full distributions and can detect changes in shape/spread; Mann–Whitney U primarily measures probabilistic ordering/rank separation and is often interpreted as a location-shift test only under additional shape assumptions. It is statistically valid for one test to reject while the other does not. For example, with 20 zeros and 20 tens in sample A and 40 fours in sample B, the two-sided KS test rejects strongly while two-sided Mann–Whitney does not reject (equal rank-win probabilities).
*   **Non-rejection is not equivalence**: The current `method='ks'` decision label `match` means only `p >= alpha` (failure to reject equality), **not** evidence establishing equal or equivalent distributions. Likewise `no-significant-difference` for Mann–Whitney does not certify equality. The numeric p-values/statistics should be reported with this qualification. An equivalence claim needs its own prespecified margin and appropriate procedure.
*   **Semantic aliases**:
    *   `mb.stats.perf_shift(...)` == `mb.stats.perf_compare(..., method='mannwhitney')`
    *   `mb.stats.perf_match(...)` == `mb.stats.perf_compare(..., method='ks')`
    *   `mb.stats.perf_win(...)` == `mb.stats.perf_compare(..., method='a12')`

### **`mb.stats.topo_compare(*args, space='objs', axes=None, method='ks', alpha=None, threshold=None, **kwargs)`**
Compares marginal distributions along selected axes; non-rejection does not establish topological equivalence.
*   **Args**:
    *   `*args`: Two or more datasets (`Experiment`, `Run`, `Population` or `SmartArray`).
    *   `space` (*str*): `'objs'` or `'vars'`. Defaults to `'objs'`.
    *   `axes` (*list*): Specific indices to test.
    *   `method` (*str*): 
        *   `'ks'`: **Kolmogorov-Smirnov** test (Default).
        *   `'anderson'`: **Anderson-Darling k-sample** test.
        *   `'emd'`: **Earth Mover's Distance** (Wasserstein Metric).
*   **Returns**: `DistMatchResult`.
*   **Semantic aliases**:
    *   `mb.stats.topo_match(...)` == `mb.stats.topo_compare(..., method='ks')`
    *   `mb.stats.topo_tail(...)` == `mb.stats.topo_compare(..., method='anderson')`
    *   `mb.stats.topo_shift(...)` == `mb.stats.topo_compare(..., method='emd')`
*   **`topo_shift` default threshold**:
    *   If omitted, `threshold=mb.defaults.displacement_threshold` (current default: `0.1`).

### **`mb.stats.attainment(source, level=0.5)`**
Calculates the attainment surface at the requested probability `level`.
*   **Methodology**: Grounded in **Empirical Attainment Functions (EAF)**.
*   **Three or more objectives**: The boundary is approximated by considering only points in the observed fronts. An empty result does not imply that the region attained at the requested level is empty. `mb.view.bands` and `mb.view.gap` inherit this limitation.
*   **Returns**: `AttainmentSurface` (SmartArray subclass). Can be plotted using `mb.view.topology`.

### **`mb.stats.attainment_gap(exp1, exp2, level=0.5, workers=0)`**
Calculates the spatial Gap in attainment between two groups.
*   **Methodology**: Based on **EAF Difference** analysis. In three or more objectives, comparisons use the same observed-point approximation as `attainment`.
*   **`workers`**: Accepted for compatibility but ignored. The calculation is serial.
*   **Returns**: `AttainmentDiff` object.

### **`mb.stats.ranks(*args, gen=-1)`**
Performs **Rank Structure** analysis based on Pareto dominance.
*   **Returns**: `RankCompareResult`.
*   **Canonical view**: `mb.view.ranks(result)`

### **`mb.stats.strata(*args, metric=None, mode='collective', gen=-1, **kwargs)`**
Performs **Strata Distribution** analysis, summarizing rank-wise quality with the chosen metric.
*   **Returns**: `StrataCompareResult`.
*   **Canonical view**: `mb.view.strata(result)`
*   **Ontology note**: uses the internal layer decomposition as its structural base.

### **`mb.stats.tiers(data, other=None, gen=-1)`**
Performs **Tier Duel** analysis between two groups in a shared rank system, or returns an existing `TierResult` if supplied alone.
*   **Returns**: `TierResult`.
*   **Canonical view**: `mb.view.tiers(result)`

### **`mb.stats.emd(strat1, strat2)`**
Computes the **Earth Mover's Distance** between two strata profiles.


---

<a name="reportable"></a>
## **8. The Reporting Contract (`Reportable`)**

MoeaBench enforces a **Standardized Reporting Interface**. Every analytical object (`Experiment`, `MetricMatrix`, `StatsResult`) inherits from the `Reportable` mixin.

### **The Interface**
*   **`.report(show=True, **kwargs) \to str`**: Returns a detailed technical narrative explaining the object's context, data, and scientific meaning.
    *   **`show=True` (Default)**: Automatically detects the environment (Console vs. Jupyter) and displays the report.
    *   **`show=False`**: Silent mode; only returns the string without printing.
    *   Additional keywords are type-specific. For example, some diagnostic results support `full=True`; `full` is not a universal `Reportable` argument.

### **Participating Objects**
1.  **`mb.experiment`**: Summarizes the experimental protocol (MOP, MOEA, Status).
2.  **`mb.metrics.MetricMatrix`**: Summarizes mathematical performance, search dynamics, and stochastic stability.
3.  **Statistical result objects**: Summarize hypothesis tests, rank structure, strata distribution, tier duels, and topological matching. Obtain them from the corresponding `mb.stats` functions.

> [!NOTE]
> **Transparency Policy (Explainable Verdicts)**
> As of v0.7.7, all narrative reports explicitly state the decision criteria for qualitative judgments.
> *   **Stability**: Shows Coefficient of Variation (e.g., `CV=0.01 < 0.05`).
> *   **Stratification**: Explicitly states displacement depth trigger (`> 10%`).
> *   **Statistics**: Clarifies significance (`p < 0.05`) and effect size thresholds.

The output is something like:

```text
Rank Structure Report

Data             | Depth | Pressure
--------------------------------------
NSGA-II on DTLZ2 |     3 |   0.9412
```

---

<a name="system"></a>
## **9. System Utilities (`mb.system`)**

The `system` module provides utilities for environmental inspection.

### **`mb.system.check_dependencies()`**
Prints import availability for the checked dependencies and MOEA engines (`pymoo`, `deap`); returns `None`. This is not numerical certification.

### **`mb.system.info(show=True)`**
Returns a dictionary with environment metadata used for scientific reproducibility and optionally displays it immediately.
*   **show** (*bool*): If `True` (default), prints/renders the environment summary. If `False`, returns the dictionary silently.
*   **Returns**: `dict` with fields such as MoeaBench version, Python version, NumPy version, platform, and timestamp.

### **`mb.system.export_objectives(data, filename=None)`**
Exports final objective data to CSV (`f1`, `f2`, …). For experiments, concatenates individual final fronts rather than computing the global nondominated union; use `exp.front()` to export that union explicitly. For population inputs exports feasible objectives.
*   **data**: `experiment`, `Run`, `Population`, or objective array.
*   **filename**: Optional output path.
*   **Returns**: `None`; displays the path written.

### **`mb.system.export_variables(data, filename=None)`**
Exports decision variables to CSV (`x1`, `x2`, …).
*   **data**: `experiment`, `Run`, `Population`, or decision array. For an experiment, concatenates the final nondominated decision rows from each run in the same order as `export_objectives(exp)`; for a run, exports `run.set()`. Population and array inputs export the supplied decision rows. Use `exp.set()` to export global nondominated decisions explicitly. An experiment without runs emits a warning and writes no file.
*   **filename**: Optional output path.
*   **Returns**: `None`; displays the path written.

### **`mb.system.version(show=True)`**
Returns the current library version string.
*   **show** (*bool*): If `True` (default), prints the version banner to terminal/notebook and returns the version string. If `False`, returns the version silently.

### Environment verification

| Operation | Behavior and return |
| --- | --- |
| `verify_version(show=True, force=False)` | Compares installed versions with the certified manifest; returns status and differences. A mismatch is not a numerical failure. |
| `verify_stability(show=True, atol=1e-12, rtol=1e-8)` | Explicitly executes installed numerical stability checks and returns results; does not modify certified records. |
| `verify_experiment(exp, show=True)` | Compares current and recorded experiment environments and returns status/differences. |
| `verification_status(exp=None)` | Returns the verification summary without running checks. |
| `certification_history()` | Reads immutable numerical certification records packaged with the release. |
| `matching_certified_environments()` | Lists exact environment-version matches; does not prove numerical identity. |

See [reproducibility.md](reproducibility.md) for technical background.

### **`mb.system.output(text, markdown=None)`**
Environment-aware output helper used by non-report utilities.
*   **text**: Plain-text fallback for terminal output.
*   **markdown**: Optional notebook-specific Markdown rendering.
*   **Returns**: The plain-text string that was emitted.

---

<a name="persistence"></a>
## **10. Persistence & Data Format**

MoeaBench uses a standardized ZIP-based persistence format. Archives preserve both the serialized experiment state and human/machine-readable provenance.

An existing archive is replaced only after its replacement has been written successfully. The experiment configuration must be serializable: for example, a stop callback defined as a lambda or local function can cause `save()` to fail.

**Load experiment archives only from sources you trust.** Every `load()` mode deserializes `Moeabench.joblib`, even when restoring only configuration or data. If you only need numeric results, use the CSV exports instead of deserializing the experiment.

### **Experiment Interface**
Any mode other than `all`, `config` or `data` raises `ValueError` before the archive is opened or written.

*   **`.save(path, mode='all')`**:
    *   `all`: Persists the experimental recipe and execution payload.
    *   `config`: Persists the configured experiment without stored runs.
    *   `data`: Produces an archive containing the serialized experiment and data artifacts; when loaded with `mode='data'`, only execution runs/results are imported into the receiving experiment.
*   **`.load(path, mode='all')`**:
    *   `all`: Restores the serialized experiment state.
    *   `config`: Restores configuration while preserving runs already present in the receiving object.
    *   `data`: Restores runs/results without replacing the receiving object's configuration.

### **File Structure (inside ZIP)**
The v2 archive always contains:

1.  `Moeabench.joblib`: Serialized experiment state used for restoration.
2.  `metadata.json`: Machine-readable scientific provenance and experiment context.
3.  `README.md`: Human-readable scientific metadata and configuration summary, including SPDX metadata from the experiment.

When the selected save mode includes execution data and runs are available, it additionally contains:

4.  `result.csv`: Global non-dominated final approximation, when it can be generated.
5.  `pof.csv`: On-demand MOP sample from `pf(500)`, when available; this is not the calibrated RF. Calibrated reference state is retained in the serialized MOP.

### **`metadata.json` contract**
The archive records the MoeaBench version, Python/platform information, dependency versions when available, and the UTC export timestamp (`provenance.timestamp_utc`). The environment that produced the results is recorded separately in `context.execution_environment` when available. The experiment context also includes the experiment name, `author`, `license`, `created_at`, year/year override, persistence mode, MOP/MOEA identities, stop policy, repeat setting, and per-run `seed` and `component_seeds` metadata.

A newly created experiment therefore persists `author="Public domain"` and `license="CC0-1.0"` unless those properties were explicitly replaced. These are the experiment's actual stored values, not persistence-time substitutions.

---

<a name="extensibility"></a>
## **11. Extensibility (Plugin API)**

MoeaBench is designed as a **host framework**. By inheriting from our base classes, your custom logic becomes a "first-class citizen," gaining instant access to the entire analytical suite (metrics, persistence, and specialized plots). The framework employs a host-guest plugin architecture where custom extensions integrate seamlessly with the core logic.

### **11.1. BaseMop (`mb.mops.BaseMop`)**
The abstract skeleton for all problem plugins. To create a new problem, you must inherit from this class and implement its core mathematical definitions.

**Core mathematical contract:**

* `__init__(self, **kwargs)`: call the base initializer with the objective count `M`, decision count `N` and bounds `xl`, `xu`. Bounds may be scalars or have `N` entries, default to `[0, 1]`, and must be finite with `xl < xu`; built-in MOEAs search within them. Custom MOEAs can read them with `self.get_bounds()`.
* `evaluation(self, X, n_ieq_constr=0)`: vectorized evaluation of a population matrix of shape `(population, N)`. Return `{'F': objectives}`, with objective shape `(population, M)`. The optional constraint-count argument is passed by the solver interface. For constrained problems, also implement `get_n_ieq_constr()` and return aligned `G` inequalities when requested, using `G <= 0` for feasibility.
* `ps(self, n_points=100)`: optional, strongly recommended finite decision-reference sampler. An unimplemented method raises `NotImplementedError`; a sample need not be complete or contain exactly the requested number of distinct objectives.
* `pf(self, n_points=100)`: by default evaluates `ps()` to produce an objective-space sample. An objective-only override is supported. Neither operation calibrates or persists a reference.

**Example: A Simple Convex Problem**
```python
import numpy as np
import moeabench as mb

class MyConvexProblem(mb.mops.BaseMop):
    def __init__(self):
        # 2 Objectives, 10 Variables, variables in range [0, 1]
        super().__init__(M=2, N=10, xl=0.0, xu=1.0)

    def evaluation(self, X, n_ieq_constr=0):
        # f1: simply the first variable
        f1 = X[:, 0]
        # f2: convex transformation (ZDT1-style)
        g = 1 + 9 * np.mean(X[:, 1:], axis=1)
        f2 = g * (1 - np.sqrt(f1 / g))
        
        return {'F': np.column_stack([f1, f2])}
```

### **11.2. Custom MOEAs (`mb.moeas.BaseMoea`)**
To wrap your own search algorithm, inherit from `BaseMoea`. This ensures that your solver integrates with the `Experiment.run()` lifecycle, including automatic seed management and result persistence.

**The Contract:**
*   **`evaluation(self, seed=None)`**: The search entry point. If `seed` is an explicit parameter, `exp.run()` passes the scheduled run seed. Otherwise it calls `evaluation()` without arguments; the plugin must manage randomness accordingly.
*   **Data Return**: Return the seven-element tuple `(F_gens, X_gens, F_final, F_nd_history, X_nd_history, F_dom_history, X_dom_history)` of aligned histories and final objectives. Each history is a list of generation matrices. For constrained problems the framework reconstructs scientific objective and feasibility histories from aligned decisions.

**Example: A Random Search Skeleton**
```python
import moeabench as mb
import numpy as np

class RandomSearch(mb.moeas.BaseMoea):
    def evaluation(self, seed=None):
        from moeabench.core.run import Population

        mop = self.get_problem()
        rng = np.random.default_rng(seed)
        X = rng.uniform(mop.xl, mop.xu, (self.population, mop.N))
        F = self.evaluation_benchmark(X)["F"]
        pop = Population(F, X)
        nd, dom = pop.non_dominated(), pop.dominated()
        return ([F], [X], F, [nd.objs], [nd.vars],
                [dom.objs], [dom.vars])

# One-generation example for an unconstrained problem.
mop = mb.mops.DTLZ2(M=3)
algo = RandomSearch(problem=None, population=100, generations=1)
exp = mb.experiment(mop=mop, moea=algo)
exp.run()
```
> [!TIP]
> For a detailed walkthrough on implementing and using custom plugins, see **`examples/example_05.py`**.

---

<a name="references"></a>
## **12. References**
For benchmark geometry and configuration, see [mops.md](mops.md). For mathematical derivations and evidence, see [rf.md](rf.md).

*   **[DTLZ]** K. Deb, L. Thiele, M. Laumanns, and E. Zitzler. "[Scalable multi-objective optimization test problems](https://doi.org/10.1109/CEC.2002.1007032)." Proc. IEEE Congress on Evolutionary Computation (CEC), 2002.
*   **[DPF]** L. Zhen, M. Li, R. Cheng, D. Peng, and X. Yao. "[Multiobjective test problems with degenerate Pareto fronts](https://doi.org/10.48550/arXiv.1806.02706)." IEEE Transactions on Evolutionary Computation, vol. 22, no. 5, 2018.

## **13. API Status**

The documentation above reflects the public API prepared for version 1.0.0:

- `mb.view` exposes only canonical chart names (`topology`, `bands`, `gap`, `density`, `history`, `spread`, `ranks`, `strata`, `tiers`).
- `mb.stats` uses canonical comparators (`perf_compare`, `topo_compare`) and method aliases (`perf_shift`, `perf_match`, `perf_win`, `topo_match`, `topo_shift`, `topo_tail`).
- For reportable analysis objects use `report(show=True, **kwargs)` rather than legacy `summary()` reporting wrappers. Structured reference assessments still expose `summary()`. Type-specific options such as `full=True` are documented only for result classes that implement them.


