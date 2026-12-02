# GT investigation: visual atlas

Historical reconstruction from recorded investigation summaries. Values below are rounded historical observations, not newly executed experiments. Original artifacts and scripts must be cross-checked before treating these as certified evidence.

## DTLZ1 and DTLZ2 sampling (issue #119)

256 points. Mean distance and largest gap as reported in the November 19 investigation.

| Problem | Method | Mean distance | Largest gap |
|---|---|---:|---:|
| DTLZ1 | Original | .00129034 | .00927234 |
| DTLZ1 | FPS | .00069747 | .00273359 |
| DTLZ1 | Regular grid with extremes | .00069324 | .00138648 |
| DTLZ2 | Original | .0015400 | .0030800 |
| DTLZ2 | FPS | .0015478 | .0057831 |

```mermaid
xychart-beta
    title "DTLZ1 sampling diagnostics"
    x-axis ["Original", "FPS", "Regular"]
    y-axis "Distance" 0 --> 0.01
    bar [0.00927234, 0.00273359, 0.00138648]
    line [0.00129034, 0.00069747, 0.00069324]
```

Bars: largest gap; line: mean distance.

```mermaid
xychart-beta
    title "DTLZ2 sampling diagnostics"
    x-axis ["Original", "FPS"]
    y-axis "Distance" 0 --> 0.006
    bar [0.0030800, 0.0057831]
    line [0.0015400, 0.0015478]
```

## Historical 72-scenario audit (PR #152)

Selected reported M=5 worst-gap comparisons. First bar series: original; second: alternative.

```mermaid
xychart-beta
    title "Selected worst-gap comparisons"
    x-axis ["DTLZ1", "DTLZ2", "DTLZ7", "DTLZ9", "DPF2"]
    y-axis "Gap" 0 --> 1
    bar [0.1853, 0.3990, 0.6437, 0.0095, 0.8858]
    bar [0.1317, 0.2894, 0.5015, 0.0024, 0.3531]
```

## DTLZ5/6 final-selected original M4 K1 N16 membership

Source: [classification CI](https://github.com/monacofj/moeabench/actions/runs/46194998452).

```mermaid
xychart-beta
    title "Globally Pareto-optimal and dominated rows"
    x-axis ["DTLZ5", "DTLZ6"]
    y-axis "Rows" 0 --> 16
    bar [15, 14]
    bar [1, 2]
```

First series: globally Pareto-optimal; second: dominated. No unverified rows.

## Related plots

- [Constructive sampling resolution, IGD and IGD+](dtlz56-m4-coverage-resolution.md)
- [Continuous coverage bounds and runtime](dtlz56-m4-continuous-coverage-results.md)
- [Mathematical specification and historical evidence](../gt.md)

## Outstanding recovery

Verify historical sampling metric definitions and source artifacts; recover geometry plots, dominance margins, complete 72-scenario results, MOEA indicator comparisons, and earlier coverage convergence plots. This is a partial atlas, not a claim that all original conversation figures have been recovered.


## Three-component continuous subset coverage

Source: [GT specification](../gt.md), section "Validated raw-L1 geometry-aware proved-only alternative for BOTH original problems". These are upper bounds for the union of three proved continuous PF subsets, not the entire PF.

| Problem | Original | Proof-gated raw-L1 alternative |
|---|---:|---:|
| DTLZ5 | 0.6076874658835237 | 0.5236136309410238 |
| DTLZ6 | 0.9621471362242676 | 0.8774718649125421 |

```mermaid
xychart-beta
    title "Three-component coverage upper bounds"
    x-axis ["DTLZ5", "DTLZ6"]
    y-axis "Raw L2 upper bound" 0 --> 1
    bar [0.6076874658835237, 0.9621471362242676]
    bar [0.5236136309410238, 0.8774718649125421]
```

First series: original; second: proof-gated raw-L1 selection. The original sets contain dominated points. The selection criterion is raw L1, whereas the reported covering bounds use raw L2.


## DPF5 historical evaluator and sampler diagnostics

Source: [GT specification](../gt.md), sections 7.2, 7.3 and 8.1.

```mermaid
xychart-beta
    title "DPF5 M3 D2 effective cardinality"
    x-axis ["N128", "N512"]
    y-axis "Count" 0 --> 512
    bar [128, 512]
    bar [121, 484]
    bar [51, 190]
    bar [51, 169]
```

Series in order: requested decisions, returned decisions, unique objectives under audited evaluator, unique objectives under published equations.

```mermaid
xychart-beta
    title "DPF5 M5 D2 sample-relative dominance"
    x-axis ["Audited evaluator", "Published equations"]
    y-axis "Dominated rows" 0 --> 512
    bar [462, 0]
```

Same 512 decisions in both evaluations. This isolates the evaluator defect from sampling geometry.

```mermaid
xychart-beta
    title "DPF5 observed same-branch maximum nearest distance"
    x-axis ["M3 D2", "M5 D2", "M6 D3", "M6 D4"]
    y-axis "Euclidean distance" 0 --> 0.5
    bar [0.07854, 0.32301, 0.49741, 0.49741]
    bar [0.03738, 0.01118, 0.09446, 0.18339]
```

First series: P; second: D. Requested budget 512. Independent finite probes, not certified continuous upper bounds.

```mermaid
xychart-beta
    title "DPF5 observed same-branch median nearest distance"
    x-axis ["M3 D2", "M5 D2", "M6 D3", "M6 D4"]
    y-axis "Euclidean distance" 0 --> 0.17
    bar [0.02977, 0.12904, 0.16216, 0.16216]
    bar [0.01596, 0.00128, 0.02042, 0.04946]
```

Same series and experimental conditions as the preceding chart.


## DPF3 ordered thresholds and angular-grid coverage

Source: [GT specification](../gt.md), sections 4 and 5.

```mermaid
xychart-beta
    title "DPF3 maximum observed coordinate discrepancy"
    x-axis ["M3 D2", "M5 D2", "M6 D3", "M7 D4"]
    y-axis "Absolute difference" 0 --> 0.4
    bar [0, 0.3844009575, 0.3844009575, 0.3844009575]
```

Identical zero-gap decisions evaluated with the historical implementation and independent published equations. Finite-sample maxima, not universal error bounds.

```mermaid
xychart-beta
    title "DPF3 angular-grid cardinality"
    x-axis ["D3 q5", "D3 q9", "D4 q4", "D4 q7"]
    y-axis "Count" 0 --> 350
    bar [25, 81, 64, 343]
    bar [23, 75, 45, 266]
```

First series: decision rows; second: distinct float64 objective vectors. Here q denotes values per angle. M=5 for D=3 and M=6 for D=4.

```mermaid
xychart-beta
    title "DPF3 continuous angular-grid covering bounds"
    x-axis ["D3 q5", "D3 q9", "D4 q4", "D4 q7"]
    y-axis "Upper bound (rounded)" 0 --> 0.5
    bar [0.277680, 0.138840, 0.453450, 0.226725]
```

The mathematical bound applies to the continuous published PF under the ordered-threshold assumptions; the displayed values are rounded as in the source table. Numerical uniqueness is not mathematical uniqueness.


## Historical DPF4 and DTLZ8 diagnostics

Recovered from investigation summaries dated 2026-11-21 (issue #140). Rounded historical observations; original artifacts and scripts have not yet been independently cross-checked. These do not describe the corrected implementation.

```mermaid
xychart-beta
    title "DPF4 observed maximum coordinate discrepancy"
    x-axis ["M3 D2", "M5 D2", "M6 D3", "M7 D4"]
    y-axis "Absolute difference" 0 --> 0.6
    bar [0, 0.50967, 0.50967, 0.50967]
```

Historical comparison against published equations. Unordered thresholds were identified; a separate cancellation diagnostic at x1=1e-10 yielded zero instead of approximately 1.52e-40.

```mermaid
xychart-beta
    title "DTLZ8 M4 historical alternative cardinality"
    x-axis ["N64", "N128", "N512"]
    y-axis "Count" 0 --> 512
    bar [64, 128, 512]
    bar [64, 122, 491]
    bar [56, 112, 469]
```

Series: requested decisions, returned decisions, distinct objectives.

```mermaid
xychart-beta
    title "DTLZ8 historical static reference limit"
    x-axis ["N2000", "N10000"]
    y-axis "Count" 0 --> 10000
    bar [2000, 10000]
    bar [1000, 1000]
```

First series: requested; second: returned. Historical correction tracked in PR #146. Further source verification is required.


## Historical indicator sensitivity to GT changes

Recovered from investigation reports, not independently replayed in this atlas. See [PR 152](https://github.com/monacofj/moeabench/pull/152) and [PR 154](https://github.com/monacofj/moeabench/pull/154).

```mermaid
xychart-beta
    title "Raw IGD+ sensitivity, M5"
    x-axis ["DTLZ2", "DTLZ4", "DTLZ7", "DPF2"]
    y-axis "Raw IGD+" 0 --> 0.6
    bar [0.210979, 0.519218, 0.128167, 0.045382]
    bar [0.219204, 0.482486, 0.127164, 0.042228]
```

First series: GT budget 128; second: expanded reference, as reported in PR 152 investigation summary. Exact expanded budget must be checked against the source. PR 154 separately reported 16 real NSGA-II/SPEA2 fronts and 24 comparisons at two GT resolutions, with numerical IGD/IGD+ changes but no strict ranking reversal in those comparisons.

```mermaid
xychart-beta
    title "Median absolute-HV variation, GT 512 versus 1024"
    x-axis ["Original", "FPS", "FPS+Voronoi"]
    y-axis "Reported variation" 0 --> 0.016
    bar [0.01092, 0.00417, 0.00772]
    bar [0.01497, 0.00872, 0.01221]
```

First series: DTLZ1; second: DTLZ2. Historical November 19 experiment with fixed NSGA-II populations. Historical HV semantics and experimental artifacts require verification; do not interpret as current API certification.

| DPF5 configuration | Reported delta IGD | Delta IGD+ | Delta relative HV |
|---|---:|---:|---:|
| M3 D2 | approximately 0 | approximately 0 | approximately 0 |
| M5 D2 | +0.02731 | +0.00270 | +0.02663 |
| M6 D3 | +0.00967 | -0.00020 | +0.00562 |
| M6 D4 | +0.01539 | +0.00017 | +0.00281 |

Exploratory paired comparison, fixed 16-point objective population, GT 64, seed 101, November 19. Normalization and delta direction require source verification. GT was not certified.

```mermaid
xychart-beta
    title "DPF5 historical indicator deltas"
    x-axis ["M3 D2", "M5 D2", "M6 D3", "M6 D4"]
    y-axis "Reported delta" -0.005 --> 0.03
    bar [0, 0.02731, 0.00967, 0.01539]
    bar [0, 0.00270, -0.00020, 0.00017]
    bar [0, 0.02663, 0.00562, 0.00281]
```

Series: IGD, IGD+, relative HV. Approximate zeros shown as zero.

### Dimensional membership time and continuous coverage

[Membership audit time](figures/2026-12-02-dtlz56-dimensional-membership-time.svg)
shows the summed certification chunk times for each configuration in run 46929979199.
[Continuous covering-radius brackets](figures/2026-12-02-dtlz56-local-cover.svg)
show the local replay at 97e8f7f with K=1, n=128 and 256 subdivisions.
