# Local reference execution performance — issue #226

## Research question

Does using the maintainer's workstation reduce elapsed time for reference
verification and independent scientific jobs? Which costs are computation,
container setup and resource contention?

Existing observations are not a controlled local/hosted comparison:
1858 basic checks took 60.2 s locally (e43ae22), and 44.71 s on
[hosted run 47661854811](https://github.com/monacofj/moeabench/actions/runs/47661854811).
The earlier [paired experiment](https://github.com/monacofj/moeabench/actions/runs/47326481023)
measured median Podman/native ratios 1.007363 for solver computation
and 1.716556 for end-to-end short processes. No conclusion about workstation
scaling follows from those measurements alone.

## Initial matched workload protocol

Use the same committed revision and hash-pinned reference dependencies on
both machines. The diagnostic workload is the existing pymoo NSGA-II /
DTLZ2 benchmark (population 128, 100 generations, eight fixed seeds
22601–22608), not the accepted release certification experiment.

Run one warm-up, then three repetitions of eight independent jobs for
each feasible worker count (1, 2, 4, 8 and the effective cap). Alternate
the ordering by repetition. Bound workers by affinity, CPU quota and a
conservative memory allowance; do not increase BLAS thread count.
Compare sorted-front SHA-256, point count, seed and numerical library
profile for every job across worker counts; mismatch invalidates speedup
interpretation. Report individual solver time, batch wall time, median
speedup, resource information and host telemetry. The shell wrapper records
image build time and total container time separately. Compare only
matching revisions, workload and lock digests and output signatures.
Hosted and local image IDs may differ for separately built pinned images.

Run on a clean committed checkout:

```bash
bash tests/runner/benchmark-scaling.sh
```

Optional BENCH_WORKERS, BENCH_REPEATS (1–5), BENCH_OUTPUT. The output
directory contains scaling.json, timing.json, telemetry.json and local
build logs. Use the same script in hosted CI. No evidence is automatically
published from this diagnostic local command; review the three JSON files
before transferring them. No credentials, raw logs or private keys need
to be transferred.

## Acceptance limits

This study is infrastructure qualification, not a release certificate.
It does not establish equivalence of the full DTLZ5/6 dimensional audit
or the formal six-case statistical performance protocol. Those require
separate worker-count qualification before enabling parallel execution
in scientific certification. Preserve the original pilot and confirmatory
seeds, ordering, statistical design, numerical references and single-thread
kernels. PR #212 remains paused.

## Results

### Hosted reference measurement — 2026-12-06

[Run 47664539491](https://github.com/monacofj/moeabench/actions/runs/47664539491),
PR head `f0634939be14cd424bc4f3e443e20c9792a63553`.
[Artifact 15994540517](https://github.com/monacofj/moeabench/actions/runs/47664539491/artifacts/15994540517),
ZIP SHA-256 `c07fc835a2b682698283696c3eb2a98f9789fbcff7b6814fb227f4e30f2f181c`.

The GitHub runner permitted worker counts 1, 2 and 4. The workflow logs
recorded the following batch wall times (eight independent jobs each).

| Workers | Rep 1 (s) | Rep 2 (s) | Rep 3 (s) | Median (s) | Speedup | Parallel efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.336 | 7.160 | 6.983 | 7.160 | 1.000 | 100% |
| 2 | 3.744 | 3.614 | 3.563 | 3.614 | 1.981 | 99.1% |
| 4 | 2.794 | 2.855 | 2.764 | 2.794 | 2.563 | 64.1% |

All nine batches (72 measured workload executions) reported matching
sorted-front hashes, point counts, seed and numerical library profile
against the first sequential batch. The four-worker batch reduced
median elapsed time by approximately 61%. This is a workload-specific
qualification result, not a general scientific equivalence claim.

![Hosted batch wall time and speedup](local-reference-performance-226-hosted.svg)

The numbers above are from the workflow logs, rounded to milliseconds;
the raw JSON artifact is retained by GitHub Actions. The companion
Podman qualification and routine CI checks also passed. The benchmark
does not yet establish the workstation's absolute or relative performance.
The local measurement must use the exact tested source revision recorded
in the hosted scaling.json (the synthetic PR merge commit), or verify
matching content and benchmark/lock digests if testing an equivalent
head checkout. Preserve evidence of that distinction.

### Workstation measurement

Two maintainer runs on Ryzen 7 5800H (16 logical CPUs), source
`f0634939be14cd424bc4f3e443e20c9792a63553`, same pinned image,
workload and lock digests. Balanced and Performance each reported MATCHED
for all 96 executions. The eight seed-specific objective hashes agree
between both local runs.

| Workers | Balanced median (s) | Performance median (s) | Hosted median (s) |
|---:|---:|---:|---:|
| 1 | 9.213457 | 9.189877 | 7.160 |
| 2 | 4.867363 | 4.938283 | 3.614 |
| 4 | 2.617532 | 2.627853 | 2.794 |
| 8 | 1.505180 | 1.497525 | — |

Balanced speedup: 6.121x at eight workers; Performance: 6.137x.
Balanced mean/peak temperature: 88.29/91.88 C; Performance:
91.79/96.12 C. Cached build: 0.489/0.362 s; total: 57.502/57.739 s.
The maintainer reported acceptable host responsiveness with eight workers
during the short benchmark. No swap or memory pressure was recorded.
Performance profile yielded no practically meaningful timing gain in this
short paired observation; Balanced is preferred. Sustained responsiveness
and temperature are not yet qualified. Hosted/local hash comparison is confirmed below; timing comparisons remain descriptive.

![Local scaling comparison](local-reference-performance-226-local.svg)

### Adaptive execution policy

Default JOBS=auto reserves half the effective logical CPU capacity
(round down, minimum one). Bound by affinity, visible cgroup CPU quota,
task count and a conservative 2 GiB per worker estimate using available
host/cgroup memory. Explicit positive JOBS overrides the half-CPU rule,
not the resource caps. This is a planning heuristic, not hard isolation
or a guarantee of responsiveness. Maintain single-thread numerical kernels.
The policy yields eight workers on the measured workstation when enough
tasks and memory are available. Do not enable parallel performance
certification until worker-count equivalence is separately qualified.

### Performance certification implementation

The runner selects the same adaptive budget for the explicit performance
scope. Direct Python API and historical baseline generation remain
sequential by default. Spawned worker interpreters reuse an independent
process pool; map preserves seed order, and each pilot batch is complete
before the unchanged confirmatory sample-size decision. Existing numerical
certificate gates, historical references and statistical acceptance
criteria are preserved. Worker count is recorded in new certificate
provenance. The separate diagnostic qualification compares all 384
planned observations (IGD+, GD+, EMD, front size and seed) and the actual
six adaptive reports exactly, without issuing a release certificate.
Parallel deployment remains conditional on successful qualification.

First qualification attempt [47667979179](https://github.com/monacofj/moeabench/actions/runs/47667979179)
stopped before any measurement: the formal certificate environment gate
correctly rejected candidate 1.0.0 versus the historical certified 0.18.0.
The diagnostic now checks every non-package dependency and effective
numerical kernels, records both fingerprints and does not issue a
certificate. The production certificate gate remains unchanged.

### Independent artifact review — 2026-12-06

[Scaling run 47668203815](https://github.com/monacofj/moeabench/actions/runs/47668203815),
[artifact 15995970230](https://github.com/monacofj/moeabench/actions/runs/47668203815/artifacts/15995970230),
ZIP SHA-256 `2b9cb4cc66ca5540451e199d40d58ffba294daa46e0afcffe151d765f5f394da`.
Downloaded bytes independently hashed and parsed. Exact hosted head
`29c15006599187216ec7a662e05647ed21737723`; local head f063493.
Both local profiles and this hosted run share workload SHA-256
`4507491585dceab74dc48b846efc673dbdbeefa864d34baee3b9419bd5c4028a`
and lock SHA-256
`15aed6baabce62a2ec36f07c7d24a3a1391e5745604fd4b48316e12b4dedd3cc`.
All 264 measured observations across the three runs match the eight
seed-specific front hashes, cardinalities and numerical threadpool
signatures. This establishes equivalence for this diagnostic across
machines and profiles, not identical full source revisions.
The second hosted medians (1/2/4 workers) were 12.118/6.193/5.205 s,
illustrating hosted timing variability; the earlier hosted measurement
remains separately recorded. Neither comparison isolates CPU model effects.

[Performance qualification run 47668203821](https://github.com/monacofj/moeabench/actions/runs/47668203821),
[artifact 15995817715](https://github.com/monacofj/moeabench/actions/runs/47668203821/artifacts/15995817715),
ZIP SHA-256 `2182653dd119029f5bdebb3e41b80f6443f91289c1ec0b9b829ba165213a1bcb`.
Downloaded bytes independently hashed and parsed. Four workers, exact
candidate head bound by Actions run/checkout provenance (the container
has no git executable, hence its internal revision is unavailable).
Baseline SHA-256 `6a1b1f145c300be69b98571122067acf6934f7518d2394ee9a0c8250984e74c9`.
Every one of the 384 paired observations matched exactly, as did all six
adaptive reports (eight pilot and eight confirmatory seeds per case).
No formal certificate was emitted.

| Case | Serial (s) | Four workers (s) |
|---|---:|---:|
| DTLZ2 NSGA-II | 45.077 | 23.754 |
| DTLZ2 NSGA-III | 52.592 | 22.865 |
| DTLZ2 MOEA/D | 135.483 | 62.301 |
| DTLZ7 NSGA-II | 43.960 | 20.445 |
| DTLZ7 NSGA-III | 52.308 | 22.827 |
| DPF1 NSGA-III | 51.825 | 22.203 |
| Total | 381.246 | 174.394 |

The full-observation batches took 54.26% less elapsed time (2.186x).
![Performance protocol scaling](local-reference-performance-226-protocol.svg)

The local eight-worker equivalence and sustained responsiveness check
for the actual performance protocol is still required. This diagnostic
does not qualify DTLZ5/6 GT audits or certify a release.

### Local sustained qualification

Run `bash tests/runner/qualify-performance-local.sh` from a clean committed
checkout with the Balanced host profile. JOBS=auto selects the resource
budget; the diagnostic reports the actual worker count. The wrapper records
exact archive revision, image, power profile, timing, telemetry and the
complete observation/report comparison. It does not publish or certify.
Review host responsiveness during the run and return qualification.json,
telemetry.json and timing.json, including any observed usability problems.
If memory limits select fewer than eight workers, report the actual count
rather than overriding the resource caps. A successful diagnostic is not a
formal numeric or performance certificate.

### Maintainer decision — 2026-12-06

The local sustained run at 146c7e7 selected two workers and completed in
777.649 s (Balanced). The maintainer reported no responsiveness loss.
Host available memory in a subsequent diagnostic was 4.66 GiB with 16
logical CPUs. Six successive representative experiments in one process
reported cumulative peak RSS 175.2, 942.9, 945.9, 945.9, 947.0, 949.1 MiB.
These are not independent per-case peaks or bounds for eight workers.
The maintainer prioritizes computation and accepts OS-managed paging.
Remove the transient host MemAvailable cap; preserve explicit cgroup
memory limits, affinity, quota, task count and one-thread kernels.
Report actual allocation and host-wide CPU, memory, swap, pressure and
temperature observations after execution. Advisory thresholds (1% low
pressure, 5% substantial stalls, 80% peak CPU and 2 GiB headroom per
additional worker) are heuristics, not measured causal thresholds.
No mid-run worker adjustment. Eight-worker full-protocol qualification
remains outstanding; no release certificate is issued here.

### Avoid repeated qualification

The maintainer requested reuse of the completed scientific equivalence
experiments. The scaling benchmark and full performance equivalence
workflow are now explicit dispatch only. Ordinary PR changes to resource
allocation and reporting trigger short independent policy checks; the
existing ordinary regression and final verification workflows are unchanged.
The already-qualified execution mechanism is unchanged by host allocation
and reporting edits. The actual full-protocol evidence covers two and
four workers; the eight-worker simple benchmark is not full-protocol
evidence. Review that limitation before any certification using a new
worker count. No scientific certificate or regression assertion is changed.
