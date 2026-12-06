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

Pending. Use the same diagnostic, compare output signatures and report
wall times and CPU/thermal telemetry. Do not interpret a local speed
advantage before receiving those measurements.
