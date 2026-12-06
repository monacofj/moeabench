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

Pending matched hosted and workstation measurements. Do not infer a
local speed advantage from the independent-workload pilot alone.
