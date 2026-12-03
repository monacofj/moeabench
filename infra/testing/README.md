# Podman reference testing (candidate, issue #216)

The infrastructure runs the existing test.py contracts on a committed source snapshot. It does not regenerate historical references, issue release certificates, or replace ADR 0050, 0056 or 0059 gates. A passing container is evidence for its tested source and runtime, not a blanket scientific certificate.

## Requirements

Linux x86_64 with the approved effective NumPy/OpenBLAS dispatch, rootless Podman, GNU Make, Git, Bash, util-linux flock, Python 3.11+ on the host, and GitHub CLI (gh) for publication. The container uses Python 3.14.4. Do not run the Make commands through sudo. The source checkout must have no tracked modifications; untracked files are excluded by git archive.

## Commands

| Command | Purpose |
| --- | --- |
| make test-env | Build candidate image |
| make test | Existing full basic suite |
| make test-unit | Unit scope |
| make test-integration | Full integration scope, with deterministic example preparation |
| make test-numeric | Frozen numerical basic suite |
| make test-scheduler JOBS=4 | Small independent scheduler pilot |
| make certify-gt JOBS=4 | Run dimensional DTLZ5/6 audit tasks when the scientific implementation is present |
| make certify-gt JOBS=2 RUN=/path/to/run | Resume same source and image |
| make test-publish RUN=/path/to/run/attempt-ID | Retry publication without recomputation |

PUBLISH=0 disables GitHub publication. Otherwise authentication is checked on the host before execution; interactive login may require user consent. Credentials are not mounted into the container. Evidence is published to per-attempt refs in monacofj/moeabench and linked from issue #216. The account must have repository write access. Source commits must already exist on GitHub.

## Evidence and limits

Runs are stored under `${XDG_STATE_HOME:-$HOME/.local/state}/moeabench/testing`. Source SHA, image ID, exit code, build and execution logs remain local. Each attempt has its own directory and publication record. Task checkpoints bind source/image identity, command and file digests. Resume requires the original image still to exist and the same committed source. Incomplete tasks restart from their beginning; previous attempts remain archived. Digest validation detects changes to the checkpoint artifacts but does not independently establish mathematical validity. A successful process exit is not equivalent to scientific acceptance.

JOBS is an upper bound on independent subprocesses; automatic selection uses CPU affinity and available cgroup limits. BLAS threads remain fixed at one. The provisional memory planning allowance is 2 GiB per worker where a cgroup memory limit is available; it is not an enforced per-task maximum. Progress counts completed tasks and reports elapsed time and cgroup CPU/memory readings where available. No internal percentage or ETA is fabricated.

Publication transfers allowlisted dimensional audit JSON/NPZ files and checkpoint records, with a SHA-256 manifest; limits are 90 MiB per file and 512 MiB total. Raw logs and archived incomplete task directories remain local. The repository is public: review the scope before extending the allowlist. Failed publication can be retried independently. GNU Make reports recipe failures via its own exit status; exact test exit code is preserved in the attempt record.

## Qualification status

CI run 47155641118 (commit 01c31d324e050b206e1a204391ad5fbcefdcb0ed) passed the scheduler smoke checks and the unchanged basic suite with the observed version lock. The other two existing regression workflows also passed. The lock was derived from run 47150647216. The version lock alone does not fix the base image or wheel bytes. Full publication, host-side resume, scientific worker-count equivalence, native/container performance comparison and the complete digest/hash lock require additional evidence. The dimensional audit currently lives on PR #212, not the infrastructure branch. The Make target deliberately refuses to run an absent scientific implementation.

No release baseline or accepted ADR is modified by this candidate. PR #217 must remain unmerged pending maintainer authorization.
