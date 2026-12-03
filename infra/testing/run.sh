#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
scope="${1:?select build/basic/unit/integration/numeric/pilot/gt}"
command -v podman >/dev/null || { echo "Install Podman first." >&2; exit 2; }
case "$scope" in build|basic|unit|integration|numeric|pilot|gt) ;; *) exit 2;; esac
# Clean source snapshot; never send host credentials or arbitrary untracked files.
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "Commit tracked changes before running reference tests." >&2; exit 2
fi
if [[ "$scope" != build && "${PUBLISH:-1}" == 1 ]]; then
  bash infra/testing/publish.sh auth
fi
sha="$(git rev-parse HEAD)"
root="${XDG_STATE_HOME:-$HOME/.local/state}/moeabench/testing"
mkdir -p "$root"
run="$(mktemp -d "$root/$scope-${sha:0:12}-XXXXXXXX")"
mkdir "$run/source" "$run/evidence"
git archive "$sha" | tar -xf - -C "$run/source"
image="localhost/moeabench-test:$sha"
if [[ "${JOBS:-auto}" == auto ]]; then JOBS="$(nproc)"; fi
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "JOBS must be positive or auto" >&2; exit 2; }
printf '%s\n' "$sha" > "$run/source-sha.txt"
set +e
podman build --file "$run/source/infra/testing/Containerfile" --tag "$image" "$run/source" 2>&1 | tee "$run/build.log"
rc=${PIPESTATUS[0]}
set -e
if (( rc != 0 )); then
  printf '%s\n' "$rc" > "$run/exit-code.txt"
  if [[ "$scope" != build && "${PUBLISH:-1}" == 1 ]]; then
    bash infra/testing/publish.sh "$run" || echo "Publication failed; retry with make test-publish RUN=$run" >&2
  fi
  exit "$rc"
fi
podman image inspect --format '{{.Id}}' "$image" > "$run/image-id.txt"
if [[ "$scope" == build ]]; then echo "Candidate image built: $image"; exit 0; fi
echo "Evidence directory: $run"
set +e
podman run --rm --userns=keep-id --user "$(id -u):$(id -g)" \
  --volume "$run/source:/workspace:Z" --workdir /workspace \
  --volume "$run/evidence:/evidence:Z" \
  --env HOME=/tmp --env "TEST_SCOPE=$scope" --env "JOBS=$JOBS" \
  --env "RUN_IDENTITY=$sha:$(cat "$run/image-id.txt")" \
  "$image" bash infra/testing/inside.sh 2>&1 | tee "$run/test.log"
rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$rc" > "$run/exit-code.txt"
echo "Test exit code: $rc; evidence: $run"
if [[ "${PUBLISH:-1}" == 1 ]]; then
  if ! bash infra/testing/publish.sh "$run"; then
    echo "Publication failed; retry with make test-publish RUN=$run" >&2
    if (( rc == 0 )); then exit 3; fi
  fi
fi
exit "$rc"
