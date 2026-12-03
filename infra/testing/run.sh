#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
scope="${1:?select build/basic/unit/integration/numeric}"
command -v podman >/dev/null || { echo "Install Podman first." >&2; exit 2; }
case "$scope" in build|basic|unit|integration|numeric) ;; *) exit 2;; esac
# Clean source snapshot; never send host credentials or arbitrary untracked files.
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "Commit tracked changes before running reference tests." >&2; exit 2
fi
sha="$(git rev-parse HEAD)"
root="${XDG_STATE_HOME:-$HOME/.local/state}/moeabench/testing"
mkdir -p "$root"
run="$(mktemp -d "$root/$scope-${sha:0:12}-XXXXXXXX")"
mkdir "$run/source"
git archive "$sha" | tar -xf - -C "$run/source"
image="localhost/moeabench-test:$sha"
podman build --file "$run/source/infra/testing/Containerfile" --tag "$image" "$run/source" 2>&1 | tee "$run/build.log"
podman image inspect --format '{{.Id}}' "$image" > "$run/image-id.txt"
printf '%s\n' "$sha" > "$run/source-sha.txt"
if [[ "$scope" == build ]]; then echo "Candidate image built: $image"; exit 0; fi
echo "Evidence directory: $run"
set +e
podman run --rm --userns=keep-id --user "$(id -u):$(id -g)" \
  --volume "$run/source:/workspace:Z" --workdir /workspace \
  --env HOME=/tmp --env "TEST_SCOPE=$scope" \
  "$image" bash infra/testing/inside.sh 2>&1 | tee "$run/test.log"
rc=${PIPESTATUS[0]}
set -e
printf '%s\n' "$rc" > "$run/exit-code.txt"
echo "Test exit code: $rc; evidence: $run"
if [[ "${PUBLISH:-1}" == 1 ]]; then
  echo "Automatic publication not implemented yet; evidence retained locally." >&2
fi
exit "$rc"
