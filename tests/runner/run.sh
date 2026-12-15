#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
scope="${1:?select build/basic/unit/integration/numeric/scientific/examples/pilot/gt/certify-numeric/certify-performance/performance-stability/new-performance-baseline/qualify-release}"
command -v podman >/dev/null || { echo "Install Podman first." >&2; exit 2; }
case "$scope" in build|basic|unit|integration|numeric|scientific|examples|pilot|gt|certify-numeric|certify-performance|performance-stability|new-performance-baseline|qualify-release) ;; *) exit 2;; esac
# Clean source snapshot; never send host credentials or arbitrary untracked files.
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "Commit tracked changes before running reference tests." >&2; exit 2
fi
sha="$(git rev-parse HEAD)"
root="${XDG_STATE_HOME:-$HOME/.local/state}/moeabench/testing"
mkdir -p "$root"
JOBS="${JOBS:-auto}"
MEM_FLOOR="${MEM_FLOOR:-2G}"
[[ "$MEM_FLOOR" =~ ^[0-9]+[KMGkmg]?$ ]] || { echo "Invalid MEM_FLOOR" >&2; exit 2; }
GT_PLAN="${GT_PLAN:-dimensional}"
[[ "$GT_PLAN" == dimensional || "$GT_PLAN" == diversification || "$GT_PLAN" == selection || "$GT_PLAN" == qualification ]] || { echo "Invalid GT_PLAN" >&2; exit 2; }
[[ "$scope" == gt || "$GT_PLAN" == dimensional ]] || { echo "GT_PLAN applies only to gt" >&2; exit 2; }
[[ "$JOBS" == auto || "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "JOBS must be positive or auto" >&2; exit 2; }
if [[ "$scope" == certify-performance || "$scope" == new-performance-baseline ]]; then
  if [[ -z "${NUMERIC_RUN:-}" ]]; then
    pointer="$root/latest-numeric-certification"
    [[ -f "$pointer" && ! -L "$pointer" ]] || { echo "No recorded successful numerical certification. Run make certify-numeric or specify NUMERIC_RUN." >&2; exit 2; }
    if ! IFS= read -r NUMERIC_RUN < "$pointer" || [[ -z "$NUMERIC_RUN" ]]; then
      echo "Empty, unreadable or unterminated numerical certification pointer. Specify NUMERIC_RUN or run make certify-numeric." >&2
      exit 2
    fi
    if [[ "$NUMERIC_RUN" != /*/artifacts ]] || ! cmp -s "$pointer" <(printf '%s\n' "$NUMERIC_RUN"); then
      echo "Malformed numerical certification pointer. Specify NUMERIC_RUN or run make certify-numeric." >&2
      exit 2
    fi
  fi
  echo "Using numerical certification artifacts: $NUMERIC_RUN"
  for name in numeric-certificate.json certified_environment.json; do
    [[ -f "$NUMERIC_RUN/$name" && ! -L "$NUMERIC_RUN/$name" ]] || { echo "Missing numeric evidence: $name" >&2; exit 2; }
  done
fi
if [[ -n "${2:-}" ]]; then
  [[ "$scope" == gt || "$scope" == pilot ]] || exit 2
  run="$(realpath "$2")"
  [[ "$(dirname "$run")" == "$(realpath "$root")" && "$(basename "$run")" == "$scope-${sha:0:12}-"* ]] || exit 2
  [[ "$(cat "$run/source-sha.txt")" == "$sha" ]] || { echo "Source mismatch" >&2; exit 2; }
  if [[ "$scope" == gt ]]; then
    saved_plan=dimensional
    if [[ -f "$run/gt-plan.txt" ]]; then saved_plan="$(cat "$run/gt-plan.txt")"; fi
    [[ "$saved_plan" == "$GT_PLAN" ]] || { echo "GT plan mismatch" >&2; exit 2; }
  fi
  image="$(cat "$run/image-id.txt")"
  [[ "$image" =~ ^(sha256:)?[a-f0-9]{64}$ ]] || exit 2
  podman image exists "$image" || { echo "Original image unavailable; cannot resume" >&2; exit 2; }
else
  run="$(mktemp -d "$root/$scope-${sha:0:12}-XXXXXXXX")"
  mkdir "$run/evidence"
  printf '%s\n' "$sha" > "$run/source-sha.txt"
  if [[ "$scope" == gt ]]; then printf '%s\n' "$GT_PLAN" > "$run/gt-plan.txt"; fi
fi
if [[ "$scope" == certify-performance || "$scope" == new-performance-baseline ]]; then
  python3 tests/runner/stage_numeric.py "$NUMERIC_RUN" "$run/evidence/"
fi
exec 9>"$run/run.lock"
flock -n 9 || { echo "Run already active" >&2; exit 2; }
# Each attempt has an immutable publication identity; checkpoints remain in the run.
attempt="$(mktemp -d "$run/attempt-XXXXXXXX")"
printf "%s\n" "$sha" > "$attempt/source-sha.txt"
# Copy only the two explicit, already-built distribution inputs.
if [[ "$scope" == qualify-release ]]; then
  mkdir "$run/distribution"
  for name in moeabench-1.0.0-py3-none-any.whl moeabench-1.0.0.tar.gz; do
    input="${DIST:-dist}/$name"
    [[ -f "$input" && ! -L "$input" ]] || { echo "Missing distribution artifact: $name (set DIST to the existing directory)" >&2; exit 2; }
    cp -- "$input" "$run/distribution/$name"
  done
fi
# Fresh source for every invocation: do not trust generated or edited prior copies.
source_dir="$(mktemp -d "$run/source-XXXXXXXX")"
git archive "$sha" | tar -xf - -C "$source_dir"
if [[ "$scope" == certify-numeric || "$scope" == numeric ]]; then
  python3 tests/runner/numeric_baseline.py check --root "$source_dir"
fi
# Documentation examples are inputs only to the explicit examples scope.
# Remove only the disposable extracted copy, never the maintainer checkout.
if [[ "$scope" != examples ]]; then
  rm -rf -- "$source_dir/examples"
  [[ ! -e "$source_dir/examples" && ! -L "$source_dir/examples" ]]
fi
if [[ -z "${2:-}" ]]; then
  image="localhost/moeabench-test:$sha"
  build_target=default
  if [[ "$scope" == examples ]]; then
    image="localhost/moeabench-examples:$sha"
    build_target=examples
  fi
  if [[ "$scope" == qualify-release ]]; then
    image="localhost/moeabench-release-check:$sha"
    build_target=release-check
  fi
  set +e
  podman build --target "$build_target" --iidfile "$run/image-id.txt" --file "$source_dir/tests/runner/Containerfile" --tag "$image" "$source_dir" 2>&1 | tee "$run/build.log"
  rc=${PIPESTATUS[0]}
  set -e
  if (( rc != 0 )); then
    printf '%s\n' "$rc" > "$attempt/exit-code.txt"
    cp "$attempt/exit-code.txt" "$run/exit-code.txt"
    if [[ "$scope" != build ]]; then
      python3 tests/runner/snapshot.py "$run" "$attempt" || echo "Diagnostic snapshot failed" >&2
    fi
    exit "$rc"
  fi
  image="$(cat "$run/image-id.txt")"
fi
if [[ "$scope" == build ]]; then echo "Candidate image built: $image"; exit 0; fi
cp "$run/image-id.txt" "$attempt/image-id.txt"
echo "Evidence directory: $run"
# Optional host-side observation; never change the scientific exit code.
stop="$attempt/telemetry.stop"
python3 tests/runner/telemetry.py "$attempt/telemetry.json" "$stop" 9>&- &
monitor=$!
stop_monitor() { touch "$stop"; wait "$monitor" || echo "Telemetry unavailable" >&2; }
trap stop_monitor EXIT
memory_args=()
distribution_args=()
if [[ "$scope" == qualify-release ]]; then
  distribution_args=(--volume "$run/distribution:/distribution:ro,Z" --env "MEMORY_GUARD_HOST_ONLY=1")
fi
if [[ "$scope" == certify-performance || "$scope" == performance-stability || "$scope" == new-performance-baseline || "$scope" == qualify-release ]]; then
  # Fail closed before launching the workload; no unbounded fallback.
  budget_mode=budget
  if [[ "$scope" == qualify-release ]]; then budget_mode=release-budget; fi
  if ! budget="$(python3 tests/runner/performance_memory.py "$budget_mode")"; then
    echo "Bounded execution refused: insufficient host memory." | tee "$attempt/test.log" >&2
    printf '75\n' > "$attempt/exit-code.txt"
    cp "$attempt/exit-code.txt" "$run/exit-code.txt"
    stop_monitor
    trap - EXIT
    python3 tests/runner/snapshot.py "$run" "$attempt" || echo "Diagnostic snapshot failed" >&2
    echo "Attempt directory: $attempt"
    exit 75
  fi
  echo "PERFORMANCE_MEMORY: hard RAM limit $budget bytes, no container swap" | tee "$attempt/memory-limit.txt"
  memory_args=(--memory "$budget" --memory-swap "$budget" --env "PERFORMANCE_MEMORY_LIMIT=$budget")
fi
set +e
podman run "${memory_args[@]}" "${distribution_args[@]}" --rm --userns=keep-id --user "$(id -u):$(id -g)" \
  --volume "$source_dir:/workspace:Z" --workdir /workspace \
  --volume "$run/evidence:/evidence:Z" \
  --env HOME=/tmp --env "TEST_SCOPE=$scope" --env "JOBS=$JOBS" --env "MEM_FLOOR=$MEM_FLOOR" --env "GT_PLAN=$GT_PLAN" \
  --env "RUN_IDENTITY=$sha:$(cat "$run/image-id.txt")" \
  "$image" python tests/runner/memory_guard.py bash tests/runner/inside.sh 2>&1 | tee "$attempt/test.log"
rc=${PIPESTATUS[0]}
set -e
stop_monitor
trap - EXIT
python3 tests/runner/performance_report.py "$attempt" || echo "Performance report unavailable" >&2
printf '%s\n' "$rc" > "$attempt/exit-code.txt"
cp "$attempt/exit-code.txt" "$run/exit-code.txt"
snapshot_rc=0
python3 tests/runner/snapshot.py "$run" "$attempt" || snapshot_rc=$?
echo "Test exit code: $rc; evidence: $run"
if (( snapshot_rc != 0 )); then
  echo "Evidence snapshot failed; originals retained at $run" >&2
  if (( rc == 0 )); then exit 3; else exit "$rc"; fi
fi
if (( rc == 0 )) && [[ -n "${ATTESTATION_KEY:-}" ]]; then
  case "$scope" in
    basic|unit|integration|numeric)
      # Opt-in by a trusted maintainer, after Podman exits.
      # Never mount a signing key into a container or sign untrusted source.
      if ! python3 tests/runner/attestation.py emit --root "$PWD" --scope "$scope" \
          --artifacts "$attempt/artifacts" --evidence "$attempt/attestation.json" --key "$ATTESTATION_KEY"; then
        echo "Attestation failed; test evidence remains local at $attempt" >&2
        exit 3
      fi ;;
  esac
fi
if [[ "$scope" == certify-numeric && "$rc" == 0 ]]; then
  # Publish only after successful completion and evidence snapshot.
  pointer_tmp="$(mktemp "$root/.latest-numeric-certification-XXXXXXXX")"
  printf '%s\n' "$(realpath "$attempt/artifacts")" > "$pointer_tmp"
  mv -fT -- "$pointer_tmp" "$root/latest-numeric-certification"
fi
echo "Attempt directory: $attempt"
if [[ "${PUBLISH:-0}" == 1 && -f "$attempt/attestation.json.sig" ]]; then
  python3 tests/runner/export_receipt.py --root "$PWD" --attempt "$attempt" ||
    echo "Receipt export failed; retry with make test-publish RUN=$attempt" >&2
fi
exit "$rc"
