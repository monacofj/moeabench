#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Explicit infrastructure benchmark; does not issue any scientific certificate.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "Commit tracked changes first" >&2; exit 2; }
sha="$(git rev-parse HEAD)"
out="$(realpath -m "${BENCH_OUTPUT:-${XDG_STATE_HOME:-$HOME/.local/state}/moeabench/benchmark-$sha-$(date +%s)}")"
mkdir -p "$(dirname "$out")"
mkdir "$out"
src="$(mktemp -d)"
trap 'rm -rf -- "$src"' EXIT
git archive "$sha" | tar -xf - -C "$src"
start="$(date +%s.%N)"
podman build --iidfile "$out/image-id.txt" -f "$src/tests/runner/Containerfile" "$src" 2>&1 | tee "$out/build.log"
built="$(date +%s.%N)"
python3 tests/runner/telemetry.py "$out/telemetry.json" "$out/stop" &
monitor=$!
stop_monitor() { touch "$out/stop"; wait "$monitor" || true; }
trap 'stop_monitor; rm -rf -- "$src"' EXIT
podman run --rm --network=none --pull=never --userns=keep-id --user "$(id -u):$(id -g)" \
  --volume "$src:/workspace:Z" --volume "$out:/benchmark:Z" --workdir /workspace \
  --env HOME=/tmp --env PYTHONHASHSEED=0 \
  "$(cat "$out/image-id.txt")" bash -c 'python scripts/check_numerical_reference_runtime.py && python tests/runner/benchmark_scaling.py --revision "$1" --max-workers "$2" --repetitions "$3" --output /benchmark/scaling.json' \
  benchmark "$sha" "${BENCH_WORKERS:-8}" "${BENCH_REPEATS:-3}"
ended="$(date +%s.%N)"
stop_monitor
trap 'rm -rf -- "$src"' EXIT
python3 - "$out" "$start" "$built" "$ended" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
start, built, ended = map(float, sys.argv[2:])
(out/"timing.json").write_text(json.dumps({"build_seconds":built-start,
    "container_wall_seconds":ended-built, "total_seconds":ended-start,
    "image":(out/"image-id.txt").read_text().strip()}, indent=2)+"\n")
PY
echo "Benchmark evidence: $out"
