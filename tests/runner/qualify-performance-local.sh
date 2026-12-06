#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Non-certifying local equivalence and sustained load diagnostic.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "Commit tracked changes first" >&2; exit 2; }
sha="$(git rev-parse HEAD)"
out="$(realpath -m "${QUAL_OUTPUT:-${XDG_STATE_HOME:-$HOME/.local/state}/moeabench/performance-qualification-$sha-$(date +%s)}")"
mkdir -p "$(dirname "$out")"
mkdir "$out"
src="$(mktemp -d)"
trap 'rm -rf -- "$src"' EXIT
git archive "$sha" | tar -xf - -C "$src"
printf '%s\n' "$sha" > "$out/source-sha.txt"
printf '%s\n' "$(powerprofilesctl get 2>/dev/null || echo unknown)" > "$out/power-profile.txt"
start="$(date +%s.%N)"
podman build --iidfile "$out/image-id.txt" -f "$src/tests/runner/Containerfile" "$src" 2>&1 | tee "$out/build.log"
built="$(date +%s.%N)"
python3 tests/runner/telemetry.py "$out/telemetry.json" "$out/stop" &
monitor=$!
stop_monitor() { touch "$out/stop"; wait "$monitor" || true; }
trap 'stop_monitor; rm -rf -- "$src"' EXIT
echo "Qualification evidence: $out"
set +e
podman run --rm --network=none --pull=never --userns=keep-id --user "$(id -u):$(id -g)" \
  --volume "$src:/workspace:Z" --volume "$out:/evidence:Z" --workdir /workspace \
  --env HOME=/tmp --env PYTHONPATH=/workspace --env PYTHONHASHSEED=0 \
  "$(cat "$out/image-id.txt")" python tests/runner/qualify_performance_workers.py \
  --jobs "${JOBS:-auto}" --output /evidence/qualification.json 2>&1 | tee "$out/qualification.log"
rc=${PIPESTATUS[0]}
set -e
ended="$(date +%s.%N)"
stop_monitor
trap 'rm -rf -- "$src"' EXIT
python3 - "$out" "$start" "$built" "$ended" "$rc" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
start, built, ended = map(float, sys.argv[2:5])
(out/"timing.json").write_text(json.dumps({"build_seconds":built-start,
    "container_wall_seconds":ended-built, "total_seconds":ended-start,
    "exit_code":int(sys.argv[5]), "revision":(out/"source-sha.txt").read_text().strip(),
    "power_profile":(out/"power-profile.txt").read_text().strip(),
    "image":(out/"image-id.txt").read_text().strip()}, indent=2)+"\n")
PY
echo "Qualification exit=$rc; evidence: $out"
exit "$rc"
