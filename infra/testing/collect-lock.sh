#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Collect a candidate lock. Review and commit the resulting files before adoption.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out="$(realpath -m "${1:?output directory required}")"
mkdir -p "$out"
base=docker.io/library/python:3.14.4-slim
podman pull --platform linux/amd64 "$base"
digest="$(podman image inspect --format '{{.Digest}}' "$base")"
[[ "$digest" =~ ^sha256:[a-f0-9]{64}$ ]]
pinned="docker.io/library/python@$digest"
printf '%s\n' "$pinned" > "$out/base-image.txt"
podman run --rm --userns=keep-id --user "$(id -u):$(id -g)" \
  --env HOME=/tmp --volume "$out:/out:Z" \
  --volume "$PWD/infra/testing/requirements.lock:/requirements.lock:ro,Z" \
  "$pinned" bash -eu -c '
    python -m pip download --only-binary=:all: --no-deps -r /requirements.lock -d /tmp/wheels
    python - <<'"'"'PY'"'"'
import hashlib
from pathlib import Path
import re

def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()

wheels = {}
for wheel in Path("/tmp/wheels").glob("*.whl"):
    name, version, *_ = wheel.name.split("-")
    with wheel.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    key = canonical(name), version
    if key in wheels:
        raise RuntimeError(f"Ambiguous wheel: {key}")
    wheels[key] = digest

lines = ["# Candidate Linux amd64 / CPython 3.14 wheel lock."]
for line in Path("/requirements.lock").read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    name, version = line.split("==")
    digest = wheels.pop((canonical(name), version))
    lines.append(f"{line} --hash=sha256:{digest}")
assert not wheels, wheels
Path("/out/requirements-hashed.lock").write_text("\n".join(lines) + "\n")
PY
  '
echo "Candidate lock written to $out; not an approved environment."
