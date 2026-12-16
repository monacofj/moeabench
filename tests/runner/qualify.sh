#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
for script in tests/runner/*.sh; do bash -n "$script"; done
command -v ssh-keygen >/dev/null
for check in check_attestation check_adaptive check_merge_gate check_report check_publication check_scheduler check_memory_guard check_release_export check_verification_defaults check_clean; do
  python3 "tests/runner/$check.py"
done
if [[ "${1:-}" == --host-only ]]; then exit 0; fi
command -v podman >/dev/null
# Disposable credentials never leave this pilot or enter the container.
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
ssh-keygen -q -t ed25519 -N '' -f "$tmp/key"
export XDG_STATE_HOME="$tmp/state"
export ATTESTATION_KEY="$tmp/key"
make test PUBLISH=0
python3 tests/runner/check_live_receipt.py "$tmp/state/moeabench/testing" "$PWD" "$tmp/key.pub"
