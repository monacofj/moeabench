#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Compatibility entry point: local export only, no remote publication.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
exec python3 tests/runner/export_receipt.py --root . --attempt "${1:?attempt directory required}"
