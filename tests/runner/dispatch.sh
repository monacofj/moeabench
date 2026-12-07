#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
scope="${1:?scope required}"
case "$scope" in
  basic|unit|integration|numeric|scientific|examples|certify-numeric|gt)
    [[ -z "${NUMERIC_CI_RUN:-}" ]] || { echo "NUMERIC_CI_RUN is only for performance" >&2; exit 2; } ;;
  certify-performance)
    [[ "${NUMERIC_CI_RUN:-}" =~ ^[0-9]+$ ]] || { echo "Specify NUMERIC_CI_RUN=<successful numeric workflow run ID>" >&2; exit 2; } ;;
  *) exit 2 ;;
esac
command -v gh >/dev/null || { echo "Install GitHub CLI (gh)." >&2; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "Commit tracked changes before remote execution." >&2; exit 2; }
ref="$(git symbolic-ref --short HEAD)" || { echo "Checkout a branch first." >&2; exit 2; }
sha="$(git rev-parse HEAD)"
repo=monacofj/moeabench
remote_sha="$(gh api "repos/$repo/git/ref/heads/$ref" --jq .object.sha)"
[[ "$sha" == "$remote_sha" ]] || { echo "Push this exact revision first." >&2; exit 2; }
gh workflow run reference-execution.yml --repo "$repo" --ref "$ref" \
  -f "scope=$scope" -f "revision=$sha" -f "numeric_run=${NUMERIC_CI_RUN:-}"
echo "Requested $scope on GitHub Actions for $sha."
echo "Inspect: https://github.com/$repo/actions/workflows/reference-execution.yml"
