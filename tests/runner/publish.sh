#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Host-only authentication and publication. Never pass credentials to Podman.
set -euo pipefail
repo=monacofj/moeabench
issue=216
command -v gh >/dev/null || { echo "Install GitHub CLI (gh)." >&2; exit 2; }
if ! gh auth status --hostname github.com >/dev/null 2>&1; then
  if [[ -t 0 && -t 1 ]]; then
    gh auth login --hostname github.com
  else
    echo "GitHub authentication required; run gh auth login interactively." >&2
    exit 2
  fi
fi
if [[ "${1:-}" == auth ]]; then exit 0; fi
run="$(realpath "${1:?evidence directory required}")"
root="$(realpath "${XDG_STATE_HOME:-$HOME/.local/state}/moeabench/testing")"
parent="$(dirname "$run")"
[[ "$(dirname "$parent")" == "$root" ]] || exit 2
base="$(basename "$parent")"
attempt="$(basename "$run")"
[[ "$base" =~ ^(basic|unit|integration|numeric|scientific|examples|pilot|gt|certify-numeric|certify-performance)-[a-f0-9]{12}-[A-Za-z0-9]{8}$ && "$attempt" =~ ^attempt-[A-Za-z0-9]{8}$ ]] || exit 2
id="$base-$attempt"
# Publish bounded structured summaries only; raw logs stay local pending explicit review.
for name in source-sha.txt exit-code.txt; do
  [[ -f "$run/$name" && ! -L "$run/$name" ]] || exit 2
done
sha="$(cat "$run/source-sha.txt")"
rc="$(cat "$run/exit-code.txt")"
[[ "$sha" =~ ^[a-f0-9]{40}$ && "$rc" =~ ^[0-9]{1,3}$ ]] || exit 2
image=unavailable
if [[ -f "$run/image-id.txt" && ! -L "$run/image-id.txt" ]]; then
  image="$(cat "$run/image-id.txt")"
  [[ "$image" =~ ^(sha256:)?[a-f0-9]{64}$ ]] || exit 2
fi
# Unique evidence ref per run; retry does not overwrite previously published content.
ref="evidence/testing/$id"
if ! gh api "repos/$repo/git/ref/heads/$ref" >/dev/null 2>&1; then
  gh api --method POST "repos/$repo/git/refs" -f "ref=refs/heads/$ref" -f "sha=$sha" >/dev/null
fi
payload="$(printf 'run=%s\nsource=%s\nimage=%s\nexit_code=%s\n' "$id" "$sha" "$image" "$rc")"
encoded="$(printf '%s' "$payload" | base64 -w0)"
path="evidence/testing/$id/result.txt"
if existing="$(gh api "repos/$repo/contents/$path?ref=$ref" --jq .content 2>/dev/null)"; then
  [[ "$(printf '%s' "$existing" | base64 -d)" == "$payload" ]] || { echo "Conflicting evidence; refusing overwrite." >&2; exit 2; }
else
  gh api --method PUT "repos/$repo/contents/$path" -f "message=Record local test $id [skip ci]" -f "branch=$ref" -f "content=$encoded" >/dev/null
fi
python3 "$(dirname "$0")/publish_artifacts.py" "$run" "$repo" "$ref" "evidence/testing/$id"
url="https://github.com/$repo/tree/$ref/evidence/testing/$id"
comments="$(gh api --paginate "repos/$repo/issues/$issue/comments" --jq '.[].body')"
if ! grep -F "$url" >/dev/null <<< "$comments"; then
  gh issue comment "$issue" --repo "$repo" --body "Local test run $id: exit code $rc. Source: $sha. Evidence: $url"
fi
printf '%s\n' "$url" > "$run/published.txt"
echo "Published: $url"
