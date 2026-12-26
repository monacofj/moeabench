# SPDX-License-Identifier: GPL-3.0-or-later
"""Report path-policy observations only; never schedule tests or validate receipts."""
import argparse
import json
from pathlib import Path
import subprocess


SCOPES = ("unit", "integration", "numeric")
# Exact paths, and only edits to existing regular non-executable files.
# See docs/research/ci-impact-279.md for the rationale for each exception.
EXEMPT = dict.fromkeys(("CHANGELOG.md", "docs/test.md"), SCOPES)


def changes(root, base, candidate):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args],
                                       stderr=subprocess.PIPE)

    base, candidate = (git("rev-parse", "--verify", "--end-of-options",
                           f"{ref}^{{commit}}").decode("ascii").strip()
                       for ref in (base, candidate))
    raw = git("diff", "--raw", "-z", "--no-renames", "--no-abbrev",
              "--no-ext-diff", "--ignore-submodules=none", base, candidate, "--")
    entries = raw.split(b"\0")
    if entries.pop() != b"" or len(entries) % 2:
        raise ValueError("Malformed Git diff")
    for meta, name in zip(entries[::2], entries[1::2]):
        old, new, _, _, status = meta.decode("ascii").split()
        if not old.startswith(":") or not name or status not in ("A", "D", "M", "T"):
            raise ValueError("Unexpected Git diff entry")
        yield name.decode("utf-8", errors="surrogateescape"), status, old[1:], new


def observe(root, base, candidate):
    blocked = set()
    findings = []
    for path, status, old, new in changes(root, base, candidate):
        regular_edit = (status, old, new) == ("M", "100644", "100644")
        exempt = EXEMPT.get(path, ()) if regular_edit else ()
        scopes = [scope for scope in SCOPES if scope not in exempt]
        if scopes:
            blocked.update(scopes)
        findings.append(dict(path=path, status=status, not_exempt=scopes))
    return {
        "mode": "observation-only",
        "no_path_blocker": [scope for scope in SCOPES if scope not in blocked],
        "changes": findings,
    }


def planned_execution(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise ValueError("Expected a routine CI plan object")
    execute, reuse = plan.get("execute"), plan.get("reuse")
    if (not isinstance(execute, list) or not isinstance(reuse, dict)
            or not all(isinstance(scope, str) for scope in execute)
            or sorted(execute + list(reuse)) != sorted(SCOPES)):
        raise ValueError("Expected each BASIC scope exactly once in the routine CI plan")
    return execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--plan", type=Path, help="Existing routine CI plan for the same candidate")
    args = parser.parse_args()
    try:
        result = observe(args.root, args.base, args.candidate)
        if args.plan is not None:
            execute = planned_execution(args.plan)
            result["scheduled_with_no_path_blocker"] = [
                scope for scope in result["no_path_blocker"] if scope in execute
            ]
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(mode="observation-only", no_path_blocker=[], error=str(exc))))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
