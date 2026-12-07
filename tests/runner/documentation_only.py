# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative documentation-only merge-candidate classification."""
import argparse
import subprocess
import re

# Markdown only, in known documentation locations. Research data, notebooks,
# executable examples, configuration, workflows and package resources excluded.
DOC = re.compile(r"(?:CHANGELOG\.md|README\.md|docs/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.md)\Z")


def documentation_only(root, base, candidate):
    try:
        # Compare exact trees; disable rename detection so both sides of a
        # rename must independently satisfy the policy. Reject type changes.
        raw = subprocess.check_output(
            ["git", "-C", str(root), "diff", "--no-renames", "--raw",
             "-z", base, candidate, "--"], stderr=subprocess.DEVNULL)
        entries = raw.split(b"\0")
        if not entries or entries.pop() != b"" or not entries or len(entries)%2:
            return False
        for meta, name in zip(entries[::2], entries[1::2]):
            old, new, _, _, status = meta.decode("ascii").split()
            if status not in ("A", "D", "M"):
                return False
            # Only plain non-executable regular files, never symlinks.
            if old not in (":000000", ":100644") or new not in ("000000", "100644"):
                return False
            if not DOC.fullmatch(name.decode("utf-8")):
                return False
        return True
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--candidate", required=True)
    args = p.parse_args()
    print("true" if documentation_only(args.root, args.base, args.candidate) else "false")
