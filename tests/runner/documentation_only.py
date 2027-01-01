# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative documentation-only merge-candidate classification."""
import argparse
import subprocess
import re

# Markdown only, in known documentation locations. Research data, notebooks,
# executable examples, configuration, workflows and package resources excluded.
DOC = re.compile(r"(?:CHANGELOG\.md|README\.md|docs/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.md)\Z")
# Exact manuscript inputs, not an exemption for whole directories. Makefiles,
# workflows and packaging/license configuration require ordinary verification.
EDITORIAL = re.compile(r"(?:paper|paper-joss|joss)/(?:paper\.(?:md|bib)|README\.md)\Z")


def documentation_only(root, base, candidate):
    return _paths_only(root, base, candidate, editorial=False)


def editorial_only(root, base, candidate):
    return _paths_only(root, base, candidate, editorial=True)


def _paths_only(root, base, candidate, editorial):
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
            path = name.decode("utf-8")
            if not (DOC.fullmatch(path) or (editorial and EDITORIAL.fullmatch(path))):
                return False
        return True
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--editorial", action="store_true")
    args = p.parse_args()
    classify = editorial_only if args.editorial else documentation_only
    print("true" if classify(args.root, args.base, args.candidate) else "false")
