# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline, fail-closed scheduling plan. No workflow skip is enabled yet.

Invoke from a protected verifier checkout with candidate data and an
independently maintained policy. Evidence directories are untrusted.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import attestation

ORDINARY = ("unit", "integration", "numeric")
MAX_EVIDENCE = 128


def plan(root, evidence_root, policy, mode):
    if mode == "full" or mode == "merge":
        return {"mode": mode, "execute": ["basic"], "reuse": [],
                "certification_gate_required": mode == "merge"}
    if mode != "adaptive":
        raise ValueError("Unknown execution mode")
    pending = list(ORDINARY)
    reused = []
    if evidence_root.is_dir() and not evidence_root.is_symlink():
        for i, directory in enumerate(evidence_root.iterdir()):
            if i >= MAX_EVIDENCE:
                break
            if not directory.is_dir() or directory.is_symlink():
                continue
            for scope in ("basic", *tuple(pending)):
                try:
                    attestation.verify(root, directory / "artifacts",
                                       directory / "attestation.json",
                                       directory / "attestation.json.sig",
                                       policy, scope)
                except (ValueError, KeyError, TypeError, AttributeError,
                        OSError, OverflowError, subprocess.SubprocessError):
                    continue
                covered = list(pending) if scope == "basic" else [scope]
                for item in covered:
                    pending.remove(item)
                    reused.append(item)
                break
            if not pending:
                break
    return {"mode": mode, "execute": pending, "reuse": reused,
            "certification_gate_required": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--evidence-root", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--mode", choices=("adaptive", "full", "merge"), required=True)
    args = p.parse_args()
    # The planner is a diagnostic; the calling protected workflow must
    # independently enforce the merge certification gate.
    print(json.dumps(plan(args.root, args.evidence_root, args.policy, args.mode),
                     sort_keys=True))


if __name__ == "__main__":
    main()
