# SPDX-License-Identifier: GPL-3.0-or-later
"""Export an already signed ordinary execution receipt; never contact GitHub."""
import argparse
from pathlib import Path
import shutil
import tempfile
import subprocess
import tarfile

import attestation as a
import routine_ci as ci


def export(root, attempt):
    root = root.resolve()
    attempt = attempt.resolve()
    # Verify the same committed tree used by the executor and signer.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        archive = tmp / "source.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git", "-C", str(root), "archive", "HEAD"], stdout=stream, check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(tmp / "tree", filter="data")
        return export_verified(root, tmp / "tree", attempt)


def export_verified(root, committed, attempt):
    item = ci.signed(committed, committed, attempt)
    scope = item["scope"]
    parent = root / "evidence"
    slots = parent / "receipts"
    for directory in (parent, slots):
        a.require(not directory.is_symlink(), "Unsafe receipt directory")
        directory.mkdir(exist_ok=True)
    target = slots / scope
    a.require(not target.is_symlink() and
              (not target.exists() or target.is_dir()), "Unsafe receipt slot")
    entries = a.load(attempt / "artifacts/manifest.json")
    # signed() has already checked the allowlist, hashes and receipt completeness.
    with tempfile.TemporaryDirectory(prefix=".export-", dir=slots) as tmp:
        stage = Path(tmp) / "new"
        artifacts = stage / "artifacts"
        artifacts.mkdir(parents=True)
        for name in ("attestation.json", "attestation.json.sig"):
            shutil.copyfile(attempt / name, stage / name)
        for name in (*entries, "manifest.json"):
            source = attempt / "artifacts" / name
            a.require(source.stat().st_size <= a.LIMIT, "Oversized receipt artifact")
            shutil.copyfile(source, artifacts / name)
        ci.signed(committed, committed, stage)
        old = Path(tmp) / "old"
        if target.exists():
            target.rename(old)
        try:
            stage.rename(target)
        except BaseException:
            if old.exists():
                old.rename(target)
            raise
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--attempt", type=Path, required=True)
    args = p.parse_args()
    print("Receipt exported:", export(args.root, args.attempt))
    print("Review and commit the receipt with ordinary development changes.")
