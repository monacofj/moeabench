# SPDX-License-Identifier: GPL-3.0-or-later
"""Snapshot only known audit outputs; retain immutable per-attempt evidence."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from report import collect

root, attempt = map(Path, sys.argv[1:])
out = attempt / "artifacts"
out.mkdir(exist_ok=False)
pattern = re.compile(r"gt175-(?:dimensional-full|diversification|selection|qualification)-(DTLZ5|DTLZ6)-M(5|6|10|20|40)(?:-[A-Za-z0-9-]+)?\.(json|npz)")
task_root = root / "evidence" / "tasks"
manifest = {}
total = 0
for directory in sorted(task_root.glob("*")):
    if directory.is_symlink() or not directory.is_dir():
        continue
    if not re.fullmatch(r"(?:(?:diversification|selection|qualification)-)?(DTLZ5|DTLZ6)-M(5|6|10|20|40)|pilot-[0-3]", directory.name):
        continue
    for source in sorted(directory.iterdir()):
        if source.is_symlink() or not source.is_file():
            continue
        if not (pattern.fullmatch(source.name) or source.name == "complete.json" or
                (directory.name.startswith("pilot-") and source.name == "result.txt")):
            continue
        size = source.stat().st_size
        total += size
        if size > 90 * 1024**2 or total > 512 * 1024**2:
            raise RuntimeError("Evidence exceeds publication budget; original files retained locally")
        relative = Path(directory.name) / source.name
        target = out / relative
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        with target.open("rb") as stream:
            manifest[str(relative)] = {"bytes": size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
# On-demand examples: publish only the bounded structured verdicts, not raw logs.
source = root / "evidence" / "examples" / "examples-results.json"
if source.exists():
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 1024**2:
        raise RuntimeError("Unsafe examples summary")
    data = source.read_bytes()
    name = "examples-results.json"
    (out / name).write_bytes(data)
    total += len(data)
    manifest[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
# Formal certification artifacts are distinct from operational reports.
for name in ("numeric-certificate.json", "certified_environment.json", "performance-vs-0.18.0.json"):
    source = root / "evidence" / name
    if not source.exists():
        continue
    if source.is_symlink() or not source.is_file():
        raise RuntimeError("Unsafe certification artifact")
    size = source.stat().st_size
    total += size
    if size > 90 * 1024**2 or total > 512 * 1024**2:
        raise RuntimeError("Certification artifact exceeds publication budget")
    target = out / name
    shutil.copyfile(source, target)
    manifest[name] = {"bytes": size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
# Ordinary pytest receipts contain only hashes and counts, never node IDs.
for scope in ("unit", "integration", "numeric"):
    name = f"receipt-{scope}.json"
    source = root / "evidence" / "receipts" / name
    if not source.exists():
        continue
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 16384:
        raise RuntimeError("Unsafe pytest receipt")
    data = source.read_bytes()
    (out / name).write_bytes(data)
    total += len(data)
    manifest[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
# Host telemetry belongs to this attempt, not to a resumable task.
source = attempt / "telemetry.json"
if source.is_file() and not source.is_symlink():
    data = source.read_bytes()
    if len(data) > 2 * 1024**2:
        raise RuntimeError("Telemetry exceeds publication budget")
    total += len(data)
    if total > 512 * 1024**2:
        raise RuntimeError("Publication budget exceeded")
    (out / source.name).write_bytes(data)
    manifest[source.name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
# Older synthetic transport fixtures lack attempt metadata; preserve their contract.
if (attempt / "source-sha.txt").is_file():
    for name, data in collect(attempt).items():
        target = out / name
        target.write_text(data, encoding="utf-8")
        size = target.stat().st_size
        total += size
        if total > 512 * 1024**2:
            raise RuntimeError("Publication budget exceeded")
        manifest[name] = {"bytes": size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
