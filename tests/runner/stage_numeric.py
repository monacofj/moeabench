# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage a successful numeric attempt's immutable evidence for a separate study."""
import hashlib
import json
from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
if source.name != "artifacts" or source.is_symlink():
    raise ValueError("NUMERIC_RUN must identify an attempt artifacts directory")
if not source.parent.parent.name.startswith("certify-numeric-"):
    raise ValueError("Expected a numeric certification attempt")
if (source.parent / "exit-code.txt").read_text().strip() != "0":
    raise ValueError("Numeric certification attempt was not successful")
manifest = json.loads((source / "manifest.json").read_text())
for name in ("numeric-certificate.json", "certified_environment.json"):
    path = source / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("Unsafe or missing numeric evidence: " + name)
    data = path.read_bytes()
    if manifest.get(name) != {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}:
        raise ValueError("Numeric evidence digest mismatch: " + name)
    with (destination / name).open("xb") as stream:
        stream.write(data)
