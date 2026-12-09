# SPDX-License-Identifier: GPL-3.0-or-later
"""Transfer separately issued numeric evidence, never overwrite historical files."""
import json
from pathlib import Path
import shutil
import sys

# Direct invocation must resolve the development checkout, not site-packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import certification as cert
from moeabench.system import version

operation, directory = sys.argv[1:]
root = Path(directory)
slot = cert._RESOURCE_ROOT / version(show=False) / "numeric-certificate.json"
from moeabench.environment_verification import _MANIFEST_PATH
environment = _MANIFEST_PATH
names = {"numeric-certificate.json": slot, "certified_environment.json": environment}

if operation == "export-numeric":
    cert.require_current_numeric_certificate()
    for name, source in names.items():
        with (root / name).open("xb") as out:
            out.write(source.read_bytes())
elif operation == "import-numeric":
    # The supplied pair is staged in a disposable checkout, never the host tree.
    if slot.exists() and slot.read_bytes() != (root / "numeric-certificate.json").read_bytes():
        raise FileExistsError("Refusing to replace existing numeric certificate")
    record = json.loads((root / "numeric-certificate.json").read_text())
    manifest = json.loads((root / "certified_environment.json").read_text())
    if record.get("source_identity") != cert.source_identity():
        raise RuntimeError("Numeric evidence does not match both content identities")
    if record.get("environment") != manifest.get("versions"):
        raise RuntimeError("Numeric certificate and environment manifest disagree")
    slot.parent.mkdir(parents=True, exist_ok=True)
    for name, target in names.items():
        if target == slot and target.exists():
            continue
        shutil.copyfile(root / name, target)
    cert.require_current_numeric_certificate()
else:
    raise ValueError("Unknown transfer operation")
