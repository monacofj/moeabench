# SPDX-License-Identifier: GPL-3.0-or-later
"""Discover bounded immutable evidence candidates without running remote code.

The remote refs, paths and file bytes are untrusted. This is a transport,
not an acceptance decision. Use only from a protected verifier checkout.
"""
import argparse
import base64
import json
from pathlib import Path
import re
import subprocess
import tempfile

REPO = "monacofj/moeabench"
REF = re.compile(r"refs/heads/evidence/testing/((?:basic|unit|integration|numeric)-[0-9a-f]{12}-[A-Za-z0-9]{8}-attempt-[A-Za-z0-9]{8})")
MAX_CANDIDATES = 64
FILES = ("results.json", "manifest.json", "report.md", "execution.log", "telemetry.json", "receipt-unit.json", "receipt-integration.json", "receipt-numeric.json")
LIMIT = 2 * 1024**2


def api(path, *args):
    out = subprocess.check_output(["gh", "api", "--method", "GET", path, *args], timeout=30)
    if len(out) > 12 * LIMIT:
        raise ValueError("Evidence response exceeds budget")
    return json.loads(out)


def candidates(revision):
    # Listing refs is read-only; prefer current revision, then other revisions
    # (documentation-only edits may retain content identity).
    raw = subprocess.check_output(["git", "ls-remote", "--refs",
        f"https://github.com/{REPO}.git", "refs/heads/evidence/testing/*"], text=True, timeout=30)
    if len(raw) > LIMIT:
        raise ValueError("Too many evidence refs")
    found = []
    for line in raw.splitlines():
        sha, sep, ref = line.partition("\t")
        match = REF.fullmatch(ref)
        if sep and match and re.fullmatch(r"[0-9a-f]{40}", sha):
            found.append((match.group(1), sha))
    return sorted(found, key=lambda item: (revision[:12] not in item[0].split("-"), item[0]))[:MAX_CANDIDATES]


def read_file(prefix, name, sha, limit):
    result = api(f"repos/{REPO}/contents/{prefix}/{name}", "-f", f"ref={sha}")
    if (result.get("type") != "file" or result.get("encoding") != "base64"
            or type(result.get("size")) is not int or not 0 < result["size"] <= limit):
        raise ValueError("Unexpected evidence file")
    data = base64.b64decode(result["content"].replace("\n",""), validate=True)
    if len(data) != result["size"]:
        raise ValueError("Evidence size mismatch")
    return data


def discover(revision, output):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid requested revision")
    output.mkdir(parents=True, exist_ok=False)
    count = 0
    for name, sha in candidates(revision):
        prefix = f"evidence/testing/{name}"
        try:
            record = read_file(prefix, "attestation.json", sha, LIMIT)
            signature = read_file(prefix, "attestation.json.sig", sha, 16384)
            manifest = read_file(prefix+"/artifacts", "manifest.json", sha, LIMIT)
            entries = json.loads(manifest)
            if not isinstance(entries,dict) or not set(entries) <= set(FILES) - {"manifest.json"} or "results.json" not in entries:
                raise ValueError("Unexpected ordinary evidence manifest")
            with tempfile.TemporaryDirectory(dir=output) as temp:
                staged = Path(temp)/name
                artifacts = staged/"artifacts"
                artifacts.mkdir(parents=True)
                (staged/"attestation.json").write_bytes(record)
                (staged/"attestation.json.sig").write_bytes(signature)
                (artifacts/"manifest.json").write_bytes(manifest)
                for filename in entries:
                    (artifacts/filename).write_bytes(read_file(prefix+"/artifacts", filename, sha, LIMIT))
                staged.rename(output/name)
            count += 1
        except (ValueError, KeyError, TypeError, AttributeError, OSError, subprocess.SubprocessError):
            # Missing signatures, inaccessible refs and corrupt transport are
            # never reusable; ordinary tests remain pending.
            continue
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Discovered {discover(args.revision,args.output)} evidence candidates")
