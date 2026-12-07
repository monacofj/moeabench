# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify a frozen artifact snapshot and publish it in one evidence commit."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

attempt = Path(sys.argv[1]).resolve()
repo, ref, prefix = sys.argv[2:]
root = attempt / "artifacts"
if not root.exists():
    sys.exit(0)  # Build failure: no scientific artifacts exist.
manifest = root / "manifest.json"
if not manifest.is_file() or manifest.is_symlink():
    raise RuntimeError("Missing complete artifact manifest")
entries = json.loads(manifest.read_text())
pattern = re.compile(r"(?:(?:(?:diversification|selection|qualification)-)?DTLZ[56]-M(?:5|6|10|20|40)|pilot-[0-3])/(?:gt175-(?:dimensional-full|diversification|selection|qualification)-DTLZ[56]-M(?:5|6|10|20|40)(?:-[A-Za-z0-9-]+)?\.(?:json|npz)|complete\.json|result\.txt)")
total = 0
for name, expected in entries.items():
    if name not in {"examples-results.json", "report.md", "results.json", "execution.log", "numeric-certificate.json", "certified_environment.json", "performance-vs-0.18.0.json", "telemetry.json", "receipt-unit.json", "receipt-integration.json", "receipt-numeric.json"} and not pattern.fullmatch(name):
        raise RuntimeError("Unexpected artifact path")
    path = root / name
    if path.resolve() != path or not path.is_file():
        raise RuntimeError("Unsafe or missing artifact")
    size = path.stat().st_size
    total += size
    if size != expected["bytes"] or size > 90 * 1024**2 or total > 512 * 1024**2:
        raise RuntimeError("Artifact size mismatch or budget exceeded")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
            raise RuntimeError("Artifact digest mismatch")

# Detached signatures bind the manifest without making its hash circular.
# This transports an issuer assertion; only the independent verifier grants trust.
sidecars = {}
for name in ("attestation.json", "attestation.json.sig"):
    path = attempt / name
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 2 * 1024**2:
            raise RuntimeError("Unsafe attestation sidecar")
        sidecars[name] = path.read_bytes()
if sidecars:
    if set(sidecars) != {"attestation.json", "attestation.json.sig"}:
        raise RuntimeError("Incomplete detached attestation")
    record = json.loads(sidecars["attestation.json"])
    canonical = (json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)+"\n").encode("ascii")
    if record.get("artifact_manifest_sha256") != hashlib.sha256(canonical).hexdigest():
        raise RuntimeError("Attestation manifest mismatch")

# Git transport avoids REST contents API payload limits. Use a temporary repository
# and an empty Git credential-helper configuration scoped to this subprocess.
def git(*args, **kwargs):
    return subprocess.run(["git", "-c", "credential.helper=", "-c",
                           "credential.helper=!gh auth git-credential", *args],
                          check=True, text=True, **kwargs)

with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    git("init", "-q", tmp)
    git("-C", tmp, "remote", "add", "origin", f"https://github.com/{repo}.git")
    git("-C", tmp, "fetch", "--depth=1", "origin", f"refs/heads/{ref}")
    git("-C", tmp, "checkout", "--detach", "FETCH_HEAD")
    target = work / prefix / "artifacts"
    if target.exists():
        # Retry must match the already published snapshot exactly.
        remote = {str(p.relative_to(target)): p.read_bytes()
                  for p in target.rglob("*") if p.is_file()}
        local = {n: (root/n).read_bytes() for n in entries}
        local["manifest.json"] = manifest.read_bytes()
        remote_sidecars = {name: (target.parent/name).read_bytes() for name in ("attestation.json", "attestation.json.sig") if (target.parent/name).is_file()}
        if remote != local or remote_sidecars != sidecars:
            raise RuntimeError("Conflicting published artifacts; refusing overwrite")
    else:
        import shutil
        target.mkdir(parents=True)
        for name in [*entries, "manifest.json"]:
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, dest)
        # Only the already validated manifest entries may bypass ignore rules.
        expected_paths = [str((target / name).relative_to(work)) for name in [*entries, "manifest.json"]]
        for name, data in sidecars.items():
            dest = target.parent/name
            dest.write_bytes(data)
            expected_paths.append(str(dest.relative_to(work)))
        git("-C", tmp, "add", "-f", "--", *expected_paths)
        staged = git("-C", tmp, "diff", "--cached", "--name-only", "-z",
                     capture_output=True).stdout.split("\0")
        if set(filter(None, staged)) != set(expected_paths):
            raise RuntimeError("Staged publication differs from manifest")
        git("-C", tmp, "-c", "user.name=MoeaBench evidence",
            "-c", "user.email=moeabench-evidence@users.noreply.github.com",
            "commit", "-m", "Record local execution artifacts [skip ci]")
        git("-C", tmp, "push", "origin", f"HEAD:refs/heads/{ref}")
