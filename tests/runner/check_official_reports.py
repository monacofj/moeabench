# SPDX-License-Identifier: GPL-3.0-or-later
"""Check versioned operational evidence and hosted import without network."""
import hashlib
import io
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile

import attestation as a
import import_hosted_report as h

ROOT = Path(__file__).resolve().parents[2]
for origin in ("receipts", "hosted"):
    for slot in sorted((ROOT / "evidence" / origin).iterdir()):
        if not slot.is_dir():
            continue
        record = a.load(slot / "attestation.json")
        artifacts = slot / "artifacts"
        manifest = a.load(artifacts / "manifest.json")
        assert {"report.md", "results.json", "execution.log"} <= set(manifest)
        assert record["scope"] == slot.name
        assert record["artifact_manifest_sha256"] == a.manifest(artifacts)
        report = a.load(artifacts / "results.json")
        assert record["batches"] == a.complete(report, slot.name)
        assert record["inventory_sha256"] == a.receipts(artifacts, record["batches"])
        assert report["source"] == record["source_revision"]
        assert report["image"].removeprefix("sha256:") == record["image_sha256"]
        if origin == "receipts":
            assert (slot / "attestation.json.sig").stat().st_size > 0
        else:
            provenance = a.load(slot / "provenance.json")
            assert provenance["source_revision"] == record["source_revision"]
            assert not provenance["receipt_reuse"] and not provenance["certification"]

slot = ROOT / "evidence/hosted/basic"
provenance = a.load(slot / "provenance.json")
files = {str(p.relative_to(slot)): p.read_bytes()
         for p in slot.rglob("*") if p.is_file() and p.name != "provenance.json"}
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for name, data in files.items():
        z.writestr("basic/" + name, data)
archive = buffer.getvalue()
digest = "sha256:" + hashlib.sha256(archive).hexdigest()
run_id = provenance["run_id"]
artifact = dict(name="routine-executed", expired=False, size_in_bytes=len(archive),
                id=provenance["artifact_id"], digest=digest)
run = dict(status="completed", conclusion="success", event="pull_request",
           head_repository={"full_name": provenance["repository"]},
           path=provenance["workflow"], head_sha=provenance["head_sha"])

def api(path):
    if path.endswith(f"/runs/{run_id}"):
        return run
    if path.endswith(f"/runs/{run_id}/artifacts?per_page=100"):
        return {"artifacts": [artifact]}
    if path.endswith("/commits/" + provenance["source_revision"]):
        return {"parents": [{"sha": provenance["head_sha"]}]}
    raise AssertionError(path)

def download(args, stdout, check):
    assert args[-1].endswith(f"/{artifact['id']}/zip") and check
    stdout.write(archive)

with tempfile.TemporaryDirectory() as tmp, patch.object(h, "api", api), patch.object(h.subprocess, "run", download):
    root = Path(tmp)
    target = h.import_report(root, run_id, "basic")
    for name, data in files.items():
        assert (target / name).read_bytes() == data
    assert a.load(target / "provenance.json")["archive_sha256"] == digest
    h.import_report(root, run_id, "basic")
    artifact["digest"] = "sha256:" + "0" * 64
    try:
        h.import_report(root, run_id, "basic")
    except ValueError as error:
        assert "digest mismatch" in str(error)
    else:
        raise AssertionError("Corrupted archive was accepted")
    for name, data in files.items():
        assert (target / name).read_bytes() == data
print("Official local and hosted reports: manifests, completeness, import and safe replacement passed.")
