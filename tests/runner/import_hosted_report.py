# SPDX-License-Identifier: GPL-3.0-or-later
"""Import reviewed hosted ordinary reports; never grant receipt reuse or commit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import attestation as a
import routine_ci as ci
import discover_evidence as transport


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path]))


def import_report(root, run_id, scope):
    repo = transport.REPO
    prefix = f"repos/{repo}/actions"
    run = api(f"{prefix}/runs/{run_id}")
    a.require(run["status"] == "completed" and run["conclusion"] == "success"
              and run["head_repository"]["full_name"] == repo
              and run["event"] in ("pull_request", "workflow_dispatch")
              and run["path"].split("@")[0] in
              {f".github/workflows/{name}" for name in ci.WORKFLOWS},
              "Not a successful same-repository ordinary workflow")
    entries = api(f"{prefix}/runs/{run_id}/artifacts?per_page=100")["artifacts"]
    matches = [x for x in entries if x["name"] == "routine-executed"
               and not x["expired"] and 0 < x["size_in_bytes"] <= 8*1024**2]
    a.require(len(matches) == 1, "Missing or ambiguous hosted evidence")
    artifact = matches[0]
    parent = root / "evidence"
    slots = parent / "hosted"
    for directory in (parent, slots):
        a.require(not directory.is_symlink(), "Unsafe report directory")
        directory.mkdir(exist_ok=True)
    target = slots / scope
    a.require(not target.is_symlink() and
              (not target.exists() or target.is_dir()), "Unsafe report slot")
    with tempfile.TemporaryDirectory(prefix=".import-", dir=slots) as tmp:
        tmp = Path(tmp)
        archive = tmp / "receipt.zip"
        with archive.open("wb") as stream:
            subprocess.run(["gh", "api", f"{prefix}/artifacts/{artifact['id']}/zip"],
                           stdout=stream, check=True)
        a.require(0 < archive.stat().st_size <= 8*1024**2, "Oversized archive")
        digest = "sha256:" + hashlib.sha256(archive.read_bytes()).hexdigest()
        a.require(digest == artifact["digest"], "Hosted archive digest mismatch")
        stage = tmp / "new"
        stage.mkdir()
        # Extract only known flat receipt files, never arbitrary archive paths.
        with zipfile.ZipFile(archive) as z:
            names = set()
            total = 0
            for entry in z.infolist():
                if entry.is_dir() or not entry.filename.startswith(scope + "/"):
                    continue
                rel = entry.filename[len(scope)+1:]
                a.require(rel == "attestation.json" or
                          (rel.startswith("artifacts/") and
                           rel.count("/") == 1 and rel.split("/")[-1] in
                           {"manifest.json", "report.md", "results.json",
                            "execution.log", "telemetry.json",
                            "receipt-unit.json", "receipt-integration.json",
                            "receipt-numeric.json"}), "Unexpected evidence path")
                a.require(rel not in names and entry.file_size <= a.LIMIT,
                          "Duplicate or oversized entry")
                names.add(rel)
                total += entry.file_size
                a.require(total <= 16*1024**2, "Uncompressed evidence budget exceeded")
                path = stage / rel
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(z.read(entry))
        record = a.load(stage / "attestation.json")
        artifacts = stage / "artifacts"
        manifest = a.load(artifacts / "manifest.json")
        a.require({"report.md", "results.json", "execution.log"} <= set(manifest),
                  "Incomplete operational reports")
        a.require(names == {"attestation.json", "artifacts/manifest.json"} |
                  {"artifacts/" + name for name in manifest},
                  "Unmanifested hosted evidence")
        a.require(record["schema"] == a.NAMESPACE and record["scope"] == scope
                  and record["command"] == ["make", ci.COMMANDS[scope]]
                  and record["artifact_manifest_sha256"] == a.manifest(artifacts),
                  "Invalid receipt or manifest")
        report = a.load(artifacts / "results.json")
        a.require(record["batches"] == a.complete(report, scope)
                  and record["inventory_sha256"] == a.receipts(artifacts, record["batches"])
                  and record["source_revision"] == report["source"]
                  and record["image_sha256"] == report["image"].removeprefix("sha256:"),
                  "Inconsistent receipt")
        revision = record["source_revision"]
        a.require(len(revision) == 40
                  and all(c in "0123456789abcdef" for c in revision),
                  "Invalid source revision")
        if run["event"] == "workflow_dispatch":
            a.require(revision == run["head_sha"], "Different dispatch revision")
        elif revision != run["head_sha"]:
            commit = api(f"repos/{repo}/commits/{revision}")
            a.require(run["head_sha"] in {p["sha"] for p in commit["parents"]},
                      "Source is not the tested PR merge candidate")
        provenance = dict(schema=1, kind="hosted-operational-report",
                          repository=repo, run_id=run_id, artifact_id=artifact["id"],
                          archive_sha256=digest, workflow=run["path"],
                          head_sha=run["head_sha"], source_revision=revision,
                          scope=scope, receipt_reuse=False, certification=False)
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
        old = tmp / "old"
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--scope", choices=ci.COMMANDS, default="basic")
    args = parser.parse_args()
    print("Review and commit:", import_report(args.root.resolve(), args.run, args.scope))
