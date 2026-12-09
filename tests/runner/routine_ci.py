# SPDX-License-Identifier: GPL-3.0-or-later
"""Routine scheduling only. No scientific certificate is issued or accepted here."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import attestation as a
import discover_evidence as transport

SCOPES = ("unit", "integration", "numeric")
WORKFLOWS = ("reference-execution.yml", "reference-adaptive.yml")
COMMANDS = {"basic": "test", "unit": "test-unit",
            "integration": "test-integration", "numeric": "test-numeric"}


def record(root, verifier, folder):
    """Validate completeness, exact inputs and reference execution contract.

    The trusted maintainer or the successful hosted workflow asserts the actual
    pinned build and observed inventory. No per-source administrative registry.
    This is a cooperative maintainer model, not adversarial proof.
    """
    evidence = folder / "attestation.json"
    item = a.load(evidence)
    scope = item["scope"]
    a.require(scope in COMMANDS and item["schema"] == a.NAMESPACE, "Unknown scope/schema")
    a.require(evidence.read_bytes() == a.canonical(item), "Noncanonical receipt")
    a.require(item["identity"] == a.identity(root), "Changed scientific inputs")
    a.require(item["reference_environment_sha256"] == a.reference_environment(root),
              "Changed reference environment")
    a.require(item["execution_contract"] == a.execution_contract(root) ==
              a.execution_contract(verifier), "Unqualified runner change")
    a.require(a.HEX.fullmatch(item["image_sha256"]), "Invalid observed image")
    artifacts = folder / "artifacts"
    a.require(item["artifact_manifest_sha256"] == a.manifest(artifacts), "Changed artifacts")
    report = a.load(artifacts / "results.json")
    a.require(item["batches"] == a.complete(report, scope), "Incomplete execution")
    a.require(item["inventory_sha256"] == a.receipts(artifacts, item["batches"]),
              "Incomplete selection receipt")
    a.require(item["source_revision"] == report["source"] and
              item["image_sha256"] == report["image"].removeprefix("sha256:"),
              "Provenance mismatch")
    a.require(item["command"] == ["make", COMMANDS[scope]], "Unexpected command")
    issued = datetime.fromisoformat(item["issued_at"])
    a.require(issued.tzinfo is not None and issued <= datetime.now(timezone.utc),
              "Invalid issue date")
    return item


def signed(root, verifier, folder):
    item = record(root, verifier, folder)
    # Reuse the already qualified maintainer public key, read from the base.
    # Legacy pilot inventory, image and contract registries are not consulted.
    trust = a.load(verifier / "tests/runner/trust-policy.candidate.json")
    a.require(trust["schema"] == a.NAMESPACE and bool(trust["allowed_signers"]),
              "No trusted issuer")
    a.require(datetime.fromisoformat(item["issued_at"]) >=
              datetime.fromisoformat(trust["not_before"]), "Revoked evidence")
    sig = folder / "attestation.json.sig"
    a.require(sig.is_file() and not sig.is_symlink() and sig.stat().st_size < 16384,
              "Missing signature")
    with tempfile.TemporaryDirectory() as tmp:
        allowed = Path(tmp) / "signers"
        allowed.write_text("\n".join(trust["allowed_signers"]) + "\n")
        subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(allowed), "-I",
                        trust["principal"], "-n", a.NAMESPACE, "-s", str(sig)],
                       input=(folder/"attestation.json").read_bytes(),
                       check=True, stdout=subprocess.DEVNULL)
    return item


def api(path):
    return transport.api(path)


def hosted(root, verifier, output, pending):
    """Only completed successful same-repository runs with actual execution
    receipts, not skipped scopes or self-published unsigned Git branches."""
    repo = transport.REPO
    for workflow in WORKFLOWS:
        trusted = verifier / ".github/workflows" / workflow
        if not trusted.is_file() and not (verifier / "tests/runner/routine_ci.py").is_file():
            # First deployment pilot only; legacy checks remain authoritative.
            trusted = root / ".github/workflows" / workflow
        if not trusted.is_file():
            continue
        try:
            runs = api(f"repos/{repo}/actions/workflows/{workflow}/runs?status=success&per_page=12")["workflow_runs"]
        except (ValueError, KeyError, OSError, subprocess.SubprocessError):
            continue
        for run in runs:
            if not pending:
                return
            try:
                if (run["conclusion"] != "success" or run["head_repository"]["full_name"] != repo
                    or run["path"].split("@")[0] != f".github/workflows/{workflow}"
                    or run["event"] not in ("workflow_dispatch", "pull_request")):
                    continue
                run_id = int(run["id"])
                artifacts = api(f"repos/{repo}/actions/runs/{run_id}/artifacts")["artifacts"]
                matches = [x for x in artifacts if x["name"] == "routine-executed" and
                           not x["expired"] and 0 < x["size_in_bytes"] <= 8*1024**2]
                if len(matches) != 1:
                    continue
                dest = output / str(run_id)
                dest.mkdir()
                subprocess.run(["gh", "run", "download", str(run_id), "--repo", repo,
                                "--name", "routine-executed", "--dir", str(dest)],
                               check=True, timeout=60, stdout=subprocess.DEVNULL)
                for folder in sorted(dest.iterdir()):
                    if not folder.is_dir() or folder.is_symlink():
                        continue
                    try:
                        item = record(root, verifier, folder)
                        rev = item["source_revision"]
                        if run["event"] == "workflow_dispatch":
                            a.require(rev == run["head_sha"], "Different dispatch revision")
                        # Exact workflow bytes at the actual tested revision.
                        workflow_bytes = transport.read_file(".github/workflows", workflow, rev, a.LIMIT)
                        a.require(workflow_bytes == trusted.read_bytes(), "Different workflow")
                        yield item, f"GitHub Actions run {run_id}"
                    except (ValueError, KeyError, TypeError, AttributeError, OSError, subprocess.SubprocessError):
                        continue
            except (ValueError, KeyError, TypeError, AttributeError, OSError, subprocess.SubprocessError):
                continue


def cover(item, pending, reuse, origin):
    for scope in SCOPES if item["scope"] == "basic" else (item["scope"],):
        if scope in pending:
            pending.remove(scope)
            reuse[scope] = origin


def plan(root, verifier, revision, allow_reuse):
    pending, reuse = list(SCOPES), {}
    if allow_reuse:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Candidate-tree data only. The trusted base supplies this verifier.
            evidence = root / "evidence" / "receipts"
            if not (evidence.parent.is_symlink() or evidence.is_symlink()):
                for scope in COMMANDS:
                    folder = evidence / scope
                    if not folder.is_dir() or folder.is_symlink():
                        continue
                    try:
                        item = signed(root, verifier, folder)
                        a.require(item["scope"] == scope, "Wrong receipt slot")
                        cover(item, pending, reuse, f"evidence/receipts/{scope}")
                    except (ValueError, KeyError, TypeError, AttributeError, OSError, subprocess.SubprocessError):
                        continue
                    if not pending:
                        break
            # Only search hosted evidence for scopes not covered locally.
            if pending:
                hosted_dir = tmp / "hosted"
                hosted_dir.mkdir()
                for item, origin in hosted(root, verifier, hosted_dir, pending):
                    cover(item, pending, reuse, origin)
                    if not pending:
                        break
    return {"execute": pending, "reuse": reuse}


def scientific_signal(root, base):
    current, previous = a.identity(root), a.identity(base)
    changed = [k for k in ("source_sha256", "verification_sha256")
               if current[k] != previous[k]]
    if a.reference_environment(root) != a.reference_environment(base):
        changed.append("reference_environment")
    # A changed certification archive also demands review; never infer approval.
    def registry(tree):
        directory = tree / "moeabench/certifications"
        if not directory.exists():
            directory = tree / "moeabench/resources/certifications"
        return {p.relative_to(directory).as_posix(): a.file_digest(p)
                for p in directory.rglob("*") if p.is_file()}
    if registry(root) != registry(base):
        changed.append("certification_registry")
    if changed:
        return ("REVIEW: changed " + ", ".join(changed) +
                ". Check applicability of numeric, performance and GT evidence "
                "under ADRs 0050/0056/0059. Re-certify only affected scopes "
                "if needed; preferably locally. No automatic certification.")
    return ("NO NEW TRIGGER: scientific identities, environment and registry "
            "unchanged relative to base. Existing unresolved obligations remain; "
            "this is not a certification verdict.")


def bundle(root, state, scope, destination):
    attempts = list(state.glob(f"{scope}-*/attempt-*/artifacts"))
    a.require(len(attempts) == 1, "Expected one actual attempt")
    item = a.claim(root, attempts[0], scope)
    target = destination / scope
    target.mkdir(parents=True, exist_ok=False)
    shutil.copytree(attempts[0], target / "artifacts")
    (target / "attestation.json").write_bytes(a.canonical(item))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("plan", "bundle"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--verifier", type=Path)
    p.add_argument("--revision")
    p.add_argument("--allow-reuse", action="store_true")
    p.add_argument("--scope", choices=COMMANDS)
    p.add_argument("--state", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.action == "bundle":
        bundle(args.root, args.state, args.scope, args.output)
        return
    result = plan(args.root, args.verifier, args.revision, args.allow_reuse)
    result["scientific_review"] = scientific_signal(args.root, args.verifier)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
