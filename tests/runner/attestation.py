# SPDX-License-Identifier: GPL-3.0-or-later
"""Detached SSH signatures for reusable ordinary test execution evidence.

Prototype: run from a trusted checkout, not candidate-controlled code.
Trust policy and approved image IDs are externally supplied. No CI skip
is enabled by this module. Scientific certification is a separate gate.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

NAMESPACE = "moeabench-test-attestation-v1"
SCOPES = {
    "basic": ["UNIT", "INTEGRATION (BASIC)", "STABILITY (BASIC)"],
    "unit": ["UNIT"],
    "integration": ["INTEGRATION (BASIC)"],
    "numeric": ["STABILITY (BASIC)"],
}
HEX = re.compile(r"[0-9a-f]{64}")
LIMIT = 2 * 1024**2

def require(condition, message):
    if not condition:
        raise ValueError(message)

def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)+"\n").encode("ascii")

def unique(pairs):
    result = {}
    for k,v in pairs:
        require(k not in result, "Duplicate JSON key")
        result[k] = v
    return result

def load(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= LIMIT, "Missing or oversized JSON")
    return json.loads(path.read_bytes(), object_pairs_hook=unique)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def file_digest(path):
    require(path.is_file() and not path.is_symlink(), "Missing or unsafe file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def identity(root):
    # Import only from the trusted verifier's own checkout; never execute
    # the candidate's source_identity.py.
    import importlib.util
    trusted = Path(__file__).resolve().parents[2] / "moeabench/source_identity.py"
    spec = importlib.util.spec_from_file_location("_trusted_identity", trusted)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.source_identity(root)

def execution_contract(root):
    runner = root / "tests/runner"
    paths = ["Containerfile", "requirements-hashed.lock", "inside.sh", "run.sh", "report.py", "snapshot.py", "attestation.py", "reference_receipt.py"]
    return digest(canonical({name:file_digest(runner/name) for name in paths}))

def complete(report, scope):
    require(scope in SCOPES, "Unsupported attestation scope")
    require(report.get("kind") == "operational-test-result" and report.get("exit_code") == 0, "Execution unsuccessful")
    batches = report["batches"]
    names = [b["suite"] for b in batches]
    require(names == SCOPES[scope]+["TOTAL"], "Missing or unexpected suite")
    for b in batches:
        require(b["status"] == "PASS" and type(b["passed"]) is int and b["passed"] > 0 and b["passed"] == b["total"], "Incomplete suite")
        require(all(b[k] == 0 for k in ("failed","errors","skipped")), "Nonpassing tests")
    require(sum(b["passed"] for b in batches[:-1]) == batches[-1]["passed"], "Inconsistent total")
    return batches

def manifest(directory):
    require(directory.is_dir() and not directory.is_symlink(), "Unsafe artifact directory")
    entries = load(directory/"manifest.json")
    require(isinstance(entries,dict) and "results.json" in entries, "Missing results")
    for name, info in entries.items():
        require(name in {"report.md","results.json","execution.log","telemetry.json","receipt-unit.json","receipt-integration.json","receipt-numeric.json"}, "Unexpected ordinary evidence")
        path = directory/name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == info["bytes"] and file_digest(path) == info["sha256"], "Artifact mismatch")
    return digest(canonical(entries))

RECEIPT_SCOPES = {"UNIT":"unit", "INTEGRATION (BASIC)":"integration", "STABILITY (BASIC)":"numeric"}
MARKERS = {"unit":"scope_unit", "integration":"scope_integration and (level_smoke or level_basic)", "numeric":"scope_stability and (level_smoke or level_basic)"}

def receipts(artifacts, batches):
    entries = load(artifacts/"manifest.json")
    result = {}
    for batch in batches[:-1]:
        scope = RECEIPT_SCOPES[batch["suite"]]
        name = f"receipt-{scope}.json"
        require(name in entries, "Receipt missing from signed manifest")
        item = load(artifacts/name)
        require(item["schema"] == "moeabench-pytest-receipt-v1" and item["scope"] == scope and item["marker"] == MARKERS[scope], "Unexpected receipt selection")
        require(item["complete"] is True and item["exit_code"] == 0 and item["selected"] == item["passed"] == batch["passed"], "Incomplete receipt")
        require(HEX.fullmatch(item["inventory_sha256"]), "Invalid inventory hash")
        result[batch["suite"]] = item["inventory_sha256"]
    require({n for n in entries if n.startswith("receipt-")} == {f"receipt-{RECEIPT_SCOPES[n]}.json" for n in result}, "Unexpected receipt scope")
    return result

def reference_environment(root):
    return file_digest(root / "moeabench/resources/certified_environment.json")

def claim(root, artifacts, scope):
    report = load(artifacts/"results.json")
    batches = complete(report,scope)
    image = report.get("image","").removeprefix("sha256:")
    require(HEX.fullmatch(image), "Invalid image")
    source = report.get("source","")
    require(re.fullmatch(r"[0-9a-f]{40}",source), "Invalid execution revision")
    actual = subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    require(source == actual, "Attestation must originate from tested revision")
    require(not subprocess.check_output(["git","-C",str(root),"status","--porcelain","--untracked-files=no"],text=True).strip(), "Dirty source")
    # Compute identities from the exact Git archive, not mutable/untracked files.
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp)/"source.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git","-C",str(root),"archive",actual],stdout=stream,check=True)
        import tarfile
        with tarfile.open(archive) as tar:
            tar.extractall(Path(tmp)/"tree",filter="data")
        source_root = Path(tmp)/"tree"
        source_id = identity(source_root)
        contract = execution_contract(source_root)
        environment = reference_environment(source_root)
    return dict(schema=NAMESPACE, scope=scope, command=["make", {"basic":"test","unit":"test-unit","integration":"test-integration","numeric":"test-numeric"}[scope]],
                source_revision=source, identity=source_id, execution_contract=contract,
                image_sha256=image, reference_environment_sha256=environment,
                artifact_manifest_sha256=manifest(artifacts),
                batches=batches, inventory_sha256=receipts(artifacts,batches), issued_at=datetime.now(timezone.utc).isoformat())

def verify(root, artifacts, evidence, signature, policy, scope):
    # Policy is a trusted external file. Its key allowlist is not read from PR code.
    p = load(policy)
    require(p.get("schema") == NAMESPACE, "Unknown trust policy")
    record = load(evidence)
    require(isinstance(record,dict), "Malformed record")
    require(record.get("schema") == NAMESPACE and record.get("scope") == scope, "Scope/schema mismatch")
    require(evidence.read_bytes() == canonical(record), "Noncanonical attestation")
    require(record["identity"] == identity(root) and record["execution_contract"] == execution_contract(root), "Stale execution")
    require(record["reference_environment_sha256"] == reference_environment(root), "Changed reference environment")
    require(record["image_sha256"] in p["approved_images"], "Unqualified image")
    require(record["execution_contract"] in p["approved_contracts"], "Unqualified execution contract")
    require(record["artifact_manifest_sha256"] == manifest(artifacts), "Manifest mismatch")
    report = load(artifacts/"results.json")
    require(record["batches"] == complete(report,scope), "Result mismatch")
    # Independently approved expected counts, keyed by both scientific digests.
    # Missing inventory is not proof of completeness and must force execution.
    identity_key = digest(canonical(record["identity"]))
    expected = p["approved_inventory"][identity_key]
    require(record["inventory_sha256"] == receipts(artifacts,record["batches"]), "Receipt mismatch")
    for batch in record["batches"][:-1]:
        approved = expected[batch["suite"]]
        require(batch["passed"] == approved["count"] and record["inventory_sha256"][batch["suite"]] == approved["sha256"], "Incomplete approved inventory")
    require(record["source_revision"] == report["source"] and record["image_sha256"] == report["image"].removeprefix("sha256:"), "Provenance mismatch")
    require(record["command"] == ["make", {"basic":"test","unit":"test-unit","integration":"test-integration","numeric":"test-numeric"}[scope]], "Command mismatch")
    issued = datetime.fromisoformat(record["issued_at"])
    require(issued.tzinfo is not None and issued <= datetime.now(timezone.utc), "Invalid timestamp")
    require(issued >= datetime.fromisoformat(p["not_before"]), "Revoked or obsolete evidence")
    with tempfile.TemporaryDirectory() as tmp:
        allowed = Path(tmp)/"allowed_signers"
        allowed.write_text("\n".join(p["allowed_signers"])+"\n")
        require(signature.is_file() and not signature.is_symlink() and signature.stat().st_size < 16384, "Missing signature")
        subprocess.run(["ssh-keygen","-Y","verify","-f",str(allowed),"-I",p["principal"],"-n",NAMESPACE,"-s",str(signature)],input=evidence.read_bytes(),check=True)
    return record

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["emit","verify"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--scope", choices=SCOPES, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args()
    if args.action == "emit":
        require(args.key is not None, "Explicit issuer key required")
        require(not args.evidence.exists() and not Path(str(args.evidence)+".sig").exists(), "Refusing overwrite")
        with args.evidence.open("xb") as out:
            out.write(canonical(claim(args.root,args.artifacts,args.scope)))
        subprocess.run(["ssh-keygen","-Y","sign","-f",str(args.key),"-n",NAMESPACE,str(args.evidence)],check=True)
    else:
        require(args.policy is not None, "External trust policy required")
        verify(args.root,args.artifacts,args.evidence,Path(str(args.evidence)+".sig"),args.policy,args.scope)
        print("VALID")

if __name__ == "__main__":
    main()
