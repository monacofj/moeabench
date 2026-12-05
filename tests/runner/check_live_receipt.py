# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end transport/signature smoke check with a disposable pilot key.

The inventory in this pilot is derived from the observed run, NOT an
independently approved production inventory. No trust policy is installed.
"""
import sys
from pathlib import Path
import tempfile
import subprocess
import tarfile
import attestation as a
import adaptive

state, root, public_key = map(Path,sys.argv[1:])
attempts = list(state.glob("basic-*/attempt-*/attestation.json"))
a.require(len(attempts)==1,"Expected exactly one signed basic attempt")
record_path = attempts[0]
attempt = record_path.parent
artifacts = attempt/"artifacts"
record = a.load(record_path)
a.require((attempt/"exit-code.txt").read_text().strip()=="0","Failed basic execution")
a.require(record["scope"]=="basic","Unexpected scope")
expected = {b["suite"]:{"count":b["passed"],"sha256":record["inventory_sha256"][b["suite"]]}
            for b in record["batches"][:-1]}
policy = dict(schema=a.NAMESPACE, principal="qualification-only",
              allowed_signers=["qualification-only "+public_key.read_text().strip()],
              approved_images=[record["image_sha256"]],
              approved_contracts=[],
              approved_inventory={},
              not_before="2000-01-01T00:00:00+00:00")
with tempfile.TemporaryDirectory() as tmp:
    # The executor tests git archive, not the developer's working directory.
    # Verify the same committed tree independently, without local generated files.
    revision = subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    a.require(revision == record["source_revision"],"Qualification revision changed")
    archive = Path(tmp)/"source.tar"
    with archive.open("wb") as stream:
        subprocess.run(["git","-C",str(root),"archive",revision],stdout=stream,check=True)
    candidate = Path(tmp)/"candidate"
    with tarfile.open(archive) as tar:
        tar.extractall(candidate,filter="data")
    policy["approved_contracts"] = [a.execution_contract(candidate)]
    policy["approved_inventory"] = {a.digest(a.canonical(a.identity(candidate))):expected}
    print("Signed identity:",record["identity"])
    print("Committed identity:",a.identity(candidate))
    print("Signed contract:",record["execution_contract"])
    print("Committed contract:",a.execution_contract(candidate))
    path=Path(tmp)/"policy.json"
    path.write_bytes(a.canonical(policy))
    a.verify(candidate,artifacts,record_path,attempt/"attestation.json.sig",path,"basic")
    plan=adaptive.plan(candidate,attempt.parent,path,"adaptive")
    a.require(not plan["execute"] and set(plan["reuse"])==set(adaptive.ORDINARY),"Adaptive reuse failed")
    policy["approved_inventory"]={}
    path.write_bytes(a.canonical(policy))
    plan=adaptive.plan(candidate,attempt.parent,path,"adaptive")
    a.require(plan["execute"]==list(adaptive.ORDINARY),"Fallback failed")
print("QUALIFICATION ONLY: signed receipt and fallback verified")
print(a.canonical({"identity":record["identity"],"inventory":expected,
                   "image":record["image_sha256"],"contract":record["execution_contract"]}).decode(),end="")
