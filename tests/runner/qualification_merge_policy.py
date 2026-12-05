# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise positive and negative policy paths without issuing scientific approval.

This harness uses a temporary synthetic acceptance decision for the actual
candidate identity. Its output cannot satisfy the real acceptance job.
"""
import argparse
import tempfile
from pathlib import Path
import attestation as a
import merge_gate as g
from ci_plan import snapshot

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repository",type=Path,required=True)
    p.add_argument("--revision",required=True)
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/"candidate"
        snapshot(args.repository,args.revision,root)
        identity=a.identity(root)
        key=a.digest(a.canonical(identity))
        decision=dict(identity=identity,
                      reference_environment_sha256=a.reference_environment(root),
                      execution_contract=a.execution_contract(root),
                      requirements={kind:dict(status="ACCEPTED",
                          rationale="SYNTHETIC QUALIFICATION ONLY",
                          evidence_sha256=["0"*64]) for kind in g.KINDS})
        policy=Path(tmp)/"synthetic.json"
        data=dict(schema=g.SCHEMA,candidates={key:decision})
        policy.write_bytes(a.canonical(data))
        assert g.evaluate(root,policy)["fresh_basic_required"]
        for kind in sorted(g.KINDS):
            original=decision["requirements"][kind]
            decision["requirements"][kind]={"status":"FAILED","rationale":"Synthetic rejection"}
            policy.write_bytes(a.canonical(data))
            try:
                g.evaluate(root,policy)
            except ValueError:
                pass
            else:
                raise RuntimeError("Failed certification was accepted")
            decision["requirements"][kind]=original
        print("QUALIFICATION ONLY: positive and negative policy decisions validated; no certification issued")

if __name__=="__main__":
    main()
