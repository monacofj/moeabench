# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline merge certification gate, using independently approved evidence.

Policy must be maintained outside the candidate checkout. It explicitly
binds a scientific acceptance decision to content and reference identities.
Unknown applicability is a blocking condition. No certification is launched.
This gate does not replace the fresh independent basic CI job.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import attestation as a

SCHEMA = "moeabench-merge-acceptance-v1"
KINDS = {"numeric", "performance", "gt"}
HEX = re.compile(r"[a-f0-9]{64}")


def evaluate(root, policy_path):
    policy = a.load(policy_path)
    a.require(policy["schema"] == SCHEMA, "Unknown merge policy")
    identity = a.identity(root)
    key = a.digest(a.canonical(identity))
    decision = policy["candidates"][key]
    a.require(decision["identity"] == identity, "Scientific identity mismatch")
    a.require(decision["reference_environment_sha256"] == a.reference_environment(root),
              "Reference environment changed")
    a.require(decision["execution_contract"] == a.execution_contract(root),
              "Execution contract changed")
    requirements = decision["requirements"]
    a.require(set(requirements) == KINDS, "Unknown certification applicability")
    verdicts = {}
    for kind, entry in requirements.items():
        a.require(isinstance(entry, dict), "Invalid certification decision")
        state = entry["status"]
        reason = entry.get("rationale")
        a.require(isinstance(reason, str) and bool(reason.strip()), "Missing acceptance rationale")
        if state == "NOT_APPLICABLE":
            verdicts[kind] = state
            continue
        a.require(state == "ACCEPTED", f"{kind}: certification not accepted")
        # This digest represents the protected authority's reviewed evidence;
        # it is not a claim of automatic validation of arbitrary certificates.
        hashes = entry["evidence_sha256"]
        a.require(isinstance(hashes,list) and bool(hashes) and
                  all(isinstance(h,str) and HEX.fullmatch(h) for h in hashes),
                  f"{kind}: missing reviewed evidence digests")
        verdicts[kind] = state
    return {"identity":identity, "certifications":verdicts,
            "fresh_basic_required":True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--policy", required=True, type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(evaluate(args.root,args.policy),sort_keys=True))
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        print(f"MERGE BLOCKED: {exc}",file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
