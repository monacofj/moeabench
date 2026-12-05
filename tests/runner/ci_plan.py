# SPDX-License-Identifier: GPL-3.0-or-later
"""Protected-checkout entry point for a candidate-data-only planning job.

The caller must pin the verifier revision independently of the candidate.
The policy is supplied by repository administration, never by candidate code.
This program does not run candidate code, and never treats an unavailable
policy or transport as permission to skip.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import tarfile
import re
import adaptive
import sys
import discover_evidence
import merge_gate

def snapshot(repo, revision, destination):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid candidate revision")
    archive = destination.parent / "candidate.tar"
    with archive.open("wb") as stream:
        subprocess.run(["git","-C",str(repo),"archive",revision],stdout=stream,check=True)
    with tarfile.open(archive) as tar:
        tar.extractall(destination,filter="data")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repository",type=Path,required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--merge-policy",type=Path)
    p.add_argument("--mode",choices=("adaptive","merge","full"),required=True)
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/"candidate"
        snapshot(args.repository,args.revision,root)
        evidence=Path(tmp)/"evidence"
        if args.mode=="adaptive":
            try:
                discover_evidence.discover(args.revision,evidence)
            except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
                pass
        # Keep SSH verifier diagnostics off the machine-readable stdout.
        import os
        stdout = os.dup(1)
        try:
            os.dup2(2,1)
            result=adaptive.plan(root,evidence,args.policy,args.mode)
            sys.stdout.flush()
        finally:
            os.dup2(stdout,1)
            os.close(stdout)
        if args.mode=="merge":
            if args.merge_policy is None:
                raise ValueError("Independent scientific acceptance policy required")
            result["scientific_acceptance"]=merge_gate.evaluate(root,args.merge_policy)
        print(json.dumps(result,sort_keys=True))

if __name__=="__main__":
    main()
