# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired overhead experiment on one host; not a performance certificate."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

ENV = dict(NPY_DISABLE_CPU_FEATURES="X86_V4", OPENBLAS_CORETYPE="HASWELL",
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           MPLBACKEND="Agg", PYTHONHASHSEED="0")

def run(argv, env=None):
    start = time.perf_counter()
    proc = subprocess.run(argv, env=env, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {argv!r}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return proc.stdout.strip(), time.perf_counter()-start

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-python", type=Path, required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--pairs", type=int, default=10)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.pairs < 3:
        p.error("At least three measured pairs required")
    if not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", args.image):
        p.error("Use an immutable local image ID")
    here = Path(__file__).resolve().parent
    workload = here/"benchmark_workload.py"
    lock = here/"requirements-hashed.lock"
    native = str(args.native_python.absolute())
    env = {**os.environ, **ENV}
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    cpu = min(os.sched_getaffinity(0))
    
    # Pin the numerical workload, not the rootless Podman control process.
    native_cmd = ["taskset", "-c", str(cpu), native]
    pod = ["podman", "run", "--rm", "--network=none", "--pull=never",
           "--userns=keep-id", "--user", f"{os.getuid()}:{os.getgid()}",
           "--volume", f"{here}:/benchmark:ro,Z"]
    for key, value in ENV.items():
        pod += ["--env", f"{key}={value}"]
    pod += ["--env", "HOME=/tmp", args.image, "taskset", "-c", str(cpu), "python"]
    meta = ('import json,platform,importlib.metadata as m; '
            'print(json.dumps(dict(python=platform.python_version(), '
            'machine=platform.machine(), system=platform.system(), '
            'packages={d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions()})))')
    hosts = {k:json.loads(run(cmd+["-c",meta], env if k=="native" else None)[0])
             for k,cmd in [("native",native_cmd),("podman",pod)]}
    expected = {}
    for line in lock.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, version = line.split()[0].split("==")
        expected[name.lower().replace("_","-")] = version
    for k, info in hosts.items():
        if (info["python"],info["machine"],info["system"]) != ("3.14.4","x86_64","Linux"):
            raise RuntimeError(f"{k}: incompatible platform")
        for name, version in expected.items():
            if info["packages"].get(name) != version:
                raise RuntimeError(f"{k}: dependency mismatch: {name}")
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    evidence = dict(image=args.image, cpu=cpu, host=platform.platform(),
                    source_commit=run(["git","-C",str(here),"rev-parse","HEAD"])[0],
                    workload_sha256=hashlib.sha256(workload.read_bytes()).hexdigest(),
                    lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
                    environments=hosts, environment_variables=ENV, pairs=[])
    def measure(mode, seed):
        cmd = native_cmd+[str(workload)] if mode=="native" else pod+["/benchmark/benchmark_workload.py"]
        raw, wall = run(cmd+["--seed",str(seed)], env if mode=="native" else None)
        data = json.loads(raw)
        if not math.isfinite(data["seconds"]) or data["seconds"] <= 0:
            raise RuntimeError("Invalid measured time")
        data["wall_seconds"] = wall
        return data
    def compare(a,b):
        def pools(d):
            return sorted(tuple(str(x.get(k)) for k in ("internal_api","version","num_threads","architecture")) for x in d["threadpools"])
        return all(a[k]==b[k] for k in ("sha256","points","seed","numpy","pymoo")) and pools(a)==pools(b)
    def save():
        tmp=output/"evidence.tmp"
        tmp.write_text(json.dumps(evidence,indent=2,sort_keys=True)+chr(10))
        tmp.replace(output/"evidence.json")
    evidence["warmup"] = {k:measure(k,17) for k in ("native","podman")}
    save()
    if not compare(evidence["warmup"]["native"],evidence["warmup"]["podman"]):
        raise RuntimeError("Warmup outputs or numerical runtime differ")
    for i in range(args.pairs):
        order=("native","podman") if i%2==0 else ("podman","native")
        pair={k:measure(k,100+i) for k in order}
        pair["order"]=order
        pair["equivalent"]=compare(pair["native"],pair["podman"])
        evidence["pairs"].append(pair)
        save()
        print(f'Pair {i+1}/{args.pairs}: equivalent={pair["equivalent"]}',flush=True)
        if not pair["equivalent"]:
            raise RuntimeError("Paired outputs or numerical runtime differ; do not interpret overhead")
    for key in ("seconds","wall_seconds"):
        ratios=[p["podman"][key]/p["native"][key] for p in evidence["pairs"]]
        evidence[key+"_ratio"]={"median":statistics.median(ratios),"min":min(ratios),"max":max(ratios)}
    save()
    print(json.dumps({k:v for k,v in evidence.items() if k.endswith("_ratio")},indent=2))

if __name__ == "__main__":
    main()
