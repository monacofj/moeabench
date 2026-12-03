# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired native/container workload; not a release performance certificate."""
import argparse
import hashlib
import json
import platform
import sys
import time

import numpy as np
import pymoo
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from threadpoolctl import threadpool_info

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    problem = get_problem("dtlz2", n_var=12, n_obj=3)
    started = time.perf_counter()
    result = minimize(problem, NSGA2(pop_size=128), ("n_gen", 100),
                      seed=args.seed, verbose=False)
    elapsed = time.perf_counter() - started
    f = np.asarray(result.F, dtype="<f8")
    order = np.lexsort(tuple(f[:, i] for i in reversed(range(f.shape[1]))))
    print(json.dumps({"seed": args.seed, "seconds": elapsed,
                      "points": len(f), "sha256": hashlib.sha256(f[order].tobytes()).hexdigest(),
                      "python": platform.python_version(), "numpy": np.__version__,
                      "pymoo": pymoo.__version__, "platform": platform.platform(),
                      "threadpools": threadpool_info()}, sort_keys=True))

if __name__ == "__main__":
    main()
