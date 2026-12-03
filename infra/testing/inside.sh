#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd /workspace
# Install only the checked-out candidate, without resolving new dependencies.
python -m venv --system-site-packages /tmp/moeabench-venv
source /tmp/moeabench-venv/bin/activate
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
python - <<'PY'
import json, platform, sys, importlib.metadata as im
from pathlib import Path
expected = json.loads(Path("moeabench/resources/certified_environment.json").read_text())["versions"]
assert platform.system() == "Linux" and platform.machine() == "x86_64"
assert platform.python_version() == expected["python"]
for name in ("numpy", "scipy", "pymoo", "deap", "moocore", "pandas"):
    assert im.version(name) == expected[name], (name, im.version(name), expected[name])
print(json.dumps({"python": sys.version, "platform": platform.platform(), "packages": sorted((d.metadata["Name"], d.version) for d in im.distributions())}, sort_keys=True))
PY
python scripts/check_numerical_reference_runtime.py
case "$TEST_SCOPE" in
  basic|integration)
    python - <<'PY'
from pathlib import Path
import moeabench as mb
for algorithm, filename in ((mb.moeas.NSGA2, "example_full_exp1.zip"), (mb.moeas.NSGA3, "example_full_exp2.zip")):
    path = Path("examples") / filename
    if not path.exists():
        exp = mb.experiment(mop=mb.mops.DTLZ2(M=3), moea=algorithm(population=32, generations=8, seed=17))
        exp.run(repeat=3, silent=True)
        exp.save(str(path))
PY
    ;;
esac
case "$TEST_SCOPE" in
  pilot|gt)
    # Qualify the actual execution environment against unchanged numeric references.
    python test.py --numeric-stability --basic
    exec python infra/testing/schedule.py --plan "$TEST_SCOPE" --jobs "$JOBS" --identity "$RUN_IDENTITY" --output /evidence/tasks
    ;;
  basic) exec python test.py --basic ;;
  unit) exec python test.py --unit ;;
  integration) exec python test.py --integration --basic ;;
  numeric) exec python test.py --numeric-stability --basic ;;
  *) exit 2 ;;
esac
