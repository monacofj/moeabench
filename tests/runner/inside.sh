#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd /workspace
if [[ "$TEST_SCOPE" == qualify-release ]]; then
  exec python tests/runner/release_qualification.py
fi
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
if [[ "$TEST_SCOPE" == basic || "$TEST_SCOPE" == unit ]]; then
  python -m compileall -q moeabench tests scripts test.py
  python scripts/audit/verify_conventional_metric_references.py
fi
case "$TEST_SCOPE" in
  basic|unit|integration|numeric)
    export PYTHONPATH="/workspace/tests/runner${PYTHONPATH:+:$PYTHONPATH}"
    export PYTEST_PLUGINS=reference_receipt
    export MOEABENCH_RECEIPT_DIR=/evidence/receipts
    ;;
esac
case "$TEST_SCOPE" in
  pilot|gt)
    # Qualify the actual execution environment against unchanged numeric references.
    python test.py --numeric-stability --basic
    exec python tests/runner/schedule.py --plan "$TEST_SCOPE" --gt-plan "${GT_PLAN:-dimensional}" --jobs "$JOBS" --identity "$RUN_IDENTITY" --output /evidence/tasks
    ;;
  basic) exec python test.py --basic ;;
  unit) exec python test.py --unit ;;
  scientific) exec python test.py --scientific ;;
  examples) exec python tests/runner/examples.py ;;
  integration) exec python test.py --integration --basic ;;
  numeric) exec python test.py --numeric-stability --basic ;;
  certify-numeric)
    python test.py --certify-numeric
    python tests/runner/certification_artifacts.py export-numeric /evidence
    ;;
  performance-stability)
    exec python tests/runner/performance_driver.py --stability --jobs "$JOBS" \
      --reference moeabench/certifications/0.18.0/performance-reference.json \
      --output /evidence/performance-stability.json
    ;;
  new-performance-baseline)
    python tests/runner/certification_artifacts.py import-numeric /evidence
    exec python test.py --new-performance-baseline --output /evidence/performance-reference-candidate.json
    ;;
  certify-performance)
    python tests/runner/certification_artifacts.py import-numeric /evidence
    exec python tests/runner/performance_driver.py --jobs "$JOBS" \
      --reference moeabench/certifications/0.18.0/performance-reference.json \
      --output /evidence/performance-vs-0.18.0.json
    ;;
  *) exit 2 ;;
esac
