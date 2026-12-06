# SPDX-License-Identifier: GPL-3.0-or-later
"""Machine-readable pytest selection and outcome receipt, enabled only by Podman.

No regression assertions or pytest exit status are changed. Parameter values
are hashed, never published. Failure to produce a complete receipt prevents
attestation reuse, not ordinary execution diagnostics.
"""
import hashlib
import json
import os
from pathlib import Path

SUITES = {
    "scope_unit": "unit",
    "scope_integration and (level_smoke or level_basic)": "integration",
    "scope_stability and (level_smoke or level_basic)": "numeric",
}

_selected = []
_reports = {}


def inventory_digest(nodeids):
    encoded = json.dumps(sorted(nodeids), ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def pytest_sessionstart(session):
    _selected.clear()
    _reports.clear()


def pytest_collection_finish(session):
    _selected[:] = [item.nodeid for item in session.items]


def pytest_runtest_logreport(report):
    _reports.setdefault(report.nodeid, []).append(
        (report.when, report.outcome, hasattr(report, "wasxfail")))


def pytest_sessionfinish(session, exitstatus):
    directory = os.environ.get("MOEABENCH_RECEIPT_DIR")
    scope = SUITES.get(session.config.getoption("markexpr"))
    if not directory or scope is None:
        return
    selected = set(_selected)
    passed = sum(_reports.get(nodeid) == [
        ("setup", "passed", False), ("call", "passed", False),
        ("teardown", "passed", False)] for nodeid in selected)
    receipt = {
        "schema": "moeabench-pytest-receipt-v1",
        "scope": scope,
        "marker": session.config.getoption("markexpr"),
        "inventory_sha256": inventory_digest(_selected),
        "selected": len(_selected),
        "passed": passed,
        "exit_code": int(exitstatus),
        "complete": bool(selected) and len(selected) == len(_selected)
                    and set(_reports) == selected and passed == len(selected)
                    and int(exitstatus) == 0,
    }
    try:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        with (target / f"receipt-{scope}.json").open("x", encoding="ascii") as out:
            json.dump(receipt, out, sort_keys=True, separators=(",", ":"))
            out.write("\n")
    except OSError as exc:
        # Operational evidence is optional until independent qualification.
        # Existing scientific/pytest exit semantics remain unchanged.
        print("Receipt unavailable:", type(exc).__name__)
