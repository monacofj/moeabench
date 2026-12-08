# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only access to the packaged certification history."""
import json
from pathlib import Path

_RESOURCE_ROOT = Path(__file__).parent / "resources" / "certifications"


def certification_history(root=None):
    """Enumerate recorded certificates; never infer numerical agreement from versions."""
    base = Path(root) if root is not None else _RESOURCE_ROOT
    results = []
    if not base.exists():
        return results
    for path in sorted(base.glob("*/numeric-certificate.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != "moeabench-numeric-certificate":
            raise ValueError("Invalid stored numerical certificate: " + str(path))
        performance_records = []
        for performance_path in sorted(path.parent.glob("performance-vs-*.json")):
            performance = json.loads(performance_path.read_text(encoding="utf-8"))
            if performance.get("schema") != "moeabench-performance-certificate":
                raise ValueError("Invalid stored performance certificate: " + str(performance_path))
            performance_records.append({
                "status": performance["status"],
                "baseline_source_revision": performance["baseline_source_revision"],
                "candidate_source_revision": performance["candidate_source_revision"],
                "source_identity": performance.get("source_identity"),
                "file": performance_path.name,
            })
        results.append({
            "version": record["version"], "source_revision": record["source_revision"],
            "source_identity": record.get("source_identity"),
            "environment": record["environment"],
            "numerical_fixtures_sha256": record["numerical_fixtures_sha256"],
            "evidence_url": record.get("evidence_url"), "numeric_certified": True,
            "performance_certifications": performance_records,
        })
    return results


def matching_certified_environments(current=None, root=None):
    """Report exact version fingerprint matches, not numerical equivalence claims."""
    from .environment_verification import snapshot
    fingerprint = snapshot() if current is None else current
    return [entry for entry in certification_history(root)
            if entry["environment"] == fingerprint]
