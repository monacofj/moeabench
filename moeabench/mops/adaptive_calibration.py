# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit resumable finite-reference calibration (ADR 0057)."""
import hashlib
import json
import os
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .gt_assessment import _assess_rf, _original_problem_kind


def _atomic(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _digest(points):
    return hashlib.sha256(np.asarray(points, dtype="<f8").tobytes()).hexdigest()


def _metrics(mop, points, probes, seed):
    a = _assess_rf(mop, reference=points, probes=probes, seed=seed)
    if a.validity.status == "fail":
        raise ArithmeticError("Independent reference validity check failed")
    v = a.coverage.value or {}
    d = np.unique(points, axis=0)
    near = cKDTree(d).query(d, k=2)[0][:, 1] if len(d) > 1 else []
    result = {key: v.get(key) for key in ("max_probe_gap", "mean_probe_gap")}
    result["mean_nearest_neighbor"] = float(np.mean(near)) if len(near) else None
    result["cv_nearest_neighbor"] = (float(np.std(near)/np.mean(near))
                                      if len(near) and np.mean(near) > 0 else None)
    return result, a.validity.status


def calibrate_adaptive(mop, *, targets, checkpoint, source_baseline,
                       initial_points=128, probes=128, seed=0,
                       allow_expensive=False, confirm=None,
                       warning_seconds=60., warning_bytes=512*1024**2,
                       max_rounds=None, stagnation_rounds=3, force=False):
    """Refine a reference in persisted rounds; targets are empirical maxima.

    A round adds a larger deterministic sample to the retained reference.
    Membership uncertainty remains explicit. Returns a status dictionary,
    including the best completed reference even when interrupted or stopped.
    Existing calibration files are not overwritten without explicit force.
    """
    from .calibration import _reference_array, analytical_pair, _decision_array, install_reference
    allowed = {"max_probe_gap", "mean_probe_gap",
               "mean_nearest_neighbor", "cv_nearest_neighbor"}
    if not targets or not set(targets) <= allowed:
        raise ValueError("Specify supported finite quality targets")
    targets = {str(k): float(v) for k,v in targets.items()}
    if any(not np.isfinite(v) or v <= 0 for v in targets.values()):
        raise ValueError("Targets must be positive and finite")
    if type(initial_points) is not int or initial_points < 2:
        raise ValueError("initial_points must be an integer >= 2")
    if type(probes) is not int or probes < 2 or type(seed) is not int or seed < 0:
        raise ValueError("Invalid probe configuration")
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds < 1):
        raise ValueError("max_rounds must be positive or None")
    if type(stagnation_rounds) is not int or stagnation_rounds < 1:
        raise ValueError("stagnation_rounds must be positive")
    if not np.isfinite(warning_seconds) or warning_seconds <= 0 or not np.isfinite(warning_bytes) or warning_bytes <= 0:
        raise ValueError("Cost warning thresholds must be positive and finite")
    if _original_problem_kind(mop) is None:
        raise ValueError("Adaptive calibration requires an original supported MOP")
    path, dest = Path(checkpoint), Path(source_baseline)
    if path.resolve() == dest.resolve():
        raise ValueError("Checkpoint and calibration destination must differ")
    if dest.exists() and not force:
        raise FileExistsError("Existing calibrated reference requires force=True")
    # Bind the checkpoint to the exact implementation and configuration.
    from ..source_identity import __file__ as identity_file
    from . import gt_assessment
    import inspect
    source_files = {Path(__file__), Path(gt_assessment.__file__),
                    Path(identity_file), Path(inspect.getfile(type(mop)))}
    package_root = Path(__file__).resolve().parents[1]
    source_files.update(package_root.rglob("*.py"))
    h = hashlib.sha256()
    for file in sorted(source_files):
        h.update(str(file.relative_to(package_root)).encode())
        h.update(file.read_bytes())
    config = dict(problem=type(mop).__name__, name=mop.name, M=int(mop.M),
                  N=int(mop.N), targets=targets, initial_points=initial_points,
                  probes=probes, seed=seed, source=h.hexdigest(),
                  destination=str(dest.resolve()), numpy=np.__version__)
    import scipy
    config["scipy"] = scipy.__version__
    state = dict(schema="rf_adaptive_v2", config=config, history=[],
                 points=[], decisions=None, digest=None, decision_digest=None, next_n=initial_points)
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("schema") != "rf_adaptive_v2" or state.get("config") != config:
            raise ValueError("Checkpoint configuration or source differs")
        if _digest(state["points"]) != state["digest"]:
            raise ValueError("Checkpoint point digest mismatch")
        if (state["decisions"] is None) != (state["decision_digest"] is None):
            raise ValueError("Checkpoint decision digest mismatch")
        if state["decisions"] is not None:
            if _digest(state["decisions"]) != state["decision_digest"]:
                raise ValueError("Checkpoint decision digest mismatch")
            _decision_array(state["decisions"], mop, np.asarray(state["points"]))
    def score(values):
        if any(values.get(k) is None for k in targets):
            return float("inf")
        return max(values[k]/v for k,v in targets.items())
    def result(status):
        return dict(status=status, checkpoint=str(path), history=state["history"],
                    count=len(state["points"]), targets=targets,
                    points=np.asarray(state["points"], dtype=float).reshape(-1,mop.M),
                    decisions=None if state["decisions"] is None else np.asarray(state["decisions"]))
    def finish():
        points = _reference_array(state["points"], mop)
        data = dict(schema="mop_gt_v1", problem_id=mop.name,
                    mop_dimension=mop.M, gt_source="analytical",
                    gt_reference=points.tolist(), adaptive=state["history"])
        if dest.exists() and not force:
            raise FileExistsError("Existing calibrated reference requires force=True")
        decisions = _decision_array(state["decisions"], mop, points)
        if decisions is not None:
            data["rs_reference"] = decisions.tolist()
        _atomic(dest, data)
        install_reference(mop, points, decisions, "analytical", dest, state["history"])
        return result("targets_met")
    completed = 0
    try:
        while True:
            history = state["history"]
            if history and score(history[-1]["best_metrics"]) <= 1:
                return finish()
            if max_rounds is not None and completed >= max_rounds:
                return result("round_limit")
            if len(history) >= stagnation_rounds+1:
                scores = [score(r["best_metrics"]) for r in history[-stagnation_rounds-1:]]
                if scores[-1] >= scores[0]*(1-1e-6):
                    return result("stagnation")
            n = state["next_n"]
            estimate = (history[-1]["seconds"]*(n/history[-1]["requested"])**2
                        if history else None)
            # Lower bound only: sampler-specific work arrays can be larger.
            bytes_est = int(8*(n*(mop.M+max(0,mop.N))+len(state["points"])*(mop.M + (mop.N if state["decisions"] is not None else 0))))
            if bytes_est >= warning_bytes or (estimate is not None and estimate >= warning_seconds):
                msg = (f"Adaptive RF round n={n}: estimated seconds={estimate}, "
                       f"minimum array bytes={bytes_est}; actual cost may be larger.")
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
                if not allow_expensive and not (confirm is not None and confirm(msg)):
                    return result("authorization_required")
            start = time.perf_counter()
            candidate, decisions = analytical_pair(mop, n)
            if state["points"]:
                candidate, indices = np.unique(np.vstack((state["points"],candidate)),axis=0,return_index=True)
                decisions = (np.vstack((state["decisions"], decisions))[indices]
                             if state["decisions"] is not None and decisions is not None else None)
            metrics, membership = _metrics(mop,candidate,probes,seed)
            if any(metrics.get(k) is None for k in targets):
                return result("unsupported_target")
            previous = history[-1]["best_metrics"] if history else None
            if previous is None or score(metrics) < score(previous):
                state["points"] = candidate.tolist()
                state["decisions"] = None if decisions is None else decisions.tolist()
                best = metrics
            else:
                best = previous
            state["history"].append(dict(requested=n, count=len(candidate),
                seconds=time.perf_counter()-start, metrics=metrics,
                best_metrics=best, membership=membership,
                coverage="finite probes only"))
            state["next_n"] = n*2
            state["digest"] = _digest(state["points"])
            state["decision_digest"] = None if state["decisions"] is None else _digest(state["decisions"])
            _atomic(path,state)
            completed += 1
    except KeyboardInterrupt:
        # Last atomically persisted round remains usable; discard partial round.
        if path.exists():
            state = json.loads(path.read_text(encoding="utf-8"))
        return result("interrupted")
