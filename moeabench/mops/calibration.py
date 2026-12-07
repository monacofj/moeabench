# SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ground-Truth calibration for MOPs, independent of experimental FAIR scores.

Existing baselines_v4_ecdf sidecars can be read for their gt_reference, but
their FAIR/ECDF payload is deliberately neither computed nor interpreted.
"""

import inspect
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

GT_SCHEMA = "mop_gt_v1"


def _reference_array(raw, mop):
    gt = np.asarray(raw, dtype=float)
    if gt.ndim != 2 or gt.shape[1] != mop.M or not len(gt):
        raise ValueError(
            f"Ground Truth for {mop.name!r} must be a nonempty (N, {mop.M}) array."
        )
    if not np.all(np.isfinite(gt)):
        raise ValueError("Ground Truth must contain only finite objective values.")
    return gt


def _decision_array(raw, mop, objectives, *, evaluated=None):
    if raw is None:
        return None
    decisions = np.asarray(raw, dtype=float)
    if decisions.shape != (len(objectives), mop.N) or not np.all(np.isfinite(decisions)):
        raise ValueError("RS must contain finite decision rows aligned with RF")
    evaluated = np.asarray(mop.evaluation(decisions)["F"] if evaluated is None else evaluated, dtype=float)
    if evaluated.shape != objectives.shape or not np.allclose(
            evaluated, objectives, rtol=1e-10, atol=1e-12):
        raise ValueError("RS evaluation does not match the supplied RF")
    return decisions


def analytical_pair(mop, n_points):
    # Preserve independent pf overrides; do not claim correspondence from
    # separately sampled nondeterministic calls. Native DPF3 delegates to ps.
    from .base_mop import BaseMop
    from .DPF3 import DPF3
    pf = getattr(mop.pf, "__func__", None)
    if pf in (BaseMop.pf, DPF3.pf):
        decisions = mop.ps(n_points)
        objectives = _reference_array(mop.evaluation(decisions)["F"], mop)
        return objectives, _decision_array(decisions, mop, objectives, evaluated=objectives)
    return _reference_array(mop.pf(n_points=n_points), mop), None


def install_reference(mop, objectives, decisions, provenance, path, history=None):
    mop._gt_reference = np.array(objectives, copy=True)
    mop._rs_reference = None if decisions is None else np.array(decisions, copy=True)
    mop._gt_source = str(path)
    mop._gt_provenance = provenance
    mop._rf_history = history


def _sidecar_path(mop, source_baseline):
    if source_baseline is not None:
        return Path(source_baseline)
    try:
        return Path(inspect.getfile(mop.__class__)).resolve().parent / (
            f"{mop.name}_M{mop.M}.json"
        )
    except (TypeError, OSError):
        return Path(f"{mop.name}_M{mop.M}.json")


def _load_sidecar(path, mop):
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or "gt_reference" not in data:
        raise ValueError(f"Calibration sidecar {path} contains no gt_reference.")
    if data.get("problem_id") != mop.name:
        raise ValueError(f"Calibration sidecar {path} belongs to a different MOP.")
    if int(data.get("mop_dimension", -1)) != mop.M:
        raise ValueError(f"Calibration sidecar {path} has a different objective count.")
    # Existing mop_gt_v1 sidecars already record gt_source. Missing or
    # unrecognized provenance must never promote an external GT to an
    # analytical certificate.
    origin = data.get("gt_source")
    if origin not in ("analytical", "external", "empirical_search"):
        origin = None
    objectives = _reference_array(data["gt_reference"], mop)
    decisions = _decision_array(data.get("rs_reference"), mop, objectives)
    return objectives, origin, decisions, data.get("adaptive")


def calibrate_mop(
    mop,
    source_baseline=None,
    source_gt=None,
    source_search=None,
    force=False,
    *,
    n_points=None,
    source_rf=None,
    source_rs=None,
    **kwargs,
):
    """Calibrate and retain a MOP-owned objective-space Ground Truth.

    The historical public arguments and True=fresh/False=loaded return
    convention are preserved. Previously accepted ECDF-only options cannot
    be used to request FAIR baselines from the independent GT service.

    The reference is stored on this MOP instance and in a portable sidecar.
    The legacy baseline JSON format is accepted on load for GT migration.
    """
    if kwargs:
        unsupported = ", ".join(sorted(kwargs))
        raise NotImplementedError(
            f"FAIR/ECDF calibration options are unavailable: {unsupported}. "
            "Ground-Truth calibration remains supported."
        )
    if source_rf is not None:
        if source_gt is not None:
            raise ValueError("Supply source_rf or source_gt, not both")
        source_gt = source_rf
    if source_rs is not None and (source_gt is None or source_search is not None):
        raise ValueError("source_rs requires an explicit objective reference")
    path = _sidecar_path(mop, source_baseline)
    if path.is_file() and not force:
        gt, origin, decisions, history = _load_sidecar(path, mop)
        install_reference(mop, gt, decisions, origin, path, history)
        return False

    decisions = None
    if source_search is not None:
        from ..core.experiment import experiment
        exp = experiment(mop=mop, moea=source_search)
        exp.run()
        population = exp.non_dominated()
        gt = population.objectives
        decisions = getattr(population, "variables", None)
        provenance = "empirical_search"
    elif source_gt is not None:
        if isinstance(source_gt, (str, Path)):
            gt = np.loadtxt(source_gt, delimiter=",", ndmin=2)
        else:
            gt = source_gt
        decisions = (np.loadtxt(source_rs, delimiter=",", ndmin=2)
                     if isinstance(source_rs, (str, Path)) else source_rs)
        provenance = "external"
    else:
        if n_points is None:
            # ADR 0018: preserve the adopted DTLZ / DPF GT sample densities.
            n_points = 10000 if str(mop.name).upper().startswith("DPF") else 2000
        if not isinstance(n_points, int) or n_points < 1:
            raise ValueError("n_points must be a positive integer.")
        gt, decisions = analytical_pair(mop, n_points)
        provenance = "analytical"

    gt = _reference_array(gt, mop)
    if provenance != "analytical":
        decisions = _decision_array(decisions, mop, gt)
    # Write before updating in-memory state: a failed write must not claim
    # successful calibration. Do not overwrite the frozen FAIR payload unless
    # force=True was explicitly requested.
    data = {
        "schema": GT_SCHEMA,
        "problem_id": mop.name,
        "mop_dimension": mop.M,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gt_source": provenance,
        "gt_reference": gt.tolist(),
    }
    if decisions is not None:
        data["rs_reference"] = decisions.tolist()
    from .adaptive_calibration import _atomic
    _atomic(path, data)
    install_reference(mop, gt, decisions, provenance, path)
    return True


def calibrated_gt(mop):
    """Return a defensive copy of the calibrated MOP GT, or raise clearly."""
    gt = getattr(mop, "_gt_reference", None)
    if gt is None:
        raise ValueError(
            f"MOP {mop.name!r} has no calibrated Ground Truth. "
            "Call mop.calibrate() before using scale='abs'."
        )
    return _reference_array(gt, mop).copy()
