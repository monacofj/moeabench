# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only finite reference view; quality is not a continuum certificate."""
from functools import cached_property
from copy import copy, deepcopy

import numpy as np
from scipy.spatial import cKDTree

from .gt_assessment import GTProperty, _assess_rf


from .calibration import _calibrated_rf_points


class ReferenceFront:
    """Snapshot of the calibrated objective-space reference and diagnostics."""

    def __init__(self, mop):
        self._mop = copy(mop)
        self._points = _calibrated_rf_points(mop)
        self._provenance = getattr(mop, "_gt_provenance", None)
        self._mop._gt_reference = self._points
        self._mop._gt_provenance = self._provenance
        decisions = getattr(mop, "_rs_reference", None)
        self._decisions = None if decisions is None else decisions.copy()
        self._history = deepcopy(getattr(mop, "_rf_history", None))

    @property
    def points(self):
        return self._points.copy()

    @property
    def provenance(self):
        return self._provenance

    @property
    def history(self):
        """Completed adaptive rounds, or None for non-adaptive references."""
        return deepcopy(self._history)

    @cached_property
    def _quality(self):
        return _assess_rf(self._mop, decision_reference=self._decisions)

    @property
    def feasibility(self):
        return self._quality.feasibility

    @property
    def assessment(self):
        return self._quality

    @property
    def membership(self):
        return self._quality.validity

    @property
    def coverage(self):
        return self._quality.coverage

    @property
    def components(self):
        return self._quality.components

    @cached_property
    def density(self):
        points = np.unique(self._points, axis=0)
        if len(points) < 2:
            return GTProperty("not_applicable", basis="Fewer than two unique points")
        distances = cKDTree(points).query(points, k=2)[0][:, 1]
        return GTProperty("unverified", value={
            "minimum": float(distances.min()),
            "mean": float(distances.mean()),
            "median": float(np.median(distances)),
            "maximum": float(distances.max()),
            "cv": float(distances.std()/distances.mean()) if distances.mean() > 0 else None,
        }, basis="Observed raw Euclidean nearest-neighbor distances; no acceptance threshold",
            unit="objective distance")

    @property
    def regularity(self):
        return self._quality.regularity

    def report(self):
        return self._quality.summary().replace("GT assessment:", "RF assessment:", 1) + "\nDensity: " + str(self.density.to_dict())
