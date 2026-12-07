# SPDX-License-Identifier: GPL-3.0-or-later
"""Decision-space snapshot aligned row-for-row with the calibrated RF."""


from .calibration import _calibrated_rf_points


class ReferenceSet:
    def __init__(self, mop):
        self._objectives = _calibrated_rf_points(mop)
        decisions = getattr(mop, "_rs_reference", None)
        self._points = None if decisions is None else decisions.copy()
        self._provenance = getattr(mop, "_gt_provenance", None)

    @property
    def available(self):
        return self._points is not None

    @property
    def points(self):
        return None if self._points is None else self._points.copy()

    @property
    def objectives(self):
        return self._objectives.copy()

    @property
    def provenance(self):
        return self._provenance

    def report(self):
        if not self.available:
            return "RS unavailable: no aligned decision witnesses."
        return f"RS: {len(self._points)} aligned decision rows; source={self.provenance}."
