#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Finite reference fronts and sets: analytical, external and empirical."""
import mb_path
import moeabench as mb
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    mop = mb.mops.DTLZ2(M=3)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        mop.calibrate(source_baseline=root/"analytical.json", n_points=128)
        F, X = mop.rf.points, mop.rs.points
        assert mop.rs.available
        np.testing.assert_allclose(mop.evaluation(X)["F"], F)
        print(mop.rf.report())
        mop.calibrate(source_baseline=root/"external.json", source_rf=F)
        assert not mop.rs.available
        mop.calibrate(source_baseline=root/"paired.json", source_rf=F, source_rs=X)
        assert mop.rs.available
        mop.calibrate(source_baseline=root/"search.json",
                      source_search=mb.moeas.NSGA2(population=30, generations=5, seed=7))
        print(mop.rf.provenance, mop.rs.available)
        result = mop.calibrate_adaptive(
            targets={"mean_nearest_neighbor": 0.1},
            checkpoint=root/"checkpoint.json", source_baseline=root/"adaptive.json",
            initial_points=32, max_rounds=3)
        print(result["status"], result["count"])


if __name__ == "__main__":
    main()
