# SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
# SPDX-License-Identifier: GPL-3.0-or-later
"""New research-only tests for DPF5 paired isolation; no historical edits."""
import pytest
from scripts.audit.gt_dpf5_fixed_impact_issue119 import audit


@pytest.mark.parametrize("m,d",[(3,2),(5,2),(6,3),(6,4)])
def test_fixed_x_and_fixed_population_isolation(m,d):
    row=audit(m,d,48,12,101)
    assert len(row["fixed_population_sha256"]) == 64
    assert row["current_reference"]["h_sol"] == row["published_formula_counterfactual"]["h_sol"]
    assert row["gt_pareto_membership_certified"] is False
    assert row["gt_pareto_completeness_certified"] is False


