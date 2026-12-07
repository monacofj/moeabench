# SPDX-License-Identifier: GPL-3.0-or-later
"""Preserve deterministic research replay seeds after relocation."""
import random
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _deterministic_test_rng():
    random.seed(20260316)
    np.random.seed(20260316)
