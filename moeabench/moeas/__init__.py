# SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
# SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>
#
# SPDX-License-Identifier: GPL-3.0-or-later


"""Multiobjective evolutionary algorithms for MoeaBench experiments.

The pymoo-backed algorithms are ``NSGA3``, ``U_NSGA3``, ``SPEA2``,
``MOEAD``, and ``RVEA``. ``NSGA2`` is an alias for the DEAP-backed
``NSGA2deap``. Implement custom algorithms by subclassing ``BaseMoea``.

Example::

    import moeabench as mb

    exp = mb.experiment()
    exp.mop = mb.mops.DTLZ2()
    exp.moea = mb.moeas.NSGA3(population=48, generations=10, seed=42)
    exp.run()
"""

from .NSGA2deap import NSGA2deap
from .NSGA3 import NSGA3
from .U_NSGA3 import U_NSGA3
from .SPEA2 import SPEA2
from .MOEAD import MOEAD
from .RVEA import RVEA
from ..core.base_moea import BaseMoea

# Optional: Convenience alias for NSGA2
NSGA2 = NSGA2deap
