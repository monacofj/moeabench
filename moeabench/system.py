# SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
# SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>
#
# SPDX-License-Identifier: GPL-3.0-or-later

import importlib.util as _importlib_util
from .core.base import emit_output as _emit_output

def version(show: bool = True) -> str:
    """Returns the current moeabench version and optionally prints it."""
    v = "1.0.0"
    if show:
        _emit_output(f"moeabench v{v}", markdown=f"**moeabench** `v{v}`")
    return v

# Reuse the same comparison engine for the public API and experiment lifecycle.
# Import lazily to avoid initialization cycles with core experiment imports.
def verify_version(show: bool = True, force: bool = False):
    from .environment_verification import verify_version as _verify
    return _verify(show=show, force=force)


def verify_stability(show: bool = True, **kwargs):
    from .environment_verification import verify_stability as _verify
    return _verify(show=show, **kwargs)


def verify_experiment(exp, show: bool = True):
    from .environment_verification import verify_experiment as _verify
    return _verify(exp, show=show)


def verification_status(exp=None):
    from .environment_verification import environment_report
    return environment_report(exp)



def certification_history():
    """Read immutable numeric certification records supplied with this release."""
    from .certification import certification_history as _history
    return _history()


def matching_certified_environments():
    """List exact environment version matches; not proof of numerical identity."""
    from .certification import matching_certified_environments as _matching
    return _matching()


def check_dependencies():
    """Prints a report of declared runtime dependencies."""
    deps = ["numpy", "scipy", "moocore", "matplotlib", "pandas", "plotly",
            "IPython", "ipywidgets", "joblib", "tqdm"]
    lines = [f"moeabench v{version(show=False)} dependency report"]
    md_lines = [f"### moeabench `v{version(show=False)}` Dependency Report", ""]
    for dep in deps:
        spec = _importlib_util.find_spec(dep)
        status = "INSTALLED" if spec is not None else "MISSING"
        lines.append(f"- {dep:<12}: {status}")
        md_lines.append(f"- **{dep}**: `{status}`")
    
    # Check for moea engines
    engines = ["pymoo", "deap"]
    lines.append("")
    lines.append("moea engines")
    md_lines.extend(["", "#### MOEA Engines"])
    for eng in engines:
        spec = _importlib_util.find_spec(eng)
        status = "AVAILABLE" if spec is not None else "UNAVAILABLE"
        lines.append(f"- {eng:<12}: {status}")
        md_lines.append(f"- **{eng}**: `{status}`")
    _emit_output("\n".join(lines), markdown="\n".join(md_lines))

def info(show: bool = True) -> dict:
    """
    Returns environment metadata for scientific reproducibility and optionally displays it.
    """
    import sys
    import platform
    import numpy as np
    from datetime import datetime
    
    payload = {
        "moeabench_version": version(show=False),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "timestamp": datetime.now().isoformat()
    }
    payload["verification"] = verification_status()
    if show:
        lines = [
            "moeabench environment info",
            f"- moeabench : {payload['moeabench_version']}",
            f"- python    : {payload['python_version']}",
            f"- numpy     : {payload['numpy_version']}",
            f"- platform  : {payload['platform']}",
            f"- timestamp : {payload['timestamp']}",
            f"- versions  : {payload['verification']['versions']}",
            f"- stability : {payload['verification']['stability']}",
        ]
        md_lines = [
            "### moeabench Environment Info",
            "",
            f"- **moeabench**: `{payload['moeabench_version']}`",
            f"- **python**: `{payload['python_version']}`",
            f"- **numpy**: `{payload['numpy_version']}`",
            f"- **platform**: `{payload['platform']}`",
            f"- **timestamp**: `{payload['timestamp']}`",
            f"- **versions**: `{payload['verification']['versions']}`",
            f"- **stability**: `{payload['verification']['stability']}`",
        ]
        _emit_output("\n".join(lines), markdown="\n".join(md_lines))
    return payload


def output(text: str, markdown: str | None = None) -> str:
    """Environment-aware output helper for non-report functions."""
    return _emit_output(text, markdown=markdown)

def export_objectives(data, filename=None):
    """
    Exports Pareto Front/objectives to a CSV file.
    
    Args:
        data: Experiment, Run, Population or objective array.
        filename (str): Output CSV path.
    """
    from .metrics.evaluator import _extract_data
    _, fronts, name, _ = _extract_data(data)
    
    if len(fronts) == 0:
         _emit_output("Warning: no objective data to export.", markdown="> Warning: no objective data to export.")
         return
         
    import numpy as np
    import os
    
    # Merge if multiple fronts (Experiment case)
    final_objs = np.vstack(fronts)
    
    if filename is None:
        filename = f"{name}_objectives.csv".replace(" ", "_").lower()
    
    # Header
    M = final_objs.shape[1]
    header = ",".join([f"f{i+1}" for i in range(M)])
    
    try:
        import pandas as pd
        df = pd.DataFrame(final_objs, columns=[f"f{i+1}" for i in range(M)])
        df.to_csv(filename, index=False)
    except ImportError:
        np.savetxt(filename, final_objs, delimiter=",", header=header, comments='')
        
    path = os.path.abspath(filename)
    _emit_output(f"Objectives exported to: {path}", markdown=f"Objectives exported to: `{path}`")

def export_variables(data, filename=None):
    """
    Exports decision variables to CSV. For Experiment and Run inputs,
    export the same per-run final nondominated rows as export_objectives.
    Population and array inputs export the supplied decision rows.
    """
    from .core.experiment import experiment
    from .core.run import Run, Population
    import numpy as np
    import os

    if isinstance(data, experiment):
        vars_list = [r.set() for r in data]
        name = data.name
    elif isinstance(data, Run):
        vars_list = [data.set()]
        name = data.name
    elif isinstance(data, Population):
        vars_list = [data.variables]
        name = data.label
    elif isinstance(data, np.ndarray):
        vars_list = [data]
        name = "Array"
    else:
        _emit_output(
            "Error: export_variables requires Experiment, Run, Population or ndarray.",
            markdown="**Error**: `export_variables` requires `Experiment`, `Run`, `Population`, or `ndarray`."
        )
        return

    vars_list = [v for v in vars_list if v is not None]
    if not vars_list:
        _emit_output("Warning: no decision data to export.",
                     markdown="> Warning: no decision data to export.")
        return

    final_vars = np.vstack(vars_list)
    
    if filename is None:
        filename = f"{name}_variables.csv".replace(" ", "_").lower()
        
    N = final_vars.shape[1]
    header = ",".join([f"x{i+1}" for i in range(N)])

    try:
        import pandas as pd
        df = pd.DataFrame(final_vars, columns=[f"x{i+1}" for i in range(N)])
        df.to_csv(filename, index=False)
    except ImportError:
        np.savetxt(filename, final_vars, delimiter=",", header=header, comments='')
        
    path = os.path.abspath(filename)
    _emit_output(f"Variables exported to: {path}", markdown=f"Variables exported to: `{path}`")


__all__ = [
    "version",
    "verify_version",
    "verify_stability",
    "certification_history",
    "matching_certified_environments",
    "verify_experiment",
    "verification_status",
    "check_dependencies",
    "info",
    "output",
    "export_objectives",
    "export_variables",
]
