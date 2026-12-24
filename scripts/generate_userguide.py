#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate the user-guide figures in the existing reference environment."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

FIGURES = (
    "hello_space.png",
    "hello_time.png",
    "topo_bands.png",
    "topo_gap.png",
    "topo_density.png",
    "perf_spread.png",
    "perf_density.png",
    "rankplot.png",
    "caste_collective.png",
    "caste_individual.png",
)


def generate(output):
    import matplotlib.pyplot as plt
    import moeabench as mb

    mb.defaults.backend = "matplotlib"

    def save(name, result):
        # Topography returns a scatter wrapper; other views return a
        # Matplotlib figure, axes, or (figure, axes).
        if isinstance(result, tuple):
            result = result[0]
        fig = getattr(result, "_static_figure", None)
        if fig is None:
            fig = getattr(result, "figure", result)
        fig.savefig(output / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Generated: {name}", flush=True)

    # Getting Started
    exp = mb.experiment()
    exp.mop = mb.mops.DTLZ2()
    exp.moea = mb.moeas.NSGA3()
    exp.run()
    save("hello_space.png", mb.view.topology(exp))
    save("hello_time.png", mb.view.history(exp))

    # Scientific Analysis: two independently seeded groups.
    exp1 = mb.experiment()
    exp1.name = "NSGA-III"
    exp1.mop = mb.mops.DTLZ2()
    exp1.moea = mb.moeas.NSGA3(seed=1)
    exp1.run(repeat=10)

    exp2 = mb.experiment()
    exp2.name = "SPEA2"
    exp2.mop = mb.mops.DTLZ2()
    exp2.moea = mb.moeas.SPEA2(seed=101)
    exp2.run(repeat=10)

    save("topo_bands.png", mb.view.bands(exp1))
    save("topo_gap.png", mb.view.gap(exp1, exp2))
    save("topo_density.png", mb.view.density(exp1, exp2, domain="topo"))

    ref = [exp1, exp2]
    hv1 = mb.metrics.hv(exp1, ref=ref)
    hv2 = mb.metrics.hv(exp2, ref=ref)
    save("perf_spread.png", mb.view.spread(hv1, hv2))
    save("perf_density.png", mb.view.density(hv1, hv2))

    ranks = mb.stats.ranks(exp1, gen=0)
    save("rankplot.png", mb.view.ranks(ranks))
    strata = mb.stats.strata(exp1, gen=0)
    save("caste_collective.png", mb.view.strata(strata))
    strata = mb.stats.strata(exp1, mode="individual", gen=0)
    save("caste_individual.png", mb.view.strata(strata))


def run_container():
    if shutil.which("podman") is None:
        raise SystemExit("Install Podman before running make userguide.")
    root = Path(__file__).resolve().parents[1]
    image = "localhost/moeabench-userguide:local"
    with tempfile.TemporaryDirectory(prefix="moeabench-userguide-") as tmp:
        stage = Path(tmp)
        context = stage / "context"
        work = stage / "work"
        output = stage / "output"
        for directory in (context, work, output):
            directory.mkdir()

        # Reuse the reference image definition and locked dependencies;
        # do not expose the repository, host credentials, or test evidence.
        for relative in (
            "pyproject.toml",
            "README.md",
            "tests/runner/Containerfile",
            "tests/runner/requirements-hashed.lock",
        ):
            destination = context / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / relative, destination)

        shutil.copytree(
            root / "moeabench", work / "moeabench",
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copy2(__file__, work / "generate_userguide.py")

        subprocess.run([
            "podman", "build", "--target", "default",
            "--file", str(context / "tests/runner/Containerfile"),
            "--tag", image, str(context),
        ], check=True)
        subprocess.run([
            "podman", "run", "--rm", "--network=none",
            "--userns=keep-id", "--user", f"{os.getuid()}:{os.getgid()}",
            "--volume", f"{work}:/workspace:ro,Z",
            "--volume", f"{output}:/output:Z",
            "--workdir", "/workspace",
            "--env", "HOME=/tmp",
            "--env", "MPLBACKEND=Agg",
            image, "python", "generate_userguide.py", "--output", "/output",
        ], check=True)

        # Stage every figure before updating the documentation.
        missing = [
            name for name in FIGURES
            if not (output / name).is_file() or (output / name).stat().st_size == 0
        ]
        if missing:
            raise SystemExit("Missing generated figures: " + ", ".join(missing))
        for name in FIGURES:
            shutil.copy2(output / name, root / "docs/images" / name)
        print(f"Updated {len(FIGURES)} user-guide figures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output is not None:
        generate(args.output)
    else:
        try:
            run_container()
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"User-guide figure generation failed (exit {exc.returncode}).") from exc


if __name__ == "__main__":
    main()
