# SPDX-License-Identifier: GPL-3.0-or-later
"""Plot the six archived membership timings from the dimensional CI run."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

RESEARCH = Path(__file__).resolve().parents[2] / "docs/research"
STEM = "2026-12-02-dtlz56-dimensional"


def main():
    with (RESEARCH / "data" / f"{STEM}-certified.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"svg.hashsalt": "issue175", "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for offset, problem, color in [(-0.19, "DTLZ5", "#276786"), (0.19, "DTLZ6", "#975020")]:
        group = sorted((r for r in rows if r["problem"] == problem), key=lambda r: int(r["M"]))
        dimensions = [int(r["M"]) for r in group]
        if dimensions != [10, 20, 40]:
            raise ValueError(f"Unexpected configurations for {problem}")
        bars = ax.bar([i + offset for i in range(3)], [float(r["chunk_seconds"]) for r in group],
                      width=0.36, color=color, label=problem)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(range(3), dimensions)
    ax.set(xlabel="Objectives (M)", ylabel="Membership audit time (s)", ylim=(0, 8),
           title="Global Pareto membership of 128 decisions per configuration")
    ax.legend(title="K = 1")
    fig.savefig(RESEARCH / "figures" / f"{STEM}-membership-time.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
