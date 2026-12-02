# SPDX-License-Identifier: GPL-3.0-or-later
"""Summarize six dimensional audit JSONs and render continuous radius brackets."""
import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt

RESEARCH = Path(__file__).resolve().parents[2] / "docs/research"
STEM = "2026-12-02-dtlz56-local-cover"


def rational(field):
    return Fraction(int(field["numerator_hex"], 16), int(field["denominator_hex"], 16))


def summarize(directory):
    rows = []
    for problem in ("DTLZ5", "DTLZ6"):
        for m in (10, 20, 40):
            source = directory / f"gt175-dimensional-full-{problem}-M{m}.json"
            record = json.loads(source.read_text())["reports"]["128"]
            bounds = record["bounds"]
            rows.append(dict(problem=problem, M=m, K=1, n=128,
                             lower=rational(bounds["lower"]), upper=rational(bounds["upper"]),
                             upper64=rational(bounds["checkpoints"]["64"]),
                             upper128=rational(bounds["checkpoints"]["128"]),
                             splits=bounds["splits"], targets=bounds["certified_targets"],
                             upper_seconds=bounds["seconds"], digest=record["decision_digest"]))
    with (RESEARCH / "data" / f"{STEM}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot():
    with (RESEARCH / "data" / f"{STEM}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"svg.hashsalt": "issue175", "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for i, row in enumerate(rows):
        endpoints = [float(Fraction(row[key])) for key in ("lower", "upper")]
        ax.plot(endpoints, [i, i], "o-", color="#276786")
    ax.set_yticks(range(len(rows)), [f"{r['problem']}   M={r['M']}" for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set(xlabel="Continuous covering radius (raw Euclidean distance)",
           title="Lower and upper bounds after 256 subdivisions")
    fig.savefig(RESEARCH / "figures" / f"{STEM}.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, help="rebuild CSV from local audit outputs")
    args = parser.parse_args()
    if args.reports:
        summarize(args.reports)
    plot()
