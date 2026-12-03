# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded, reproducible survey of certified outer-angle intervals."""
import csv
import json
import platform
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter

from .dtlz56_outer_bracket import bracket_outer_angle
from .dtlz56_implicit_radial_cover import replay_implicit


def survey():
    for problem in ("DTLZ5", "DTLZ6"):
        for m in (4, 5, 6):
            d = m-2
            shapes = {
                "all_upper": (F(1),)*d,
                "terminal_lower": (F(1),)*(d-1)+(F(0),),
                "leading_lower": (F(0),)+(F(1),)*(d-1),
                "upper_with_interior": (F(1),)+(F(1,2),)*(d-1),
                "all_interior_control": (F(1,2),)*d,
            }
            # Binary-exact tails; two distinct positive radial values.
            tails = (F(3,4), F(1)) if problem == "DTLZ5" else (F(1,1024), F(1))
            for label, inner in shapes.items():
                for tail in tails:
                    start = perf_counter()
                    result = bracket_outer_angle(
                        (*inner, tail), problem=problem, m=m, k=1,
                        steps=4, depth=4, root_bits=32, pi_terms=8)
                    for trial in result["trials"]:
                        record = trial["certificate"]
                        if record["conclusion"] != "unverified":
                            assert replay_implicit(
                                (trial["outer"], *result["fixed"]), record,
                                **result["configuration"])
                    if label == "all_interior_control":
                        assert result["status"] == "empty"
                    yield dict(problem=problem, M=m, shape=label, tail=tail,
                               bracket=result, elapsed_seconds=perf_counter()-start)


def encode(value):
    if isinstance(value, F):
        return {"numerator_hex": hex(value.numerator),
                "denominator_hex": hex(value.denominator)}
    raise TypeError(type(value).__name__)


def main():
    rows = []
    for result in survey():
        rows.append(result)
        b = result["bracket"]
        print("Outer survey:", result["problem"], result["M"],
              result["shape"], str(result["tail"]), b["status"],
              str(b["pf_lower"]), str(b["dominated_upper"]),
              flush=True)
    metadata = dict(source_sha=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(),
        python=sys.version, platform=platform.platform())
    Path("gt175-outer-survey.json").write_text(json.dumps(
        dict(metadata=metadata, rows=rows), default=encode,
        indent=2, allow_nan=False), encoding="utf-8")
    with Path("gt175-outer-survey.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["problem","M","shape","tail","status","pf_lower",
                         "dominated_upper","elapsed_seconds"])
        for r in rows:
            b = r["bracket"]
            writer.writerow([r["problem"],r["M"],r["shape"],r["tail"],b["status"],
                             b["pf_lower"],b["dominated_upper"],r["elapsed_seconds"]])


if __name__ == "__main__":
    main()
