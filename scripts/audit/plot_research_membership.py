# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the archived membership-count summary as deterministic SVG."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/research/data/2026-12-01-dtlz56-production-audit.csv"
OUT = ROOT / "docs/research/figures/2026-12-01-dtlz56-production-membership.svg"


def render(rows):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="320" viewBox="0 0 760 320">',
             '<rect width="760" height="320" fill="white"/>',
             '<g font-family="sans-serif" font-size="15" fill="#202124">',
             '<text x="20" y="30" font-size="19">Actual production GT membership audit</text>',
             '<text x="20" y="53" font-size="13">K=1; eight decisions per configuration; after refinement</text>']
    for i, row in enumerate(rows):
        y = 80 + i * 43
        label = escape(f'{row["problem"]} M={row["M"]}')
        parts.append(f'<text x="20" y="{y+18}">{label}</text>')
        x = 160
        for key, color in (("globally_pf", "#287b56"), ("dominated", "#b63c42"), ("unverified", "#dfac31")):
            n = int(row[key])
            if n:
                w = n * 60
                parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="26" fill="{color}"/>')
                parts.append(f'<text x="{x+w/2:g}" y="{y+18}" text-anchor="middle" fill="white">{n}</text>')
                x += w
    parts.extend(['<text x="20" y="278">Green: globally PF; red: dominated; amber: unverified</text>',
                  '<text x="20" y="300" font-size="12">Membership only; no coverage certification. Source: CI 46706785025.</text>',
                  '</g></svg>'])
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    with DATA.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(rows), encoding="utf-8")
