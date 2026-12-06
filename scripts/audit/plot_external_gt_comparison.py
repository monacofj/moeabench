# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the log-derived cross-framework coverage summary as SVG."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"docs/research/data/2026-12-01-dtlz56-pymoo-comparison.csv"
OUTPUT=ROOT/"docs/research/figures/2026-12-01-dtlz56-pymoo-comparison.svg"

def render(rows):
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="420" viewBox="0 0 920 420">','<rect width="920" height="420" fill="white"/>','<g font-family="sans-serif" fill="#222" font-size="13">','<text x="20" y="24" font-size="17">DTLZ5/6: finite certified-target coverage (n=32, K=1)</text>','<text x="20" y="46">Green: constructive MoeaBench; blue: native pymoo; lower is better</text>']
    for panel,key,title in [(0,"all_max","Maximum nearest distance"),(1,"all_mean","IGD1 (mean nearest distance)")]:
        base=20+panel*450
        out.append(f'<text x="{base}" y="78" font-weight="bold">{title}</text>')
        for j,r in enumerate(rows):
            y=104+(j//2)*70+(j%2)*23
            if j%2==0:
                out.append(f'<text x="{base}" y="{y+14}">{escape(r["problem"])} M={r["M"]}</text>')
            v=float(r[key])
            color="#287b56" if r["method"]=="constructive" else "#6488ce"
            out.append(f'<rect x="{base+110}" y="{y}" width="{v*280:.3f}" height="17" fill="{color}"/>')
            out.append(f'<text x="{base+115+v*280:.3f}" y="{y+13}">{v:.4f}</text>')
    out.append('</g></svg>')
    return "\n".join(out)+"\n"

if __name__=="__main__":
    with DATA.open() as f:
        OUTPUT.write_text(render(list(csv.DictReader(f))),encoding="utf-8")
