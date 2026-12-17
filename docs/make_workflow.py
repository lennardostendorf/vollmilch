"""Vollmilch workflow diagram (SVG). python make_workflow.py docs/

The PNG is a 2x screenshot of the SVG, e.g.
google-chrome --headless --hide-scrollbars --force-device-scale-factor=2 --window-size=1840,560 \
    --screenshot=vollmilch_workflow.png vollmilch_workflow.svg
"""
import html
import re
import sys
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
LOGO = (OUT / "vollmilch_logo.svg").read_text() if (OUT / "vollmilch_logo.svg").exists() else ""

W, H = 1840, 560
INK, MUTED, LINE = "#1f2a3a", "#5c6b80", "#4a5a70"
FONT = "font-family=\"Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif\""
MONO = "font-family=\"'JetBrains Mono', Menlo, Consolas, monospace\""

# lines: plain = main point, "(...)" = detail of the line above
STAGES = [
    dict(title="Set up", cmd="vollmilch init · inspect", color="#5b7ba3", tint="#eef3f9",
         lines=["Multiplex image", "(qptiff, OME-TIFF/-Zarr, PNG)", "Regions from QuPath",
                "Config wizard", "(samples.csv: design)"]),
    dict(title="Segment", cmd="vollmilch segment", color="#2f8f83", tint="#ecf7f5",
         lines=["Cellpose-SAM", "(nuclei · expand · cells)", "or tissue squares", "(grid mode)",
                "QC images"]),
    dict(title="Extract", cmd="vollmilch extract", color="#3d7fb0", tint="#edf4fa",
         lines=["Per-cell measures", "(cell / nucleus · mean / median)", "Thumbnails",
                "Spot detection", "(RNA FISH, punctate stains)"]),
    dict(title="Embed", cmd="vollmilch embed", color="#7a5ea8", tint="#f3effa",
         lines=["asinh cofactors", "UMAP · Leiden", "Harmony integration",
                "Re-embed populations", "(--gates, --measure)"]),
    dict(title="Report & gate", cmd="vollmilch report", color="#c2832b", tint="#fbf4ea",
         lines=["Interactive HTML report", "Gates · split views", "Cell thumbnails",
                "Save plot", "(PNG 2–8× · SVG)"]),
    dict(title="Export", cmd="vollmilch export · to_*", color="#4f8a3c", tint="#eff7ec",
         lines=["Populations to QuPath", "(cells, classes, spots)", "Seurat (R)",
                "SpatialExperiment (R)", "SpatialData (Python)"]),
]
# labels on the arrows between stages
ARROWS = ["config.yaml", "masks", "cells", "UMAP", "gates.json"]

M, GAP = 36, 78
CW = (W - 2 * M - GAP * (len(STAGES) - 1)) / len(STAGES)
TOP, HEAD, BOX_H = 150, 58, 248

parts = []
a = parts.append


def text(x, y, s, size=13, weight=400, fill=INK, anchor="start", font=FONT, extra=""):
    a(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
      f'text-anchor="{anchor}" {font} {extra}>{html.escape(s)}</text>')


def chip(x, y, w, h, cmd, desc, color):
    a(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" rx="{h / 2}" fill="#ffffff" '
      f'stroke="{color}" stroke-width="1.4"/>')
    a(f'<circle cx="{x + 18:.1f}" cy="{y + h / 2:.1f}" r="5" fill="{color}"/>')
    text(x + 32, y + h / 2 + 4.5, cmd, 13, 600, INK, font=MONO)
    text(x + 32 + 7.9 * len(cmd) + 12, y + h / 2 + 4.5, desc, 14, 400, MUTED)


a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">')
a("""<defs>
<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#4a5a70"/></marker>
<marker id="arrm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#7a5ea8"/></marker>
<filter id="sh" x="-5%" y="-5%" width="110%" height="120%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#1f2a3a" flood-opacity="0.10"/></filter>
</defs>""")
a(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

if LOGO:
    inner = re.sub(r"^<svg[^>]*>|</svg>$", "", LOGO.strip())
    inner = re.sub(r"<title>.*?</title>", "", inner)
    a(f'<g transform="translate({M},26) scale(2)" shape-rendering="crispEdges">{inner}</g>')
text(M + 80, 62, "Vollmilch workflow", 28, 700)
text(M + 80, 90, "multiplex histology → cells → gates → QuPath / Seurat / SpatialData", 15, 400, MUTED)

xs = [M + i * (CW + GAP) for i in range(len(STAGES))]
ay = TOP + HEAD + (BOX_H - HEAD) / 2
for i, (st, x) in enumerate(zip(STAGES, xs)):
    a(f'<g filter="url(#sh)"><rect x="{x:.1f}" y="{TOP}" width="{CW:.1f}" height="{BOX_H}" rx="12" '
      f'fill="{st["tint"]}" stroke="{st["color"]}" stroke-width="1.5"/></g>')
    a(f'<path d="M{x:.1f},{TOP + 12} a12,12 0 0 1 12,-12 h{CW - 24:.1f} a12,12 0 0 1 12,12 v{HEAD - 12} h{-CW:.1f} z" fill="{st["color"]}"/>')
    text(x + 16, TOP + 25, f"{i + 1}  {st['title']}", 17, 700, "#ffffff")
    text(x + 16, TOP + 45, st["cmd"], 12.5, 500, "#ffffff", font=MONO, extra='opacity="0.92"')
    # body: main lines 26 px apart, a detail line sits 20 px under its main line
    steps = [20 if ln.startswith("(") else 26 for ln in st["lines"][1:]]
    total = sum(steps)
    y = TOP + HEAD + (BOX_H - HEAD) / 2 - total / 2 + 6
    for k, ln in enumerate(st["lines"]):
        if k:
            y += steps[k - 1]
        sub = ln.startswith("(")
        text(x + CW / 2, y, ln, 13 if sub else 15.5, 400 if sub else 500, MUTED if sub else INK, "middle")
    if i < len(STAGES) - 1:
        x1, x2 = x + CW + 4, x + CW + GAP - 4
        a(f'<line x1="{x1:.1f}" y1="{ay}" x2="{x2:.1f}" y2="{ay}" stroke="{LINE}" stroke-width="2.4" '
          f'marker-end="url(#arr)"/>')
        text((x1 + x2) / 2, ay - 10, ARROWS[i], 10, 500, MUTED, "middle", MONO)

# re-embed loop: report -> embed, over the top
x4, x5 = xs[3] + CW * 0.62, xs[4] + CW * 0.38
a(f'<path d="M{x5:.1f},{TOP - 4} C{x5:.1f},{TOP - 34} {x4:.1f},{TOP - 34} {x4:.1f},{TOP - 6}" fill="none" '
  f'stroke="#7a5ea8" stroke-width="1.8" stroke-dasharray="5 4" marker-end="url(#arrm)"/>')
text((x4 + x5) / 2, TOP - 30, "gated population", 11.5, 500, "#7a5ea8", "middle")

# vollmilch run bracket under stages 2-5
by = TOP + BOX_H + 22
bx1, bx2 = xs[1] + 6, xs[4] + CW - 6
a(f'<path d="M{bx1:.1f},{by - 8} v8 H{bx2:.1f} v-8" fill="none" stroke="{LINE}" stroke-width="1.6"/>')
label, desc = "vollmilch run", "= segment + extract + embed + report, resumable"
lw = 7.9 * len(label) + 7.0 * len(desc) + 40
a(f'<rect x="{(bx1 + bx2) / 2 - lw / 2:.1f}" y="{by - 2}" width="{lw:.1f}" height="16" fill="#ffffff"/>')
text((bx1 + bx2) / 2 - lw / 2 + 10, by + 10, label, 13, 700, INK, font=MONO)
text((bx1 + bx2) / 2 - lw / 2 + 10 + 7.9 * len(label) + 10, by + 10,
     desc, 14, 400, MUTED)
text((bx1 + bx2) / 2, by + 34, "changed features, thumbnails or spots: only extract again, the masks are reused",
     13, 400, MUTED, "middle")

# optional side tools
cy, ch = H - 62, 36
chips = [("vollmilch cofactors", "tune asinh cofactors per marker", "#7a5ea8"),
         ("vollmilch pixels", "pixel clusters, no segmentation", "#2f8f83"),
         ("quattropak", "figures from vollmilch_out", "#c2832b")]
widths = [7.9 * len(c) + 7.1 * len(d) + 56 for c, d, _ in chips]
gap = 28
cx = (W - sum(widths) - gap * (len(chips) - 1)) / 2
text(cx - 14, cy + ch / 2 + 5, "also:", 14, 600, MUTED, "end")
for (c, d, col), w in zip(chips, widths):
    chip(cx, cy, w, ch, c, d, col)
    cx += w + gap
a("</svg>")
(OUT / "vollmilch_workflow.svg").write_text("\n".join(parts), encoding="utf-8")
print("written", OUT / "vollmilch_workflow.svg")
