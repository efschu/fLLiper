#!/usr/bin/env python3
"""Render the X-curve charts (when does a P<->D flip pay off) as SVG.

    python3 render_x_curves.py [--png]   # reads x_curves_data.json next to this file, writes x-curve-*.svg

Same look as the perf tables (render_perf_tables.py). Standard library only.
nf   : X (new tokens) at which the flip beats extending on D, over the cached depth,
       one line per k (requests riding one flip). Only measured crossings are drawn.
27b  : the same chart for the 27B INT8.
--png additionally renders each SVG with ImageMagick `convert` for a visual check.
"""
import subprocess
import sys
import textwrap
import json
import os
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
BG, PANEL, GRID = "#1b1d21", "rgb(35,38,43)", "#2e3238"
TEXT, DIM, WHITE = "#f0f1f2", "rgb(128,134,143)", "#ffffff"
FONT = "DejaVu Sans Mono"
FONT_CSS = "'DejaVu Sans Mono', Menlo, Consolas, 'Liberation Mono', monospace"
PALETTE = ["#4cc9f0", "#f9c74f", "#90be6d", "#f9844a", "#c77dff", "#f94144", "#43aa8b"]
W, H = 958, 560
PL, PR, PT, PB = 76, 24, 92, 84


def t(x, y, s, size=11, fill=TEXT, anchor="start", weight="normal", rot=None):
    r = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{r}>{escape(str(s))}</text>')


NOTE_COLS = 165   # characters per note line at 9 px monospace


def head(title, sub, total_h):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{total_h}" viewBox="0 0 {W} {total_h}" '
        f'font-family="{FONT}" style="font-family: {FONT_CSS}">',
        f"<title>{escape(title)}</title>",
        f'<rect width="{W}" height="{total_h}" fill="{BG}"/>',
        t(16, 32, title, 15, WHITE, weight="bold"),
        t(16, 50, sub, 11, DIM),
    ]


def axes(parts, xmax, ymax, xticks, yticks, xlabel, ylabel, xfmt, yfmt):
    pw, ph = W - PL - PR, H - PT - PB
    parts.append(f'<rect x="{PL}" y="{PT}" width="{pw}" height="{ph}" fill="{PANEL}"/>')
    sx = lambda v: PL + v / xmax * pw
    sy = lambda v: PT + ph - v / ymax * ph
    for v in yticks:
        parts.append(f'<line x1="{PL}" x2="{PL + pw}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="{GRID}"/>')
        parts.append(t(PL - 8, sy(v) + 4, yfmt(v), 10, DIM, "end"))
    for v in xticks:
        parts.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{PT}" y2="{PT + ph}" stroke="{GRID}"/>')
        parts.append(t(sx(v), PT + ph + 16, xfmt(v), 10, DIM, "middle"))
    parts.append(t(PL + pw / 2, H - 46, xlabel, 11, TEXT, "middle"))
    parts.append(t(18, PT + ph / 2, ylabel, 11, TEXT, "middle", rot=-90))
    return sx, sy


def kfmt(v):
    return f"{v / 1000:g}k"


def render_x(tb):
    note_lines = textwrap.wrap(tb["note"], NOTE_COLS)
    parts = head(tb["title"], tb["subtitle"], H + 12 * (len(note_lines) - 1))
    parts.append(t(16, 68, f"{tb['model']} · {tb['hardware']} · calibration {tb.get('source_label') or tb.get('source', '')} {tb['created'][:10]}", 10, DIM))
    xmax, ymax = tb["reach"], tb.get("ymax", 32000)
    sx, sy = axes(parts, xmax, ymax, range(0, xmax + 1, 50000), range(0, ymax + 1, tb.get("ystep", 4000)),
                  "cached depth (tokens)", "X: new tokens above which the flip pays off", kfmt, kfmt)
    cap = tb.get("ceiling")
    if cap:
        parts.append(f'<line x1="{PL}" x2="{W - PR}" y1="{sy(cap):.1f}" y2="{sy(cap):.1f}" stroke="{DIM}" stroke-dasharray="5 4"/>')
        # place the label where no curve is: left/right, above/below the ceiling, first position without a point in the text box
        lab = f"X ceiling = {cap} tokens"
        span = 175.0 * xmax / (W - PL - PR)          # text width (px) in depth units
        dy = 150.0 * ymax / (H - PT - 70)            # half the text height plus margin in X units
        def free(x0, x1, y0, y1):
            return not any(x0 <= p["depth"] <= x1 and y0 <= min(p["x"], ymax) <= y1
                           for s in tb["series"] for p in s["points"] if p["crossing"])
        spots = [("start", PL + 8, xmax * 0.0, span, "above"), ("end", W - PR - 4, xmax - span, xmax, "above"),
                 ("start", PL + 8, 0.0, span, "below"), ("end", W - PR - 4, xmax - span, xmax, "below")]
        for anc, px, x0, x1, side in spots:
            y0, y1 = (cap, cap + dy) if side == "above" else (cap - dy, cap)
            if free(x0, x1, y0, y1):
                parts.append(t(px, sy(cap) - 6 if side == "above" else sy(cap) + 14, lab, 10, DIM, anc))
                break
        else:
            parts.append(t(sx(xmax * 0.5), sy(cap) - 6, lab, 10, DIM, "middle"))
    lx = PL + 8
    for i, s in enumerate(tb["series"]):
        col = PALETTE[i % len(PALETTE)]
        seg = []
        for p in s["points"]:
            if p["crossing"]:
                seg.append((sx(p["depth"]), sy(min(p["x"], ymax))))
            else:
                if len(seg) > 1:
                    parts.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in seg)}" fill="none" stroke="{col}" stroke-width="2"/>')
                seg = []
                parts.append(f'<circle cx="{sx(p["depth"]):.1f}" cy="{PT + 8 + i * 7}" r="2.2" fill="{col}"/>')
        if len(seg) > 1:
            parts.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in seg)}" fill="none" stroke="{col}" stroke-width="2"/>')
        for p in s["points"]:
            if p["crossing"]:
                parts.append(f'<circle cx="{sx(p["depth"]):.1f}" cy="{sy(min(p["x"], ymax)):.1f}" r="2.6" fill="{col}"/>')
        parts.append(f'<rect x="{lx}" y="{H - 34}" width="10" height="10" fill="{col}"/>')
        parts.append(t(lx + 15, H - 25, f"k={s['k']} requests per flip", 10, TEXT))
        lx += 160
    parts.append(t(16, 84, "Calibration edge: 256 = P is already cheaper at the smallest n (floor), "
                           "4096 = D is cheaper over the whole measured range (edge)", 9, DIM))
    for i, line in enumerate(note_lines):
        parts.append(t(16, H - 10 + 12 * i, line, 9, DIM))
    parts.append("</svg>")
    return "\n".join(parts)


def main():
    data = json.load(open(os.path.join(HERE, "x_curves_data.json")))
    for key, fn in (("nf", render_x), ("27b", render_x)):
        if key in data:
            out = os.path.join(HERE, f"x-curve-{data[key]['id']}.svg")
            open(out, "w").write(fn(data[key]))
            print(out)
            if "--png" in sys.argv[1:]:
                png = out[:-4] + ".png"
                subprocess.run(["convert", "-density", "144", out, "-strip", png], check=True)
                print(png)


if __name__ == "__main__":
    main()
