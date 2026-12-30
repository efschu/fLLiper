#!/usr/bin/env python3
"""Render the fLLiper performance tables (one SVG per model/format) from perf_data.json.

    python3 render_perf_tables.py [--data perf_data.json] [--out .] [--png]

Only the JSON carries numbers. A new measurement changes perf_data.json (cells, n, footer lines) and
this script is re-run; nothing in here knows a figure. A cell that is absent from the JSON is drawn as
'–' (not measured). --png additionally renders each SVG with ImageMagick `convert` for a visual check.

Cell format in the JSON: {"v": <median>, "n": <number of samples>}; columns and their units are fixed
below so that every table has the same layout.
"""
import argparse
import json
import os
import subprocess
from xml.sax.saxutils import escape

# key, header line 1, header line 2 (unit), width px, number format
COLUMNS = [
    ("depth", "Depth", "tokens", 70, None),
    ("prefill_p", "Prefill P", "tok/s, GPU", 104, "{:,.0f}"),
    ("prefill_d", "Prefill D", "tok/s, GPU", 104, "{:,.0f}"),
    ("decode_bs1", "bs1", "", 78, "{:.1f}"),
    ("decode_bs2", "bs2", "", 78, "{:.1f}"),
    ("decode_bs3", "bs3", "", 78, "{:.1f}"),
    ("decode_bs4", "bs4", "", 78, "{:.1f}"),
    ("decode_bs5", "bs5", "", 78, "{:.1f}"),
    ("decode_bs6", "bs6", "", 78, "{:.1f}"),
    ("flip_pd", "Flip P→D", "s, wall", 90, "{:.2f}"),
    ("flip_dp", "Flip D→P", "s, wall", 90, "{:.2f}"),
]
DECODE_KEYS = [c[0] for c in COLUMNS if c[0].startswith("decode_")]
ROW_ORDER = ["2k", "10k", "32k", "64k", "96k", "128k", "160k", "192k", "224k", "262k"]   # bins of extract_perf_data.py
DECODE_HEAD = "Decode (tok/s, GPU compute only)"

BG = "#1b1d21"
GRID = "#3b3f46"
TEXT = "#d6d8db"
HEAD = "#f0f1f2"
DIM = "rgb(128,134,143)"
TITLE = "#ffffff"
FONT_ATTR = "DejaVu Sans Mono"   # presentation attribute (ImageMagick reads this one)
FONT_CSS = "'DejaVu Sans Mono', Menlo, Consolas, 'Liberation Mono', monospace"   # browsers use the style

INSTR_DESC = {
    "p-chunk-gpu": "Prefill P = new tokens / GPU ms of the slowest PP stage per chunk (chunks >= 512 tokens), depth = chunk midpoint.",
    "p-chunk-gpu>=16000": "Prefill P = new tokens / GPU ms of the slowest PP stage per 16k chunk (>= 16,000 tokens), depth = chunk midpoint.",
    "d-fwd-gpu": ("Prefill D = D-direct forwards of >= 256 new tokens / GPU ms of the slowest rank that logs GPU time "
                  "(Form A: host rank TP0), depth = cached + new/2; short forwards carry a fixed per-forward cost."),
    "decode-ladder": ("Decode (ladder) = bs x accept length / per-round max-rank GPU ms; code probe, warm runs, "
                      "depth = measured prompt + gen/2."),
    "decode-log-windows": ("Decode (log windows) = bs x accept length / per-round max-rank GPU ms over >= 8-round windows "
                           "with every round at bs = running requests; depth = KV tokens in use / bs (shared prefixes counted once)."),
    "decode-probe-windows": "Decode (probe windows) = bs x accept length / per-round max-rank GPU ms over the rounds of the decode probes.",
    "front-flip-total": ("Flips = front flip_total (wall, includes the wait for the other group to drain), keyed by the "
                         "largest P prompt of the epoch; first flip per direction excluded (see sources)."),
}
GENERAL = ("GPU = compute-honest (no pipeline fill, host gap or queueing); wall rates are lower. Row = nearest depth bin "
           "(log scale); cell = median, n = samples, letter = run; – = not measured.")
HW = ("Measured on the reference machine (1x RTX 5090 @ 400 W + 2x RTX 3080 @ 230 W, PCIe, no P2P), "
      "release-candidate builds, September-October 2026.")

PAD = 16
ROW_H = 34
HEAD_H = 26
FS = 13
FS_SMALL = 9
FS_FOOT = 11
FOOT_LH = 15
CHAR_W_FOOT = 7.3    # conservative 11 px monospace advance (DejaVu 6.6, wider fallbacks up to 7.2)


def wrap(line, width_px):
    maxc = max(20, int(width_px / CHAR_W_FOOT))
    out, cur = [], ""
    for word in line.split(" "):
        if cur and len(cur) + 1 + len(word) > maxc:
            out.append(cur)
            cur = "    " + word
        else:
            cur = (cur + " " + word) if cur else word
    if cur:
        out.append(cur)
    return out


def text(x, y, s, size=FS, fill=TEXT, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def _s(x):
    return "–" if x is None else f"{x:.2f} s"


def footer_lines(table):
    """Generated from the cells: one line per source run (letter, run id, build, profile, date, flip summary),
    the legend of the instruments in use, then the static lines."""
    cells = table.get("cells", {})
    src = table.get("sources", {})
    order = sorted(src, key=lambda t: src[t].get("stamp", ""))
    letters = {t: chr(ord("a") + i) for i, t in enumerate(order)}
    lines = []
    for t in order:
        s = src[t]
        ff, sm, sn = s.get("first_flip_s", {}), s.get("steady_max_s", {}), s.get("steady_n", {})
        line = (f"{letters[t]}: {t} · {s.get('build')} · profile {s.get('profile')} · "
                f"{s.get('date')} · first flip P→D {_s(ff.get('P->D'))}, D→P {_s(ff.get('D->P'))}")
        if sm.get("P->D") is not None or sm.get("D->P") is not None:
            line += (f"; steady max D→P {_s(sm.get('D->P'))} (n={sn.get('D->P')}), "
                     f"P→D {_s(sm.get('P->D'))} (n={sn.get('P->D')})")
        unk = s.get("unkeyed_flips") or []
        if unk:
            line += "; flips without a request (no depth): " + ", ".join(
                f"{'D→P' if d == 'DP' else 'P→D'} {v:.2f} s" for d, v in unk)
        lines.append(line)
    used = {}
    for col, rows in cells.items():
        for c in rows.values():
            used.setdefault(c.get("instr"), set()).add(col)
    for instr in sorted(i for i in used if i):
        lines.append(INSTR_DESC.get(instr, instr))
    lines += table.get("notes", [])
    lines += [GENERAL, HW]
    return lines, (letters if len(order) > 1 else {})


def render(table):
    widths = [c[3] for c in COLUMNS]
    tw = sum(widths)
    W = tw + 2 * PAD
    cells = table["cells"]
    rows = [r for r in ROW_ORDER if any(r in cells.get(k, {}) for k in cells)]
    sub = wrap(table["subtitle"], tw) if table.get("subtitle") else []
    y0 = PAD + 22 + 16 * len(sub) + 8
    grid_top = y0
    head_rows = 2
    body_top = grid_top + head_rows * HEAD_H
    body_bot = body_top + len(rows) * ROW_H
    foot = []
    flines, letters = footer_lines(table) if table.get("sources") else (table.get("footer", []), {})
    for line in flines:
        foot.extend(wrap(line, tw))
    H = body_bot + 12 + len(foot) * FOOT_LH + PAD
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="{FONT_ATTR}" style="font-family: {FONT_CSS}">',
         f'<title>{escape(table["title"])}</title>',
         f'<rect width="{W}" height="{H}" fill="{BG}"/>',
         text(PAD, PAD + 16, table["title"], size=15, fill=TITLE, weight="bold")]
    for k, line in enumerate(sub):
        o.append(text(PAD, PAD + 34 + 16 * k, line, size=FS_FOOT, fill=DIM))
    # column x positions
    xs = [PAD]
    for w in widths:
        xs.append(xs[-1] + w)
    # header, line 1: Decode spans the six bs columns
    dec_i0 = [c[0] for c in COLUMNS].index(DECODE_KEYS[0])
    dec_i1 = [c[0] for c in COLUMNS].index(DECODE_KEYS[-1]) + 1
    hy1 = grid_top + HEAD_H - 8
    hy2 = grid_top + 2 * HEAD_H - 8
    for i, (key, h1, h2, w, _) in enumerate(COLUMNS):
        if key.startswith("decode_"):
            o.append(text(xs[i] + 8, hy2, h1, fill=HEAD))
        else:
            o.append(text(xs[i] + 8, hy1, h1, fill=HEAD, weight="bold"))
            o.append(text(xs[i] + 8, hy2, f"({h2})", size=FS_FOOT, fill=DIM))
    o.append(text((xs[dec_i0] + xs[dec_i1]) / 2, hy1, DECODE_HEAD, fill=HEAD, anchor="middle", weight="bold"))
    # body
    for r, label in enumerate(rows):
        yb = body_top + r * ROW_H + ROW_H - 8   # value baseline below the small n/source tag
        for i, (key, _, _, w, fmt) in enumerate(COLUMNS):
            if key == "depth":
                o.append(text(xs[i] + 8, yb, label, fill=HEAD))
                continue
            c = cells.get(key, {}).get(label)
            if not c:
                o.append(text(xs[i] + 8, yb, "–", fill=DIM))
                continue
            o.append(text(xs[i] + 8, yb, fmt.format(c["v"])))
            if c.get("n") is not None:
                tag = f"n{c['n']}"
                if letters and c.get("samples"):
                    tag = "".join(sorted(letters[t] for t in c["samples"] if t in letters)) + " " + tag
                o.append(text(xs[i + 1] - 5, body_top + r * ROW_H + 11, tag, size=FS_SMALL,
                              fill=DIM, anchor="end"))
    # grid
    g = []
    for x in xs:
        top = grid_top + (HEAD_H if dec_i0 < xs.index(x) < dec_i1 else 0)
        g.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{body_bot}"/>')
    g.append(f'<line x1="{xs[0]}" y1="{grid_top}" x2="{xs[-1]}" y2="{grid_top}"/>')
    g.append(f'<line x1="{xs[dec_i0]}" y1="{grid_top + HEAD_H}" x2="{xs[dec_i1]}" y2="{grid_top + HEAD_H}"/>')
    for r in range(len(rows) + 1):
        y = body_top + r * ROW_H
        g.append(f'<line x1="{xs[0]}" y1="{y}" x2="{xs[-1]}" y2="{y}"/>')
    o.append(f'<g stroke="{GRID}" stroke-width="1" shape-rendering="crispEdges">' + "".join(g) + "</g>")
    # footer
    fy = body_bot + 12 + FOOT_LH - 3
    for line in foot:
        o.append(text(PAD, fy, line, size=FS_FOOT, fill=DIM))
        fy += FOOT_LH
    o.append("</svg>")
    return "\n".join(o) + "\n"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(here, "perf_data.json"))
    ap.add_argument("--out", default=here)
    ap.add_argument("--png", action="store_true", help="also write <id>.png via ImageMagick for a visual check")
    a = ap.parse_args()
    data = json.load(open(a.data))
    for t in data["tables"]:
        svg = os.path.join(a.out, t["id"] + ".svg")
        with open(svg, "w") as f:
            f.write(render(t))
        print(svg)
        if a.png:
            png = os.path.join(a.out, t["id"] + ".png")
            subprocess.run(["convert", "-density", "144", svg, "-strip", png], check=True)
            print(png)


if __name__ == "__main__":
    main()
