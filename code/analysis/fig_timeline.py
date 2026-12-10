"""Print version of the milestone timeline (Fig. 7 of the paper).

The dashboard draws the same timeline for the screen. For print the text has to stay at 7 pt or more at the final
size (240 mm wide, a landscape full page), so the labels are re-stacked automatically: place() puts each label in
a row above or below its timeline so that no two labels overlap and no leader line crosses a label.
Units are points at the final size. Usage: python fig_timeline.py data/milestones.csv timeline.svg; the published
PDF is that SVG printed by headless Chrome on a page of the same size, and the PNG is the PDF rendered at 1000 dpi.
Label widths are measured with Arial from C:/Windows/Fonts; change FONT and FONT_BOLD on other systems.
"""
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from PIL import ImageFont

FONT = "C:/Windows/Fonts/arial.ttf"
FONT_BOLD = "C:/Windows/Fonts/arialbd.ttf"
FAMILY = "Arial, Helvetica, sans-serif"

W = 680.0                     # 240 mm
X0, X1 = 92.0, 664.0          # 1950 and 2025 on the axis; lane titles sit left of X0
LABEL, YEAR_W = 7.0, 7.0      # milestone label size (pt)
ROW = 8.6                     # distance between label rows
# era boundaries and their positions on the dashboard's 2576-unit canvas, rescaled to X0..X1, so both figures share one
# (piecewise-linear) time axis
BY = [1950, 1965, 1975, 1995, 2010, 2015, 2022, 2025]
BX_DASH = [272.1, 513.8, 721.1, 1101.0, 1273.6, 1584.5, 2102.4, 2516.9]
BX = [X0 + (b - BX_DASH[0]) / (BX_DASH[-1] - BX_DASH[0]) * (X1 - X0) for b in BX_DASH]
COL = ["#2A78D6", "#EB6834", "#1BAF7A", "#B8860B", "#D1548C", "#1F8A2A", "#4A3AA7"]
HEAD = [(["Conceptual", "Foundations"], "1950–1965"),
        (["Era 1", "Computer-", "Assisted", "Instruction"], "1965–1975"),
        (["Era 2", "Intelligent", "Tutoring", "Systems"], "1975–1995"),
        (["Era 3", "Adaptive &", "Web-Based", "Learning"], "1995–2010"),
        (["Era 4", "Learning", "Analytics &", "Data Mining"], "2010–2015"),
        (["Era 5", "Deep Learning &", "Multimodal AIEd"], "2015–2022"),
        (["Era 6", "Generative AI &", "Agentic Learning"], "2022–2025")]
LANES = [("Computing & internet", ["Advancement in", "Computing &", "the Internet"]),
         ("AI in education", ["Integration of", "AI into", "Education"]),
         ("Education", ["Impact of AI", "on Education"])]
INK, HEADC, SOFT, SHADE, DASH, BG = "#0B0B0B", "#52514E", "#6E6C66", "#F3F3F2", "#D6D5CE", "#FFFFFF"

_f = {}


def width(text, size, bold=False):
    key = (size, bold)
    if key not in _f:
        _f[key] = ImageFont.truetype(FONT_BOLD if bold else FONT, size * 20)  # measure at 20x, then scale back
    return _f[key].getlength(text) / 20


def x_of(year):
    i = 0
    while i < 6 and year >= BY[i + 1]:
        i += 1
    return BX[i] + (year - BY[i]) / (BY[i + 1] - BY[i]) * (BX[i + 1] - BX[i])


def era_of(year):
    i = 0
    while i < 6 and year >= BY[i + 1]:
        i += 1
    return i


def place(ms, seed=42, steps=200000):
    """Row (+n above, -n below the line) and side of each label of one timeline.

    A label overlapping another in its row costs most, then a leader line (drawn to labels beyond the first row)
    cutting through a label nearer the line, then the number of rows and labels set left of their point.
    The layout with the lowest cost is found by simulated annealing (seed 42), starting from every label in row 1.
    """
    import math
    import random
    ms = list(ms)
    xs = [x_of(m.year) for m in ms]
    ws = [width(str(m.year), LABEL, True) + width(" " + m.milestone, LABEL) for m in ms]

    def span(i, left):
        return (xs[i] - 2.5 - ws[i], xs[i] - 2.5) if left else (xs[i] + 2.5, xs[i] + 2.5 + ws[i])

    sides = [[e for e in (False, True) if span(i, e)[0] >= X0 - 4 and span(i, e)[1] <= W - 3] for i in range(len(ms))]
    rows = [r for k in range(1, 9) for r in (k, -k)]

    def cost(st):
        c = 0.0
        sp = [span(i, e) for i, (r, e) in enumerate(st)]
        for i, (ri, ei) in enumerate(st):
            c += 3 * (abs(ri) - 1) + 14 * ei
            for j, (rj, _) in enumerate(st):
                if j == i:
                    continue
                if j > i and ri == rj and sp[i][0] < sp[j][1] + 4 and sp[j][0] < sp[i][1] + 4:
                    c += 1000
                # leader of j passes label i: same side, i nearer the line, and j's point under i's label
                if ri * rj > 0 and abs(ri) < abs(rj) and sp[i][0] - 1.5 < xs[j] < sp[i][1] + 1.5:
                    c += 120
        up = max([r for r, _ in st if r > 0], default=0)
        down = -min([r for r, _ in st if r < 0], default=0)
        return c + 25 * (up + down)

    rnd = random.Random(seed)
    st = [(1, sides[i][0]) for i in range(len(ms))]
    cur = cost(st)
    best, best_c = list(st), cur
    for t in range(steps):
        temp = 60 * (1 - t / steps) + 0.5
        i = rnd.randrange(len(ms))
        old = st[i]
        st[i] = (rnd.choice(rows), rnd.choice(sides[i]))
        new = cost(st)
        if new <= cur or rnd.random() < math.exp((cur - new) / temp):
            cur = new
            if cur < best_c:
                best, best_c = list(st), cur
        else:
            st[i] = old
    return [(m, xs[i], r, e) for i, (m, (r, e)) in enumerate(zip(ms, best))], best_c


def svg(milestones_csv):
    ms = pd.read_csv(milestones_csv)
    placed = [place(ms[ms.lane == lane].sort_values("year", kind="stable").itertuples())[0] for lane, _ in LANES]
    # vertical layout: era headers, then each timeline as tall as its label rows need, then the year axis
    head_lines = max(len(h[0]) for h in HEAD)
    head_h = head_lines * 8.8 + 10
    top = 6 + head_h + 6
    cys, y = [], top
    for p in placed:
        up = max([r for _, _, r, _ in p if r > 0], default=1)
        down = -min([r for _, _, r, _ in p if r < 0], default=-1)
        cy = y + 4 + up * ROW
        cys.append(cy)
        y = cy + 6 + down * ROW + 12
    axis_y = y + 2
    H = axis_y + 8
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.1f} {H:.1f}" width="{W:.1f}pt" height="{H:.1f}pt" '
         f'font-family="{FAMILY}"><rect width="{W:.1f}" height="{H:.1f}" fill="{BG}"/>']
    for i in (1, 3, 5):
        o.append(f'<rect x="{BX[i]:.2f}" y="{top - 4:.2f}" width="{BX[i + 1] - BX[i]:.2f}" height="{axis_y - 9 - top + 4:.2f}" fill="{SHADE}"/>')
    for x in BX[1:7]:
        o.append(f'<line x1="{x:.2f}" x2="{x:.2f}" y1="6" y2="{axis_y - 9:.2f}" stroke="{DASH}" stroke-width="0.6" stroke-dasharray="2 1.6"/>')
    for i, (ls, per) in enumerate(HEAD):
        cx = (BX[i] + BX[i + 1]) / 2
        base = 6 + head_h - 3
        o.append(f'<text x="{cx:.2f}" y="{base:.2f}" text-anchor="middle" font-size="7" fill="{SOFT}">{per}</text>')
        for j, line in enumerate(reversed(ls)):
            o.append(f'<text x="{cx:.2f}" y="{base - 9.4 - 8.8 * j:.2f}" text-anchor="middle" font-size="7.5" '
                     f'font-weight="700" fill="{HEADC}">{escape(line)}</text>')
    ticks = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020, 2025]
    dots, labels = [], []
    for (lane, title), cy, p in zip(LANES, cys, placed):
        for j, line in enumerate(title):
            yy = cy + (j - (len(title) - 1) / 2) * 9.6 + 3
            o.append(f'<text x="{X0 - 10:.2f}" y="{yy:.2f}" text-anchor="end" font-size="8" font-weight="700" fill="{INK}">{escape(line)}</text>')
        o.append(f'<line x1="{X0:.2f}" x2="{X1:.2f}" y1="{cy:.2f}" y2="{cy:.2f}" stroke="{INK}" stroke-width="0.6"/>')
        for t in ticks:
            o.append(f'<line x1="{x_of(t):.2f}" x2="{x_of(t):.2f}" y1="{cy - 2.6:.2f}" y2="{cy + 2.6:.2f}" stroke="{INK}" stroke-width="0.6"/>')
        for m, x, r, end in p:
            col = COL[era_of(m.year)]
            n, up = abs(r), r > 0
            base = cy - 4 - ROW * (n - 1) if up else cy + 9 + ROW * (n - 1)
            if n > 1:
                y2 = base + 1.5 if up else base - 6.5
                o.append(f'<line x1="{x:.2f}" x2="{x:.2f}" y1="{cy - 1.6 if up else cy + 1.6:.2f}" y2="{y2:.2f}" '
                         f'stroke="{col}" stroke-opacity="0.45" stroke-width="0.5"/>')
            anchor = ' text-anchor="end"' if end else ""
            tx = x - 2.5 if end else x + 2.5
            labels.append(f'<text x="{tx:.2f}" y="{base:.2f}" font-size="{LABEL}" fill="{INK}"{anchor}>'
                          f'<tspan font-weight="700" fill="{col}">{m.year}</tspan> {escape(m.milestone)}</text>')
            dots.append(f'<circle cx="{x:.2f}" cy="{cy:.2f}" r="1.5" fill="{col}"/>')
    o += dots + labels
    for t in ticks:
        o.append(f'<text x="{x_of(t):.2f}" y="{axis_y:.2f}" text-anchor="middle" font-size="7" font-weight="700" fill="{SOFT}">{t}</text>')
    o.append("</svg>")
    return "".join(o), W, H


if __name__ == "__main__":
    import sys
    s, w, h = svg(sys.argv[1])
    Path(sys.argv[2]).write_text(s, encoding="utf-8")
    print(f"{w:.1f} x {h:.1f} pt")
