"""Small SVG chart helpers for the static figures in docs/. No plotting library needed.

Style follows one rule set everywhere: thin marks, hairline solid grid, text in ink
colours (never in a series colour), a legend row for two or more series, and dashed
lines only for reference values.
"""
from __future__ import annotations

import math
from html import escape

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
# categorical order is fixed: a series keeps its slot whatever else is plotted
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MUTED = "#a9a9a9"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def fmt(v: float) -> str:
    """Short number for ticks and labels."""
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 10:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    if a >= 1:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{v:.3g}"


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo or 1.0
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s for s in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s * mag - raw)) * mag
    t0 = math.ceil(lo / step - 1e-9) * step
    out = []
    while t0 <= hi + 1e-9 * span:
        out.append(round(t0, 12))
        t0 += step
    return out


def log_ticks(lo: float, hi: float) -> list[float]:
    def pick(mantissas):
        return [round(m * 10.0 ** e, 12) for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
                for m in mantissas if lo * 0.999 <= m * 10.0 ** e <= hi * 1.001]

    out = pick((1, 2, 5))
    if len(out) < 3:  # a range well under one decade needs finer steps
        out = pick((1, 1.5, 2, 3, 4, 5, 6, 8))
    if len(out) > 7:  # many decades: keep whole powers of ten
        out = [v for v in out if abs(math.log10(v) - round(math.log10(v))) < 1e-9]
    return out


class Scale:
    def __init__(self, lo: float, hi: float, p0: float, p1: float, log: bool = False):
        self.lo, self.hi, self.p0, self.p1, self.log = lo, hi, p0, p1, log

    def __call__(self, v: float) -> float:
        if self.log:
            f = (math.log10(v) - math.log10(self.lo)) / (math.log10(self.hi) - math.log10(self.lo))
        else:
            f = (v - self.lo) / ((self.hi - self.lo) or 1.0)
        return self.p0 + f * (self.p1 - self.p0)

    def ticks(self) -> list[float]:
        return log_ticks(self.lo, self.hi) if self.log else nice_ticks(self.lo, self.hi)


def padded(lo: float, hi: float, log: bool, pad: float = 0.08) -> tuple[float, float]:
    if log:
        a, b = math.log10(lo), math.log10(hi)
        d = (b - a or 1.0) * pad
        return 10 ** (a - d), 10 ** (b + d)
    d = (hi - lo or abs(hi) or 1.0) * pad
    return lo - d, hi + d


class Svg:
    def __init__(self, width: int, height: int, title: str, desc: str = ""):
        self.w, self.h = width, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family=\'{FONT}\' role="img" aria-label="{escape(title)}">',
            f"<title>{escape(title)}</title>" + (f"<desc>{escape(desc)}</desc>" if desc else ""),
            f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        ]

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=12, fill=INK2, anchor="start", weight=400, extra="") -> None:
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" {extra}>{escape(str(s))}</text>')

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1.0, dash: str | None = None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                 f'stroke-width="{width}"{d}/>')

    def save(self, path) -> None:
        with open(path, "w") as f:
            f.write("\n".join(self.parts) + "\n</svg>\n")


def text_width(s: str, size: float = 12) -> float:
    """Rough width of a label in the system sans, enough for layout."""
    return sum(0.34 if c in "ilj.,:;|' " else 0.72 if c in "mwMW%" else 0.56 for c in str(s)) * size


def frame(svg: Svg, x: float, y: float, w: float, h: float, xs: Scale, ys: Scale,
          xlabel: str, ylabel: str, title: str | None = None, xfmt=fmt, yfmt=fmt, xticks: list | None = None) -> None:
    """Grid, tick labels and axis titles for one panel. (x, y) is the plot's top-left."""
    if title:
        svg.text(x, y - 34, title, size=13, fill=INK, weight=600)
    for t in ys.ticks():
        py = ys(t)
        svg.line(x, py, x + w, py)
        svg.text(x - 8, py + 4, yfmt(t), size=11, anchor="end", extra='font-variant-numeric="tabular-nums"')
    for t in (xs.ticks() if xticks is None else xticks):
        px = xs(t)
        svg.line(px, y + h, px, y + h + 4, stroke=AXIS)
        svg.text(px, y + h + 18, xfmt(t), size=11, anchor="middle", extra='font-variant-numeric="tabular-nums"')
    svg.line(x, y + h, x + w, y + h, stroke=AXIS)
    svg.text(x + w / 2, y + h + 38, xlabel, size=12, anchor="middle")
    svg.text(x, y - 12, ylabel, size=12)


def legend(svg: Svg, x: float, y: float, items: list[tuple[str, str, str]], max_w: float) -> float:
    """Legend rows of (colour, name, value). Line keys, text in ink. Returns the height used."""
    cx, cy = x, y
    for color, name, value in items:
        label = name + (f"  {value}" if value else "")
        w = 22 + text_width(label, 12) + 18
        if cx + w > x + max_w and cx > x:
            cx, cy = x, cy + 18
        svg.line(cx, cy - 4, cx + 16, cy - 4, stroke=color, width=2)
        svg.text(cx + 22, cy, name, size=12, fill=INK)
        if value:
            svg.text(cx + 22 + text_width(name, 12) + 6, cy, value, size=12, fill=INK2,
                     extra='font-variant-numeric="tabular-nums"')
        cx += w
    return cy - y + 18


def line_panel(svg: Svg, x: float, y: float, w: float, h: float, series: list[dict], xlabel: str,
               ylabel: str, title: str | None = None, ylog: bool = False, refs: list[dict] | None = None,
               xfmt=fmt, yfmt=fmt, vrefs: list[dict] | None = None,
               yrange: tuple[float, float] | None = None, xpad: float = 0.0, point_labels=None,
               xticks: list | None = None) -> None:
    """series: [{"label", "color", "points": [(x, y), ...]}], plus "dash" for a dashed line. refs:
    [{"value", "label"}] drawn as dashed reference lines across the plot, vrefs the same but vertical. End
    markers get a surface ring. yrange widens the y axis to cover (lo, hi), so that panels side by side can
    share a scale. xpad leaves that much room (in x units) at both ends. point_labels is a function from a
    value to its text, printed above every point, for panels with only a few points. xticks replaces the
    automatic x ticks."""
    refs, vrefs = refs or [], vrefs or []
    pts = [p for s in series for p in s["points"]]
    xv = [p[0] for p in pts]
    yv = [p[1] for p in pts] + [r["value"] for r in refs] + list(yrange or ())
    x_lo, x_hi = min(xv) - xpad, max(xv) + xpad
    y_lo, y_hi = padded(min(yv), max(yv), ylog, 0.16 if point_labels else 0.10)
    if not ylog and min(yv) >= 0:
        y_lo = 0.0
    xs = Scale(x_lo, x_hi if x_hi > x_lo else x_lo + 1, x, x + w)
    ys = Scale(y_lo, y_hi, y + h, y, log=ylog)
    frame(svg, x, y, w, h, xs, ys, xlabel, ylabel, title, xfmt, yfmt, xticks)
    for r in refs:
        py = ys(r["value"])
        svg.line(x, py, x + w, py, stroke=INK2, width=1.5, dash="6 4")
        svg.text(x + w - 4, py + 14 if r.get("below") else py - 6, r["label"], size=11, anchor="end")
    for r in vrefs:
        px = xs(r["value"])
        svg.line(px, y, px, y + h, stroke=INK2, width=1.5, dash="6 4")
        svg.text(px - 5, y + 12, r["label"], size=11, anchor="end")
    for s in series:
        path = " ".join(f"{'M' if i == 0 else 'L'}{xs(px):.1f},{ys(py):.1f}" for i, (px, py) in enumerate(s["points"]))
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        svg.add(f'<path d="{path}" fill="none" stroke="{s["color"]}" stroke-width="2" stroke-linejoin="round" '
                f'stroke-linecap="round"{dash}/>')
        for px, py in s["points"][:-1]:
            svg.add(f'<circle cx="{xs(px):.1f}" cy="{ys(py):.1f}" r="2.5" fill="{s["color"]}"/>')
        ex, ey = s["points"][-1]
        svg.add(f'<circle cx="{xs(ex):.1f}" cy="{ys(ey):.1f}" r="4.5" fill="{s["color"]}" stroke="{SURFACE}" '
                f'stroke-width="2"/>')
        if point_labels:
            for px, py in s["points"]:
                svg.text(xs(px), ys(py) - 10, point_labels(py), size=11, fill=INK, anchor="middle",
                         extra='font-variant-numeric="tabular-nums"')


def scatter_panel(svg: Svg, x: float, y: float, w: float, h: float, points: list[dict], xlabel: str,
                  ylabel: str, title: str | None = None, ylog: bool = False, xlog: bool = False,
                  refs: list[dict] | None = None, vrefs: list[dict] | None = None, xfmt=fmt, yfmt=fmt,
                  paths: list[dict] | None = None) -> None:
    """points: [{"x", "y", "label", "color", "hollow"}]. A point with a label is named; a label moves to another
    side of its point when it would overlap one already placed. vrefs are vertical reference lines."""
    refs, vrefs = refs or [], vrefs or []
    xv = [p["x"] for p in points] + [r["value"] for r in vrefs]
    yv = [p["y"] for p in points] + [r["value"] for r in refs]
    x_lo, x_hi = padded(min(xv), max(xv), xlog, 0.12)
    y_lo, y_hi = padded(min(yv), max(yv), ylog, 0.12)
    xs, ys = Scale(x_lo, x_hi, x, x + w, log=xlog), Scale(y_lo, y_hi, y + h, y, log=ylog)
    frame(svg, x, y, w, h, xs, ys, xlabel, ylabel, title, xfmt, yfmt)
    for ln in paths or []:   # thin lines that join the points of one family: {"color", "points": [(x, y), ...]}
        d = " ".join(f"{'M' if i == 0 else 'L'}{xs(px):.1f},{ys(py):.1f}" for i, (px, py) in enumerate(ln["points"]))
        svg.add(f'<path d="{d}" fill="none" stroke="{ln["color"]}" stroke-width="2" stroke-linejoin="round" opacity="0.55"/>')
    for r in refs:
        py = ys(r["value"])
        svg.line(x, py, x + w, py, stroke=INK2, width=1.5, dash="6 4")
        svg.text(x + w - 4, py - 6, r["label"], size=11, anchor="end")
    for r in vrefs:
        px = xs(r["value"])
        svg.line(px, y, px, y + h, stroke=INK2, width=1.5, dash="6 4")
        svg.text(px + 5, y + 12, r["label"], size=11)
    placed: list[tuple[float, float, float, float]] = []

    def free(box) -> bool:
        return (box[0] >= x and box[2] <= min(x + w + 40, svg.w - 4) and box[1] >= y - 4 and box[3] <= y + h
                and not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed))

    def cover(box) -> float:
        return sum(max(0.0, min(box[2], b[2]) - max(box[0], b[0])) * max(0.0, min(box[3], b[3]) - max(box[1], b[1]))
                   for b in placed)

    def least_bad(options):
        """When every spot is taken: the spot that covers least of what is already there. The left margin
        is allowed (down to the axis numbers), the plot's top and bottom are not crossed."""
        ok = [o for o in options if o[3][0] >= x - 44 and o[3][2] <= svg.w - 4 and o[3][1] >= y - 4 and o[3][3] <= y + h]
        return min(ok or options, key=lambda o: cover(o[3]))

    rings = [(xs(p["x"]), ys(p["y"])) for p in points if p.get("hollow")]
    for p in points:  # reserve every marker before placing labels
        px, py = xs(p["x"]), ys(p["y"])
        half = 9 if p.get("hollow") else 7
        placed.append((px - half, py - half, px + half, py + half))
    for p in points:
        px, py = xs(p["x"]), ys(p["y"])
        if p.get("hollow"):
            svg.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="none" stroke="{p.get("color", INK2)}" '
                    f'stroke-width="1.5"/>')
        else:
            svg.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{p.get("color", SERIES[0])}" stroke="{SURFACE}" '
                    f'stroke-width="2"/>')
        if not p["label"]:
            continue
        tw = text_width(p["label"], 11)
        d = 13 if any(abs(rx - px) < 7 and abs(ry - py) < 7 for rx, ry in rings) else 9   # clear a ring drawn round it
        options = [(px + d, py + 4, "start", (px + d, py - 8, px + d + tw, py + 6)),
                   (px - d, py + 4, "end", (px - d - tw, py - 8, px - d, py + 6)),
                   (px, py - 10, "middle", (px - tw / 2, py - 22, px + tw / 2, py - 8)),
                   (px, py + 19, "middle", (px - tw / 2, py + 8, px + tw / 2, py + 22)),
                   (px + 7, py - 9, "start", (px + 7, py - 21, px + 7 + tw, py - 7)),
                   (px + 7, py + 18, "start", (px + 7, py + 7, px + 7 + tw, py + 21)),
                   (px - 7, py - 9, "end", (px - 7 - tw, py - 21, px - 7, py - 7)),
                   (px - 7, py + 18, "end", (px - 7 - tw, py + 7, px - 7, py + 21))]
        tx, ty, anchor, box = next((o for o in options if free(o[3])), None) or least_bad(options)
        placed.append(box)
        svg.text(tx, ty, p["label"], size=11, fill=INK, anchor=anchor)
