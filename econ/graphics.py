"""2D explainer graphics drawn with Pillow: title card, data charts, big numbers, timelines and comparisons.

Every graphic is drawn for any size (1920x1080 for the full video, 1080x1350 for the Shorts' middle area) and
animates in over about two seconds; after that it holds still, so frames are cached.
Charts are drawn from the FRED rows saved in research.json, never from numbers the model typed.
"""
import functools
import math
import os

from PIL import Image, ImageDraw, ImageFont

import catalog

BG = (244, 241, 234)
PANEL = (255, 255, 255)
INK = (24, 32, 48)
MUTED = (110, 116, 128)
GRID = (222, 218, 210)
TEAL = (26, 120, 135)
RED = (190, 40, 50)
GOLD = (222, 165, 40)

FONT_DIRS = ["/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/inter"]
FALLBACK = {"Bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "Regular": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"}


@functools.lru_cache(maxsize=None)
def font(size, weight="Bold"):
    for d in FONT_DIRS:
        for name in (f"Inter-{weight}.otf", f"Inter-{weight}.ttf"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return ImageFont.truetype(p, int(size))
    return ImageFont.truetype(FALLBACK["Bold" if weight in ("Bold", "Black", "ExtraBold", "SemiBold") else "Regular"],
                              int(size))


def ease(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def pop(t):
    """0 -> overshoot -> 1."""
    t = max(0.0, min(1.0, t))
    return 1 + 2.2 * (t - 1) ** 3 + 1.2 * (t - 1) ** 2 if t < 1 else 1.0


def text_w(d, s, f):
    b = d.textbbox((0, 0), s, font=f)
    return b[2] - b[0]


def wrap(d, s, f, width):
    words, lines, cur = s.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if text_w(d, t, f) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def fit_font(d, s, width, size, weight="Bold", min_size=20, max_lines=2):
    while size > min_size:
        f = font(size, weight)
        if len(wrap(d, s, f, width)) <= max_lines:
            return f
        size = int(size * 0.92)
    return font(min_size, weight)


def base(size):
    im = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(im)
    W, H = size
    # a soft accent band at the top
    d.rectangle([0, 0, W, int(H * 0.012)], fill=TEAL)
    return im, d


def source_line(d, size, text, alpha=1.0):
    W, H = size
    s = int(min(W, H) * 0.024)
    col = tuple(int(BG[i] + (MUTED[i] - BG[i]) * alpha) for i in range(3))
    d.text((int(W * 0.05), int(H - H * 0.055 - s)), f"Source: {text}", font=font(s, "Medium"), fill=col)


def heading(d, size, text, t, y=None):
    W, H = size
    a = ease(t * 2.5)
    s = int(min(W, H) * (0.06 if W > H else 0.068))
    f = fit_font(d, text, W * 0.88, s, max_lines=2)
    lines = wrap(d, text, f, W * 0.88)
    y = int(H * 0.08) if y is None else y
    col = tuple(int(BG[i] + (INK[i] - BG[i]) * a) for i in range(3))
    for k, ln in enumerate(lines):
        d.text((int(W * 0.05), y + int((1 - a) * 20) + k * int(f.size * 1.18)), ln, font=f, fill=col)
    return y + len(lines) * int(f.size * 1.18)


# ------------------------------------------------------------------ the graphics
def title_card(size, t, v):
    im, d = base(size)
    W, H = size
    a = ease(t * 1.6)
    s = int(min(W, H) * 0.028)
    d.text((int(W * 0.07), int(H * 0.3)), "THEN & NOW ECONOMICS", font=font(s, "Bold"), fill=TEAL)
    f = fit_font(d, v["text"], W * 0.86, int(min(W, H) * 0.1), weight="Black", max_lines=3)
    lines = wrap(d, v["text"], f, W * 0.86)
    y = int(H * 0.3) + int(s * 2.2)
    for k, ln in enumerate(lines):
        d.text((int(W * 0.07), y + int((1 - a) * 40)), ln, font=f, fill=INK)
        y += int(f.size * 1.15)
    d.rectangle([int(W * 0.07), y + 20, int(W * 0.07 + W * 0.25 * ease(t * 1.2 - 0.3)), y + 28], fill=RED)
    return im


def nice_ticks(lo, hi, n=5):
    span = hi - lo or abs(hi) or 1
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    a = math.floor(lo / step) * step
    out = []
    while a <= hi + step * 0.01:
        out.append(round(a, 10))
        a += step
    return out


def short_fmt(v, units):
    u = units.lower()
    if "percent" in u:
        return f"{v:g}%"
    pre = "$" if u.startswith("dollars") or "of dollars" in u else ""
    if abs(v) >= 1e6:
        return f"{pre}{v / 1e6:g}M"
    if abs(v) >= 1e3:
        return f"{pre}{v / 1e3:g}k"
    return f"{pre}{v:g}"


def chart(size, t, v, series):
    s = series[v["series"]]
    im, d = base(size)
    W, H = size
    vertical = H > W
    top = heading(d, size, v.get("title") or s["name"], t)
    sub = font(int(min(W, H) * 0.026), "Medium")
    d.text((int(W * 0.05), top + 4), f"{s['name']} ({s['units']})"[:90], font=sub, fill=MUTED)
    rows = [(dt, val) for dt, val in s["rows"] if v["from"] <= int(dt[:4]) <= v["to"]]
    if len(rows) > 500:
        k = len(rows) / 500
        rows = [rows[int(i * k)] for i in range(500)] + [rows[-1]]
    x0, x1 = int(W * (0.12 if not vertical else 0.16)), int(W * 0.94)
    y0, y1 = top + int(H * (0.1 if not vertical else 0.08)), int(H * (0.86 if not vertical else 0.84))
    vals = [r[1] for r in rows]
    lo, hi = min(vals), max(vals)
    if lo > 0 and lo < (hi - lo) * 0.6:
        lo = 0.0
    ticks = nice_ticks(lo, hi)
    lo, hi = min(ticks[0], lo), max(ticks[-1], hi)
    span = (hi - lo) or 1
    t0 = int(rows[0][0][:4]) + (int(rows[0][0][5:7]) - 1) / 12
    t1 = int(rows[-1][0][:4]) + (int(rows[-1][0][5:7]) - 1) / 12
    tspan = (t1 - t0) or 1

    def X(dt):
        yr = int(dt[:4]) + (int(dt[5:7]) - 1) / 12 if isinstance(dt, str) else dt
        return x0 + (yr - t0) / tspan * (x1 - x0)

    def Y(val):
        return y1 - (val - lo) / span * (y1 - y0)

    lab = font(int(min(W, H) * 0.024), "Medium")
    for tk in ticks:
        y = Y(tk)
        d.line([x0, y, x1, y], fill=GRID, width=2)
        tw = text_w(d, short_fmt(tk, s["units"]), lab)
        d.text((x0 - tw - 12, y - lab.size * 0.6), short_fmt(tk, s["units"]), font=lab, fill=MUTED)
    if lo < 0 < hi:
        d.line([x0, Y(0), x1, Y(0)], fill=MUTED, width=2)
    # year labels
    yr0, yr1 = int(t0), int(t1)
    step = max(1, round((yr1 - yr0) / (5 if vertical else 8)))
    step = min((m for m in (1, 2, 5, 10, 20, 25, 50) if m >= step), default=step)
    for yr in range(math.ceil(yr0 / step) * step, yr1 + 1, step):
        x = X(float(yr))
        tw = text_w(d, str(yr), lab)
        d.text((x - tw / 2, y1 + 12), str(yr), font=lab, fill=MUTED)
    # highlighted years (shaded bands)
    for yr in v.get("highlight", []):
        a = ease(t * 2 - 1.2)
        if a <= 0:
            continue
        xa, xb = X(float(yr)), X(float(yr) + 1)
        band = Image.new("RGBA", size, (0, 0, 0, 0))
        ImageDraw.Draw(band).rectangle([xa, y0, max(xb, xa + 6), y1], fill=GOLD + (int(70 * a),))
        im.paste(band, (0, 0), band)
        d = ImageDraw.Draw(im)
        d.text((xa + 6, y0 - lab.size * 1.3), str(yr), font=font(lab.size, "Bold"), fill=GOLD)
    # the line, drawn in over 1.6 s
    prog = ease(t / 1.6)
    n = max(2, int(len(rows) * prog))
    pts = [(X(dt), Y(val)) for dt, val in rows[:n]]
    lw = max(4, int(min(W, H) * 0.006))
    d.line(pts, fill=TEAL, width=lw, joint="curve")
    ex, ey = pts[-1]
    r = lw * 1.6
    d.ellipse([ex - r, ey - r, ex + r, ey + r], fill=RED)
    if prog >= 0.999:
        last = catalog.fmt(rows[-1][1], s["units"])
        lf = font(int(min(W, H) * 0.03), "Bold")
        tw = text_w(d, last, lf)
        tx = max(x0, min(ex - tw / 2, x1 - tw))
        ty = ey - lf.size * 2.2 if ey - lf.size * 2.2 > y0 else ey + lf.size * 0.9
        d.rounded_rectangle([tx - 10, ty - 6, tx + tw + 10, ty + lf.size * 1.25], radius=10, fill=PANEL,
                            outline=RED, width=3)
        d.text((tx, ty), last, font=lf, fill=RED)
    source_line(d, size, f"FRED, {s['agency']} ({s['id']})")
    return im


def stat(size, t, v, src):
    im, d = base(size)
    W, H = size
    k = pop(t / 0.7)
    big = fit_font(d, v["value"], W * 0.86, int(min(W, H) * 0.3), weight="Black", max_lines=1)
    f = font(max(10, int(big.size * k)), "Black")
    tw = text_w(d, v["value"], f)
    cy = int(H * 0.42)
    d.text(((W - tw) / 2, cy - f.size * 0.6), v["value"], font=f, fill=RED)
    lf = fit_font(d, v.get("label", ""), W * 0.8, int(min(W, H) * 0.06), weight="SemiBold", max_lines=2)
    a = ease(t * 2 - 0.5)
    col = tuple(int(BG[i] + (INK[i] - BG[i]) * a) for i in range(3))
    y = cy + big.size * 0.55
    for ln in wrap(d, v.get("label", ""), lf, W * 0.8):
        d.text(((W - text_w(d, ln, lf)) / 2, y), ln, font=lf, fill=col)
        y += lf.size * 1.2
    source_line(d, size, src)
    return im


def timeline(size, t, v, src):
    im, d = base(size)
    W, H = size
    ev = v["events"]
    n = len(ev)
    yf, lf = font(int(min(W, H) * 0.06), "Black"), font(int(min(W, H) * 0.034), "SemiBold")
    if W > H:
        y = int(H * 0.5)
        xa, xb = int(W * 0.08), int(W * 0.92)
        d.line([xa, y, xa + (xb - xa) * ease(t / 0.8), y], fill=INK, width=6)
        for i, e in enumerate(ev):
            a = ease((t - 0.4 - i * 0.45) / 0.5)
            if a <= 0:
                continue
            x = xa + (xb - xa) * (i + 0.5) / n
            r = 16 * a
            d.ellipse([x - r, y - r, x + r, y + r], fill=RED if i == n - 1 else TEAL)
            yt = e["year"]
            d.text((x - text_w(d, yt, yf) / 2, y - yf.size * 1.9 + (1 - a) * 20), yt, font=yf, fill=INK)
            yy = y + 34
            for ln in wrap(d, e["label"], lf, (xb - xa) / n * 0.9)[:3]:
                d.text((x - text_w(d, ln, lf) / 2, yy), ln, font=lf, fill=INK)
                yy += lf.size * 1.2
    else:
        x = int(W * 0.14)
        ya, yb = int(H * 0.1), int(H * 0.88)
        d.line([x, ya, x, ya + (yb - ya) * ease(t / 0.8)], fill=INK, width=6)
        for i, e in enumerate(ev):
            a = ease((t - 0.4 - i * 0.45) / 0.5)
            if a <= 0:
                continue
            y = ya + (yb - ya) * (i + 0.5) / n
            r = 16 * a
            d.ellipse([x - r, y - r, x + r, y + r], fill=RED if i == n - 1 else TEAL)
            d.text((x + 40 + (1 - a) * 20, y - yf.size * 0.9), e["year"], font=yf, fill=INK)
            yy = y + yf.size * 0.35
            for ln in wrap(d, e["label"], lf, W * 0.7)[:2]:
                d.text((x + 40, yy), ln, font=lf, fill=INK)
                yy += lf.size * 1.15
    source_line(d, size, src)
    return im


def compare(size, t, v, src):
    im, d = base(size)
    W, H = size
    top = heading(d, size, v.get("title") or "", t) if v.get("title") else int(H * 0.1)
    vertical = H > W
    boxes = []
    if not vertical:
        bw, bh = int(W * 0.38), int(H * 0.5)
        y = top + int((H - top - bh) * 0.45)
        boxes = [(int(W * 0.07), y), (int(W * 0.55), y)]
    else:
        bw, bh = int(W * 0.86), int((H - top) * 0.36)
        boxes = [(int(W * 0.07), top + int(H * 0.04)), (int(W * 0.07), top + int(H * 0.08) + bh)]
    for i, (side, (bx, by)) in enumerate(zip(("left", "right"), boxes)):
        a = ease((t - 0.2 - i * 0.5) / 0.6)
        if a <= 0:
            continue
        col = TEAL if i == 0 else RED
        oy = int((1 - a) * 40)
        d.rounded_rectangle([bx, by + oy, bx + bw, by + bh + oy], radius=28, fill=PANEL, outline=col, width=6)
        lf = fit_font(d, v[side]["label"], bw * 0.85, int(min(W, H) * 0.055), max_lines=1)
        d.text((bx + (bw - text_w(d, v[side]["label"], lf)) / 2, by + oy + bh * 0.14), v[side]["label"], font=lf,
               fill=MUTED)
        vf = fit_font(d, v[side]["value"], bw * 0.85, int(min(W, H) * 0.15), weight="Black", max_lines=1)
        d.text((bx + (bw - text_w(d, v[side]["value"], vf)) / 2, by + oy + bh * 0.42), v[side]["value"], font=vf,
               fill=col)
    if not vertical and t > 0.6:
        vs = font(int(min(W, H) * 0.06), "Black")
        d.text(((W - text_w(d, "vs", vs)) / 2, boxes[0][1] + bh * 0.42), "vs", font=vs, fill=INK)
    source_line(d, size, src)
    return im


class Painter:
    """Draws graphic frames, caching each graphic once its animation has finished."""

    def __init__(self, research):
        self.series = {s["id"]: s for s in research.get("series", [])}
        self.sources = {s["id"]: s for s in research.get("sources", [])}
        self.cache = {}

    def src_text(self, sid):
        s = self.sources.get(sid)
        if not s:
            return ""
        return f"{s['publisher']}" + (f", {s['date'][:4]}" if s.get("date") and s["kind"] == "news" else "")

    def draw(self, v, t, size):
        key = (id(v), size)
        if t >= 2.6 and key in self.cache:
            return self.cache[key]
        typ = v["type"]
        if typ == "title":
            im = title_card(size, t, v)
        elif typ == "chart":
            im = chart(size, t, v, self.series)
        elif typ == "stat":
            im = stat(size, t, v, self.src_text(v.get("source")))
        elif typ == "timeline":
            im = timeline(size, t, v, self.src_text(v.get("source")))
        elif typ == "compare":
            im = compare(size, t, v, self.src_text(v.get("source")))
        else:
            im = Image.new("RGB", size, BG)
        if t >= 2.6:
            self.cache[key] = im
        return im
