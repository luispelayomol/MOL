"""MÖL Wrapped 2026 – animated vertical video (1080x1920, 30 fps).

Takes the five static slides and adds Spotify-Wrapped-style motion:
envelope opening intro, element build-ins, bold colour-block transitions,
glints, shine sweeps and pulse rings. The slide artwork itself is untouched.

Usage: python3 render.py <slides_dir> <out.mp4>
slides_dir must contain 1.jpg … 5.jpg in story order.
"""
import math
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H, FPS = 1080, 1920, 30
LIME = (215, 242, 92)
LILAC = (185, 166, 245)
PURPLE = (91, 63, 214)
INK = (14, 10, 34)

SLIDES_DIR = None


# ---------------------------------------------------------------- easing
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, start, dur):
    return clamp((t - start) / dur)


def ease_out_cubic(p):
    return 1 - (1 - p) ** 3


def ease_in_out(p):
    return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def ease_in_cubic(p):
    return p ** 3


def ease_out_back(p, s=1.9):
    p -= 1
    return 1 + (s + 1) * p ** 3 + s * p ** 2


def ease_out_expo(p):
    return 1 if p >= 1 else 1 - 2 ** (-10 * p)


def lerp(a, b, p):
    return a + (b - a) * p


# ---------------------------------------------------------------- helpers
def to_np(im):
    return np.asarray(im, dtype=np.float32)


def to_im(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def star_poly(cx, cy, r, inner=0.18, rot=0.0):
    pts = []
    for i in range(8):
        a = rot + i * math.pi / 4 - math.pi / 2
        rr = r if i % 2 == 0 else r * inner
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return pts


def add_glow_star(frame, cx, cy, r, color, alpha):
    """Additive 4-point sparkle with soft glow (frame: float np array)."""
    if alpha <= 0.01 or r < 1:
        return frame
    pad = int(r * 1.6) + 8
    x0, y0 = int(cx - pad), int(cy - pad)
    size = 2 * pad
    lay = Image.new("L", (size * 2, size * 2), 0)
    d = ImageDraw.Draw(lay)
    d.polygon([((x - x0) * 2, (y - y0) * 2) for x, y in star_poly(cx, cy, r)], fill=255)
    lay = lay.resize((size, size), Image.LANCZOS)
    glow = lay.filter(ImageFilter.GaussianBlur(r * 0.35))
    m = (np.maximum(to_np(lay), to_np(glow) * 1.4) / 255.0) * alpha
    xs, ys = max(0, x0), max(0, y0)
    xe, ye = min(W, x0 + size), min(H, y0 + size)
    if xe <= xs or ye <= ys:
        return frame
    mm = m[ys - y0:ye - y0, xs - x0:xe - x0, None]
    region = frame[ys:ye, xs:xe]
    frame[ys:ye, xs:xe] = region + (np.array(color, np.float32) - region * 0.3) * mm
    return frame


def zoom_frame(img, s, cx=W / 2, cy=H / 2, dx=0, dy=0):
    """Scale an RGB PIL image about (cx, cy), keep canvas size."""
    if abs(s - 1) < 1e-4 and dx == 0 and dy == 0:
        return img
    a = 1 / s
    return img.transform(
        (W, H), Image.AFFINE,
        (a, 0, cx - a * cx - dx * a, 0, a, cy - a * cy - dy * a),
        resample=Image.BILINEAR, fillcolor=INK)


def feather_rect(size, box, blur):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rectangle(box, fill=255)
    return m.filter(ImageFilter.GaussianBlur(blur)) if blur else m


# ---------------------------------------------------------------- slides
def load_base(path):
    src = Image.open(path).convert("RGB")
    sw, sh = src.size
    s = W / sw
    ih = round(sh * s)
    oy = (H - ih) // 2
    # extended background: cover-scaled, blurred, slightly darkened
    cs = H / sh
    cov = src.resize((round(sw * cs), H), Image.LANCZOS)
    cx = (cov.width - W) // 2
    bg = cov.crop((cx, 0, cx + W, H)).filter(ImageFilter.GaussianBlur(45))
    bg = to_im(to_np(bg) * 0.8)
    sharp = src.resize((W, ih), Image.LANCZOS)
    mask = Image.new("L", (W, ih), 255)
    md = ImageDraw.Draw(mask)
    fade = 70
    for i in range(fade):
        v = int(255 * (i / fade) ** 1.5)
        md.line([(0, i), (W, i)], fill=v)
        md.line([(0, ih - 1 - i), (W, ih - 1 - i)], fill=v)
    bg.paste(sharp, (0, oy), mask)
    return bg, s, oy


class Layer:
    def __init__(self, box, kind, start, dur=0.6, **kw):
        self.box, self.kind, self.start, self.dur, self.kw = box, kind, start, dur, kw


class Slide:
    def __init__(self, idx, layers, duration, fx=None):
        self.base, self.s, self.oy = load_base(f"{SLIDES_DIR}/{idx}.jpg")
        self.duration = duration
        self.fx = fx
        blurred = self.base.filter(ImageFilter.GaussianBlur(30))
        bl = to_np(blurred)
        plate = to_np(self.base)
        self.layers = []
        for L in layers:
            x0, y0, x1, y1 = self.map_box(L.box)
            pad = 26
            px0, py0, px1, py1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
            crop = self.base.crop((px0, py0, px1, py1))
            m = feather_rect(crop.size, (pad, pad, crop.width - pad, crop.height - pad), 10)
            rgba = crop.convert("RGBA")
            rgba.putalpha(m)
            L.img = rgba
            L.pos = (px0, py0)
            L.center = ((px0 + px1) / 2, (py0 + py1) / 2)
            hmask = Image.new("L", (W, H), 0)
            ImageDraw.Draw(hmask).rounded_rectangle((x0 - 10, y0 - 10, x1 + 10, y1 + 10), radius=60, fill=255)
            hmask = hmask.filter(ImageFilter.GaussianBlur(28))
            hm = to_np(hmask.crop((px0, py0, px1, py1)))[..., None] / 255.0
            dim = L.kw.get("dim", 0.6)
            reg = plate[py0:py1, px0:px1]
            plate[py0:py1, px0:px1] = reg * (1 - hm) + bl[py0:py1, px0:px1] * dim * hm
            self.layers.append(L)
        self.plate = to_im(plate)
        self.build_end = max((L.start + L.dur for L in self.layers), default=0) + 0.15

    def map_box(self, b):
        x0, y0, x1, y1 = b
        return (round(x0 * self.s), round(y0 * self.s + self.oy),
                round(x1 * self.s), round(y1 * self.s + self.oy))

    def map_pt(self, x, y):
        return x * self.s, y * self.s + self.oy

    def render(self, t, zoom=True):
        shake = 0.0
        frame = self.plate.copy()
        for L in self.layers:
            p = prog(t, L.start, L.dur)
            if p <= 0:
                continue
            sc, dx, dy, a, sx = 1.0, 0.0, 0.0, 1.0, 1.0
            k = L.kind
            if k == "up":
                e = ease_out_cubic(p)
                dy = (1 - e) * L.kw.get("dist", 90)
                a = clamp(p * 2.2)
            elif k == "down":
                e = ease_out_cubic(p)
                dy = -(1 - e) * 60
                a = clamp(p * 2)
            elif k == "pop":
                sc = max(0.01, lerp(0.35, 1.0, ease_out_back(p, 2.2)))
                a = clamp(p * 3)
            elif k == "slam":
                sc = lerp(L.kw.get("from", 1.9), 1.0, ease_out_expo(p))
                a = clamp(p * 3.5)
                land = L.start + L.dur * 0.45
                if t > land:
                    st = t - land
                    shake = max(shake, 18 * math.exp(-st * 11) * math.sin(st * 70))
            elif k == "flip":
                sx = max(0.02, ease_out_back(p, 1.4))
                sc = lerp(0.8, 1.0, ease_out_cubic(p))
                dy = (1 - ease_out_cubic(p)) * 120
                a = clamp(p * 3)
            img = L.img
            if a < 1:
                al = img.getchannel("A").point(lambda v, a=a: int(v * a))
                img = img.copy()
                img.putalpha(al)
            if abs(sc - 1) > 1e-3 or abs(sx - 1) > 1e-3:
                nw = max(1, round(img.width * sc * sx))
                nh = max(1, round(img.height * sc))
                img = img.resize((nw, nh), Image.BILINEAR)
            cx, cy = L.center
            x = round(cx - img.width / 2 + dx)
            y = round(cy - img.height / 2 + dy)
            frame.paste(img, (x, y), img)
        # settle onto the untouched artwork once everything has landed
        fp = prog(t, self.build_end, 0.35)
        if fp > 0:
            frame = Image.blend(frame, self.base, fp)
        arr = to_np(frame)
        if self.fx:
            arr = self.fx(self, arr, t)
        frame = to_im(arr)
        if zoom:
            s = 1.0 + 0.035 * clamp(t / self.duration)
            frame = zoom_frame(frame, s, dy=shake * 0.4, dx=shake)
        elif shake:
            frame = zoom_frame(frame, 1.0, dx=shake, dy=shake * 0.4)
        return frame


# ---------------------------------------------------------------- per-slide fx
def fx_s1(sl, arr, t):
    x, y = sl.map_pt(722, 423)
    tw = 0.5 + 0.5 * math.sin(t * 5.5)
    a = clamp((t - 1.0) * 3) * (0.35 + 0.65 * tw)
    return add_glow_star(arr, x, y, 34 + 12 * tw, LIME, a)


def fx_s3(sl, arr, t):
    # camera flash right as the camera lands
    p = prog(t, 0.78, 0.45)
    if 0 < p < 1:
        a = (1 - p) ** 2 * 0.85
        arr = arr + (255 - arr) * a
    return arr


def fx_s4(sl, arr, t):
    for i, (px, py, r) in enumerate([(567, 360, 38), (225, 621, 34), (567, 1017, 40),
                                     (762, 160, 16), (147, 330, 14), (780, 550, 14)]):
        x, y = sl.map_pt(px, py)
        tw = 0.5 + 0.5 * math.sin(t * 4.2 + i * 1.7)
        a = clamp((t - 1.3) * 2) * tw * 0.75
        arr = add_glow_star(arr, x, y, r * (0.8 + 0.4 * tw), (225, 235, 255), a)
    # holographic shine sweeping across the card
    for start in (1.35, 3.0):
        p = prog(t, start, 0.9)
        if 0 < p < 1:
            pos = lerp(-500, 1700, ease_in_out(p))
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            band = np.exp(-(((xx + yy * 0.55) - pos) / 70.0) ** 2) * 0.55
            arr = arr + (255 - arr) * (band * sl.card_mask)[..., None]
    return arr


def fx_s5(sl, arr, t):
    cx, cy = sl.map_pt(432, 975)
    yy, xx = np.ogrid[0:H, 0:W]
    d = np.sqrt(((xx - cx) / 1.0) ** 2 + ((yy - cy) / 0.32) ** 2).astype(np.float32)
    ring = np.zeros((H, W), np.float32)
    k = clamp((t - 1.2) * 2)
    for j in range(3):
        ph = ((t * 0.55 + j / 3) % 1.0)
        r = 60 + ph * 560
        ring += np.exp(-((d - r) / 9.0) ** 2) * (1 - ph) * 0.55 * k
    col = np.array([120, 220, 255], np.float32)
    arr = arr + (col - arr * 0.4) * ring[..., None] * 0.6
    # ambient sparkles
    for i, (px, py, r) in enumerate([(90, 165, 16), (770, 160, 20), (735, 505, 14), (115, 620, 12), (790, 870, 12)]):
        x, y = sl.map_pt(px, py)
        tw = 0.5 + 0.5 * math.sin(t * 3.8 + i * 2.1)
        arr = add_glow_star(arr, x, y, r * (0.8 + 0.5 * tw), (210, 225, 255), k * tw * 0.7)
    return arr


def make_card_mask(sl):
    x0, y0, x1, y1 = sl.map_box((180, 320, 688, 1030))
    rr = Image.new("L", (W, H), 0)
    ImageDraw.Draw(rr).rounded_rectangle((x0, y0, x1, y1), radius=40, fill=255)
    lum = sl.base.convert("L").point(lambda v: 255 if v > 55 else 0)
    m = Image.composite(lum, Image.new("L", (W, H), 0), rr)
    m = m.filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.MinFilter(15))
    m = m.filter(ImageFilter.GaussianBlur(3))
    return to_np(m) / 255.0


# ---------------------------------------------------------------- timeline
LOGO = (300, 75, 565, 150)
HANDLE = (300, 1040, 565, 1105)

INTRO = 3.3
SEG = []  # (slide_index, global_start, duration)


def build_slides():
    s1 = Slide(1, [
        Layer(LOGO, "down", 0.05, 0.5),
        Layer((60, 185, 810, 510), "slam", 0.15, 0.7, **{"from": 2.2}),
        Layer((215, 565, 645, 1012), "pop", 0.75, 0.7),
        Layer(HANDLE, "up", 1.0, 0.5, dist=40),
    ], 3.0, fx_s1)
    s2 = Slide(2, [
        Layer(LOGO, "down", 0.15, 0.5),
        Layer((190, 205, 675, 282), "up", 0.3, 0.55),
        Layer((40, 292, 824, 486), "slam", 0.55, 0.65, **{"from": 2.4}),
        Layer((185, 500, 680, 606), "up", 1.05, 0.55),
        Layer((118, 640, 760, 1015), "up", 1.3, 0.7, dist=160),
        Layer(HANDLE, "up", 1.5, 0.5, dist=40),
    ], 3.8)
    s3 = Slide(3, [
        Layer(LOGO, "down", 0.15, 0.5),
        Layer((60, 188, 805, 392), "slam", 0.3, 0.7, **{"from": 2.0}),
        Layer((135, 398, 765, 838), "pop", 0.65, 0.65),
        Layer((300, 852, 565, 934), "up", 1.15, 0.5),
        Layer((180, 935, 685, 1018), "up", 1.3, 0.5),
        Layer(HANDLE, "up", 1.45, 0.5, dist=40),
    ], 3.9, fx_s3)
    s4 = Slide(4, [
        Layer((195, 110, 670, 182), "up", 0.2, 0.55),
        Layer((160, 188, 705, 278), "up", 0.35, 0.55),
        Layer((168, 305, 700, 1050), "flip", 0.55, 0.8, dim=0.3),
        Layer((300, 1060, 565, 1112), "up", 1.2, 0.5, dist=40),
    ], 4.3, fx_s4)
    s4.card_mask = make_card_mask(s4)
    s5 = Slide(5, [
        Layer(LOGO, "down", 0.15, 0.5),
        Layer((110, 190, 755, 315), "slam", 0.3, 0.7, **{"from": 2.1}),
        Layer((150, 322, 715, 412), "up", 0.75, 0.55),
        Layer((205, 455, 660, 1000), "pop", 0.95, 0.75, dim=0.4),
        Layer((300, 1060, 565, 1112), "up", 1.35, 0.5, dist=40),
    ], 4.8, fx_s5)
    return [s1, s2, s3, s4, s5]


TRANS = 0.8  # transition length; slides swap at its midpoint

STATE = {}


def init_worker(slides_dir):
    global SLIDES_DIR
    SLIDES_DIR = slides_dir
    slides = build_slides()
    STATE["slides"] = slides
    # global schedule: slide k starts at start[k]; transitions centered on boundaries
    starts = [INTRO]
    for sl in slides[:-1]:
        starts.append(starts[-1] + sl.duration)
    STATE["starts"] = starts
    STATE["total"] = starts[-1] + slides[-1].duration
    s1 = slides[0]
    ih = H - 2 * s1.oy
    STATE["card"] = s1.plate.crop((0, s1.oy, W, s1.oy + ih))
    dark = to_im(to_np(s1.plate.resize((9, 16), Image.BOX).resize((W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(40))) * 0.6)
    STATE["intro_bg"] = dark


def total_frames(slides_dir):
    init_worker(slides_dir)
    return int(round(STATE["total"] * FPS))


# ---------------------------------------------------------------- intro (envelope)
EX0, EX1, EY0, EY1 = 130, 950, 1160, 1660  # envelope rect
FLAP_H = 330


def draw_env_layers(t, oy, rot):
    """Returns (back_rgba, front_rgba) full-frame layers, 2x supersampled."""
    SS = 2
    rx0, ry0, rx1, ry1 = 40, 650, 1040, 1800
    rw, rh = (rx1 - rx0) * SS, (ry1 - ry0) * SS

    def P(x, y):
        return ((x - rx0) * SS, (y + oy - ry0) * SS)

    back = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    front = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    db, df = ImageDraw.Draw(back), ImageDraw.Draw(front)
    # back panel
    db.rectangle([P(EX0, EY0), P(EX1, EY1)], fill=(120, 96, 222, 255))
    # flap
    fp = ease_in_out(prog(t, 1.1, 0.5))
    c = math.cos(fp * math.pi)
    apex = (540, EY0 + FLAP_H * c)
    if c >= 0:
        flap_col = tuple(int(v) for v in np.array(LILAC) * (0.92 + 0.08 * c)) + (255,)
        tgt = df
    else:
        flap_col = (150, 128, 236, 255)
        tgt = db
    # pocket (front)
    df.polygon([P(EX0, EY0), P(540, EY0 + 300), P(EX1, EY0), P(EX1, EY1), P(EX0, EY1)],
               fill=LILAC + (255,))
    df.polygon([P(EX0, EY1), P(540, EY0 + 250), P(EX1, EY1)], fill=(198, 182, 250, 255))
    tgt.polygon([P(EX0, EY0), P(*apex), P(EX1, EY0)], fill=flap_col)
    # seal sparkle on closed flap
    if c > 0.2:
        sa = int(255 * clamp((c - 0.2) / 0.8))
        pts = [P(x, y) for x, y in star_poly(apex[0], apex[1] - 8, 46 + 6 * math.sin(t * 9))]
        df.polygon(pts, fill=LIME + (sa,))
    back = back.resize((rw // SS, rh // SS), Image.LANCZOS)
    front = front.resize((rw // SS, rh // SS), Image.LANCZOS)
    if rot:
        back = back.rotate(rot, Image.BICUBIC, center=(540 - rx0, 1400 - ry0))
        front = front.rotate(rot, Image.BICUBIC, center=(540 - rx0, 1400 - ry0))
    return back, front, (rx0, ry0)


def rounded_card(img, w, h, radius):
    c = img.resize((max(1, int(w)), max(1, int(h))), Image.BILINEAR).convert("RGBA")
    m = Image.new("L", c.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, c.width - 1, c.height - 1), radius=int(radius), fill=255)
    c.putalpha(m)
    return c


def render_intro(t):
    s1 = STATE["slides"][0]
    zp = ease_in_out(prog(t, 2.35, 0.95))
    bg = Image.blend(STATE["intro_bg"], s1.plate, zp)
    arr = to_np(bg)
    # twinkles
    for i, (x, y, r) in enumerate([(170, 430, 30), (900, 560, 40), (220, 900, 22), (860, 1000, 26),
                                   (520, 330, 18), (960, 1750, 24), (110, 1780, 30)]):
        tw = 0.5 + 0.5 * math.sin(t * 6 + i * 1.3)
        a = clamp(t * 2) * (1 - zp) * tw
        arr = add_glow_star(arr, x, y, r * (0.7 + 0.5 * tw), LIME if i % 2 == 0 else LILAC, a)
    frame = to_im(arr)

    # envelope motion
    ein = ease_out_back(prog(t, 0.0, 0.7), 1.6)
    oy = (1 - ein) * 1300
    drop = ease_in_cubic(prog(t, 2.25, 0.75))
    oy += drop * 1400
    wig = prog(t, 0.7, 0.45)
    rot = 5 * math.sin(wig * math.pi * 4) * (1 - wig) if 0 < wig < 1 else 0
    back, front, (rx0, ry0) = draw_env_layers(t, oy, rot)

    # card
    card_src = STATE["card"]
    cw0 = 520
    ch0 = cw0 * card_src.height / card_src.width
    up = ease_in_out(prog(t, 1.45, 0.95))
    top = lerp(EY0 + 40, 240, up) + oy * (1 - up)
    cx0 = 540 - cw0 / 2
    # zoom to full frame
    fx, fy, fw, fh = 0, s1.oy, W, card_src.height
    x = lerp(cx0, fx, zp)
    y = lerp(top, fy, zp)
    w = lerp(cw0, fw, zp)
    h = lerp(ch0, fh, zp)
    tilt = lerp(-4 * up * (1 - up) * 4, 0, zp) if up < 1 else 0
    card = rounded_card(card_src, w, h, lerp(26, 0, zp))
    inside = top + ch0 > EY0 + oy and zp == 0

    frame.paste(back, (rx0, ry0), back)
    if inside:
        # clip card to the envelope interior while it is still in the pocket
        clip_h = int(EY1 + oy - y)
        if clip_h > 0:
            cc = card.crop((0, 0, card.width, min(card.height, clip_h)))
            frame.paste(cc, (int(x), int(y)), cc)
        frame.paste(front, (rx0, ry0), front)
    else:
        frame.paste(front, (rx0, ry0), front)
        if zp > 0 and zp < 1:
            sh = Image.new("RGBA", (int(w) + 80, int(h) + 80), (0, 0, 0, 0))
            ImageDraw.Draw(sh).rounded_rectangle((40, 50, int(w) + 40, int(h) + 50), radius=30,
                                                 fill=(0, 0, 0, int(140 * (1 - zp))))
            sh = sh.filter(ImageFilter.GaussianBlur(22))
            frame.paste(sh, (int(x) - 40, int(y) - 40), sh)
        if tilt:
            card = card.rotate(tilt, Image.BICUBIC, expand=True)
        frame.paste(card, (int(x + (w - card.width) / 2), int(y + (h - card.height) / 2)), card)
    return frame


# ---------------------------------------------------------------- transitions
COLS = [LIME, LILAC, PURPLE, INK]


def trans_stripes(A, B, p):
    """Diagonal colour bands sweep across (Wrapped-style)."""
    out = A if p < 0.5 else B
    arr = to_np(out)
    n = 7
    bh = H / n + 2
    yy = np.arange(H, dtype=np.float32)
    for i in range(n):
        lo, hi = int(i * H / n), int(min(H, (i + 1) * H / n + 1))
        d = i * 0.06
        pin = ease_in_out(clamp((p - d) / 0.5))
        pout = ease_in_out(clamp((p - 0.5 - d * 0.5) / 0.45))
        left = pout * (W + 400) - 200
        right = pin * (W + 400) - 200
        c = np.array(COLS[i % 3], np.float32)
        l, r = int(max(0, left)), int(min(W, right))
        if r > l:
            arr[lo:hi, l:r] = c
    return to_im(arr)


def trans_iris(A, B, p):
    cx, cy = W / 2, H * 0.5
    yy, xx = np.ogrid[0:H, 0:W]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    R = math.hypot(W, H) / 2 + 40
    if p < 0.5:
        q = ease_in_out(p / 0.5)
        arr = to_np(A)
        r1 = q * R * 1.05
        r2 = max(0, (q - 0.25) / 0.75) * R
        arr[d < r1] = LIME
        arr[d < r2] = LILAC
    else:
        q = ease_in_out((p - 0.5) / 0.5)
        arr = np.empty((H, W, 3), np.float32)
        arr[:] = LILAC
        bb = to_np(B)
        r = q * R * 1.05
        ring = (d < r + 50) & (d >= r)
        arr[ring] = LIME
        inside = d < r
        arr[inside] = bb[inside]
    return to_im(arr)


def trans_zoom(A, B, p):
    q = ease_in_out(p)
    a = zoom_frame(A, 1 + 1.6 * ease_in_cubic(p))
    b = zoom_frame(B, lerp(0.7, 1.0, ease_out_cubic(p)))
    flash = math.exp(-((p - 0.5) / 0.12) ** 2)
    arr = to_np(a) * (1 - q) + to_np(b) * q
    arr = arr + (np.array(LIME, np.float32) - arr) * flash * 0.55
    return to_im(arr)


def trans_bars(A, B, p):
    arr = to_np(A if p < 0.5 else B)
    n = 6
    bw = W / n
    for i in range(n):
        d = (i if i % 2 == 0 else n - i) * 0.035
        pin = ease_in_out(clamp((p - d) / 0.45))
        pout = ease_in_out(clamp((p - 0.5 - d) / 0.42))
        top = H - pin * (H + 100)
        bot = H - pout * (H + 100)
        x0, x1 = int(i * bw), int(min(W, (i + 1) * bw + 1))
        y0, y1 = int(max(0, top)), int(min(H, bot))
        if y1 > y0:
            arr[y0:y1, x0:x1] = COLS[(i + 1) % 3]
    return to_im(arr)


TRANSITIONS = [trans_stripes, trans_iris, trans_zoom, trans_bars]


# ---------------------------------------------------------------- frame dispatch
def slide_frame(k, t_global):
    sl = STATE["slides"][k]
    return sl.render(t_global - STATE["starts"][k])


def render_frame(fi):
    t = fi / FPS
    starts = STATE["starts"]
    if t < INTRO:
        im = render_intro(t)
    else:
        im = None
        for k in range(1, 5):
            b = starts[k]
            if b - TRANS / 2 <= t < b + TRANS / 2:
                p = (t - (b - TRANS / 2)) / TRANS
                A = slide_frame(k - 1, t)
                B = slide_frame(k, t)
                im = TRANSITIONS[k - 1](A, B, p)
                break
        if im is None:
            k = max(i for i in range(5) if starts[i] <= t)
            im = slide_frame(k, t)
    return im.tobytes()


def main():
    slides_dir, out = sys.argv[1], sys.argv[2]
    only = sys.argv[3:]  # optional frame indices -> png previews
    n = total_frames(slides_dir)
    if only:
        for f in only:
            Image.frombytes("RGB", (W, H), render_frame(int(f))).save(f"{out}_{f}.png")
        return
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-profile:v", "high", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init_worker, initargs=(slides_dir,)) as pool:
        for i, buf in enumerate(pool.imap(render_frame, range(n), chunksize=4)):
            ff.stdin.write(buf)
            if i % 60 == 0:
                print(f"frame {i}/{n}", flush=True)
    ff.stdin.close()
    ff.wait()
    print("done", n, "frames")


if __name__ == "__main__":
    main()
