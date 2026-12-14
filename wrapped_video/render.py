"""MÖL Wrapped 2026 – animated vertical video (1080x1920, 30 fps), v2.

Run prep.py first (it splits every slide into a clean background plate and
cut-out element layers). This script then animates:
  * flowing neon waves in every background (elements stay crisp on top)
  * a holographic card pack that tears open (Wrapped "paquete de tarjetas")
  * clean element build-ins (slam / pop / rise) and idle floating
  * Wrapped-style transitions: sound-wave burst, story swipe, ring ripple

Usage: python3 render.py <cache_dir> <out.mp4> [frame ...]
"""
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
LIME = np.array([215, 242, 92], np.float32)
INK = np.array([14, 11, 26], np.float32)

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


# ------------------------------------------------------------------ easing
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, start, dur):
    return clamp((t - start) / dur)


def ease_out_cubic(p):
    return 1 - (1 - p) ** 3


def ease_in_cubic(p):
    return p ** 3


def ease_in_out(p):
    return 4 * p ** 3 if p < 0.5 else 1 - (-2 * p + 2) ** 3 / 2


def ease_out_back(p, s=1.7):
    p -= 1
    return 1 + (s + 1) * p ** 3 + s * p ** 2


def ease_out_expo(p):
    return 1.0 if p >= 1 else 1 - 2 ** (-10 * p)


def lerp(a, b, p):
    return a + (b - a) * p


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ compositing
def blit(frame, rgba, M, alpha=1.0, persp=False):
    """Composite an RGBA uint8 layer onto float32 frame using a 2x3 affine or 3x3 homography."""
    if alpha <= 0.003:
        return
    h, w = rgba.shape[:2]
    pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    if persp:
        tp = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
    else:
        tp = cv2.transform(pts, M).reshape(-1, 2)
    x0, y0 = np.floor(tp.min(0)).astype(int) - 1
    x1, y1 = np.ceil(tp.max(0)).astype(int) + 1
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1c <= x0c or y1c <= y0c:
        return
    bw, bh = x1c - x0c, y1c - y0c
    T = np.array([[1, 0, -x0c], [0, 1, -y0c], [0, 0, 1]], np.float64)
    if persp:
        M2 = T @ M
        warped = cv2.warpPerspective(rgba, M2, (bw, bh), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        M3 = np.vstack([M, [0, 0, 1]])
        M2 = (T @ M3)[:2]
        warped = cv2.warpAffine(rgba, M2, (bw, bh), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = warped[..., 3:4].astype(np.float32) * (alpha / 255.0)
    roi = frame[y0c:y1c, x0c:x1c]
    roi += (warped[..., :3].astype(np.float32) - roi) * a


def affine(cx, cy, s=1.0, rot=0.0, tx=0.0, ty=0.0, sx=1.0):
    """Layer-local matrix: scale/rotate about (cx, cy) (layer coords) then place at (cx+tx, cy+ty)."""
    r = math.radians(rot)
    c, si = math.cos(r) * s, math.sin(r) * s
    A = np.array([[c * sx, -si], [si * sx, c]])
    off = np.array([cx + tx, cy + ty]) - A @ np.array([cx, cy])
    return np.hstack([A, off[:, None]]).astype(np.float64)


def homography(w, h, dst_cx, dst_cy, scale=1.0, ry=0.0, rx=0.0, rz=0.0, f=1800.0):
    """3D-rotate a w x h layer about its centre and project to screen centred at (dst_cx, dst_cy)."""
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    ay, ax, az = math.radians(ry), math.radians(rx), math.radians(rz)
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    R = Rz @ Rx @ Ry
    dst = []
    for x, y in src:
        p = np.array([(x - w / 2) * scale, (y - h / 2) * scale, 0.0])
        q = R @ p
        z = f + q[2]
        dst.append([dst_cx + q[0] * f / z, dst_cy + q[1] * f / z])
    return cv2.getPerspectiveTransform(src, np.array(dst, np.float32))


def star_pts(cx, cy, r, inner=0.17):
    pts = []
    for i in range(8):
        a = i * math.pi / 4 - math.pi / 2
        rr = r if i % 2 == 0 else r * inner
        pts.append([cx + rr * math.cos(a), cy + rr * math.sin(a)])
    return np.array(pts, np.float32)


def glow_star(frame, cx, cy, r, color, alpha):
    if alpha <= 0.01 or r < 2:
        return
    pad = int(r * 2) + 6
    x0, y0 = int(cx) - pad, int(cy) - pad
    size = 2 * pad
    m = np.zeros((size * 2, size * 2), np.uint8)
    cv2.fillPoly(m, [((star_pts(cx - x0, cy - y0, r) * 2)).astype(np.int32)], 255, cv2.LINE_AA)
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    g = cv2.GaussianBlur(m, (0, 0), r * 0.3)
    m = np.clip(np.maximum(m, g * 1.5), 0, 1) * alpha
    xs, ys, xe, ye = max(0, x0), max(0, y0), min(W, x0 + size), min(H, y0 + size)
    if xe <= xs or ye <= ys:
        return
    mm = m[ys - y0:ye - y0, xs - x0:xe - x0, None]
    roi = frame[ys:ye, xs:xe]
    roi += (np.array(color, np.float32) - roi) * mm


def zoom(frame, s, dx=0.0, dy=0.0):
    if abs(s - 1) < 1e-4 and dx == 0 and dy == 0:
        return frame
    M = np.array([[s, 0, W / 2 - s * W / 2 + dx], [0, s, H / 2 - s * H / 2 + dy]], np.float32)
    return cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------ background wave motion
def flow_maps(kind, t, amp):
    if kind == "flow":
        dx = (15 * np.sin(YY * (2 * np.pi / 560) + 1.7 * t)
              + 7 * np.sin(XX * (2 * np.pi / 430) + YY * 0.004 + 2.3 * t))
        dy = (15 * np.sin(XX * (2 * np.pi / 640) + 1.3 * t + 1.0)
              + 9 * np.sin(YY * (2 * np.pi / 380) - 1.9 * t))
        # slow "breathing" towards / away from the centre
        b = 0.022 * math.sin(t * 2.1)
        dx += (XX - W / 2) * b
        dy += (YY - H / 2) * b
    elif kind == "rings":
        cy1, cy2 = 0.0, 0.0
        cx = W * 0.5
        cy1 = H * 0.43
        cy2 = H * 0.75
        wgt = smoothstep(H * 0.6, H * 0.7, YY)
        ex = XX - cx
        ey1 = YY - cy1
        ey2 = (YY - cy2) * 3.0
        d1 = np.sqrt(ex ** 2 + ey1 ** 2) + 1
        d2 = np.sqrt(ex ** 2 + ey2 ** 2) + 1
        r1 = 10 * np.sin(d1 * (2 * np.pi / 95) - 5.0 * t)
        r2 = 9 * np.sin(d2 * (2 * np.pi / 110) - 5.0 * t)
        dx = (ex / d1 * r1) * (1 - wgt) + (ex / d2 * r2) * wgt
        dy = (ey1 / d1 * r1) * (1 - wgt) + (ey2 / d2 * r2 / 3.0) * wgt
    else:  # drift
        dx = 6 * np.sin(YY * (2 * np.pi / 700) + 1.2 * t)
        dy = 6 * np.sin(XX * (2 * np.pi / 800) + 1.0 * t)
    return (XX - dx * amp).astype(np.float32), (YY - dy * amp).astype(np.float32)


def moving_bg(plate, kind, t, amp):
    if amp <= 0.001:
        return plate.astype(np.float32)
    mx, my = flow_maps(kind, t, amp)
    out = cv2.remap(plate, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    if kind == "flow":
        # neon pulse travelling through the waves
        lum = out.max(axis=2, keepdims=True) / 255.0
        pulse = 1 + 0.16 * amp * np.sin(YY[..., None] * 0.006 - t * 3.2) * lum
        out *= pulse
    return out


# ------------------------------------------------------------------ slides
class Layer:
    def __init__(self, rgba, pos):
        self.rgba = rgba
        self.x, self.y = pos
        h, w = rgba.shape[:2]
        self.w, self.h = w, h
        self.cx, self.cy = w / 2, h / 2

    def draw(self, frame, s=1.0, rot=0.0, tx=0.0, ty=0.0, alpha=1.0, sx=1.0):
        M = affine(self.cx, self.cy, s, rot, tx, ty, sx)
        M[0, 2] += self.x
        M[1, 2] += self.y
        blit(frame, self.rgba, M, alpha)


def load_slide(cache, n):
    d = np.load(os.path.join(cache, f"{n}.npz"))
    layers = {}
    for k in d.files:
        if k.startswith("L"):
            name = k.split("_", 1)[1]
            idx = k.split("_", 1)[0][1:]
            layers[name] = Layer(d[k], tuple(d[f"P{idx}_{name}"]))
    return {"plate": d["plate"], "design": d["design"], "oy": int(d["oy"]), "L": layers}


def anim_in(kind, t, start, dur):
    """Returns (scale, ty, alpha, shake)."""
    if kind == "none":
        return 1, 0, 1, 0
    p = prog(t, start, dur)
    if p <= 0:
        return 1, 0, 0, 0
    if kind == "rise":
        e = ease_out_cubic(p)
        return 1, (1 - e) * 70, clamp(p * 2.2), 0
    if kind == "drop":
        e = ease_out_cubic(p)
        return 1, -(1 - e) * 50, clamp(p * 2.2), 0
    if kind == "pop":
        return max(0.01, lerp(0.3, 1, ease_out_back(p, 2.0))), 0, clamp(p * 4), 0
    if kind == "slam":
        s = lerp(2.0, 1, ease_out_expo(p))
        land = start + dur * 0.4
        sh = 0
        if t > land:
            st = t - land
            sh = 16 * math.exp(-st * 10) * math.sin(st * 65)
        return s, 0, clamp(p * 4), sh
    if kind == "big":  # rises from below with bounce
        e = ease_out_back(p, 1.5)
        return lerp(0.7, 1, e), (1 - e) * 260, clamp(p * 3), 0
    return 1, 0, 1, 0


class Slide:
    kind = "flow"
    duration = 4.0
    builds = {}  # name -> (kind, start, dur)
    idle = {}

    def __init__(self, data):
        self.d = data
        self.plate = data["plate"]
        self.L = data["L"]

    def bg(self, t):
        amp = clamp(t / 0.8) if self.ramp else 1.0
        return moving_bg(self.plate, self.kind, t, amp)

    ramp = False

    def idle_xform(self, name, t):
        """Gentle floating once the element has landed."""
        k = self.idle.get(name)
        if not k:
            return 1, 0, 0
        amp = clamp((t - k.get("after", 0)) / 0.6)
        ph = k.get("ph", 0)
        s = 1 + k.get("pulse", 0) * math.sin(t * 2.4 + ph) * amp
        ty = k.get("bob", 0) * math.sin(t * 2.0 + ph) * amp
        rot = k.get("rock", 0) * math.sin(t * 1.7 + ph) * amp
        return s, ty, rot

    def render(self, t):
        frame = self.bg(t)
        shake = 0.0
        for name, L in self.L.items():
            kind, st, du = self.builds.get(name, ("none", 0, 0))
            s, ty, a, sh = anim_in(kind, t, st, du)
            shake += sh
            s2, ty2, rot = self.idle_xform(name, t)
            L.draw(frame, s * s2, rot, 0, ty + ty2, a)
        frame = self.fx(frame, t)
        z = 1.0 + 0.03 * clamp(t / self.duration)
        return zoom(frame, z, shake, shake * 0.4)

    def fx(self, frame, t):
        return frame

    def P(self, x, y):  # source (864-wide) coords -> frame coords
        return x * 1.25, y * 1.25 + self.d["oy"]


class S1(Slide):
    duration = 3.4
    ramp = True
    idle = {"drink": {"bob": 12, "rock": 2.0, "after": 0.2},
            "title": {"pulse": 0.012, "after": 0.2}}

    def fx(self, frame, t):
        x, y = self.P(722, 423)
        tw = 0.5 + 0.5 * math.sin(t * 5.5)
        glow_star(frame, x, y, 30 + 14 * tw, LIME, clamp(t * 2) * (0.3 + 0.7 * tw))
        return frame


class S2(Slide):
    duration = 3.9
    builds = {"logo": ("drop", 0.1, 0.5), "kicker": ("rise", 0.25, 0.55),
              "band": ("slam", 0.5, 0.65), "sub": ("rise", 1.0, 0.55),
              "objects": ("big", 1.2, 0.8), "handle": ("rise", 1.5, 0.5)}
    idle = {"objects": {"bob": 10, "rock": 1.2, "after": 2.0},
            "band": {"pulse": 0.015, "after": 1.4, "ph": 1.0}}


class S3(Slide):
    duration = 3.9
    builds = {"logo": ("drop", 0.1, 0.5), "title": ("slam", 0.25, 0.7),
              "objects": ("pop", 0.6, 0.65), "name": ("rise", 1.1, 0.5),
              "sub": ("rise", 1.25, 0.5), "handle": ("rise", 1.4, 0.5)}
    idle = {"objects": {"bob": 11, "rock": 1.5, "after": 1.4}}

    def fx(self, frame, t):
        p = prog(t, 0.75, 0.45)
        if 0 < p < 1:
            a = (1 - p) ** 2 * 0.85
            frame += (255 - frame) * a
        return frame


class S5(Slide):
    duration = 4.8
    kind = "rings"
    builds = {"logo": ("drop", 0.1, 0.5), "title": ("slam", 0.25, 0.7),
              "sub": ("rise", 0.7, 0.55), "char": ("big", 0.9, 0.85), "handle": ("rise", 1.3, 0.5)}
    idle = {"char": {"bob": 16, "rock": 3.5, "after": 1.8}}

    def fx(self, frame, t):
        k = clamp((t - 0.5) * 2)
        for i, (px, py, r) in enumerate([(90, 165, 16), (770, 160, 20), (735, 505, 14),
                                         (115, 620, 12), (790, 870, 12), (60, 940, 10)]):
            x, y = self.P(px, py)
            tw = 0.5 + 0.5 * math.sin(t * 3.8 + i * 2.1)
            glow_star(frame, x, y, r * (0.8 + 0.6 * tw), (215, 228, 255), k * tw * 0.8)
        return frame


# ------------------------------------------------------------------ holographic pack
FONT_BIG = os.path.join(HERE, "fonts", "Anton.ttf")
FONT_SM = os.path.join(HERE, "fonts", "ArchivoBlack.ttf")
PW, PH = 640, 880
TEAR_Y = 78


def holo_texture(w, h, seed):
    """Large iridescent foil texture (pastel cyan / pink / lilac / white)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(seed)
    f = np.zeros((h, w), np.float32)
    for _ in range(5):
        a, b = rng.uniform(-1, 1, 2)
        k = rng.uniform(0.004, 0.011)
        f += np.sin((x * a + y * b) * k + rng.uniform(0, 6.28))
    f = (f - f.min()) / (f.max() - f.min())
    pal = np.array([[245, 250, 255], [150, 240, 245], [205, 225, 255], [250, 190, 235],
                    [215, 195, 255], [180, 250, 225], [245, 250, 255]], np.float32)
    idx = f * (len(pal) - 1)
    i0 = np.floor(idx).astype(int).clip(0, len(pal) - 2)
    fr = (idx - i0)[..., None]
    tex = pal[i0] * (1 - fr) + pal[i0 + 1] * fr
    # fine foil grain + vertical streaks like the reference pack
    streak = 0.5 + 0.5 * np.sin(x * 0.045 + np.sin(y * 0.01) * 2)
    tex = tex * (0.93 + 0.07 * streak[..., None])
    noise = rng.normal(0, 4, (h, w, 1)).astype(np.float32)
    return np.clip(tex + noise, 0, 255)


def pack_shape():
    """Alpha of a foil pack with crimped top/bottom edges."""
    m = np.zeros((PH, PW), np.uint8)
    teeth = 12
    pts_top, pts_bot = [], []
    for i in range(0, PW + 1, teeth):
        pts_top.append([i, 0 if (i // teeth) % 2 == 0 else 7])
        pts_bot.append([PW - i, PH if (i // teeth) % 2 == 0 else PH - 7])
    poly = np.array(pts_top + [[PW, 10], [PW, PH - 10]] + pts_bot + [[0, PH - 10], [0, 10]], np.int32)
    big = np.zeros((PH * 2, PW * 2), np.uint8)
    cv2.fillPoly(big, [poly * 2], 255, cv2.LINE_AA)
    m = cv2.resize(big, (PW, PH), interpolation=cv2.INTER_AREA)
    return m


def pack_text(lines, small, tag):
    """Black print on the pack (title, vertical WRAPPED2026, small caption)."""
    im = Image.new("L", (PW, PH), 0)
    d = ImageDraw.Draw(im)
    fb = ImageFont.truetype(FONT_BIG, 136)
    y = 110
    for ln in lines:
        d.text((42, y), ln, font=fb, fill=255)
        y += 146
    fs = ImageFont.truetype(FONT_SM, 21)
    d.multiline_text((44, PH - 128), small, font=fs, fill=255, spacing=4)
    d.text((PW - 128, PH - 104), tag, font=fs, fill=255)
    # vertical brand strip
    fv = ImageFont.truetype(FONT_BIG, 64)
    v = Image.new("L", (640, 110), 0)
    ImageDraw.Draw(v).text((0, 0), "WRAPPED2026", font=fv, fill=255)
    v = v.crop(v.getbbox()).rotate(-90, expand=True)
    im.paste(255, (PW - 30 - v.width, 118), v)
    ImageDraw.Draw(im).ellipse((PW - 30 - v.width + v.width / 2 - 26, 30 + 10, PW - 30 - v.width / 2 + 26, 30 + 62),
                               fill=255)
    fl = ImageFont.truetype(FONT_SM, 22)
    tw = d.textlength("MÖL", font=fl)
    cxl = PW - 30 - v.width / 2
    ImageDraw.Draw(im).text((cxl - tw / 2, 54), "MÖL", font=fl, fill=0)
    return np.asarray(im, np.float32) / 255.0


class Pack:
    def __init__(self, lines, small, tag, seed):
        self.shape = pack_shape().astype(np.float32) / 255.0
        self.text = pack_text(lines, small, tag)
        self.tex = holo_texture(PW + 400, PH + 400, seed)
        y, x = np.mgrid[0:PH, 0:PW].astype(np.float32)
        # pillow shading: darker at the sides & crimps
        sx = 1 - 0.18 * ((x - PW / 2) / (PW / 2)) ** 4
        sy = 1 - 0.25 * (np.clip(np.abs(y - PH / 2) - PH / 2 + 60, 0, None) / 60) ** 2
        self.shade = (sx * sy)[..., None]
        self.x, self.y = x, y
        rng = np.random.default_rng(seed + 1)
        jag = np.cumsum(rng.normal(0, 1.2, PW))
        jag = jag - np.linspace(jag[0], jag[-1], PW)
        self.tear = TEAR_Y + np.clip(jag, -6, 6)

    def image(self, t, tilt):
        ox = int(200 + 140 * math.sin(t * 0.9) + tilt * 6)
        oy = int(200 + 120 * math.cos(t * 0.7))
        tex = self.tex[oy:oy + PH, ox:ox + PW]
        # moving specular sheen
        pos = (t * 260 + tilt * 30) % (PW + PH + 600) - 300
        sheen = np.exp(-(((self.x * 0.8 + self.y * 0.6) - pos) / 90) ** 2)[..., None] * 0.5
        rgb = tex * self.shade
        rgb = rgb + (255 - rgb) * sheen
        ta = self.text[..., None]
        rgb = rgb * (1 - ta) + np.array([12, 12, 14], np.float32) * ta
        # crimp seal lines
        a = self.shape.copy()
        return rgb, a

    def layers(self, t, tilt):
        rgb, a = self.image(t, tilt)
        cut = (self.y > self.tear[None, :]).astype(np.float32)
        cut = cv2.GaussianBlur(cut, (0, 0), 0.8)
        body = np.dstack([rgb, a * cut * 255]).clip(0, 255)
        strip = np.dstack([rgb, a * (1 - cut) * 255]).clip(0, 255)
        return body.astype(np.uint8), strip.astype(np.uint8)


def rounded_rgba(img, radius):
    h, w = img.shape[:2]
    m = np.zeros((h * 2, w * 2), np.uint8)
    cv2.rectangle(m, (radius * 2, 0), (w * 2 - radius * 2, h * 2), 255, -1)
    cv2.rectangle(m, (0, radius * 2), (w * 2, h * 2 - radius * 2), 255, -1)
    for cx, cy in [(radius, radius), (w - radius, radius), (radius, h - radius), (w - radius, h - radius)]:
        cv2.circle(m, (cx * 2, cy * 2), radius * 2, 255, -1, cv2.LINE_AA)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    return np.dstack([img, m])


def stage_bg(t):
    """Dark stage with violet floor glow, like the reference pack screen."""
    g = np.exp(-(((XX - W / 2) / 700) ** 2 + ((YY - H * 0.92) / 520) ** 2))
    g2 = np.exp(-(((XX - W / 2) / 500) ** 2 + ((YY - H * 0.48) / 700) ** 2)) * 0.25
    col = np.array([88, 60, 230], np.float32)
    f = INK + col * (g * (0.85 + 0.1 * math.sin(t * 2)) + g2)[..., None]
    return f


def pack_sequence(frame, pack, t, card, card_final, after_out=None):
    """Draws the pack timeline on frame.

    card: RGBA uint8 (the card that comes out)
    card_final: function(p) -> (cx, cy, scale, ry, rx) for the card once it leaves the pack
    Timeline: 0-0.7 drop in, 0.7-1.5 float, 1.5-2.0 tear strip, 1.9-2.7 card rises,
    2.3-3.1 pack falls, 2.7-3.5 card to final.
    """
    cx = W / 2
    drop = ease_out_back(prog(t, 0.0, 0.75), 1.3)
    py = lerp(-700, H * 0.5, drop)
    fall = ease_in_cubic(prog(t, 2.35, 0.75))
    py += fall * 1500
    float_amp = clamp((t - 0.6) / 0.5) * (1 - prog(t, 2.2, 0.3))
    py += 14 * math.sin(t * 2.6) * float_amp
    ry = 14 * math.sin(t * 1.9) * float_amp + (1 - drop) * 25
    rx = 7 * math.sin(t * 1.5 + 1) * float_amp
    rz = 2.5 * math.sin(t * 1.3) * float_amp
    shake = 0
    if 1.45 < t < 1.65:
        shake = 6 * math.sin((t - 1.45) * 120)
    body, strip = pack.layers(t, ry)
    Hm = homography(PW, PH, cx + shake, py, 1.0, ry, rx, rz)

    # card (behind the pack body) rising out
    ch, cw = card.shape[:2]
    rise = ease_in_out(prog(t, 1.9, 0.85))
    out = ease_in_out(prog(t, 2.75, 0.8))
    base_scale = (PW - 80) / cw
    py_still = lerp(-700, H * 0.5, drop)  # pack position ignoring the fall
    in_y = py_still + lerp(40, -330, rise)
    in_ry = (ry * 0.5) * (1 - rise) + 6 * math.sin(t * 2) * rise
    fx, fy, fs, fry, frx = card_final(out)
    c_x = lerp(cx, fx, out)
    c_y = lerp(in_y, fy, out)
    c_s = lerp(base_scale, fs, out)
    c_ry = lerp(in_ry, fry, out)
    c_rx = lerp(rx * 0.5 * (1 - rise), frx, out)
    if t > 1.9:
        Hc = homography(cw, ch, c_x, c_y, c_s, c_ry, c_rx)
        blit(frame, card, Hc, 1.0, persp=True)

    if fall < 1:
        blit(frame, body, Hm, 1.0, persp=True)
        # strip: rides the pack until torn, then flies away up-left
        tp = ease_in_out(prog(t, 1.55, 0.55))
        if tp < 1:
            Hs = Hm.copy()
            if tp > 0:
                T = np.array([[1, 0, -60 * tp], [0, 1, -260 * tp ** 1.4], [0, 0, 1]])
                ang = math.radians(-12 * tp)
                pcx, pcy = cx, py - PH / 2 + TEAR_Y / 2
                R = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
                C = np.array([[1, 0, pcx], [0, 1, pcy], [0, 0, 1]])
                Ci = np.array([[1, 0, -pcx], [0, 1, -pcy], [0, 0, 1]])
                Hs = T @ C @ R @ Ci @ Hm
            blit(frame, strip, Hs, 1 - tp ** 3, persp=True)
    return frame


# ------------------------------------------------------------------ S4 (pack -> top drink card)
class S4(Slide):
    kind = "drift"
    duration = 6.0
    PACK_T = 0.25  # pack starts dropping
    builds = {"title": ("rise", 3.9, 0.55), "sub": ("rise", 4.05, 0.55), "handle": ("rise", 4.2, 0.5)}

    def __init__(self, data):
        super().__init__(data)
        self.pack = Pack(["Tu", "top", "drink"], "PAQUETE DE DRINKS\nCOLECCIONABLES", "#1", 7)
        self.card = self.L.pop("card")

    def render(self, t):
        tp = t - self.PACK_T
        reveal = ease_in_out(prog(tp, 3.0, 0.8))
        bgd = self.bg(t)
        stage = stage_bg(t)
        frame = stage * (1 - reveal) + bgd * reveal
        L = self.card
        fcx, fcy = L.x + L.w / 2, L.y + L.h / 2

        if tp < 3.55:
            pack_sequence(frame, self.pack, max(0.0, tp), L.rgba,
                          lambda p: (fcx, fcy, 1.0, 0.0, 0.0))
        else:
            # card has landed: idle 3D sway
            k = clamp((tp - 3.55) / 0.6)
            ry = 7 * math.sin((tp - 3.55) * 1.6) * k
            rx = 3 * math.sin((tp - 3.55) * 1.2) * k
            Hc = homography(L.w, L.h, fcx, fcy + 6 * math.sin(tp * 1.8) * k, 1.0, ry, rx)
            blit(frame, L.rgba, Hc, 1.0, persp=True)
            self.shine(frame, tp, Hc)
        for name, Ly in self.L.items():
            kind, st, du = self.builds.get(name, ("none", 0, 0))
            s, ty, a, _ = anim_in(kind, t, st, du)
            Ly.draw(frame, s, 0, 0, ty, a)
        k = clamp((t - 3.7) * 2)
        for i, (px, py, r) in enumerate([(762, 160, 16), (147, 330, 14), (780, 550, 14), (90, 760, 12)]):
            x, y = self.P(px, py)
            tw = 0.5 + 0.5 * math.sin(t * 4.2 + i * 1.7)
            glow_star(frame, x, y, r * (0.8 + 0.5 * tw), (225, 235, 255), k * tw * 0.8)
        return zoom(frame, 1.0 + 0.02 * clamp((t - 3.5) / 2.5))

    def shine(self, frame, tp, Hc):
        L = self.card
        for start in (3.75, 5.0):
            p = prog(tp, start, 0.85)
            if 0 < p < 1:
                y, x = np.mgrid[0:L.h, 0:L.w].astype(np.float32)
                pos = lerp(-300, L.w + L.h * 0.55 + 300, ease_in_out(p))
                band = np.exp(-(((x + y * 0.55) - pos) / 60.0) ** 2) * 0.6
                a = (L.rgba[..., 3].astype(np.float32) / 255.0) * band
                lay = np.dstack([np.full((L.h, L.w, 3), 255, np.uint8), (a * 255).astype(np.uint8)])
                blit(frame, lay, Hc, 1.0, persp=True)


# ------------------------------------------------------------------ intro (pack -> cover)
class Intro:
    duration = 3.9

    def __init__(self, s1data):
        self.pack = Pack(["Tu", "MÖL", "Wrapped"], "PAQUETE DE DRINKS\nCOLECCIONABLES", "#1-5", 3)
        self.s1 = s1data
        self.card = rounded_rgba(s1data["design"], 30)
        self.oy = s1data["oy"]

    def render(self, t, s1_frame):
        out = ease_in_out(prog(t, 2.75, 0.8))
        stage = stage_bg(t)
        frame = stage * (1 - out) + s1_frame * out if out > 0 else stage
        ch, cw = self.card.shape[:2]
        card = self.card
        if out > 0.98:
            return s1_frame
        if out > 0:
            # corners square up as the card becomes the full screen
            r = int(lerp(30, 1, out))
            card = rounded_rgba(self.s1["design"], max(1, r))

        def final(p):
            return W / 2, self.oy + ch / 2, 1.0, 0.0, 0.0
        pack_sequence(frame, self.pack, t, card, final)
        return frame


# ------------------------------------------------------------------ transitions
def wave_colors(s):
    """Map 0..1 wave intensity to the neon sound-wave palette."""
    stops = np.array([[14, 11, 26], [40, 30, 140], [70, 70, 255], [80, 200, 255],
                      [150, 230, 90], [215, 250, 170]], np.float32)
    idx = np.clip(s, 0, 1) * (len(stops) - 1)
    i0 = np.floor(idx).astype(int).clip(0, len(stops) - 2)
    fr = (idx - i0)[..., None]
    return stops[i0] * (1 - fr) + stops[i0 + 1] * fr


D_TOP = np.sqrt(((XX - W / 2) / 1.5) ** 2 + (YY + 120) ** 2)
D_BOT = np.sqrt(((XX - W / 2) / 1.5) ** 2 + (YY - H - 120) ** 2)
D_WAVE = np.minimum(D_TOP, D_BOT)
D_RING = np.sqrt((XX - W / 2) ** 2 + ((YY - H * 0.55) * 1.0) ** 2)


def neon_arcs(dist, reach, phase, period):
    """Glowing sound-wave arcs out to `reach` px from their source; returns (alpha, colour)."""
    x = (dist - phase) / period
    band = 0.5 + 0.5 * np.cos(x * 2 * np.pi)
    core = band ** 6
    soft = band ** 2
    fade = 1 - smoothstep(reach * 0.55, reach, dist)
    a = np.clip((core * 1.0 + soft * 0.45) * fade, 0, 1)
    # outer arcs blue, inner (closer to the source) lime-green
    near = 1 - smoothstep(0, max(reach, 1), dist)
    s = np.clip(0.35 + 0.45 * core + 0.35 * near * core, 0, 1)
    return a, wave_colors(s * 0.999 + 0.0)


def through_dark(A, B, p):
    """A dims to the stage colour, then B rises out of it."""
    if p < 0.5:
        k = ease_in_out(p / 0.5)
        return A * (1 - k) + INK * k
    k = ease_in_out((p - 0.5) / 0.5)
    return INK * (1 - k) + B * k


def trans_waves(A, B, p):
    """Wrapped intro look: neon sound waves pulse in from top & bottom, swap, pull back."""
    base = through_dark(A, B, p)
    reach = math.sin(math.pi * p) ** 0.7 * 1050
    a, col = neon_arcs(D_WAVE, reach, p * 260, 125)
    return base * (1 - a[..., None]) + col * a[..., None]


def trans_rings(A, B, p):
    """Concentric rings ripple out from the centre (matches the last slide's rings)."""
    base = through_dark(A, B, p)
    reach = math.sin(math.pi * p) ** 0.6 * 1150
    a, col = neon_arcs(D_RING, reach, -p * 300, 105)
    col = col * np.array([0.8, 0.95, 1.1], np.float32)
    return np.clip(base * (1 - a[..., None]) + col * a[..., None], 0, 255)


def trans_swipe(A, B, p):
    e = ease_in_out(p)
    out = np.empty_like(A)
    off = int(round(e * H))
    out[:H - off] = A[off:] * (1 - 0.35 * e)
    out[H - off:] = B[:off]
    # thin lime edge line between the stories
    if 0 < off < H:
        y = H - off
        out[max(0, y - 3):y + 3] = LIME
    return out


# ------------------------------------------------------------------ timeline
STATE = {}


def init(cache):
    sl = [load_slide(cache, n) for n in range(1, 6)]
    STATE["intro"] = Intro(sl[0])
    slides = [S1(sl[0]), S2(sl[1]), S3(sl[2]), S4(sl[3]), S5(sl[4])]
    STATE["slides"] = slides
    starts = [Intro.duration]
    for s in slides[:-1]:
        starts.append(starts[-1] + s.duration)
    STATE["starts"] = starts
    STATE["total"] = starts[-1] + slides[-1].duration


# transition after slide k: (function, length)
TRANS = [(trans_waves, 1.0), (trans_swipe, 0.55), (trans_swipe, 0.55), (trans_rings, 1.0)]


def frame_at(t):
    slides, starts = STATE["slides"], STATE["starts"]
    if t < Intro.duration:
        s1 = slides[0].render(0.0)
        return STATE["intro"].render(t, s1)
    for k in range(1, 5):
        fn, ln = TRANS[k - 1]
        b = starts[k]
        if b - ln / 2 <= t < b + ln / 2:
            p = (t - (b - ln / 2)) / ln
            A = slides[k - 1].render(t - starts[k - 1])
            B = slides[k].render(t - b)
            return fn(A, B, p)
    k = max(i for i in range(5) if starts[i] <= t)
    return slides[k].render(t - starts[k])


def render_frame(fi):
    f = frame_at(fi / FPS)
    return np.clip(f, 0, 255).astype(np.uint8).tobytes()


def main():
    cache, out = sys.argv[1], sys.argv[2]
    init(cache)
    n = int(round(STATE["total"] * FPS))
    if len(sys.argv) > 3:
        for f in sys.argv[3:]:
            fi = int(f)
            img = np.frombuffer(render_frame(fi), np.uint8).reshape(H, W, 3)
            cv2.imwrite(f"{out}_{fi:04d}.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print("total frames", n)
        return
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-profile:v", "high", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(4, initializer=init, initargs=(cache,)) as pool:
        for i, buf in enumerate(pool.imap(render_frame, range(n), chunksize=3)):
            ff.stdin.write(buf)
            if i % 90 == 0:
                print(f"frame {i}/{n}", flush=True)
    ff.stdin.close()
    ff.wait()
    print("done", n, "frames")


if __name__ == "__main__":
    main()
