#!/usr/bin/env python3
"""ASTRAL AGE - pilot for an 80s New Age space-magic fantasy series.

Every pixel and every sound in video.mp4 is generated here, procedurally:
the hooded traveller, the ringed planet, the chrome pyramid, the rune gate,
the constellation stag, the aurora, the chrome title lettering and the
synthesised pad/arpeggio score. No stock, no clip art, no borrowed music,
no real people, no logos.

Run:  python3 make_video.py        (needs Pillow, numpy, ffmpeg)
Writes video.mp4 (1080x1920, 48 s, H.264 + AAC) next to this file.

The film is eight 6-second acts, each a distinct shot with a slow zoom,
rising star-motes and pulsing crystal light, cross-faded:
  1  Opening title over a ringed planet, traveller on a crystal cliff
  2  Close-up: the traveller wakes, a teal crystal kindles
  3  Flight across the violet sea of floating islands
  4  The chrome pyramid and its beam
  5  The gate of runes
  6  The star stag, a constellation beast
  7  The aurora rite on the summit
  8  Dawn finale: ASTRAL AGE, episode I, to be continued
"""

import math
import os
import random
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 24
SCENE_S = 6.0
N_SCENES = 8
DUR = SCENE_S * N_SCENES
HERE = os.path.dirname(os.path.abspath(__file__))

FONT_CANDIDATES = {
    "serif_bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    ],
    "sans_bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ],
    "sans": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ],
}


def font(kind, size):
    for path in FONT_CANDIDATES[kind]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------- colour ---
def hx(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def grad_color(stops, t):
    """stops: [(pos, rgb), ...] sorted; t in 0..1."""
    if t <= stops[0][0]:
        return stops[0][1]
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if t <= p1:
            return mix(c0, c1, (t - p0) / max(p1 - p0, 1e-6))
    return stops[-1][1]


def vgrad(stops, w=W, h=H):
    """Vertical gradient image from colour stops."""
    col = np.zeros((h, 3), dtype=np.float32)
    for y in range(h):
        col[y] = grad_color(stops, y / max(h - 1, 1))
    arr = np.repeat(col[:, None, :], w, axis=1).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def screen(base, layer_rgb):
    return ImageChops.screen(base, layer_rgb)


def screen_rgba(base, rgba):
    """Screen-blend an RGBA layer (premultiplied onto black) over base."""
    arr = np.asarray(rgba).astype(np.float32)
    rgb = (arr[:, :, :3] * (arr[:, :, 3:4] / 255.0)).astype(np.uint8)
    return ImageChops.screen(base, Image.fromarray(rgb, "RGB"))


_glow_cache = {}


def glow_sprite(radius, color):
    key = (radius, color)
    if key in _glow_cache:
        return _glow_cache[key]
    d = radius * 2
    y, x = np.mgrid[0:d, 0:d].astype(np.float32)
    dist = np.sqrt((x - radius) ** 2 + (y - radius) ** 2) / radius
    fall = np.clip(1.0 - dist, 0, 1) ** 2.2
    arr = np.zeros((d, d, 3), dtype=np.float32)
    for i in range(3):
        arr[:, :, i] = color[i] * fall
    img = Image.fromarray(arr.astype(np.uint8), "RGB")
    _glow_cache[key] = img
    return img


def add_glow(img, cx, cy, radius, color, strength=1.0):
    """Screen a soft radial glow into img (in place, returns img)."""
    radius = int(radius)
    if radius < 2:
        return img
    sprite = glow_sprite(radius, color)
    if strength != 1.0:
        sprite = sprite.point(lambda v: int(v * strength))
    x0, y0 = int(cx - radius), int(cy - radius)
    box = (max(x0, 0), max(y0, 0), min(x0 + radius * 2, img.width),
           min(y0 + radius * 2, img.height))
    if box[2] <= box[0] or box[3] <= box[1]:
        return img
    crop = img.crop(box)
    part = sprite.crop((box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0))
    img.paste(ImageChops.screen(crop, part), (box[0], box[1]))
    return img


def nebula(img, blobs, strength=0.85):
    """blobs: [(cx, cy, rx, ry, color), ...] blurred and screened in."""
    layer = Image.new("RGB", img.size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    for cx, cy, rx, ry, color in blobs:
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=color)
    layer = layer.filter(ImageFilter.GaussianBlur(110))
    if strength != 1.0:
        layer = layer.point(lambda v: int(v * strength))
    return screen(img, layer)


def starfield(img, seed, count=420, ymax=H, bright=1.0):
    rng = random.Random(seed)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    tints = [(255, 255, 255), (255, 240, 200), (190, 225, 255), (255, 205, 235)]
    for _ in range(count):
        x, y = rng.uniform(0, W), rng.uniform(0, ymax)
        r = rng.choice([1, 1, 1, 2, 2, 3])
        a = int(rng.uniform(90, 255) * bright)
        c = rng.choice(tints)
        d.ellipse([x - r, y - r, x + r, y + r], fill=c + (a,))
    for _ in range(26):  # sparkles: four-point stars
        x, y = rng.uniform(30, W - 30), rng.uniform(30, ymax - 30)
        s = rng.uniform(9, 26)
        a = int(rng.uniform(120, 230) * bright)
        c = rng.choice(tints)
        d.line([x - s, y, x + s, y], fill=c + (a,), width=2)
        d.line([x, y - s, x, y + s], fill=c + (a,), width=2)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 255, 255))
    layer = layer.filter(ImageFilter.GaussianBlur(0.6))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"),
              (0, 0))
    return img


def ridge(img, seed, base_y, amp, color, rim=None, x0=0, x1=W, bottom=H):
    """A smoothed random mountain silhouette."""
    rng = random.Random(seed)
    n = 26
    pts = [rng.uniform(-amp, amp) for _ in range(n + 1)]
    for _ in range(3):
        pts = [pts[0]] + [(pts[i - 1] + 2 * pts[i] + pts[i + 1]) / 4
                          for i in range(1, n)] + [pts[-1]]
    top = [(x0 + (x1 - x0) * i / n, base_y + pts[i]) for i in range(n + 1)]
    d = ImageDraw.Draw(img)
    d.polygon(top + [(x1, bottom), (x0, bottom)], fill=color)
    if rim:
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).line(top, fill=rim + (200,), width=3)
        layer = layer.filter(ImageFilter.GaussianBlur(2))
        img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
                  .convert("RGB"), (0, 0))
    return img


_vignette = None


def vignette(img, strength=130):
    global _vignette
    if _vignette is None:
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        dist = np.sqrt(((x - W / 2) / (W * 0.72)) ** 2 +
                       ((y - H / 2) / (H * 0.62)) ** 2)
        alpha = (np.clip(dist - 0.55, 0, 1) ** 1.6 * strength).astype(np.uint8)
        arr = np.zeros((H, W, 4), dtype=np.uint8)
        arr[:, :, 3] = alpha
        _vignette = Image.fromarray(arr, "RGBA")
    return Image.alpha_composite(img.convert("RGBA"), _vignette).convert("RGB")


def smooth_poly(pts, samples=8):
    """Catmull-Rom smoothing of a closed polygon outline."""
    out = []
    n = len(pts)
    for i in range(n):
        p0, p1, p2, p3 = (pts[(i - 1) % n], pts[i], pts[(i + 1) % n],
                          pts[(i + 2) % n])
        for j in range(samples):
            t = j / samples
            t2, t3 = t * t, t * t * t
            out.append(tuple(
                0.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t +
                       (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 +
                       (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)
                for k in (0, 1)))
    return out


# ------------------------------------------------------------------ text ---
def tracked_width(text, fnt, tracking):
    d = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    return sum(d.textlength(ch, font=fnt) for ch in text) + \
        tracking * (len(text) - 1)


def draw_tracked(draw, cx, y, text, fnt, tracking, fill):
    total = tracked_width(text, fnt, tracking)
    x = cx - total / 2
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + tracking
    return total


def fit_font(kind, text, target_w, tracking_ratio=0.16, start=200):
    size = start
    while size > 20:
        fnt = font(kind, size)
        if tracked_width(text, fnt, size * tracking_ratio) <= target_w:
            return fnt, size, size * tracking_ratio
        size -= 4
    fnt = font(kind, 20)
    return fnt, 20, 20 * tracking_ratio


CHROME_STOPS = [(0.0, hx("#ffffff")), (0.32, hx("#ffe9a8")),
                (0.5, hx("#b97e26")), (0.6, hx("#fff3c4")),
                (0.78, hx("#e8b34b")), (1.0, hx("#7a4d14"))]


def chrome_title(text, target_w=940):
    """80s chrome-gold serif lettering with outline and halo."""
    fnt, size, tracking = fit_font("serif_bold", text, target_w, 0.14, 220)
    tw = tracked_width(text, fnt, tracking)
    pad = int(size * 0.55)
    w, h = int(tw) + pad * 2, int(size * 1.5) + pad * 2
    mask = Image.new("L", (w, h), 0)
    draw_tracked(ImageDraw.Draw(mask), w / 2, pad, text, fnt, tracking, 255)
    grad = vgrad(CHROME_STOPS, w, h)
    face = grad.convert("RGBA")
    face.putalpha(mask)
    outline_mask = mask.filter(ImageFilter.MaxFilter(max(5, size // 14 | 1)))
    outline = Image.new("RGBA", (w, h), hx("#2a1408") + (255,))
    outline.putalpha(outline_mask)
    glow_mask = mask.filter(ImageFilter.GaussianBlur(size // 6))
    glow = Image.new("RGBA", (w, h), hx("#ff9d2e") + (0,))
    glow.putalpha(glow_mask.point(lambda v: int(v * 0.55)))
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.alpha_composite(glow)
    out.alpha_composite(outline)
    out.alpha_composite(face)
    return out


def caption(img, text, y=1746, size=37):
    fnt, size, tracking = fit_font("sans_bold", text, 900, 0.34, size)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_tracked(d, W / 2 + 2, y + 2, text, fnt, tracking, (10, 4, 24, 220))
    draw_tracked(d, W / 2, y, text, fnt, tracking, hx("#ffe9b8") + (255,))
    # small diamond rules either side
    tw = tracked_width(text, fnt, tracking)
    cy = y + size * 0.62
    for sx in (W / 2 - tw / 2 - 46, W / 2 + tw / 2 + 46):
        d.polygon([(sx, cy - 9), (sx + 9, cy), (sx, cy + 9), (sx - 9, cy)],
                  fill=hx("#ffd98a") + (255,))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
              .convert("RGB"), (0, 0))
    return img


# ------------------------------------------------------------- traveller ---
CLOAK = hx("#241447")
CLOAK_LIT = hx("#3d2470")
VOID = hx("#0a0518")
GOLD = hx("#e8b34b")
TEAL = hx("#37e0c8")


def crystal(draw, cx, cy, s, color=TEAL, core=(255, 255, 255)):
    """A faceted floating crystal diamond."""
    top, bot = (cx, cy - s), (cx, cy + s * 1.25)
    left, right = (cx - s * 0.55, cy - s * 0.1), (cx + s * 0.55, cy - s * 0.1)
    draw.polygon([top, right, bot], fill=mix(color, (0, 0, 0), 0.35) + (255,))
    draw.polygon([top, left, bot], fill=mix(color, (255, 255, 255), 0.25)
                 + (255,))
    draw.polygon([top, (cx, cy - s * 0.1), bot],
                 fill=mix(color, (255, 255, 255), 0.55) + (255,))
    draw.ellipse([cx - s * 0.13, cy - s * 0.28, cx + s * 0.13, cy - s * 0.02],
                 fill=core + (255,))


def _traveller_stand(h, raised=False, rim=hx("#ffb36b")):
    """Hooded traveller silhouette sprite; returns (img, crystal_xy)."""
    SS = 2
    w = int(h * (1.02 if raised else 0.72))
    img = Image.new("RGBA", (w * SS, int(h * 1.06) * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def P(x, y):
        return (x * h * SS, y * h * SS)

    # cloak outline in unit space (height = 1)
    outline = [(0.345, 0.055), (0.435, 0.004), (0.52, 0.045), (0.585, 0.13),
               (0.585, 0.27), (0.66, 0.40), (0.705, 0.62), (0.775, 0.88),
               (0.735, 0.985), (0.58, 0.955), (0.46, 0.995), (0.33, 0.96),
               (0.195, 0.99), (0.085, 0.94), (0.125, 0.70), (0.165, 0.45),
               (0.235, 0.29), (0.26, 0.15), (0.295, 0.085)]
    body = smooth_poly([P(x, y) for x, y in outline], 7)
    # rim light crescent
    rim_pts = [(x - 0.016 * h * SS, y - 0.010 * h * SS) for x, y in body]
    d.polygon(rim_pts, fill=rim + (255,))
    d.polygon(body, fill=CLOAK + (255,))
    # shoulder cape, lit violet
    cape = smooth_poly([P(x, y) for x, y in
                        [(0.25, 0.30), (0.36, 0.235), (0.50, 0.225),
                         (0.60, 0.30), (0.63, 0.42), (0.52, 0.50),
                         (0.38, 0.50), (0.26, 0.42)]], 7)
    d.polygon(cape, fill=CLOAK_LIT + (255,))
    # hood void: tall and narrow, a shadowed face
    d.ellipse([P(0.365, 0.075), P(0.525, 0.295)], fill=VOID + (255,))
    d.arc([P(0.355, 0.065), P(0.535, 0.305)], start=140, end=400,
          fill=GOLD + (255,), width=max(2, int(0.008 * h * SS)))
    # gold sash
    d.polygon([P(0.30, 0.52), P(0.60, 0.66), P(0.615, 0.715),
               P(0.315, 0.575)], fill=mix(GOLD, (0, 0, 0), 0.25) + (255,))
    # clasp gem
    crystal(d, *P(0.445, 0.345), 0.030 * h * SS, TEAL)
    # arm + staff
    if raised:
        hand, tip = P(0.70, 0.40), P(0.965, 0.045)
        base = P(0.545, 0.72)
        arm = smooth_poly([P(0.55, 0.34), P(0.70, 0.36), P(0.735, 0.44),
                           P(0.60, 0.50), P(0.52, 0.44)], 6)
    else:
        hand, tip = P(0.665, 0.50), P(0.665, 0.075)
        base = P(0.665, 0.99)
        arm = smooth_poly([P(0.55, 0.36), P(0.665, 0.45), P(0.685, 0.55),
                           P(0.58, 0.56), P(0.51, 0.45)], 6)
    d.polygon(arm, fill=mix(CLOAK, (0, 0, 0), 0.2) + (255,))
    d.line([base, tip], fill=hx("#4a2c14") + (255,),
           width=max(3, int(0.016 * h * SS)))
    d.line([base, tip], fill=hx("#8a5a2a") + (255,),
           width=max(1, int(0.006 * h * SS)))
    d.ellipse([hand[0] - 0.022 * h * SS, hand[1] - 0.022 * h * SS,
               hand[0] + 0.022 * h * SS, hand[1] + 0.022 * h * SS],
              fill=hx("#1a0e33") + (255,))
    cs = 0.052 * h * SS
    crystal(d, tip[0], tip[1] - cs * 0.7, cs, TEAL)
    img = img.resize((w, int(h * 1.06)), Image.LANCZOS)
    return img, (tip[0] / SS, (tip[1] - cs * 0.7) / SS)


def _traveller_bust(h, rim=hx("#ffb36b")):
    """Close-up bust: great hood, shadowed face, amber eyes."""
    SS = 2
    w = int(h * 0.94)
    img = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def P(x, y):
        return (x * h * SS, y * h * SS)

    outline = [(0.44, 0.004), (0.585, 0.035), (0.71, 0.13), (0.755, 0.32),
               (0.72, 0.52), (0.88, 0.72), (0.94, 1.0), (0.0, 1.0),
               (0.06, 0.72), (0.22, 0.52), (0.185, 0.32), (0.215, 0.13),
               (0.32, 0.035)]
    body = smooth_poly([P(x, y) for x, y in outline], 8)
    rim_pts = [(x - 0.014 * h * SS, y - 0.009 * h * SS) for x, y in body]
    d.polygon(rim_pts, fill=rim + (255,))
    d.polygon(body, fill=CLOAK + (255,))
    # layered cape
    cape = smooth_poly([P(x, y) for x, y in
                        [(0.16, 0.62), (0.30, 0.50), (0.47, 0.475),
                         (0.64, 0.50), (0.78, 0.62), (0.84, 0.82),
                         (0.66, 0.94), (0.47, 0.90), (0.28, 0.94),
                         (0.10, 0.82)]], 7)
    d.polygon(cape, fill=CLOAK_LIT + (255,))
    d.line(smooth_poly([P(x, y) for x, y in
                        [(0.16, 0.62), (0.30, 0.50), (0.47, 0.475),
                         (0.64, 0.50), (0.78, 0.62)]], 7),
           fill=GOLD + (255,), width=max(2, int(0.007 * h * SS)))
    # hood void + almond amber eyes in the shadow
    d.ellipse([P(0.325, 0.095), P(0.615, 0.52)], fill=VOID + (255,))
    d.arc([P(0.31, 0.085), P(0.63, 0.535)], start=135, end=405,
          fill=GOLD + (255,), width=max(3, int(0.009 * h * SS)))
    for ex in (0.412, 0.528):
        cx, cy = P(ex, 0.305)
        r = 0.0135 * h * SS
        d.ellipse([cx - r * 3.4, cy - r * 2.2, cx + r * 3.4, cy + r * 2.2],
                  fill=hx("#ff9d2e") + (80,))
        d.ellipse([cx - r * 1.7, cy - r * 0.62, cx + r * 1.7, cy + r * 0.62],
                  fill=hx("#ffd98a") + (255,))
    crystal(d, *P(0.47, 0.665), 0.034 * h * SS, TEAL)
    img = img.resize((w, h), Image.LANCZOS)
    return img, (0.47 * h, 0.665 * h)


def _traveller_fly(h, rim=hx("#8ef2e2")):
    """Soaring pose, cloak streaming behind. h = sprite height."""
    SS = 2
    w = int(h * 2.05)
    img = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def P(x, y):
        return (x * h * SS, y * h * SS)

    # two cloak ribbons streaming behind, sky showing between them
    for ribbon, col in [
            ([(1.05, 0.52), (0.66, 0.60), (0.30, 0.52), (0.02, 0.66),
              (0.34, 0.74), (0.72, 0.78), (1.08, 0.70)], CLOAK),
            ([(1.02, 0.68), (0.64, 0.82), (0.28, 0.84), (0.06, 0.98),
              (0.42, 0.97), (0.80, 0.92), (1.10, 0.82)],
             mix(CLOAK, (0, 0, 0), 0.25))]:
        pts = smooth_poly([P(x, y) for x, y in ribbon], 7)
        d.polygon([(x - 0.010 * h * SS, y - 0.012 * h * SS) for x, y in pts],
                  fill=rim + (255,))
        d.polygon(pts, fill=col + (255,))
    outline = [(1.38, 0.16), (1.56, 0.20), (1.66, 0.34), (1.63, 0.52),
               (1.50, 0.64), (1.22, 0.72), (0.98, 0.66), (0.96, 0.44),
               (1.10, 0.26), (1.24, 0.18)]
    body = smooth_poly([P(x, y) for x, y in outline], 7)
    rim_pts = [(x - 0.012 * h * SS, y - 0.014 * h * SS) for x, y in body]
    d.polygon(rim_pts, fill=rim + (255,))
    d.polygon(body, fill=CLOAK + (255,))
    cape = smooth_poly([P(x, y) for x, y in
                        [(1.16, 0.30), (1.40, 0.26), (1.58, 0.40),
                         (1.52, 0.58), (1.30, 0.66), (1.12, 0.52)]], 7)
    d.polygon(cape, fill=CLOAK_LIT + (255,))
    d.ellipse([P(1.40, 0.24), P(1.60, 0.52)], fill=VOID + (255,))
    d.arc([P(1.39, 0.23), P(1.61, 0.53)], start=120, end=420,
          fill=GOLD + (255,), width=max(2, int(0.010 * h * SS)))
    d.polygon([P(1.08, 0.42), P(1.42, 0.60), P(1.38, 0.67),
               P(1.04, 0.50)], fill=mix(GOLD, (0, 0, 0), 0.25) + (255,))
    crystal(d, *P(1.24, 0.47), 0.030 * h * SS, TEAL)
    # staff thrust forward
    base, tip = P(1.52, 0.78), P(1.94, 0.30)
    d.line([base, tip], fill=hx("#4a2c14") + (255,),
           width=max(3, int(0.020 * h * SS)))
    cs = 0.070 * h * SS
    crystal(d, tip[0], tip[1] - cs * 0.6, cs, TEAL)
    img = img.resize((w, h), Image.LANCZOS)
    return img, (tip[0] / SS, (tip[1] - cs * 0.6) / SS)


def paste_sprite(img, sprite, cx, feet_y):
    """Paste sprite so its horizontal centre is cx and its base is feet_y.
    Returns the crystal position in image coords if given separately."""
    x = int(cx - sprite.width / 2)
    y = int(feet_y - sprite.height)
    img.paste(sprite, (x, y), sprite)
    return x, y


# --------------------------------------------------------------- scenery ---
def planet(img, cx, cy, r, seed=7, ring=True):
    bands = [hx("#f2d8a7"), hx("#d98cb3"), hx("#9a7fd4"), hx("#f6e3c0"),
             hx("#7fd4c9"), hx("#c97ba8"), hx("#8a6fd0"), hx("#e8c898")]
    dsize = r * 2
    arr = np.zeros((dsize, dsize, 3), dtype=np.float32)
    rng = random.Random(seed)
    edges = sorted(rng.uniform(0, 1) for _ in range(len(bands) - 1))
    for yy in range(dsize):
        t = yy / dsize
        idx = sum(1 for e in edges if t > e)
        arr[yy, :, :] = bands[idx % len(bands)]
    # wavy band boundaries
    y, x = np.mgrid[0:dsize, 0:dsize].astype(np.float32)
    wave = (np.sin(x / r * 3.1 + y / r * 1.3) * 0.012 * r).astype(int)
    arr = np.take_along_axis(arr, np.clip(
        (np.arange(dsize)[:, None] + wave), 0, dsize - 1)[:, :, None], axis=0)
    nx, ny = (x - r) / r, (y - r) / r
    nz = np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 0, 1))
    light = np.clip(0.42 + 0.68 * (-0.45 * nx - 0.55 * ny + 0.70 * nz), 0.34, 1.12)
    arr = np.clip(arr * light[:, :, None], 0, 255).astype(np.uint8)
    disc = Image.fromarray(arr, "RGB").convert("RGBA")
    mask = Image.new("L", (dsize, dsize), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, dsize - 1, dsize - 1], fill=255)
    disc.putalpha(mask.filter(ImageFilter.GaussianBlur(1.2)))

    if ring:
        rw, rh = int(r * 3.5), int(r * 1.5)
        ring_img = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
        rd = ImageDraw.Draw(ring_img)
        ring_cols = [hx("#ffe9b8"), hx("#e8b34b"), hx("#c98bd9"),
                     hx("#f6e3c0"), hx("#9a7fd4")]
        for i in range(9):
            f = 1.28 + i * 0.085
            a = int(215 - i * 16)
            rd.ellipse([rw / 2 - r * f, rh / 2 - r * f * 0.30,
                        rw / 2 + r * f, rh / 2 + r * f * 0.30],
                       outline=ring_cols[i % len(ring_cols)] + (a,),
                       width=max(2, int(r * 0.045)))
        ring_img = ring_img.filter(ImageFilter.GaussianBlur(1.5))
        back = ring_img.copy()
        ImageDraw.Draw(back).rectangle([0, rh // 2, rw, rh], fill=(0, 0, 0, 0))
        front = ring_img.copy()
        ImageDraw.Draw(front).rectangle([0, 0, rw, rh // 2], fill=(0, 0, 0, 0))
        back = back.rotate(16, resample=Image.BICUBIC)
        front = front.rotate(16, resample=Image.BICUBIC)
        img.paste(back, (int(cx - rw / 2), int(cy - rh / 2)), back)
    img.paste(disc, (int(cx - r), int(cy - r)), disc)
    if ring:
        img.paste(front, (int(cx - rw / 2), int(cy - rh / 2)), front)
    return img


def moon(img, cx, cy, r, color=hx("#f6ecd2")):
    layer = Image.new("RGBA", (r * 2, r * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([0, 0, r * 2 - 1, r * 2 - 1], fill=color + (255,))
    rng = random.Random(11)
    for _ in range(10):
        x, y = rng.uniform(r * 0.25, r * 1.75), rng.uniform(r * 0.25, r * 1.75)
        if (x - r) ** 2 + (y - r) ** 2 < (r * 0.85) ** 2:
            cr = rng.uniform(r * 0.04, r * 0.11)
            d.ellipse([x - cr, y - cr, x + cr, y + cr],
                      fill=mix(color, (90, 80, 120), 0.22) + (95,))
    shade = Image.new("RGBA", (r * 2, r * 2), (0, 0, 0, 0))
    ImageDraw.Draw(shade).ellipse([r * 0.55, -r * 0.2, r * 2.4, r * 2.2],
                                  fill=(20, 16, 60, 150))
    shade = shade.filter(ImageFilter.GaussianBlur(r * 0.18))
    layer.alpha_composite(shade)
    mask = Image.new("L", (r * 2, r * 2), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, r * 2 - 1, r * 2 - 1], fill=255)
    layer.putalpha(mask)
    img.paste(layer, (int(cx - r), int(cy - r)), layer)
    return img


def crystal_cluster(img, cx, base_y, scale, seed=3, color=TEAL):
    rng = random.Random(seed)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i in range(7):
        x = cx + rng.uniform(-1, 1) * scale * 1.5
        s = scale * rng.uniform(0.35, 1.0)
        lean = rng.uniform(-0.35, 0.35)
        col = color if i % 3 else hx("#b98cff")
        crystal(d, x + lean * s, base_y - s * 0.8, s, col)
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
              .convert("RGB"), (0, 0))
    add_glow(img, cx, base_y - scale * 0.7, int(scale * 2.6), color, 0.5)
    return img


def floating_island(img, cx, cy, w, seed=5, fall=True):
    rng = random.Random(seed)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    depth = w * rng.uniform(0.85, 1.25)
    rock = [(cx - w / 2, cy), (cx - w * 0.30, cy + depth * 0.45),
            (cx - w * 0.08, cy + depth * 0.8), (cx + w * 0.02, cy + depth),
            (cx + w * 0.16, cy + depth * 0.72), (cx + w * 0.34, cy + depth * 0.4),
            (cx + w / 2, cy)]
    d.polygon(rock, fill=hx("#2c1a52") + (255,))
    d.polygon([(cx - w / 2, cy), (cx + w / 2, cy), (cx + w * 0.34, cy + depth * 0.4),
               (cx + w * 0.02, cy + depth), (cx - w * 0.08, cy + depth * 0.8)],
              fill=hx("#1d1140") + (255,))
    d.ellipse([cx - w / 2, cy - w * 0.09, cx + w / 2, cy + w * 0.09],
              fill=hx("#4a2f86") + (255,))
    d.ellipse([cx - w * 0.42, cy - w * 0.075, cx + w * 0.42, cy + w * 0.05],
              fill=hx("#5d3ea3") + (255,))
    # glowing crystal trees
    for _ in range(max(2, int(w / 70))):
        tx = cx + rng.uniform(-0.38, 0.38) * w
        th = rng.uniform(0.16, 0.34) * w
        d.line([tx, cy - 2, tx, cy - th], fill=hx("#160b30") + (255,), width=4)
        crystal(d, tx, cy - th - 8, th * 0.30,
                TEAL if rng.random() < 0.6 else hx("#ff9dd2"))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
              .convert("RGB"), (0, 0))
    if fall:  # waterfall of light off the rim
        fx = cx + w * 0.30
        strip = Image.new("RGBA", (26, int(depth * 1.5)), (0, 0, 0, 0))
        sd = ImageDraw.Draw(strip)
        for yy in range(strip.height):
            a = int(150 * (1 - yy / strip.height))
            sd.line([3, yy, 23, yy], fill=(140, 240, 255, a))
        strip = strip.filter(ImageFilter.GaussianBlur(5))
        img.paste(Image.alpha_composite(
            img.crop((int(fx - 13), int(cy), int(fx + 13),
                      int(cy + strip.height))).convert("RGBA"),
            strip).convert("RGB"), (int(fx - 13), int(cy)))
    add_glow(img, cx, cy - w * 0.12, int(w * 0.55), hx("#37e0c8"), 0.28)
    return img


def glyphs(img, seed, count, box, color=GOLD, size=26):
    """Scattered invented rune marks (short strokes), never letters."""
    rng = random.Random(seed)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = box
    for _ in range(count):
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        s = size * rng.uniform(0.7, 1.3)
        a = int(rng.uniform(110, 220))
        for _ in range(rng.randint(2, 4)):
            ang = rng.choice([0, 45, 90, 135, 180, 225, 270, 315]) * math.pi / 180
            ln = s * rng.uniform(0.5, 1.0)
            d.line([cx, cy, cx + ln * math.cos(ang), cy + ln * math.sin(ang)],
                   fill=color + (a,), width=3)
        if rng.random() < 0.4:
            d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=color + (a,))
    layer = layer.filter(ImageFilter.GaussianBlur(0.8))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
              .convert("RGB"), (0, 0))
    return img


def rune_ring(size, seed=9, color=hx("#ffd98a"), color2=TEAL):
    """A great circular gate of invented runes; rotate it to animate."""
    SS = 2
    s = size * SS
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = s / 2
    for f, wd, col, a in [(0.485, 7, color, 255), (0.455, 3, color2, 220),
                          (0.375, 4, color, 230), (0.345, 2, color2, 180)]:
        r = s * f
        d.ellipse([c - r, c - r, c + r, c + r], outline=col + (a,),
                  width=int(wd * SS / 2))
    rng = random.Random(seed)
    for i in range(28):  # glyph cells between the rings
        ang = i / 28 * 2 * math.pi
        gx, gy = c + math.cos(ang) * s * 0.415, c + math.sin(ang) * s * 0.415
        gs = s * 0.020
        for _ in range(rng.randint(2, 4)):
            a2 = ang + rng.choice([0, math.pi / 2, math.pi / 4, -math.pi / 4])
            ln = gs * rng.uniform(0.8, 1.6)
            d.line([gx, gy, gx + ln * math.cos(a2), gy + ln * math.sin(a2)],
                   fill=color + (240,), width=max(2, SS))
    for i in range(72):  # tick marks
        ang = i / 72 * 2 * math.pi
        r0, r1 = s * 0.455, s * (0.485 if i % 3 == 0 else 0.470)
        d.line([c + math.cos(ang) * r0, c + math.sin(ang) * r0,
                c + math.cos(ang) * r1, c + math.sin(ang) * r1],
               fill=color2 + (200,), width=max(2, SS))
    for i in range(4):  # cardinal diamonds
        ang = i * math.pi / 2 + math.pi / 4
        gx, gy = c + math.cos(ang) * s * 0.415, c + math.sin(ang) * s * 0.415
        crystal(d, gx, gy, s * 0.026, TEAL)
    glow = img.filter(ImageFilter.GaussianBlur(6 * SS))
    out = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    out.alpha_composite(glow)
    out.alpha_composite(img)
    return out.resize((size, size), Image.LANCZOS)


def pyramid(img, cx, base_y, w, hgt):
    apex = (cx, base_y - hgt)
    left, right = (cx - w / 2, base_y), (cx + w / 2, base_y)
    for poly, stops in [
            ([apex, left, (cx, base_y)],
             [(0, hx("#f4e9ff")), (0.45, hx("#b98cff")), (1, hx("#5d3ea3"))]),
            ([apex, (cx, base_y), right],
             [(0, hx("#ffd9ec")), (0.45, hx("#c95b9d")), (1, hx("#4a1e5e"))])]:
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).polygon(poly, fill=255)
        face = vgrad(stops).convert("RGBA")
        face.putalpha(mask)
        img.paste(Image.alpha_composite(img.convert("RGBA"), face)
                  .convert("RGB"), (0, 0))
    band_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(band_layer)
    for i in range(1, 9):  # chrome banding, kept translucent
        t = i / 9
        y = base_y - hgt * t
        half = w / 2 * (1 - t)
        bd.line([cx - half, y, cx + half, y],
                fill=(255, 255, 255, 105) if i % 2 else hx("#2c1a52") + (110,),
                width=3)
    img.paste(Image.alpha_composite(img.convert("RGBA"), band_layer)
              .convert("RGB"), (0, 0))
    d = ImageDraw.Draw(img)
    d.line([apex, left], fill=(255, 255, 255), width=4)
    d.line([apex, right], fill=hx("#ffd9ec"), width=4)
    d.line([apex, (cx, base_y)], fill=(255, 240, 210), width=3)
    # glowing doorway
    dw, dh = w * 0.13, hgt * 0.30
    door = [(cx - dw / 2, base_y), (cx, base_y - dh), (cx + dw / 2, base_y)]
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).polygon(door, fill=255)
    face = vgrad([(0, (255, 255, 240)), (1, hx("#ff9d2e"))]).convert("RGBA")
    face.putalpha(mask)
    img.paste(Image.alpha_composite(img.convert("RGBA"), face)
              .convert("RGB"), (0, 0))
    add_glow(img, cx, base_y - dh * 0.4, int(w * 0.30), hx("#ffb36b"), 0.75)
    # apex crystal
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    crystal(ImageDraw.Draw(layer), apex[0], apex[1] - 34, 44, hx("#ff9dd2"))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
              .convert("RGB"), (0, 0))
    add_glow(img, apex[0], apex[1] - 34, 190, hx("#ff9dd2"), 0.8)
    return img, apex


def stag(img, cx, cy, scale):
    """The star stag: a constellation beast of light and speckled dark.
    Unit space roughly x -1..1, y -1..1 around (cx, cy)."""
    def P(x, y):
        return (cx + x * scale, cy + y * scale)

    body = [(-0.78, -0.05), (-0.72, -0.28), (-0.40, -0.40), (0.05, -0.42),
            (0.38, -0.38), (0.55, -0.62), (0.66, -0.80), (0.86, -0.86),
            (0.98, -0.78), (0.88, -0.68), (0.70, -0.62), (0.58, -0.34),
            (0.52, -0.05), (0.40, 0.10), (0.05, 0.16), (-0.45, 0.14),
            (-0.74, 0.08)]
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon(smooth_poly([P(x, y) for x, y in body], 6),
              fill=hx("#0d2f33") + (205,))
    # legs: jointed lines of light
    legs = [[(0.42, 0.08), (0.46, 0.48), (0.40, 0.88)],
            [(0.28, 0.12), (0.24, 0.50), (0.30, 0.90)],
            [(-0.58, 0.10), (-0.66, 0.46), (-0.58, 0.88)],
            [(-0.42, 0.13), (-0.38, 0.52), (-0.46, 0.90)]]
    tail = [(-0.78, -0.10), (-0.94, 0.06), (-0.90, 0.30)]
    antlers = [[(0.70, -0.84), (0.60, -1.12), (0.42, -1.34), (0.18, -1.44)],
               [(0.60, -1.12), (0.44, -1.20), (0.26, -1.18)],
               [(0.42, -1.34), (0.30, -1.52), (0.12, -1.58)],
               [(0.78, -0.86), (0.82, -1.16), (0.94, -1.38), (1.10, -1.46)],
               [(0.82, -1.16), (0.98, -1.22), (1.12, -1.18)],
               [(0.94, -1.38), (0.98, -1.58), (1.08, -1.70)]]
    glow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    for chain in legs + [tail] + antlers:
        pts = [P(x, y) for x, y in chain]
        gd.line(pts, fill=TEAL + (255,), width=max(3, int(scale * 0.012)),
                joint="curve")
        d.line(pts, fill=(230, 255, 250, 255),
               width=max(2, int(scale * 0.006)), joint="curve")
    outline = smooth_poly([P(x, y) for x, y in body], 6)
    gd.line(outline + [outline[0]], fill=TEAL + (200,),
            width=max(3, int(scale * 0.010)))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(7))
    img.paste(Image.alpha_composite(img.convert("RGBA"), glow_layer)
              .convert("RGB"), (0, 0))
    # star speckles inside the body + joint stars + eye
    rng = random.Random(21)
    for _ in range(130):
        x, y = rng.uniform(-0.75, 0.55), rng.uniform(-0.40, 0.13)
        px, py = P(x, y)
        r = rng.choice([1, 2, 2, 3])
        d.ellipse([px - r, py - r, px + r, py + r],
                  fill=(255, 255, 255, rng.randint(120, 255)))
    joints = [pt for chain in legs + antlers for pt in chain]
    for x, y in joints:
        px, py = P(x, y)
        r = scale * 0.016
        d.ellipse([px - r, py - r, px + r, py + r], fill=(255, 255, 255, 255))
        d.line([px - r * 2.6, py, px + r * 2.6, py], fill=TEAL + (200,), width=2)
        d.line([px, py - r * 2.6, px, py + r * 2.6], fill=TEAL + (200,), width=2)
    ex, ey = P(0.80, -0.77)
    r = scale * 0.020
    d.ellipse([ex - r, ey - r, ex + r, ey + r], fill=hx("#ffd98a") + (255,))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
              .convert("RGB"), (0, 0))
    add_glow(img, cx, cy - scale * 0.3, int(scale * 1.15), hx("#1d7a6e"), 0.55)
    return img


def aurora(img, t, bands):
    """Animated aurora ribbons screened over img. bands: [(base_y, color, amp, phase)]"""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for base_y, color, amp, phase in bands:
        top = []
        for x in range(-40, W + 41, 12):
            y = base_y + math.sin(x * 0.0062 + phase + t * 0.55) * amp + \
                math.sin(x * 0.016 - phase - t * 0.9) * amp * 0.34
            top.append((x, y))
        # curtain: bright lower edge, rays fading upward
        for k in range(6):
            lift = k * 30
            poly = [(x, y - lift) for x, y in top] + \
                   [(x, y - lift + 46) for x, y in reversed(top)]
            d.polygon(poly, fill=color + (max(16, 104 - k * 17),))
    layer = layer.filter(ImageFilter.GaussianBlur(11))
    arr = np.asarray(layer).astype(np.float32)
    fade = np.clip(1.15 - np.arange(H, dtype=np.float32) / (H * 0.78), 0, 1)
    arr[:, :, 3] *= fade[:, None]
    return screen_rgba(img, Image.fromarray(arr.astype(np.uint8), "RGBA"))


def rays_sprite(size, color=hx("#ffe9b8"), n=12):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = size / 2
    for i in range(n):
        ang = i / n * 2 * math.pi
        ln = size * (0.48 if i % 2 == 0 else 0.34)
        wdt = size * 0.016
        px, py = math.cos(ang + math.pi / 2), math.sin(ang + math.pi / 2)
        d.polygon([(c + px * wdt, c + py * wdt), (c - px * wdt, c - py * wdt),
                   (c + math.cos(ang) * ln, c + math.sin(ang) * ln)],
                  fill=color + (120,))
    return img.filter(ImageFilter.GaussianBlur(4))


# ---------------------------------------------------------------- scenes ---
def _subtitle(img, text, y, size=34, color=hx("#ffe9b8"), tracking_ratio=0.42):
    fnt, size, tracking = fit_font("sans_bold", text, 940, tracking_ratio, size)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_tracked(d, W / 2 + 2, y + 2, text, fnt, tracking, (10, 4, 24, 220))
    draw_tracked(d, W / 2, y, text, fnt, tracking, color + (255,))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
              .convert("RGB"), (0, 0))
    return img


def _cliff(img, color=hx("#170b33"), rim=hx("#ffb36b")):
    pts = [(0, H), (0, 1630), (170, 1570), (330, 1505), (470, 1525),
           (565, 1605), (625, 1760), (665, H)]
    d = ImageDraw.Draw(img)
    d.polygon(pts, fill=color)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).line(pts[1:6], fill=rim + (210,), width=4)
    layer = layer.filter(ImageFilter.GaussianBlur(2))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
              .convert("RGB"), (0, 0))
    return img


def _pulse(point, radius, color, phase=0.0, base=0.55):
    def overlay(img, p, t, xf, s):
        cx, cy = xf(*point)
        k = base + 0.30 * math.sin(t * 2.4 + phase)
        add_glow(img, cx, cy, radius * s * (0.92 + 0.10 * math.sin(t * 2.4 + phase)),
                 color, k)
        return img
    return overlay


def scene1():
    img = vgrad([(0, hx("#07031c")), (0.38, hx("#241058")),
                 (0.62, hx("#4a1e78")), (0.80, hx("#8a2f7a")),
                 (0.92, hx("#c65b7c")), (1, hx("#2a0f3a"))])
    img = nebula(img, [(240, 420, 420, 260, hx("#3d1a8a")),
                       (880, 300, 380, 240, hx("#0f4a5e")),
                       (700, 1150, 460, 300, hx("#5e1a6e"))], 0.8)
    img = starfield(img, 101, 460, ymax=1520)
    add_glow(img, 540, 845, 620, hx("#6e3ac9"), 0.55)
    img = planet(img, 540, 845, 312)
    img = ridge(img, 31, 1470, 55, hx("#2c1452"), rim=hx("#b98cff"))
    img = _cliff(img)
    img = crystal_cluster(img, 205, 1615, 46, seed=4)
    img = crystal_cluster(img, 575, 1685, 32, seed=6, color=hx("#b98cff"))
    sprite, cry = _traveller_stand(440)
    ox, oy = paste_sprite(img, sprite, 420, 1572)
    cry_pt = (ox + cry[0], oy + cry[1])
    add_glow(img, cry_pt[0], cry_pt[1], 120, TEAL, 0.8)
    title = chrome_title("ASTRAL AGE", 950)
    img.paste(title, ((W - title.width) // 2, 92), title)
    img = _subtitle(img, "ONE MINUTE OF STAR MAGIC", 92 + title.height - 18)
    img = vignette(img)

    def overlay(im, p, t, xf, s):
        im = _pulse(cry_pt, 130, TEAL)(im, p, t, xf, s)
        if 0.52 < p < 0.86:  # a shooting star crosses the planet
            q = (p - 0.52) / 0.34
            x = 120 + q * 760
            y = 520 + q * 300
            sx, sy = xf(x, y)
            d = ImageDraw.Draw(im)
            for i in range(14):
                f = i / 14
                d.line([sx - f * 190 * s, sy - f * 75 * s,
                        sx - (f + 0.07) * 190 * s, sy - (f + 0.07) * 75 * s],
                       fill=mix((255, 255, 255), hx("#241058"), f),
                       width=max(1, int(4 * (1 - f))))
            add_glow(im, sx, sy, 46 * s, (255, 255, 255), 0.9)
        return im

    return dict(static=img, overlay=overlay, zoom=(1.0, 1.055),
                focus=(540, 900), motes=(201, hx("#ffd98a")))


def scene2():
    img = vgrad([(0, hx("#12062e")), (0.5, hx("#2c1058")),
                 (1, hx("#0d2b3a"))])
    img = nebula(img, [(170, 700, 420, 520, hx("#0f4a5e")),
                       (920, 620, 400, 500, hx("#5e1a6e")),
                       (540, 1650, 560, 320, hx("#2c1a7a"))], 0.85)
    img = starfield(img, 102, 320)
    # great halo disc behind the hood
    add_glow(img, 540, 850, 660, hx("#c98a2d"), 0.75)
    yy, xx = np.mgrid[0:860, 0:860].astype(np.float32)
    dist = np.sqrt((xx - 430) ** 2 + (yy - 430) ** 2) / 400
    stops = [(0, hx("#fff6dc")), (0.7, hx("#f2d8a7")), (1, hx("#d9a84e"))]
    arr = np.zeros((860, 860, 4), dtype=np.uint8)
    for i in range(3):
        lut = np.array([grad_color(stops, v / 255)[i] for v in range(256)],
                       dtype=np.uint8)
        arr[:, :, i] = lut[np.clip(dist * 255, 0, 255).astype(int)]
    arr[:, :, 3] = np.where(dist <= 1.0, 240, 0).astype(np.uint8)
    halo = Image.fromarray(arr, "RGBA")
    hd = ImageDraw.Draw(halo)
    hd.ellipse([30, 30, 830, 830], outline=GOLD + (255,), width=6)
    hd.ellipse([58, 58, 802, 802], outline=hx("#b97e26") + (170,), width=3)
    hd.ellipse([6, 6, 854, 854], outline=hx("#ffd98a") + (140,), width=2)
    halo = halo.filter(ImageFilter.GaussianBlur(1.5))
    img.paste(halo, (540 - 430, 850 - 430), halo)
    img = glyphs(img, 41, 16, (40, 240, 1040, 1500), size=30)
    sprite, _ = _traveller_bust(1180)
    paste_sprite(img, sprite, 540, 1770)
    img = caption(img, "THE TRAVELLER WAKES", y=1802, size=34)
    img = vignette(img)

    ring = rune_ring(880, seed=12)
    cry_layer = Image.new("RGBA", (340, 420), (0, 0, 0, 0))
    cd = ImageDraw.Draw(cry_layer)
    crystal(cd, 170, 200, 105, TEAL)
    for ang, dist, ss in [(0.4, 150, 30), (2.4, 158, 24), (4.2, 146, 36),
                          (5.5, 160, 20)]:
        crystal(cd, 170 + math.cos(ang) * dist, 200 + math.sin(ang) * dist * 0.8,
                ss, hx("#b98cff") if ss % 2 else TEAL)

    def overlay(im, p, t, xf, s):
        cx, cy = xf(540, 1515 + math.sin(t * 1.6) * 14)
        rsize = int(470 * s)
        rot = ring.rotate(-t * 9, resample=Image.BICUBIC)
        rot = rot.resize((rsize, rsize), Image.LANCZOS)
        im.paste(rot, (int(cx - rsize / 2), int(cy - rsize / 2)), rot)
        csize = int(340 * s * (1 + 0.03 * math.sin(t * 2.4)))
        cry = cry_layer.resize((csize, int(csize * 420 / 340)), Image.LANCZOS)
        im.paste(cry, (int(cx - cry.width / 2), int(cy - cry.height / 2)), cry)
        add_glow(im, cx, cy, 240 * s, TEAL, 0.62 + 0.22 * math.sin(t * 2.4))
        return im

    return dict(static=img, overlay=overlay, zoom=(1.05, 1.0),
                focus=(540, 920), motes=(202, hx("#8ef2e2")))


def scene3():
    img = vgrad([(0, hx("#0a2e4a")), (0.45, hx("#14586e")),
                 (0.75, hx("#3a2a7a")), (1, hx("#1a0f3a"))])
    img = nebula(img, [(260, 380, 440, 260, hx("#0f6e7a")),
                       (850, 1250, 460, 320, hx("#3d1a8a"))], 0.8)
    img = starfield(img, 103, 280, ymax=1150)
    add_glow(img, 815, 400, 340, hx("#cfe8ff"), 0.7)
    img = moon(img, 815, 400, 165)
    clouds = Image.new("RGBA", img.size, (0, 0, 0, 0))
    cd = ImageDraw.Draw(clouds)
    rng = random.Random(55)
    for cy in (640, 1190, 1540, 1760):
        for _ in range(7):
            cx = rng.uniform(-80, W + 80)
            rx, ry = rng.uniform(180, 380), rng.uniform(26, 52)
            cd.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
                       fill=(220, 240, 255, 52))
    clouds = clouds.filter(ImageFilter.GaussianBlur(34))
    img.paste(Image.alpha_composite(img.convert("RGBA"), clouds)
              .convert("RGB"), (0, 0))
    img = floating_island(img, 205, 740, 300, seed=5)
    img = floating_island(img, 875, 1010, 370, seed=6)
    img = floating_island(img, 320, 1360, 450, seed=7)
    img = floating_island(img, 885, 1585, 300, seed=8)
    img = floating_island(img, 150, 1700, 235, seed=9)
    img = caption(img, "ACROSS THE VIOLET SEA", y=1796)
    img = vignette(img)

    sprite, cry = _traveller_fly(310)

    def overlay(im, p, t, xf, s):
        cx = 455 + math.sin(t * 0.7) * 26
        cy = 955 + math.sin(t * 1.5) * 20
        sx, sy = xf(cx, cy)
        sp = sprite.resize((int(sprite.width * s), int(sprite.height * s)),
                           Image.LANCZOS)
        im.paste(sp, (int(sx - sp.width / 2), int(sy - sp.height / 2)), sp)
        gx, gy = sx - sp.width / 2 + cry[0] * s, sy - sp.height / 2 + cry[1] * s
        add_glow(im, gx, gy, 130 * s, TEAL, 0.75 + 0.2 * math.sin(t * 2.6))
        # sparkle trail streaming from the cloak
        rng = random.Random(77)
        d = ImageDraw.Draw(im)
        for i in range(26):
            f = ((t * 0.55 + rng.random()) % 1.0)
            tx = sx - sp.width * 0.42 - f * 330 * s
            ty = sy + sp.height * 0.18 + math.sin(f * 9 + i) * 26 * s \
                + rng.uniform(-16, 16)
            r = max(1.0, (1 - f) * 4.5 * s)
            d.ellipse([tx - r, ty - r, tx + r, ty + r],
                      fill=mix(hx("#8ef2e2"), hx("#14586e"), f))
        return im

    return dict(static=img, overlay=overlay, zoom=(1.0, 1.05),
                focus=(540, 960), motes=(203, hx("#bfeaff")))


def scene4():
    img = vgrad([(0, hx("#1a0530")), (0.4, hx("#4a1160")),
                 (0.72, hx("#8a2f6e")), (1, hx("#2c0f3a"))])
    img = nebula(img, [(540, 480, 620, 380, hx("#6e1a5e")),
                       (160, 1100, 380, 420, hx("#2c1a7a"))], 0.85)
    img = starfield(img, 104, 400, ymax=1400)
    add_glow(img, 178, 332, 170, hx("#ffe9b8"), 0.7)
    img = moon(img, 178, 332, 72)
    add_glow(img, 908, 252, 120, hx("#ff9dd2"), 0.7)
    img = moon(img, 908, 252, 48, color=hx("#f2c9dd"))
    img = ridge(img, 61, 1590, 42, hx("#33154f"), rim=hx("#ff9dd2"))
    img, apex = pyramid(img, 540, 1520, 900, 820)
    # obelisks
    for ox in (138, 942):
        d = ImageDraw.Draw(img)
        d.polygon([(ox - 34, 1570), (ox - 24, 1160), (ox, 1105),
                   (ox + 24, 1160), (ox + 34, 1570)], fill=hx("#200c38"))
        d.line([(ox - 24, 1160), (ox - 34, 1570)], fill=hx("#ff9dd2"), width=3)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        crystal(ImageDraw.Draw(layer), ox, 1078, 30, hx("#ff9dd2"))
        img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
                  .convert("RGB"), (0, 0))
        add_glow(img, ox, 1078, 95, hx("#ff9dd2"), 0.7)
    img = glyphs(img, 43, 10, (90, 1180, 190, 1500), size=20)
    img = glyphs(img, 44, 10, (895, 1180, 995, 1500), size=20)
    img = ridge(img, 62, 1735, 38, hx("#200c38"), rim=hx("#c95b9d"))
    sprite, cry = _traveller_stand(175, rim=hx("#ff9dd2"))
    ox, oy = paste_sprite(img, sprite, 540, 1578)
    cry_pt = (ox + cry[0], oy + cry[1])
    add_glow(img, cry_pt[0], cry_pt[1], 62, TEAL, 0.85)
    img = caption(img, "THE CHROME PYRAMID", y=1796)
    img = vignette(img)

    def overlay(im, p, t, xf, s):
        # beam from the apex crystal to the sky
        ax, ay = xf(apex[0], apex[1] - 34)
        flick = 0.75 + 0.25 * math.sin(t * 7.0) * math.sin(t * 2.3)
        beam = Image.new("RGBA", im.size, (0, 0, 0, 0))
        bd = ImageDraw.Draw(beam)
        bd.polygon([(ax - 13 * s, ay), (ax + 13 * s, ay),
                    (ax + 74 * s, -20), (ax - 74 * s, -20)],
                   fill=(255, 205, 240, int(120 * flick)))
        bd.polygon([(ax - 5 * s, ay), (ax + 5 * s, ay),
                    (ax + 26 * s, -20), (ax - 26 * s, -20)],
                   fill=(255, 255, 255, int(170 * flick)))
        beam = beam.filter(ImageFilter.GaussianBlur(9))
        im.paste(Image.alpha_composite(im.convert("RGBA"), beam)
                 .convert("RGB"), (0, 0))
        add_glow(im, ax, ay, 200 * s, hx("#ff9dd2"), 0.65 * flick + 0.2)
        return im

    return dict(static=img, overlay=overlay, zoom=(1.05, 1.0),
                focus=(540, 1000), motes=(204, hx("#ffb8dd")))


def scene5():
    img = vgrad([(0, hx("#050218")), (0.55, hx("#1c0b45")),
                 (1, hx("#0a2438"))])
    img = nebula(img, [(200, 500, 420, 460, hx("#2c1a7a")),
                       (900, 1400, 420, 420, hx("#0f4a5e"))], 0.85)
    img = starfield(img, 105, 540)
    # portal disc: radial teal heart to violet rim, spiral arms
    cx, cy, r = 540, 880, 398
    dsize = r * 2
    y, x = np.mgrid[0:dsize, 0:dsize].astype(np.float32)
    dist = np.sqrt((x - r) ** 2 + (y - r) ** 2) / r
    stops = [(0, hx("#d8fff6")), (0.25, hx("#37e0c8")), (0.55, hx("#1a6e8a")),
             (0.82, hx("#3d2470")), (1, hx("#160a38"))]
    arr = np.zeros((dsize, dsize, 3), dtype=np.float32)
    for i in range(3):
        lut = np.array([grad_color(stops, v / 255)[i] for v in range(256)],
                       dtype=np.float32)
        arr[:, :, i] = lut[np.clip(dist * 255, 0, 255).astype(int)]
    disc = Image.fromarray(arr.astype(np.uint8), "RGB").convert("RGBA")
    mask = Image.new("L", (dsize, dsize), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, dsize - 1, dsize - 1], fill=255)
    disc.putalpha(mask.filter(ImageFilter.GaussianBlur(2)))
    img.paste(disc, (cx - r, cy - r), disc)
    spiral = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(spiral)
    for arm in range(3):
        pts = []
        for i in range(140):
            f = i / 139
            ang = arm * 2.094 + f * 5.2
            rr = 26 + f * (r - 60)
            pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
        sd.line(pts, fill=(255, 240, 200, 150), width=7)
    spiral = spiral.filter(ImageFilter.GaussianBlur(6))
    img.paste(Image.alpha_composite(img.convert("RGBA"), spiral)
              .convert("RGB"), (0, 0))
    add_glow(img, cx, cy, 330, TEAL, 0.65)
    # broken pillars
    for px, flip in [(96, 1), (984, -1)]:
        d = ImageDraw.Draw(img)
        d.rectangle([px - 46, 760, px + 46, 1700], fill=hx("#241254"))
        d.rectangle([px - 62, 700, px + 62, 762], fill=hx("#33196e"))
        d.rectangle([px - 62, 1640, px + 62, 1700], fill=hx("#33196e"))
        d.line([px - 46 * flip, 762, px - 46 * flip, 1640],
               fill=TEAL, width=3)
    img = glyphs(img, 45, 12, (58, 820, 140, 1580), size=20, color=TEAL)
    img = glyphs(img, 46, 12, (945, 820, 1025, 1580), size=20, color=TEAL)
    img = ridge(img, 63, 1675, 34, hx("#140833"), rim=TEAL)
    sprite, cry = _traveller_stand(335, raised=True, rim=hx("#8ef2e2"))
    ox, oy = paste_sprite(img, sprite, 505, 1735)
    cry_pt = (ox + cry[0], oy + cry[1])
    add_glow(img, cry_pt[0], cry_pt[1], 115, TEAL, 0.85)
    img = caption(img, "THE GATE OF RUNES", y=1806, size=34)
    img = vignette(img)

    ring = rune_ring(960, seed=9)

    def overlay(im, p, t, xf, s):
        gx, gy = xf(cx, cy)
        rsize = int(945 * s)
        rot = ring.rotate(t * 7.5, resample=Image.BICUBIC)
        rot = rot.resize((rsize, rsize), Image.LANCZOS)
        im.paste(rot, (int(gx - rsize / 2), int(gy - rsize / 2)), rot)
        add_glow(im, gx, gy, 300 * s, TEAL, 0.45 + 0.18 * math.sin(t * 2.2))
        px, py = xf(*cry_pt)
        add_glow(im, px, py, 125 * s, TEAL, 0.6 + 0.25 * math.sin(t * 2.6))
        return im

    return dict(static=img, overlay=overlay, zoom=(1.0, 1.055),
                focus=(540, 900), motes=(205, hx("#8ef2e2")))


def scene6():
    img = vgrad([(0, hx("#02181f")), (0.5, hx("#0a3440")),
                 (0.82, hx("#14504a")), (1, hx("#081c26"))])
    img = nebula(img, [(300, 420, 480, 340, hx("#0f5e4a")),
                       (850, 900, 420, 420, hx("#6e5a1a"))], 0.8)
    img = starfield(img, 106, 580, ymax=1650)
    # milky-way band
    band = Image.new("RGBA", img.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(band)
    rng = random.Random(88)
    for _ in range(900):
        f = rng.random()
        bx = 60 + f * 960 + rng.gauss(0, 60)
        by = 260 + f * 820 + rng.gauss(0, 60)
        r = rng.choice([1, 1, 2])
        bd.ellipse([bx - r, by - r, bx + r, by + r],
                   fill=(230, 255, 245, rng.randint(50, 170)))
    band = band.filter(ImageFilter.GaussianBlur(3))
    img.paste(Image.alpha_composite(img.convert("RGBA"), band)
              .convert("RGB"), (0, 0))
    img = stag(img, 540, 905, 425)
    img = ridge(img, 64, 1655, 30, hx("#06222a"), rim=TEAL)
    # pine forest, two rows
    for row, (base, hmin, hmax, col) in enumerate(
            [(1780, 150, 240, hx("#0a2e33")), (1920, 210, 330, hx("#04141a"))]):
        rng = random.Random(90 + row)
        d = ImageDraw.Draw(img)
        x = -30
        while x < W + 30:
            pw = rng.uniform(56, 96)
            ph = rng.uniform(hmin, hmax)
            for k in range(3):
                f = k / 3
                d.polygon([(x + pw * f * 0.5, base - ph * f),
                           (x + pw * (1 - f * 0.5), base - ph * f),
                           (x + pw / 2, base - ph * (f + 0.42))], fill=col)
            x += pw * rng.uniform(0.55, 0.8)
    sprite, cry = _traveller_stand(268, rim=hx("#8ef2e2"))
    ox, oy = paste_sprite(img, sprite, 295, 1728)
    cry_pt = (ox + cry[0], oy + cry[1])
    add_glow(img, cry_pt[0], cry_pt[1], 78, TEAL, 0.85)
    img = crystal_cluster(img, 845, 1725, 30, seed=8)
    img = caption(img, "THE STAR STAG", y=1806, size=34)
    img = vignette(img)

    def overlay(im, p, t, xf, s):
        gx, gy = xf(540, 770)
        add_glow(im, gx, gy, 430 * s, hx("#1d9a7e"),
                 0.34 + 0.13 * math.sin(t * 1.8))
        rng = random.Random(int(t * 3) + 500)  # twinkles on the stag
        d = ImageDraw.Draw(im)
        for _ in range(9):
            tx, ty = xf(rng.uniform(150, 930), rng.uniform(220, 1250))
            ln = rng.uniform(8, 20) * s
            d.line([tx - ln, ty, tx + ln, ty], fill=(255, 255, 255), width=2)
            d.line([tx, ty - ln, tx, ty + ln], fill=(255, 255, 255), width=2)
        return im

    return dict(static=img, overlay=overlay, zoom=(1.05, 1.0),
                focus=(540, 880), motes=(206, hx("#c9ffd9")))


def scene7():
    img = vgrad([(0, hx("#0a0630")), (0.5, hx("#241058")),
                 (0.8, hx("#5e2a6e")), (1, hx("#1a0b33"))])
    img = nebula(img, [(240, 500, 440, 400, hx("#2c1a7a")),
                       (880, 420, 400, 360, hx("#0f4a5e"))], 0.8)
    img = starfield(img, 107, 500, ymax=1450)
    add_glow(img, 540, 1480, 720, hx("#ff9d2e"), 0.6)
    sun = Image.new("RGBA", (440, 440), (0, 0, 0, 0))
    ImageDraw.Draw(sun).ellipse([10, 10, 430, 430], fill=hx("#ffe9b8") + (235,))
    sun = sun.filter(ImageFilter.GaussianBlur(6))
    img.paste(sun, (540 - 220, 1470 - 220), sun)
    peak = [(0, H), (0, 1710), (235, 1565), (400, 1425), (540, 1335),
            (680, 1425), (850, 1585), (W, 1730), (W, H)]
    d = ImageDraw.Draw(img)
    d.polygon(peak, fill=hx("#160a30"))
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).line(peak[1:8], fill=hx("#ffb36b") + (215,), width=4)
    layer = layer.filter(ImageFilter.GaussianBlur(2))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer)
              .convert("RGB"), (0, 0))
    img = crystal_cluster(img, 330, 1505, 34, seed=13)
    img = crystal_cluster(img, 770, 1545, 28, seed=14, color=hx("#ff9dd2"))
    sprite, cry = _traveller_stand(465, raised=True)
    ox, oy = paste_sprite(img, sprite, 495, 1392)
    cry_pt = (ox + cry[0], oy + cry[1])
    add_glow(img, cry_pt[0], cry_pt[1], 150, TEAL, 0.9)
    img = caption(img, "THE AURORA RITE", y=1806, size=34)
    img = vignette(img)

    rays = rays_sprite(760)

    def overlay(im, p, t, xf, s):
        im = aurora(im, t, [(265, hx("#2effa8"), 96, 0.0),
                            (455, hx("#25c8e8"), 112, 2.1),
                            (655, hx("#ff7ad9"), 86, 4.2)])
        gx, gy = xf(*cry_pt)
        rsize = int(545 * s)
        rot = rays.rotate(t * 11, resample=Image.BICUBIC)
        rot = rot.resize((rsize, rsize), Image.LANCZOS)
        im.paste(rot, (int(gx - rsize / 2), int(gy - rsize / 2)), rot)
        add_glow(im, gx, gy, 210 * s, TEAL, 0.7 + 0.25 * math.sin(t * 2.8))
        # star-wave bursting from the crystal
        rng = random.Random(99)
        d = ImageDraw.Draw(im)
        for i in range(42):
            ang = rng.uniform(0, 2 * math.pi)
            f = (t * 0.34 + rng.random()) % 1.0
            rr = f * 520 * s
            tx, ty = gx + math.cos(ang) * rr, gy + math.sin(ang) * rr * 0.82
            r = max(1.0, (1 - f) * 5 * s)
            d.ellipse([tx - r, ty - r, tx + r, ty + r],
                      fill=mix((255, 255, 255), hx("#5e2a6e"), f))
        return im

    return dict(static=img, overlay=overlay, zoom=(1.0, 1.05),
                focus=(540, 1020), motes=(207, hx("#ffd98a")))


def scene8():
    img = vgrad([(0, hx("#2a1050")), (0.35, hx("#6e2a6e")),
                 (0.62, hx("#c65b7c")), (0.82, hx("#f2a65a")),
                 (1, hx("#3a1638"))])
    img = nebula(img, [(240, 340, 420, 260, hx("#5e1a6e")),
                       (880, 520, 400, 300, hx("#8a2f4a"))], 0.75)
    img = starfield(img, 108, 220, ymax=820, bright=0.8)
    add_glow(img, 540, 640, 500, hx("#ffb36b"), 0.55)
    img = planet(img, 540, 640, 252, seed=17)
    img = floating_island(img, 148, 905, 185, seed=15, fall=False)
    img = floating_island(img, 932, 995, 215, seed=16, fall=False)
    img = ridge(img, 65, 1500, 48, hx("#4a1e4e"), rim=hx("#ffb36b"))
    img = _cliff(img, color=hx("#241036"), rim=hx("#ffd98a"))
    img = crystal_cluster(img, 205, 1615, 40, seed=18, color=hx("#ffb36b"))
    sprite, cry = _traveller_stand(252, rim=hx("#ffd98a"))
    ox, oy = paste_sprite(img, sprite, 398, 1618)
    cry_pt = (ox + cry[0], oy + cry[1])
    add_glow(img, cry_pt[0], cry_pt[1], 88, TEAL, 0.85)
    title = chrome_title("ASTRAL AGE", 880)
    ty = 1002
    img.paste(title, ((W - title.width) // 2, ty), title)
    img = _subtitle(img, "EPISODE I", ty + title.height - 6, size=40)
    img = _subtitle(img, "TO BE CONTINUED", ty + title.height + 62, size=30,
                    color=hx("#fff3e0"), tracking_ratio=0.5)
    img = vignette(img)
    return dict(static=img, overlay=_pulse(cry_pt, 100, TEAL),
                zoom=(1.055, 1.0), focus=(540, 950),
                motes=(208, hx("#ffe9b8")))


SCENE_BUILDERS = [scene1, scene2, scene3, scene4, scene5, scene6, scene7,
                  scene8]


# ----------------------------------------------------------------- audio ---
def synth_audio(path):
    """Original New Age score: slow synth pads, pentatonic arpeggio with
    echo, sparse star shimmer. Composed and synthesised here."""
    sr = 44100
    n = int(sr * DUR)
    t = np.arange(n) / sr
    left = np.zeros(n)
    right = np.zeros(n)
    chords = [  # Am(add9), Fmaj7, Cmaj9, G6 - one per two acts
        [110.00, 164.81, 246.94, 261.63, 329.63],
        [87.31, 130.81, 164.81, 220.00, 261.63],
        [130.81, 196.00, 246.94, 293.66, 329.63],
        [98.00, 146.83, 246.94, 329.63, 392.00],
    ]
    seg = DUR / len(chords)
    for ci, chord in enumerate(chords):
        start = int(ci * seg * sr)
        length = int(seg * sr) + sr  # 1 s overlap tail
        tt = np.arange(length) / sr
        env = np.minimum(tt / 2.6, 1.0) * np.exp(-np.maximum(tt - seg, 0) / 1.1)
        env *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.07 * tt + ci)
        for fi, freq in enumerate(chord):
            gain = 0.16 / (1 + fi * 0.55)
            for chan, detune in ((0, 1.0), (1, 1.0016)):
                wave_ = (np.sin(2 * np.pi * freq * detune * tt) +
                         0.38 * np.sin(2 * np.pi * freq * 2 * detune * tt) +
                         0.14 * np.sin(2 * np.pi * freq * 3 * detune * tt))
                sig = gain * env * wave_
                end = min(start + length, n)
                if chan == 0:
                    left[start:end] += sig[:end - start]
                else:
                    right[start:end] += sig[:end - start]
    # arpeggio: A-minor pentatonic plucks, echoing
    scale = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00, 1046.50]
    rng = random.Random(4242)
    arp_l, arp_r = np.zeros(n), np.zeros(n)
    idx = 2
    step = 0.5
    for beat in range(int(DUR / step)):
        idx = max(0, min(len(scale) - 1, idx + rng.choice([-2, -1, -1, 1, 1, 2])))
        freq = scale[idx]
        start = int(beat * step * sr)
        length = int(1.6 * sr)
        tt = np.arange(length) / sr
        pluck = (np.sin(2 * np.pi * freq * tt) +
                 0.45 * np.sin(2 * np.pi * freq * 2 * tt) +
                 0.18 * np.sin(2 * np.pi * freq * 3 * tt)) * \
            np.exp(-tt * 3.4) * (0.20 if beat % 2 == 0 else 0.13)
        pan = 0.5 + 0.32 * math.sin(beat * 1.7)
        end = min(start + length, n)
        arp_l[start:end] += pluck[:end - start] * (1 - pan)
        arp_r[start:end] += pluck[:end - start] * pan
    for delay, gain in ((0.375, 0.36), (0.75, 0.18)):
        d = int(delay * sr)
        arp_l[d:] += arp_l[:-d] * gain
        arp_r[d:] += arp_r[:-d] * gain
    left += arp_l
    right += arp_r
    # star shimmer: sparse high glissandi
    for _ in range(26):
        start = int(rng.uniform(1, DUR - 2) * sr)
        length = int(1.1 * sr)
        tt = np.arange(length) / sr
        f0 = rng.choice([1567.98, 1760.00, 2093.00, 2637.02])
        phase = 2 * np.pi * f0 * (tt + 0.06 * tt ** 2)
        sig = 0.035 * np.sin(phase) * np.sin(np.pi * tt / 1.1) ** 2
        end = min(start + length, n)
        left[start:end] += sig[:end - start]
        right[start:end] += sig[:end - start] * 0.8
    # gentle master fade + soft clip + normalise
    fade = np.minimum(t / 1.2, 1.0) * np.minimum((DUR - t) / 2.4, 1.0)
    left = np.tanh(left * fade * 1.15)
    right = np.tanh(right * fade * 1.15)
    peak = max(np.abs(left).max(), np.abs(right).max(), 1e-6)
    stereo = np.stack([left, right], axis=1) * (0.86 / peak)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- render ---
def render_frame(scene, p, t):
    s0, s1 = scene["zoom"]
    s = s0 + (s1 - s0) * p
    cw, ch = W / s, H / s
    fx, fy = scene["focus"]
    ox = min(max(fx - cw / 2, 0), W - cw)
    oy = min(max(fy - ch / 2, 0), H - ch)
    frame = scene["static"].crop((int(ox), int(oy), int(ox + cw), int(oy + ch)))
    frame = frame.resize((W, H), Image.LANCZOS)

    def xf(x, y):
        return ((x - ox) * s, (y - oy) * s)

    if scene["overlay"]:
        frame = scene["overlay"](frame, p, t, xf, s)
    # rising star-motes
    seed, color = scene["motes"]
    rng = random.Random(seed)
    d = ImageDraw.Draw(frame)
    for i in range(64):
        mx = rng.uniform(0, W)
        my0 = rng.uniform(0, H)
        speed = rng.uniform(16, 46)
        size = rng.uniform(1.2, 3.4)
        phase = rng.uniform(0, 6.28)
        my = (my0 - t * speed) % H
        tw = 0.45 + 0.55 * abs(math.sin(t * 1.7 + phase))
        d.ellipse([mx - size, my - size, mx + size, my + size],
                  fill=mix(hx("#1a0f3a"), color, tw))
    return frame


def main():
    scenes = []
    for i, build in enumerate(SCENE_BUILDERS):
        print(f"painting act {i + 1}/8 ...", flush=True)
        scenes.append(build())

    if "--stills" in sys.argv:  # preview the judged sheet without encoding
        tiles = []
        for i, scene in enumerate(scenes):
            frame = render_frame(scene, 0.5, i * SCENE_S + SCENE_S / 2)
            frame.save(os.path.join(HERE, f"preview-{i}.png"))
            tiles.append(frame.resize((270, 480), Image.LANCZOS))
        sheet = Image.new("RGB", (270 * 4 + 12, 480 * 2 + 4), (0, 0, 0))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % 4) * 274, (i // 4) * 484))
        sheet.save(os.path.join(HERE, "preview-sheet.jpg"), quality=88)
        print("wrote preview-*.png and preview-sheet.jpg")
        return

    audio_path = os.path.join(HERE, ".astral-score.wav")
    print("synthesising score ...", flush=True)
    synth_audio(audio_path)
    out_path = os.path.join(HERE, "video.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-i", audio_path,
           "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "160k",
           "-t", str(DUR), "-movflags", "+faststart", out_path]
    print("rendering + encoding video.mp4 ...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames_per_scene = int(SCENE_S * FPS)
    prev_last = None
    try:
        for i, scene in enumerate(scenes):
            for f in range(frames_per_scene):
                p = f / (frames_per_scene - 1)
                t = i * SCENE_S + f / FPS
                frame = render_frame(scene, p, t)
                if prev_last is not None and f < 12:  # cross-fade
                    frame = Image.blend(prev_last, frame, (f + 1) / 13)
                if f == frames_per_scene - 1:
                    prev_last = frame.copy()
                proc.stdin.write(frame.tobytes())
            print(f"  act {i + 1}/8 done", flush=True)
    finally:
        proc.stdin.close()
    proc.wait()
    os.remove(audio_path)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed with {proc.returncode}")
    size = os.path.getsize(out_path)
    print(f"video.mp4 written: {DUR:.0f}s, {W}x{H}, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
