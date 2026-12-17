#!/usr/bin/env python3
"""A tiny flour-dusted robot proudly hoisting a hilariously lopsided loaf.

Pure-stdlib programmatic drawing: a small supersampling rasterizer
(ellipses, scanline polygons, thick polylines, cubic beziers, alpha
blending, seeded speckles) renders the scene at 2048x2048, box-downscales
to 1024x1024, and writes a PNG to /output/entry.png using zlib/struct.
No image assets, no third-party libraries, no network.

The one comic idea: the loaf came out wildly uneven -- one end ballooned
huge and drooping under its own weight, the other flat and shrivelled --
and the little baker could not be prouder of it.  Flour everywhere,
chef hat askew, steam curling up into a heart.
"""

import math
import os
import random
import struct
import zlib

# --------------------------------------------------------------------------
# Palette (warm cream kitchen, mint robot, golden crust)
# --------------------------------------------------------------------------
CREAM_TOP = (250, 238, 214)
CREAM_BOT = (243, 222, 186)
BACKDROP = (252, 243, 222)
BACKDROP_RING = (224, 202, 166)
FLOOR_TOP = (233, 191, 140)
FLOOR_BOT = (222, 172, 118)
SHADOW = (150, 105, 62)
INK = (74, 48, 36)            # warm dark-brown outline
MINT = (140, 205, 190)
MINT_DARK = (96, 168, 154)
MINT_DEEP = (62, 128, 118)
MINT_SHINE = (198, 234, 222)
FACE = (255, 248, 232)
WHITE = (255, 255, 252)
CHEEK = (250, 160, 150)
EAR = (244, 168, 96)
EAR_INNER = (250, 196, 130)
EYE = (46, 36, 44)
MOUTH = (128, 52, 48)
TONGUE = (240, 120, 120)
CRUST_TOP = (230, 170, 94)
CRUST_BOT = (194, 126, 60)
CRUST_DARK = (166, 102, 48)
CRUST_LIGHT = (244, 200, 132)
SCORE = (250, 228, 178)
SACK = (238, 224, 200)
SACK_SHADE = (212, 194, 166)
ACCENT = (214, 116, 84)
PIN = (216, 164, 112)
PIN_DARK = (150, 100, 62)
STEAM = (255, 255, 255)
STEAM_EDGE = (206, 192, 172)
PANEL = (250, 236, 208)
BAND_SHADE = (232, 220, 198)

SIZE = 1024        # final image edge, in pixels
SS = 2             # supersampling factor while drawing


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_color(c1, c2, t):
    return (
        int(lerp(c1[0], c2[0], t)),
        int(lerp(c1[1], c2[1], t)),
        int(lerp(c1[2], c2[2], t)),
    )


# --------------------------------------------------------------------------
# Rasterizer.  All public coordinates are in final-image (1024) units;
# internally everything is scaled by SS onto a bytearray canvas.
# --------------------------------------------------------------------------
class Canvas:
    def __init__(self, size, ss):
        self.size = size
        self.ss = ss
        self.w = size * ss
        self.h = size * ss
        self.buf = bytearray(self.w * self.h * 3)
        self.clip = None  # optional dict: device row -> [(x0, x1), ...]
        self._blend_tables = {}

    # -- low level ---------------------------------------------------------
    def _tables(self, color, alpha):
        """Per-channel 256-entry translation tables for alpha blending,
        so a whole span blends at C speed via bytes.translate."""
        key = (color, alpha)
        tables = self._blend_tables.get(key)
        if tables is None:
            inv = 255 - alpha
            tables = tuple(
                bytes((channel * alpha + v * inv) // 255 for v in range(256))
                for channel in color
            )
            self._blend_tables[key] = tables
        return tables

    def _span(self, y, x0, x1, color, alpha):
        """Fill device-space span [x0, x1) on row y, honouring the clip."""
        if y < 0 or y >= self.h:
            return
        if self.clip is not None:
            spans = self.clip.get(y)
            if not spans:
                return
            for cx0, cx1 in spans:
                self._span_raw(y, max(x0, cx0), min(x1, cx1), color, alpha)
            return
        self._span_raw(y, x0, x1, color, alpha)

    def _span_raw(self, y, x0, x1, color, alpha):
        x0 = max(0, x0)
        x1 = min(self.w, x1)
        if x1 <= x0:
            return
        base = (y * self.w + x0) * 3
        n = x1 - x0
        if alpha >= 255:
            self.buf[base:base + n * 3] = bytes(color) * n
            return
        tables = self._tables(color, alpha)
        buf = self.buf
        for channel in range(3):
            seg = slice(base + channel, base + n * 3, 3)
            buf[seg] = buf[seg].translate(tables[channel])

    # -- shapes ------------------------------------------------------------
    def vertical_gradient(self, top, bottom):
        for y in range(self.h):
            t = y / max(1, self.h - 1)
            color = lerp_color(top, bottom, t)
            base = y * self.w * 3
            self.buf[base:base + self.w * 3] = bytes(color) * self.w

    def ellipse(self, cx, cy, rx, ry, color, alpha=255):
        ss = self.ss
        dcx, dcy = cx * ss, cy * ss
        drx, dry = max(1.0, rx * ss), max(1.0, ry * ss)
        y0 = int(math.floor(dcy - dry))
        y1 = int(math.ceil(dcy + dry))
        for y in range(y0, y1 + 1):
            t = (y + 0.5 - dcy) / dry
            if t <= -1.0 or t >= 1.0:
                continue
            half = drx * math.sqrt(1.0 - t * t)
            self._span(y, int(round(dcx - half)), int(round(dcx + half)),
                       color, alpha)

    def circle(self, cx, cy, r, color, alpha=255):
        self.ellipse(cx, cy, r, r, color, alpha)

    def soft_ellipse(self, cx, cy, rx, ry, color, alpha, steps=18):
        """Feathered ellipse: many faint, slightly larger copies so the
        edge fades instead of banding."""
        per = max(2, alpha // steps)
        for i in range(steps, 0, -1):
            grow = i / steps
            self.ellipse(cx, cy, rx * (0.82 + 0.30 * grow),
                          ry * (0.82 + 0.30 * grow), color, alpha=per)

    def polygon(self, pts, color, alpha=255, gradient=None):
        """Scanline polygon fill.  gradient=(top, bottom, y_top, y_bottom)
        in final-image units, interpolated per row."""
        ss = self.ss
        dpts = [(x * ss, y * ss) for x, y in pts]
        ys = [p[1] for p in dpts]
        y0 = int(math.floor(min(ys)))
        y1 = int(math.ceil(max(ys)))
        n = len(dpts)
        for y in range(y0, y1 + 1):
            yc = y + 0.5
            nodes = []
            for i in range(n):
                x_a, y_a = dpts[i]
                x_b, y_b = dpts[(i + 1) % n]
                if (y_a <= yc < y_b) or (y_b <= yc < y_a):
                    t = (yc - y_a) / (y_b - y_a)
                    nodes.append(x_a + t * (x_b - x_a))
            if len(nodes) < 2:
                continue
            nodes.sort()
            if gradient is not None:
                top, bottom, gy0, gy1 = gradient
                t = (y / ss - gy0) / max(1.0, gy1 - gy0)
                row_color = lerp_color(top, bottom, min(1.0, max(0.0, t)))
            else:
                row_color = color
            for i in range(0, len(nodes) - 1, 2):
                self._span(y, int(round(nodes[i])),
                           int(round(nodes[i + 1])), row_color, alpha)

    def polygon_spans(self, pts):
        """Device-space spans of a polygon, for use as a clip mask."""
        ss = self.ss
        dpts = [(x * ss, y * ss) for x, y in pts]
        ys = [p[1] for p in dpts]
        spans = {}
        n = len(dpts)
        for y in range(int(math.floor(min(ys))), int(math.ceil(max(ys))) + 1):
            yc = y + 0.5
            nodes = []
            for i in range(n):
                x_a, y_a = dpts[i]
                x_b, y_b = dpts[(i + 1) % n]
                if (y_a <= yc < y_b) or (y_b <= yc < y_a):
                    t = (yc - y_a) / (y_b - y_a)
                    nodes.append(x_a + t * (x_b - x_a))
            if len(nodes) < 2:
                continue
            nodes.sort()
            row = []
            for i in range(0, len(nodes) - 1, 2):
                row.append((int(round(nodes[i])), int(round(nodes[i + 1]))))
            spans[y] = row
        return spans

    def polyline(self, pts, width, color, alpha=255, closed=False):
        """Thick polyline: stamp circles along every segment."""
        seq = list(pts)
        if closed and len(seq) > 2:
            seq = seq + [seq[0]]
        r = width / 2.0
        step = max(1.0, width * 0.32)
        for i in range(len(seq) - 1):
            x_a, y_a = seq[i]
            x_b, y_b = seq[i + 1]
            dist = math.hypot(x_b - x_a, y_b - y_a)
            stamps = max(1, int(dist / step))
            for s in range(stamps + 1):
                t = s / stamps
                self.circle(lerp(x_a, x_b, t), lerp(y_a, y_b, t),
                            r, color, alpha)

    def arc(self, cx, cy, rx, ry, start_deg, end_deg, width, color,
            alpha=255):
        pts = []
        steps = max(8, int(abs(end_deg - start_deg) / 4))
        for i in range(steps + 1):
            a = math.radians(lerp(start_deg, end_deg, i / steps))
            pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
        self.polyline(pts, width, color, alpha)

    # -- output ------------------------------------------------------------
    def downscaled_rgb(self):
        """Box-downscale the supersampled canvas to SIZE x SIZE RGB bytes."""
        ss, w = self.ss, self.w
        out = bytearray(self.size * self.size * 3)
        src = self.buf
        area = ss * ss
        for y in range(self.size):
            for x in range(self.size):
                acc_r = acc_g = acc_b = 0
                for dy in range(ss):
                    base = ((y * ss + dy) * w + x * ss) * 3
                    for dx in range(ss):
                        i = base + dx * 3
                        acc_r += src[i]
                        acc_g += src[i + 1]
                        acc_b += src[i + 2]
                o = (y * self.size + x) * 3
                out[o] = acc_r // area
                out[o + 1] = acc_g // area
                out[o + 2] = acc_b // area
        return bytes(out)


# --------------------------------------------------------------------------
# Path helpers (final-image coordinates)
# --------------------------------------------------------------------------
def cubic(p0, p1, p2, p3, steps=28):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = (u ** 3 * p0[0] + 3 * u * u * t * p1[0]
             + 3 * u * t * t * p2[0] + t ** 3 * p3[0])
        y = (u ** 3 * p0[1] + 3 * u * u * t * p1[1]
             + 3 * u * t * t * p2[1] + t ** 3 * p3[1])
        pts.append((x, y))
    return pts


def bezier_shape(start, segments):
    """Closed outline from a start point and (c1, c2, end) cubic segments."""
    pts = [start]
    current = start
    for c1, c2, end in segments:
        pts.extend(cubic(current, c1, c2, end)[1:])
        current = end
    return pts


def rotate(pts, cx, cy, angle_deg):
    a = math.radians(angle_deg)
    cos_a, sin_a = math.cos(a), math.sin(a)
    out = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * cos_a - dy * sin_a,
                    cy + dx * sin_a + dy * cos_a))
    return out


def rounded_rect(cx, cy, w, h, r, angle_deg=0.0):
    pts = []
    corners = [
        (cx + w / 2 - r, cy - h / 2 + r, -90),
        (cx + w / 2 - r, cy + h / 2 - r, 0),
        (cx - w / 2 + r, cy + h / 2 - r, 90),
        (cx - w / 2 + r, cy - h / 2 + r, 180),
    ]
    for ccx, ccy, start in corners:
        for i in range(9):
            a = math.radians(start + i * 90 / 8)
            pts.append((ccx + r * math.cos(a), ccy + r * math.sin(a)))
    if angle_deg:
        pts = rotate(pts, cx, cy, angle_deg)
    return pts


def heart(cx, cy, scale):
    pts = []
    for i in range(72):
        t = i / 72 * 2 * math.pi
        x = 16 * math.sin(t) ** 3
        y = (13 * math.cos(t) - 5 * math.cos(2 * t)
             - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((cx + x * scale, cy - y * scale))
    return pts


def point_in_polygon(x, y, pts):
    inside = False
    n = len(pts)
    for i in range(n):
        x_a, y_a = pts[i]
        x_b, y_b = pts[(i + 1) % n]
        if (y_a > y) != (y_b > y):
            x_cross = x_a + (y - y_a) * (x_b - x_a) / (y_b - y_a)
            if x < x_cross:
                inside = not inside
    return inside


# --------------------------------------------------------------------------
# Scene pieces
# --------------------------------------------------------------------------
def draw_background(cv):
    cv.vertical_gradient(CREAM_TOP, CREAM_BOT)
    # Soft halo behind the hero, like a warm kitchen spotlight: a feathered
    # ring of shade, then the pale disc itself.
    cv.soft_ellipse(512, 478, 408, 408, BACKDROP_RING, alpha=110, steps=26)
    cv.circle(512, 478, 392, BACKDROP)
    # Floor: a gently curved horizon.
    floor = bezier_shape((-20, 838), [
        ((300, 796), (724, 796), (1044, 838)),
        ((1044, 940), (1044, 1044), (1044, 1044)),
        ((700, 1044), (324, 1044), (-20, 1044)),
        ((-20, 940), (-20, 900), (-20, 838)),
    ])
    cv.polygon(floor, FLOOR_TOP, gradient=(FLOOR_TOP, FLOOR_BOT, 800, 1024))
    # Grounding shadow under the robot, feathered so it melts into the floor.
    cv.soft_ellipse(512, 932, 228, 42, SHADOW, alpha=120, steps=22)


def draw_steam(cv):
    # A wisp of steam curling up into a heart: proud of this loaf.
    wisp = cubic((512, 240), (484, 216), (540, 200), (512, 178), steps=30)
    cv.polyline(wisp, 13, STEAM_EDGE, alpha=150)
    cv.polyline(wisp, 8, STEAM)
    shape = heart(512, 130, 3.1)
    cv.polygon(shape, STEAM)
    cv.polyline(shape, 4, STEAM_EDGE, alpha=190, closed=True)


def loaf_outline():
    """One side ballooned huge and drooping, the other flat and shrivelled.

    The left tip is thin and pinched (barely 70px tall); the right end
    domes high, swells to nearly 390px tall and sags well below the
    robot's raised hand.
    """
    return bezier_shape((172, 482), [
        # pinched, shrivelled left tip climbing slowly
        ((196, 428), (272, 388), (380, 354)),
        # top crust swelling up into the ballooned dome
        ((520, 308), (686, 264), (804, 314)),
        # the great drooping bulge, hanging heavy
        ((894, 356), (910, 508), (846, 594)),
        # underside sagging deepest under the bulge
        ((800, 658), (676, 652), (556, 618)),
        # flatter underside thinning back to the shrivelled end
        ((428, 586), (300, 548), (222, 528)),
        ((188, 518), (166, 506), (172, 482)),
    ])


def draw_loaf(cv, rng):
    outline = loaf_outline()
    cv.polygon(outline, CRUST_TOP,
               gradient=(CRUST_TOP, CRUST_BOT, 264, 658))
    # Shading, glow and a toasted rim, all clipped to the crust.
    cv.clip = cv.polygon_spans(outline)
    cv.soft_ellipse(680, 366, 300, 150, CRUST_LIGHT, alpha=95, steps=16)
    cv.soft_ellipse(776, 608, 250, 130, CRUST_DARK, alpha=95, steps=16)
    cv.soft_ellipse(292, 536, 180, 84, CRUST_DARK, alpha=60, steps=14)
    cv.soft_ellipse(520, 638, 340, 76, CRUST_DARK, alpha=55, steps=14)
    cv.polyline(outline, 26, CRUST_DARK, alpha=70, closed=True)
    cv.clip = None
    # Scoring slashes: short pale opened cuts, curved like a smile each,
    # with a toasted centre line.  Bigger on the ballooned end, because
    # everything is bigger on the ballooned end.
    slashes = [
        cubic((452, 404), (498, 374), (542, 362), (584, 346), steps=24),
        cubic((622, 398), (668, 378), (710, 372), (752, 358), steps=24),
        cubic((716, 480), (758, 466), (796, 460), (830, 444), steps=24),
    ]
    for slash in slashes:
        cv.polyline(slash, 19, SCORE, alpha=240)
        cv.polyline(slash, 5, CRUST_DARK, alpha=205)
    # Wrinkles on the shrivelled end: it never stood a chance.
    for y, x0, x1 in ((452, 234, 326), (490, 228, 310)):
        wrinkle = cubic((x0, y), (x0 + 32, y + 9), (x1 - 30, y + 7),
                        (x1, y - 5), steps=20)
        cv.polyline(wrinkle, 5, CRUST_DARK, alpha=175)
    # A matching crease where the bulge folds over itself.
    crease = cubic((700, 562), (760, 580), (812, 574), (850, 550), steps=22)
    cv.polyline(crease, 5, CRUST_DARK, alpha=140)
    # Flour dusting scattered over the crust, denser on top.
    placed = 0
    while placed < 120:
        x = rng.uniform(200, 886)
        y = rng.uniform(280, 644)
        if not point_in_polygon(x, y, outline):
            continue
        r = rng.uniform(2.5, 7.5)
        cv.ellipse(x, y, r * 1.35, r * 0.75, WHITE,
                   alpha=rng.randint(150, 255))
        placed += 1
    cv.polyline(outline, 7, INK, closed=True)


def draw_arms(cv):
    # Stubby arms stretched up to hoist the loaf; drawn before it so the
    # crust overlaps their tops, hands are added later on top.
    for shoulder, elbow, hand in (
            ((404, 782), (336, 664), (316, 538)),
            ((622, 782), (692, 706), (716, 612))):
        path = cubic(shoulder, elbow, elbow, hand, steps=36)
        cv.polyline(path, 52, INK)
        cv.polyline(path, 40, MINT)
        shine = cubic((shoulder[0] - 8, shoulder[1] - 6),
                      (elbow[0] - 8, elbow[1]), (elbow[0] - 8, elbow[1]),
                      (hand[0] - 6, hand[1] + 28), steps=30)
        cv.polyline(shine, 11, MINT_SHINE, alpha=150)


def draw_hands(cv):
    # Little cream mitts gripping the crust from the front.
    for cx, cy in ((316, 538), (716, 612)):
        cv.circle(cx, cy, 30, FACE)
        cv.arc(cx, cy, 30, 30, 0, 360, 6, INK)
        for dx in (-11, 1):
            cv.polyline([(cx + dx, cy - 16), (cx + dx, cy + 8)], 5, INK)


def draw_body(cv):
    # Feet peeking out at the bottom.
    for cx in (446, 578):
        cv.ellipse(cx, 940, 52, 20, MINT_DEEP)
        cv.arc(cx, 940, 52, 20, 0, 360, 6, INK)
    # Round little body.
    body = bezier_shape((512, 742), [
        ((612, 742), (648, 820), (640, 886)),
        ((634, 936), (580, 952), (512, 952)),
        ((444, 952), (390, 936), (384, 886)),
        ((376, 820), (412, 742), (512, 742)),
    ])
    cv.polygon(body, MINT,
               gradient=((162, 218, 202), MINT_DARK, 742, 952))
    cv.polyline(body, 7, INK, closed=True)
    # Cream belly with a little oven-door panel.
    cv.ellipse(512, 866, 84, 70, FACE)
    cv.arc(512, 866, 84, 70, 0, 360, 6, INK)
    panel = rounded_rect(512, 878, 74, 56, 14)
    cv.polygon(panel, PANEL)
    cv.polyline(panel, 5, INK, closed=True)
    cv.circle(512, 822, 7, ACCENT)  # one proud little indicator light


def draw_head(cv, rng):
    # Ears first, tucked behind the head shell.
    for cx in (356, 668):
        cv.circle(cx, 700, 34, EAR)
        cv.arc(cx, 700, 34, 34, 0, 360, 6, INK)
        cv.circle(cx, 700, 15, EAR_INNER)
    # Mint head shell.
    head = rounded_rect(512, 684, 318, 282, 118)
    cv.polygon(head, MINT,
               gradient=((170, 224, 208), MINT_DARK, 543, 825))
    cv.polyline(head, 7, INK, closed=True)
    # Cream face plate.
    face = rounded_rect(512, 692, 262, 226, 96)
    cv.polygon(face, FACE)
    cv.polyline(face, 5, INK, closed=True)
    # Rosy cheeks.
    cv.ellipse(424, 734, 34, 20, CHEEK, alpha=205)
    cv.ellipse(600, 734, 34, 20, CHEEK, alpha=205)
    # Big glossy eyes looking up at the loaf, proud as anything.
    for cx in (462, 562):
        cv.ellipse(cx, 682, 31, 40, WHITE)
        cv.arc(cx, 682, 31, 40, 0, 360, 5, INK)
        cv.ellipse(cx, 670, 23, 31, EYE)
        cv.circle(cx - 8, 654, 9, WHITE)
        cv.circle(cx + 9, 680, 5, WHITE)
        cv.circle(cx + 5, 644, 4, WHITE)
    # Brows raised high in delight.
    cv.arc(462, 636, 34, 19, 202, 338, 7, INK)
    cv.arc(562, 636, 34, 19, 202, 338, 7, INK)
    # Small open smile of triumph.
    cv.ellipse(512, 742, 22, 24, MOUTH)
    cv.arc(512, 742, 22, 24, 0, 360, 5, INK)
    cv.ellipse(512, 754, 13, 10, TONGUE)
    # Flour dusting: a patch on one cheek, speckles everywhere.  This
    # robot has clearly been *in* the flour, not merely near it.
    cv.ellipse(606, 720, 26, 19, WHITE, alpha=235)
    cv.ellipse(402, 612, 18, 12, WHITE, alpha=200)
    for _ in range(78):
        x = rng.gauss(512, 118)
        y = rng.gauss(688, 104)
        if 360 < x < 664 and 552 < y < 820:
            r = rng.uniform(2.0, 6.0)
            cv.ellipse(x, y, r * 1.3, r * 0.8, WHITE,
                       alpha=rng.randint(140, 255))
    for _ in range(28):
        x = rng.gauss(512, 86)
        y = rng.gauss(862, 62)
        if 396 < x < 628 and 756 < y < 946:
            r = rng.uniform(2.0, 5.5)
            cv.ellipse(x, y, r * 1.3, r * 0.8, WHITE,
                       alpha=rng.randint(130, 240))


def draw_hat(cv):
    # Tilted chef hat, slightly askew from the effort: one cloud-shaped
    # silhouette (no tangled inner outlines) over a simple band.
    cx, cy, angle = 436, 526, -16
    cloud_local = bezier_shape((-78, 26), [
        ((-96, -8), (-78, -44), (-44, -48)),
        ((-40, -84), (6, -102), (34, -80)),
        ((70, -86), (96, -52), (82, -22)),
        ((98, 6), (84, 30), (52, 32)),
        ((20, 40), (-30, 40), (-56, 34)),
        ((-68, 32), (-74, 30), (-78, 26)),
    ])
    cloud = rotate([(cx + x, cy + y) for x, y in cloud_local], cx, cy, angle)
    cv.polygon(cloud, WHITE)
    # Two soft creases suggesting the puffs, kept faint.
    for x0, y0, x1, y1 in ((-34, -52, -22, -6), (30, -58, 26, -8)):
        crease = cubic((cx + x0, cy + y0),
                       (cx + x0 + 8, cy + (y0 + y1) / 2),
                       (cx + x1 - 6, cy + (y0 + y1) / 2),
                       (cx + x1, cy + y1), steps=18)
        cv.polyline(rotate(crease, cx, cy, angle), 5, BAND_SHADE, alpha=200)
    cv.polyline(cloud, 6, INK, closed=True)
    band = rounded_rect(cx + 4, cy + 40, 140, 42, 16, angle_deg=angle)
    cv.polygon(band, WHITE)
    cv.polyline(band, 6, INK, closed=True)
    stripe = rounded_rect(cx + 4, cy + 50, 140, 10, 5, angle_deg=angle)
    cv.polygon(stripe, BAND_SHADE)


def draw_props(cv):
    # Flour sack on the left, open at the top with flour mounded inside.
    sack = bezier_shape((190, 716), [
        ((242, 716), (262, 762), (260, 820)),
        ((258, 870), (230, 892), (190, 892)),
        ((150, 892), (122, 870), (120, 820)),
        ((118, 762), (138, 716), (190, 716)),
    ])
    cv.polygon(sack, SACK, gradient=(SACK, SACK_SHADE, 716, 892))
    cv.polyline(sack, 6, INK, closed=True)
    # Rolled-down rim with a soft mound of flour above it.
    cv.ellipse(190, 706, 40, 20, WHITE)
    cv.arc(190, 706, 40, 20, 180, 360, 5, INK)
    rim = rounded_rect(190, 720, 92, 28, 13)
    cv.polygon(rim, SACK)
    cv.polyline(rim, 5, INK, closed=True)
    cv.polyline([(138, 772), (242, 772)], 5, SACK_SHADE)
    cv.circle(190, 830, 27, ACCENT)
    cv.polyline([(190, 814), (190, 846)], 7, WHITE)
    # Rolling pin resting on the right: short, chunky handles that sit
    # on the barrel's axis instead of spearing through it.
    cv.polyline([(800, 874), (764, 883)], 17, PIN_DARK)
    cv.polyline([(912, 850), (948, 841)], 17, PIN_DARK)
    pin = rounded_rect(856, 862, 168, 34, 17, angle_deg=-13)
    cv.polygon(pin, PIN)
    cv.polyline(pin, 6, INK, closed=True)
    # Spilled flour puddles on the floor.
    for cx, cy, rx in ((300, 916, 30), (362, 938, 22), (676, 934, 26),
                       (724, 904, 17), (238, 902, 16)):
        cv.ellipse(cx, cy, rx, rx * 0.36, WHITE, alpha=235)


def draw_scene(cv):
    rng = random.Random(20261217)
    draw_background(cv)
    draw_props(cv)
    draw_arms(cv)
    draw_loaf(cv, rng)
    draw_body(cv)
    draw_head(cv, rng)
    draw_hat(cv)
    draw_hands(cv)
    draw_steam(cv)


# --------------------------------------------------------------------------
# PNG writing (zlib + struct only)
# --------------------------------------------------------------------------
def png_bytes(rgb, size):
    raw = bytearray()
    stride = size * 3
    for y in range(size):
        raw.append(0)  # filter type: none
        raw.extend(rgb[y * stride:(y + 1) * stride])

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b""))


def main():
    canvas = Canvas(SIZE, SS)
    draw_scene(canvas)
    data = png_bytes(canvas.downscaled_rgb(), SIZE)
    os.makedirs("/output", exist_ok=True)
    with open("/output/entry.png", "wb") as fh:
        fh.write(data)


if __name__ == "__main__":
    main()
