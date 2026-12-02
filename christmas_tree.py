"""
ASCII Christmas Tree
--------------------
A rotating 3D point cloud (branches, snow, tinsel, baubles, fairy lights and
presents) projected onto a grid of letters and drawn with pygame.

    pip install numpy pygame
    python christmas_tree.py

Space pause  .  R restart  .  S screenshot  .  Esc quit
"""
import math
import sys

import numpy as np
import pygame

TAU = math.tau

# palette (linear 0..1)
WHITE = (0.94, 0.96, 1.00)
GOLD = (1.00, 0.77, 0.35)
BAUBLE_GOLD = (1.00, 0.70, 0.18)
RED = (0.92, 0.10, 0.12)
GREEN_BOX = (0.20, 0.62, 0.30)
BLUE_BOX = (0.14, 0.30, 0.90)
WARM = (1.00, 0.84, 0.48)
SNOW = (0.92, 0.95, 1.00)

# timeline, in seconds
T_GROW = (0.8, 5.5)
T_GARLAND = (5.5, 7.5)
T_BALLS = (7.0, 9.0)
T_LIGHTS = (8.5, 10.0)
T_GIFTS = (9.5, 11.0)
T_STAR = 11.0
T_MSG = 12.5

# world, y up, the tree stands on the ground at the origin
GROUND = 0.0
Y0, Y1 = 0.38, 2.62          # lowest whorl .. tip
R_BASE = 1.0                 # radius of the lowest whorl
Y_CAM = 1.28                 # height the camera looks at
FOCAL, DIST, TILT = 124.0, 7.0, 0.24

# kinds of particle
NEEDLE, SNOWCAP, TRUNK, TINSEL, BALL, LIGHT, BOX = range(7)

LIGHT_DIR = np.array([-0.50, 0.60, -0.65]) / np.linalg.norm([-0.50, 0.60, -0.65])
RAMP = "-=+*xoXO%#&W@"


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def fib_sphere(n):
    """n points spread evenly over the unit sphere"""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], 1)


def envelope(y):
    """outer radius of the tree at height y"""
    u = np.clip((np.asarray(y, float) - Y0) / (Y1 - Y0), 0, 1)
    return R_BASE * (1 - u) ** 0.95


def ease_out_back(x, k=1.70158):
    x = np.asarray(x, float) - 1
    return 1 + (k + 1) * x ** 3 + k * x ** 2


class Parts:
    """collects particles; every attribute is one row per particle"""

    def __init__(self):
        self.cols = {k: [] for k in ("p", "n", "c", "kind", "t0", "base", "phase", "centre", "pop")}

    def add(self, p, n, c, kind, t0, base=1.0, phase=0.0, centre=None, pop=False):
        p = np.atleast_2d(np.asarray(p, float))
        m = len(p)
        self.cols["p"].append(p)
        self.cols["n"].append(np.broadcast_to(np.asarray(n, float), (m, 3)))
        self.cols["c"].append(np.broadcast_to(np.asarray(c, float), (m, 3)))
        self.cols["kind"].append(np.full(m, kind))
        self.cols["t0"].append(np.broadcast_to(np.asarray(t0, float), (m,)))
        self.cols["base"].append(np.broadcast_to(np.asarray(base, float), (m,)))
        self.cols["phase"].append(np.broadcast_to(np.asarray(phase, float), (m,)))
        self.cols["centre"].append(p if centre is None else np.broadcast_to(np.asarray(centre, float), (m, 3)))
        self.cols["pop"].append(np.full(m, pop))

    def pack(self):
        return {k: np.concatenate(v) for k, v in self.cols.items()}


def grow_time(y):
    return T_GROW[0] + (T_GROW[1] - T_GROW[0]) * np.clip((y - GROUND) / (Y1 - GROUND), 0, 1)


def build():
    rng = np.random.default_rng(7)
    q = Parts()
    tips = []

    # needles: whorls of drooping branches, denser and longer at the bottom
    for i, y in enumerate(np.linspace(Y0 + 0.02, Y1 - 0.06, 24)):
        u = (y - Y0) / (Y1 - Y0)
        R = envelope(y) + 0.05
        nb = int(6 + 12 * (1 - u))
        for b in range(nb):
            a = TAU * (b + 0.5 * rng.random()) / nb + i * 0.77
            L = R * rng.uniform(0.85, 1.08)
            n = int(25 + 270 * L)
            s = rng.random(n) ** 0.65                                   # 0 trunk .. 1 tip
            d = np.array([np.cos(a), 0, np.sin(a)])
            side = np.array([-np.sin(a), 0, np.cos(a)])
            spread = (0.025 + 0.09 * s) * rng.normal(0, 1, n)
            sl = s * L
            p = d * sl[:, None] + side * spread[:, None]
            p[:, 1] = y + 0.06 * sl - 0.20 * sl ** 2 + 0.012 * rng.normal(0, 1, n)
            nrm = unit(d * 0.75 + np.array([0, 0.55, 0]) + 0.3 * rng.normal(0, 1, (n, 3)))
            ao = (0.30 + 0.70 * s ** 1.3) * rng.uniform(0.75, 1.1, n)
            snow = (s > 0.5) & (rng.random(n) < 0.06 * s) & (nrm[:, 1] > 0.5)
            green = np.array([0.10, 0.48, 0.18]) + np.array([0.12, 0.38, 0.14]) * rng.random((n, 1))
            q.add(p, nrm, np.where(snow[:, None], SNOW, green), np.where(snow, SNOWCAP, NEEDLE),
                  grow_time(y) + 0.45 * s, base=np.where(snow, 1.0, ao))
            tl = 0.93 * L
            tips.append(d * tl + [0, y + 0.06 * tl - 0.20 * tl ** 2, 0])

    # dark inner cone so nothing shows through the branches
    m = 6000
    y = Y0 + (Y1 - 0.1 - Y0) * rng.random(m)
    phi = rng.random(m) * TAU
    out = np.stack([np.cos(phi), np.full(m, 0.3), np.sin(phi)], 1)
    r = 0.6 * envelope(y)
    q.add(np.stack([np.cos(phi) * r, y, np.sin(phi) * r], 1), out, (0.10, 0.30, 0.13), NEEDLE, grow_time(y),
          base=0.75)

    # trunk
    m = 1500
    y, phi = GROUND + rng.random(m) * (Y0 + 0.1 - GROUND), rng.random(m) * TAU
    n = np.stack([np.cos(phi), np.zeros(m), np.sin(phi)], 1)
    bark = 0.75 + 0.25 * np.sign(np.sin(phi * 30 + y * 5))
    q.add(n * 0.08 + np.stack([np.zeros(m), y, np.zeros(m)], 1), n, np.array([0.42, 0.26, 0.14]) * bark[:, None],
          TRUNK, grow_time(y))

    # tinsel garland: a gold spiral drooping in swags between hanging points
    u = np.linspace(0, 1, 2600)
    turns = 3.6
    yg = Y0 + 0.15 + (Y1 - Y0 - 0.45) * u
    ag = TAU * turns * u + 0.9
    swag = -0.07 * np.abs(np.sin(ag * 2.5))
    rg = envelope(yg) + 0.07
    line = np.stack([np.cos(ag) * rg, yg + swag, np.sin(ag) * rg], 1)
    for _ in range(4):
        nrm = np.stack([np.cos(ag), np.full_like(u, 0.3), np.sin(ag)], 1) + 0.6 * rng.normal(0, 1, line.shape)
        q.add(line + 0.016 * rng.normal(0, 1, line.shape), unit(nrm), GOLD, TINSEL,
              T_GARLAND[0] + u * (T_GARLAND[1] - T_GARLAND[0]), phase=rng.random(len(u)))

    # baubles: mostly red, some gold and silver
    sphere = fib_sphere(160)
    for k in range(34):
        u = (k + rng.random()) / 34
        y = Y0 + 0.08 + u * (Y1 - Y0 - 0.38)
        a = k * 2.39996 + rng.random() * 0.4
        c = np.array([np.cos(a), 0, np.sin(a)]) * (envelope(y) + 0.06) + [0, y - 0.03, 0]
        rad = 0.058 + 0.032 * (1 - u)
        col = RED if k % 2 == 0 else BAUBLE_GOLD                              # half red, half gold
        q.add(c + sphere * rad, sphere, col, BALL, T_BALLS[0] + rng.random() * (T_BALLS[1] - T_BALLS[0]),
              centre=c, pop=True)

    # fairy lights on the branch tips
    tips = np.array(tips)
    pick = rng.choice(len(tips), min(170, len(tips)), replace=False)
    bulb = fib_sphere(16)
    light_t0 = T_LIGHTS[0] + rng.random(len(pick)) * (T_LIGHTS[1] - T_LIGHTS[0])
    for c, t0 in zip(tips[pick], light_t0):
        col = WARM if rng.random() < 0.8 else (1.0, 0.95, 0.85)
        q.add(c + bulb * 0.03, bulb, col, LIGHT, t0, centre=c, phase=rng.random() * TAU)

    # presents: boxes with a crossed ribbon and a bow
    gifts = [(0.3, 1.12, 0.30, 0.24, 0.28, 0.4, RED, GOLD), (1.5, 1.18, 0.26, 0.30, 0.26, 0.8, BLUE_BOX, GOLD),
             (2.6, 1.10, 0.34, 0.18, 0.26, 1.0, GOLD, RED), (3.7, 1.18, 0.24, 0.26, 0.24, 0.2, WHITE, RED),
             (4.7, 1.12, 0.30, 0.22, 0.30, 0.1, GREEN_BOX, RED), (5.6, 1.22, 0.22, 0.20, 0.22, 0.7, RED, WHITE)]
    loop = fib_sphere(80)
    for g, (a, dist, w, h, d, rot, body, rib) in enumerate(gifts):
        areas = np.array([w * d, h * d, h * d, h * w, h * w])
        m = int(5000 * areas.sum())
        face = rng.choice(5, m, p=areas / areas.sum())
        fa, fb = rng.random(m) - 0.5, rng.random(m) - 0.5
        lx = np.select([face == 0, face == 1, face == 2], [fa * w, np.full(m, w / 2), np.full(m, -w / 2)], fa * w)
        ly = np.where(face == 0, h, (fb + 0.5) * h)
        lz = np.select([face == 0, face <= 2, face == 3], [fb * d, fa * d, np.full(m, d / 2)], np.full(m, -d / 2))
        n = np.array([[0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1.0]])[face]
        on_x, on_z = np.abs(lx) < 0.022, np.abs(lz) < 0.022
        ribbon = np.select([face == 0, face <= 2], [on_x | on_z, on_z], on_x)
        cr, sr = math.cos(rot), math.sin(rot)
        rx = np.array([[cr, 0, -sr], [0, 1, 0], [sr, 0, cr]])
        centre = np.array([math.cos(a) * dist, GROUND, math.sin(a) * dist])
        p = np.stack([lx, ly, lz], 1) @ rx.T + centre
        t0 = T_GIFTS[0] + g * (T_GIFTS[1] - T_GIFTS[0]) / len(gifts)
        q.add(p, n @ rx.T, np.where(ribbon[:, None], rib, body), BOX, t0 + 0.25 * rng.random(m))
        bow = loop * [0.07, 0.035, 0.05] + centre + [0, h + 0.03, 0]
        q.add(bow, loop, rib, BOX, t0 + 0.3)

    return q.pack()


# falling snow, in screen cells; deterministic so a restart looks the same
FLAKES = np.random.default_rng(3).random((420, 4))


def project(p, ang, cols, rows, aspect):
    """yaw by ang, tilt the camera down, perspective -> (col, row, depth)"""
    ca, sa = math.cos(ang), math.sin(ang)
    x = p[:, 0] * ca - p[:, 2] * sa
    z = p[:, 0] * sa + p[:, 2] * ca
    y = p[:, 1] - Y_CAM
    ct, st = math.cos(TILT), math.sin(TILT)
    y, z = y * ct + z * st, -y * st + z * ct
    f = FOCAL / (DIST + z)
    return cols / 2 + x * f * aspect, rows * 0.45 - y * f, z


def rotate_normals(n, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    x = n[:, 0] * ca - n[:, 2] * sa
    z = n[:, 0] * sa + n[:, 2] * ca
    ct, st = math.cos(TILT), math.sin(TILT)
    return np.stack([x, n[:, 1] * ct + z * st, -n[:, 1] * st + z * ct], 1)


def shade(P, alive, t, nrm):
    k, base, ph = P["kind"][alive], P["base"][alive], P["phase"][alive]
    age = t - P["t0"][alive]
    diff = np.clip(nrm @ LIGHT_DIR, 0, 1)
    v = base * (0.50 + 0.90 * diff)
    v = np.where(k == SNOWCAP, 0.75 + 0.35 * diff, v)
    glint = np.maximum(0, np.sin(t * 4 + ph * TAU)) ** 8
    v = np.where(k == TINSEL, 0.55 + 0.6 * diff + 0.5 * glint, v)
    v = np.where(k == BALL, 0.45 + 0.75 * diff, v)
    v = np.where(k == LIGHT, 0.75 + 0.6 * (0.5 + 0.5 * np.sin(t * 3 + ph)), v)
    v = np.where(k == BOX, 0.40 + 0.70 * diff, v)
    v = v * np.clip(age / 0.3, 0, 1)
    spec = np.where(k == BALL, diff ** 24, 0.0)
    frost = np.where(k == NEEDLE, np.clip(1 - age / 0.5, 0, 1), 0.0)       # fresh growth glows white
    return v, spec, frost


def put(char, col, y, x, ch, tint, power):
    if 0 <= y < char.shape[0] and 0 <= x < char.shape[1]:
        char[y, x] = ord(ch)
        col[y, x] = np.asarray(tint) * power


def star_poly(cx, cy, size, aspect):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        r = size if i % 2 == 0 else size * 0.42
        pts.append((cx + math.cos(a) * r * aspect, cy + math.sin(a) * r))
    return pts


def inside(poly, px, py):
    res = np.zeros(np.broadcast(px, py).shape, bool)
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        res ^= ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-9) + x1)
    return res


def star(char, col, cx, cy, size, t, power, cell, flash=0.0):
    # thin rays first, then a filled five-pointed star on top;
    # when it lights up it bursts white with long rays, then settles to gold
    tint = np.array(GOLD) + (1 - np.array(GOLD)) * flash
    power = power * (1 + 1.6 * flash)
    for k in range(8):
        ang = k * TAU / 8 + 0.10 * np.sin(t * 0.7)
        if np.sin(ang) < -0.3:                                                  # no rays down into the tree
            continue
        reach = size * (1.6 + 0.4 * np.sin(t * 3 + k * 1.3)) * (1.0 if k % 2 == 0 else 0.6) * (1 + 0.6 * flash)
        ch = "-|/\\"[[0, 2, 1, 3][int(round((np.degrees(ang) % 180) / 45)) % 4]]
        for s in np.arange(size * 1.1, reach, 0.5):
            y, x = int(round(cy - np.sin(ang) * s)), int(round(cx + np.cos(ang) * s * cell))
            if 0 <= y < char.shape[0] and 0 <= x < char.shape[1] and col[y, x].max() < 0.3:
                put(char, col, y, x, ch, tint, power * 0.8 * (1 - s / reach))
    poly = star_poly(cx, cy, size, cell)
    ys, xs = np.mgrid[int(cy - size) - 1:int(cy + size) + 2, int(cx - size * cell) - 1:int(cx + size * cell) + 2]
    hit = inside(poly, xs + 0.5, ys + 0.5)
    for y, x in zip(ys[hit], xs[hit]):
        r = math.hypot((x + 0.5 - cx) / cell, y + 0.5 - cy) / size
        put(char, col, y, x, "@" if r < 0.45 else "#", tint, power * (1.25 - 0.4 * r))


MESSAGE = "M E R R Y   C H R I S T M A S   2 0 2 6"


def frame(P, t, cols, rows, aspect):
    info = {}
    ang = 0.55 * t
    char = np.zeros((rows, cols), np.int32)
    col = np.zeros((rows, cols, 3))

    # snow behind everything, and a dotted floor from the horizon down
    fy = (FLAKES[:, 1] * rows + (1.5 + 4 * FLAKES[:, 2]) * t) % rows
    fx = (FLAKES[:, 0] * cols + np.sin(t * 0.8 + FLAKES[:, 3] * 6) * 0.8) % cols
    for x, y, a in zip(fx.astype(int), fy.astype(int), FLAKES[:, 3]):
        put(char, col, y, x, ".+*"[int(a * 3)], WHITE, 0.35 + 0.65 * a)
    horizon = int(rows * 0.47)
    for y in range(horizon, rows - 10):
        for x in range(cols):
            if not char[y, x]:
                put(char, col, y, x, ":." [(x + y) % 2], (0.43, 0.46, 0.54), 0.25 + 0.3 * (y - horizon) / (rows - horizon))

    alive = P["t0"] <= t
    p, ctr = P["p"][alive], P["centre"][alive]
    age = t - P["t0"][alive]
    grow = np.where(P["pop"][alive], ease_out_back(np.clip(age / 0.35, 0, 1)), 1.0)
    p = ctr + (p - ctr) * grow[:, None]
    nrm = rotate_normals(P["n"][alive], ang)
    v, spec, frost = shade(P, alive, t, nrm)
    k = P["kind"][alive]
    keep = (nrm[:, 2] < 0.35) | (k != BALL)                                     # back of baubles is hidden
    sx, sy, z = project(p, ang, cols, rows, aspect)
    z = z - 0.05 * (k == LIGHT) - 0.10 * (k == BALL)                           # baubles sit on top
    cx, cy = sx.astype(int), sy.astype(int)
    ok = keep & (cx >= 0) & (cx < cols) & (cy >= 0) & (cy < rows) & (v > 0.02)
    idx = np.flatnonzero(ok)[np.argsort(-z[ok])]                                # far -> near, near wins
    c = P["c"][alive][idx] * v[idx, None]
    c = c + (1 - c) * np.maximum(spec[idx], frost[idx])[:, None]
    ramp = np.array([ord(ch) for ch in RAMP])
    ch = ramp[np.clip((v[idx] * 0.8 * len(RAMP)).astype(int), 0, len(RAMP) - 1)]
    ch = np.where(k[idx] == LIGHT, np.where(v[idx] > 1.0, ord("@"), ord("*")), ch)
    char[cy[idx], cx[idx]] = ch
    col[cy[idx], cx[idx]] = np.clip(c, 0, 1)
    info["rotation"] = math.degrees(ang) % 360
    info["lights"] = int(((k == LIGHT) & ok & (nrm[:, 2] < 0)).sum() // 16)

    if t > T_STAR:
        on = float(np.clip((t - T_STAR) / 0.6, 0, 1))
        flash = float(np.clip(1 - (t - T_STAR) / 1.0, 0, 1) ** 2)
        tx, ty, _ = project(np.array([[0, Y1 + 0.09, 0]]), ang, cols, rows, aspect)
        star(char, col, int(tx[0]), int(ty[0]), (2.0 + 2.2 * on) * (1 + 0.05 * np.sin(t * 3)), t, 1.0, aspect,
             flash=flash)

    if t > T_MSG:
        row, x0 = rows - 9, (cols - len(MESSAGE)) // 2
        shown = min(len(MESSAGE), int((t - T_MSG) * 10))
        char[row - 1:row + 2, max(x0 - 3, 0):x0 + shown + 3] = 0                  # clear a band
        for i, ch in enumerate(MESSAGE[:shown]):
            if ch != " ":
                tint = (RED, GOLD, GREEN_BOX)[(i // 2 + int(t * 1.5)) % 3]
                put(char, col, row, x0 + i, ch, tint, 0.85 + 0.25 * np.sin(t * 5 + i))
    info["letters"] = int((char > 0).sum())
    return char, col, info


# window

TITLE = "ASCII Christmas Tree"
CW, CH, FONT_PX = 9, 14, 15
COLS, ROWS = 88, 74
W, H = COLS * CW, ROWS * CH
MONO = "consolas,menlo,dejavusansmono,couriernew,monospace"
HINT = "Space pause · R restart · S screenshot · Esc quit"
DIM, ACCENT, SIGN = (96, 104, 122), (255, 196, 90), (176, 168, 196)


class Renderer:
    def __init__(self, cols=COLS, rows=ROWS, cw=CW, ch=CH, font_px=FONT_PX, hud_px=13):
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.w, self.h = cols * cw, rows * ch
        font = pygame.font.SysFont(MONO, font_px, bold=True)
        atlas = []
        for code in range(32, 127):
            s = pygame.Surface((cw, ch))
            g = font.render(chr(code), True, (255, 255, 255))
            s.blit(g, ((cw - g.get_width()) // 2, (ch - g.get_height()) // 2))
            atlas.append(pygame.surfarray.array3d(s).transpose(1, 0, 2)[:, :, 0] / 255.0)
        self.atlas = np.stack(atlas)                                             # glyph, CH, CW
        self.hud = pygame.font.SysFont(MONO, hud_px)

    def draw(self, screen, char, col, info, t, paused, fps):
        glyph = self.atlas[np.clip(char - 32, 0, 94)] * (char > 0)[:, :, None, None]   # rows, cols, CH, CW
        cell = glyph[..., None] * col[:, :, None, None, :]                        # + colour
        cell += 0.28 * col[:, :, None, None, :] * (char > 0)[:, :, None, None, None]   # tinted block
        img = cell.transpose(0, 2, 1, 3, 4).reshape(self.h, self.w, 3)
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        surf = pygame.surfarray.make_surface(img.transpose(1, 0, 2))
        # cheap bloom: shrink, blur by scaling back up, add on top
        small = pygame.transform.smoothscale(surf, (self.w // 6, self.h // 6))
        glow = pygame.transform.smoothscale(small, (self.w, self.h))
        screen.fill((5, 6, 10))
        screen.blit(surf, (0, 0))
        screen.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)

        y = self.h - 54
        screen.blit(self.hud.render("christmas_tree · ascii", True, SIGN), (14, y))
        line = f"rotation {info['rotation']:.1f}°    lights {info['lights']}    letters {info['letters']:,}"
        screen.blit(self.hud.render(line, True, DIM), (14, y + 18))
        screen.blit(self.hud.render(HINT, True, DIM), (14, y + 36))
        stamp = self.hud.render(("‖ paused" if paused else "●") + f" t {t:.2f}s", True, ACCENT)
        screen.blit(stamp, (self.w - stamp.get_width() - 14, 10))


def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(TITLE)
    clock = pygame.time.Clock()
    parts = build()
    ren = Renderer()
    t, paused = 0.0, False
    while True:
        dt = clock.tick(30) / 1000
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_r:
                    t = 0.0
                elif e.key == pygame.K_s:
                    pygame.image.save(screen, f"christmas_tree_{t:05.1f}s.png")
        if not paused:
            t += dt
        char, col, info = frame(parts, t, COLS, ROWS, CH / CW)
        ren.draw(screen, char, col, info, t, paused, clock.get_fps())
        pygame.display.flip()


if __name__ == "__main__":
    main()
