#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
INTERACTIVE 3D ASCII FLOWER BOUQUET
-----------------------------------
Cài đặt :  pip install pygame numpy
Chạy    :  python bouquet_ascii.py [LOW|MEDIUM|HIGH|ULTRA]

Phím: kéo chuột trái = xoay | vẽ trái tim = tan rã | SPACE = dừng/tiếp tục xoay
      R = khởi động lại | Q = đổi chất lượng | F11 = toàn màn hình | ESC = thoát
      (H = kích hoạt hiệu ứng trái tim không cần vẽ, để thử nhanh)

Kiến trúc: mọi thành phần của bó hoa là các "unit" cứng (cánh hoa, lá, đoạn thân,
mảnh giấy...) có ID, tọa độ gốc (HP) và ma trận xoay. Mỗi unit chứa nhiều điểm mẫu
(sample) được vẽ bằng ký tự. Trái tim được tạo từ CHÍNH các unit cánh hoa này và
chúng quay về đúng HP gốc khi tái tạo => bó hoa sau tái tạo giống hệt ban đầu.
"""
import math
import sys
import asyncio
import numpy as np
import pygame

TAU = math.tau
rad = math.radians
GOLD = rad(137.5)
CAM_DIST = 14.0
SCALE_PER_H = 0.112          # pixel / đơn vị thế giới (theo chiều cao cửa sổ)
BG = (7, 4, 14)
AUTO_RATE = 0.32             # rad/s
BIND = np.array([0.0, -2.0, 0.0])

QUALITY = {
    "LOW":    dict(rows=40, dens=10.0, dust=140, floaters=18),
    "MEDIUM": dict(rows=52, dens=14.0, dust=220, floaters=28),
    "HIGH":   dict(rows=62, dens=18.0, dust=300, floaters=36),
    "ULTRA":  dict(rows=76, dens=23.0, dust=420, floaters=48),
}
QORDER = ["LOW", "MEDIUM", "HIGH", "ULTRA"]

# ----------------------------------------------------------------------------
# Toán học
# ----------------------------------------------------------------------------
def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def rodrigues(axes, angles):
    axes = np.asarray(axes, dtype=np.float64)
    a = np.asarray(angles, dtype=np.float64)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1] = -axes[:, 2]; K[:, 0, 2] = axes[:, 1]
    K[:, 1, 0] = axes[:, 2];  K[:, 1, 2] = -axes[:, 0]
    K[:, 2, 0] = -axes[:, 1]; K[:, 2, 1] = axes[:, 0]
    s = np.sin(a)[:, None, None]; c = np.cos(a)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)

def rot_between(Ra, Rb):
    """Trục + góc của phép xoay Rb @ Ra^T."""
    M = Rb @ np.swapaxes(Ra, 1, 2)
    tr = np.trace(M, axis1=1, axis2=2)
    ang = np.arccos(np.clip((tr - 1) / 2, -1, 1))
    ax = np.stack([M[:, 2, 1] - M[:, 1, 2], M[:, 0, 2] - M[:, 2, 0], M[:, 1, 0] - M[:, 0, 1]], 1)
    nr = np.linalg.norm(ax, axis=1, keepdims=True)
    S = M + np.eye(3)[None]
    j = np.argmax(np.linalg.norm(S, axis=1), axis=1)
    v = S[np.arange(len(M)), :, j]
    axis = np.where(nr > 1e-6, ax / np.maximum(nr, 1e-9),
                    np.where((ang > 1.0)[:, None], unit(v), np.array([[0, 0, 1.0]])))
    return axis, ang

def make_frame(axis, roll):
    a = unit(axis)
    ref = np.array([0, 1.0, 0]) if abs(a[1]) < 0.9 else np.array([1.0, 0, 0])
    e1 = unit(np.cross(ref, a)); e2 = np.cross(a, e1)
    c, s = math.cos(roll), math.sin(roll)
    return np.column_stack([c * e1 + s * e2, -s * e1 + c * e2, a])

def prof_fn(name, u):
    u = np.clip(u, 0, 1)
    if name == "round":
        return np.sin(np.pi * u ** 0.75) ** 0.55
    if name == "pointed":
        return np.clip(1.3 * np.sin(0.5 * np.pi * np.minimum(1, u / 0.5)) ** 0.8 * (1 - u) ** 0.5, 0, 1)
    if name == "strap":
        return np.minimum(1, u * 8) ** 0.6 * np.sqrt(np.clip(1 - u ** 6, 0, 1))
    if name == "lance":
        return np.sin(np.pi * u ** 0.75) ** 0.8
    return np.sin(np.pi * u ** 0.6) ** 0.5          # "wide"

def make_surface(rng, dens, L, W, th0, curl, cup=0.3, ruf=0.0, prof="round", az=0.0,
                 base_r=0.0, h0=0.0, tooth=False, rfreq=4.0):
    """Bề mặt cánh hoa/lá (hệ tọa độ hoa: trục = +z). u dọc cánh, v ngang cánh."""
    nu = max(3, int(L * dens)); nv = max(2, int(W * dens))
    I, J = np.meshgrid(np.arange(nu), np.arange(nv))
    U = ((I + rng.random(I.shape)) / nu).ravel()
    V = (-1 + 2 * (J + rng.random(J.shape)) / nv).ravel()
    if tooth:
        keep = U <= 0.8 + 0.2 * (0.5 + 0.5 * np.cos(7 * np.pi * V))
        U, V = U[keep], V[keep]
    ug = np.linspace(0, 1, 33); du = ug[1] - ug[0]; thg = th0 + curl * ug
    rg = base_r + L * np.concatenate([[0], np.cumsum((np.sin(thg[1:]) + np.sin(thg[:-1])) / 2 * du)])
    hg = h0 + L * np.concatenate([[0], np.cumsum((np.cos(thg[1:]) + np.cos(thg[:-1])) / 2 * du)])
    r = np.interp(U, ug, rg); h = np.interp(U, ug, hg); th = th0 + curl * U
    w = prof_fn(prof, U)
    er = np.array([math.cos(az), math.sin(az), 0]); et = np.array([-math.sin(az), math.cos(az), 0])
    a = np.array([0, 0, 1.0])
    st, ct = np.sin(th)[:, None], np.cos(th)[:, None]
    T = st * er + ct * a
    Nin = -ct * er + st * a
    P = r[:, None] * er + h[:, None] * a + (V * W / 2 * w)[:, None] * et
    P = P + (cup * (W / 2) * w * V * V)[:, None] * Nin
    if ruf:
        P = P + (ruf * W * 0.1 * np.sin(rfreq * np.pi * V + U * 7) * smoothstep((U - 0.35) / 0.65))[:, None] * Nin
    N = unit(-Nin + (2 * cup * V)[:, None] * et)
    return dict(P=P, N=N, T=T, U=U, V=V, w=w, et=np.tile(et, (len(U), 1)))

def bez(P0, P1, P2, P3, t):
    t = t[:, None]; o = 1 - t
    p = o ** 3 * P0 + 3 * o * o * t * P1 + 3 * o * t * t * P2 + t ** 3 * P3
    d = 3 * o * o * (P1 - P0) + 6 * o * t * (P2 - P1) + 3 * t * t * (P3 - P2)
    return p, unit(d)

# ----------------------------------------------------------------------------
# Bảng ký tự: mỗi loại bề mặt có "thang" ký tự từ tối -> sáng
# ----------------------------------------------------------------------------
RAMPS = {
    "dust": ".·'`:°+o*✧", "spark": "·°+*✧✦", "stem": ":;l!i|I1",
    "leaf": ".,:;+=xo%&#8", "paper": ".,:-=~+*%#@", "ribbon": "~-=+sS$%&8@",
    "center": "°o0O8&%@", "rose": ".,:;~+=ceaoS%&8@✿", "tulip": ".:;~+=*oO%&8#@❀",
    "peony": ".,:;+=*oe0%&B#@❀", "gerbera": ".:'`!|1lIX%#@*", "daisy": ".:;'+*°oO0@",
    "carn": ".,:;~=+*xX%&$#@", "lisi": ".,:;'~+=sS%$&@", "baby": "·.°o*O",
    "wax": ".°o*0O@", "tweedia": ".°+*xX✧", "orchid": ".:;~+=oO%&@❀",
    "bud": ".,:;+=*oO%@", "floater": ".,'~:;=+oO*%@",
}
FALLBACK = {"✿": "*", "❀": "@", "✧": "+", "✦": "+", "·": ".", "°": "o"}
DIRCH = "-/|\\"
CHARS = []
for _s in list(RAMPS.values()) + [DIRCH]:
    for _c in _s:
        if _c not in CHARS:
            CHARS.append(_c)
CIDX = {c: i for i, c in enumerate(CHARS)}
RL = 16
RAMP_TBL = np.zeros((len(RAMPS), RL), np.int32)
for _k, (_n, _s) in enumerate(RAMPS.items()):
    for _j in range(RL):
        RAMP_TBL[_k, _j] = CIDX[_s[min(len(_s) - 1, int(_j * len(_s) / RL))]]
DIR_IDX = np.array([CIDX[c] for c in DIRCH])
KID = {n: i for i, n in enumerate(RAMPS)}
LIT = np.array([n not in ("dust", "spark") for n in RAMPS])

PAL = {
    "rose_wine": ((95, 8, 35), (205, 45, 80)), "rose_blush": ((200, 110, 130), (250, 190, 200)),
    "rose_coral": ((210, 70, 80), (255, 150, 140)), "tulip_pink": ((205, 80, 140), (250, 170, 205)),
    "tulip_cream": ((225, 205, 150), (255, 248, 225)), "peony_pink": ((220, 120, 155), (255, 205, 225)),
    "peony_cream": ((235, 200, 175), (255, 246, 235)), "gerb_coral": ((235, 80, 70), (255, 150, 110)),
    "gerb_peach": ((250, 140, 70), (255, 200, 120)), "daisy": ((205, 200, 185), (255, 252, 240)),
    "carn_pink": ((200, 60, 110), (250, 150, 190)), "carn_white": ((215, 205, 195), (255, 250, 240)),
    "lisi_lav": ((130, 100, 185), (205, 180, 240)), "lisi_cream": ((225, 210, 190), (255, 248, 238)),
    "orchid": ((210, 150, 190), (255, 235, 245)), "floater": ((230, 140, 175), (255, 225, 235)),
}
LEAF_PALS = [((20, 62, 38), (70, 150, 85)), ((60, 78, 30), (130, 145, 65)),
             ((22, 88, 78), (80, 170, 150)), ((28, 75, 45), (105, 175, 95))]

def pal(name):
    d, l = PAL[name]
    return np.array(d, float), np.array(l, float)

# ----------------------------------------------------------------------------
# Hình trái tim (dùng cho nhận diện và cho vị trí đích của cánh hoa)
# ----------------------------------------------------------------------------
HEART_K = 0.25
def heart_curve(n=4000):
    t = np.linspace(0, TAU, n, endpoint=False)
    return 16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)

def _heart_dense():
    x, y = heart_curve()
    P = np.column_stack([x * HEART_K, (y + 2.5) * HEART_K + 0.2])
    Pc = np.vstack([P, P[:1]])
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Pc, axis=0), axis=1))])
    return Pc, cum
HEART_PC, HEART_CUM = _heart_dense()
HEART_C = np.array([0.0, 0.2])

def heart_at(s):
    tot = HEART_CUM[-1]
    s = s % tot
    f = lambda q: np.stack([np.interp(q % tot, HEART_CUM, HEART_PC[:, 0]),
                            np.interp(q % tot, HEART_CUM, HEART_PC[:, 1])], 1)
    p = f(s)
    tg = unit(f(s + 0.04) - f(s - 0.04))
    nr = np.stack([tg[:, 1], -tg[:, 0]], 1)
    nr = np.where(((nr * (p - HEART_C)).sum(1) < 0)[:, None], -nr, nr)
    return p, tg, nr

def heart_targets(n, rng):
    tot = HEART_CUM[-1]
    s = (np.arange(n) + rng.uniform(-0.35, 0.35, n)) / n * tot
    p, tg, nr = heart_at(s)
    p = p + nr * rng.uniform(-0.1, 0.16, n)[:, None]
    P = np.column_stack([p, rng.uniform(-0.3, 0.3, n)])
    return P, np.column_stack([tg, np.zeros(n)])

# ----------------------------------------------------------------------------
# Camera3D
# ----------------------------------------------------------------------------
class Camera3D:
    def __init__(self):
        self.yaw = 0.55; self.pitch = 0.30; self.vel = 0.0; self.auto_gain = 0.0
        self.pitch_rest = None

    def matrix(self, t):
        y = self.yaw + 0.05 * math.sin(0.45 * t)
        p = self.pitch + 0.015 * math.sin(0.31 * t)
        cy, sy, cp, sp = math.cos(y), math.sin(y), math.cos(p), math.sin(p)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
        return (Rx @ Ry).astype(np.float32)

    def update(self, dt, gain_target, lock):
        self.auto_gain += (gain_target - self.auto_gain) * (1 - math.exp(-2.0 * dt))
        if lock:                     # hướng mặt trước để trái tim đối diện camera
            tgt = round(self.yaw / TAU) * TAU
            self.yaw += (tgt - self.yaw) * (1 - math.exp(-1.7 * dt))
            self.pitch += (0.07 - self.pitch) * (1 - math.exp(-1.5 * dt))
            self.vel = 0.0
        else:
            self.yaw += (AUTO_RATE * self.auto_gain + self.vel) * dt
            self.vel *= math.exp(-1.6 * dt)
            if self.pitch_rest is not None:
                self.pitch += (self.pitch_rest - self.pitch) * (1 - math.exp(-1.0 * dt))

# ----------------------------------------------------------------------------
# GestureRecognizer: nhận diện nét vẽ trái tim (chamfer distance + kiểm tra khía)
# ----------------------------------------------------------------------------
class GestureRecognizer:
    def __init__(self):
        x, y = heart_curve(300)
        t = np.column_stack([x, -y])
        t -= t.min(0); t /= t.max(0)
        self.tpl = t

    def recognize(self, pts):
        if len(pts) < 12:
            return False
        p = np.array(pts, float)
        mn, mx = p.min(0), p.max(0); size = mx - mn
        if size.min() < 60 or not (0.55 < size[0] / size[1] < 1.9):
            return False
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)]); L = cum[-1]
        if not (2.3 * size.max() < L < 7 * size.max()):
            return False
        if np.linalg.norm(p[0] - p[-1]) > 0.5 * size.max():
            return False
        s = np.linspace(0, L, 96)
        q = np.column_stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])])
        q = (q - mn) / size
        win = q[(np.abs(q[:, 0] - 0.5) < 0.05) & (q[:, 1] < 0.6)]
        if len(win) and win[:, 1].min() < 0.09:
            return False                                   # không có khía giữa
        if not ((q[q[:, 0] < 0.5, 1].min() < 0.14) and (q[q[:, 0] >= 0.5, 1].min() < 0.14)):
            return False
        D = np.linalg.norm(q[:, None] - self.tpl[None], axis=2)
        return D.min(1).mean() < 0.12 and D.min(0).mean() < 0.16

# ----------------------------------------------------------------------------
# Bouquet: dựng hình học các unit (cánh hoa, lá, thân, giấy, ruy băng)
# ----------------------------------------------------------------------------
def species_specs(name):
    sp = []
    if name == "rose":
        n = 15
        for i in range(n):
            t = i / (n - 1)
            sp.append(dict(L=.30 + .34 * t, W=.42 + .52 * t, th0=rad(5 + 60 * t ** 1.5), curl=rad(-32 + 78 * t),
                           cup=.55 - .2 * t, ruf=.15 * t, prof="round", az=i * GOLD, base_r=.03 + .13 * t,
                           h0=.1 * (1 - t), t=t))
    elif name == "peony":
        n = 26
        for i in range(n):
            t = i / (n - 1)
            sp.append(dict(L=.35 + .55 * t, W=.6 + .7 * t, th0=rad(10 + 60 * t ** 1.2), curl=rad(-8 + 48 * t),
                           cup=.4, ruf=.25 + .5 * t, rfreq=5.5, prof="round", az=i * GOLD,
                           base_r=.04 + .2 * t, h0=.05 * (1 - t), t=t))
    elif name == "tulip":
        for i in range(6):
            o = i < 3
            sp.append(dict(L=1.35 if o else 1.25, W=.8 if o else .72, th0=rad(3 if o else 1), curl=rad(14 if o else 9),
                           cup=.6, prof="pointed", az=(i * TAU / 3 + .2) if o else ((i - 3) * TAU / 3 + TAU / 6 + .2),
                           base_r=.2 if o else .15, t=.9 if o else .5))
    elif name == "gerbera":
        for rows, (n, L, th, h0, br, off) in enumerate([(26, .78, 78, 0, .18, 0), (22, .7, 70, .05, .16, .5),
                                                        (16, .6, 60, .09, .14, .25)]):
            for i in range(n):
                sp.append(dict(L=L, W=.2, th0=rad(th), curl=rad(-8), cup=.12, prof="strap",
                               az=(i + off) * TAU / n, base_r=br, h0=h0, t=.4 + .3 * rows))
    elif name == "daisy":
        for rows, (n, L, th, h0, off) in enumerate([(16, .5, 84, 0, 0), (12, .45, 76, .03, .5)]):
            for i in range(n):
                sp.append(dict(L=L, W=.15, th0=rad(th), curl=rad(-6), cup=.1, prof="strap",
                               az=(i + off) * TAU / n, base_r=.12, h0=h0, t=.5 + .4 * rows))
    elif name == "carn":
        cfg = [(6, .35, .35, 8, -8, .04), (8, .48, .42, 25, 8, .08), (10, .6, .5, 42, 20, .12), (12, .72, .55, 60, 30, .16)]
        for r, (n, L, W, th, cu, br) in enumerate(cfg):
            for i in range(n):
                sp.append(dict(L=L, W=W, th0=rad(th), curl=rad(cu), cup=.45, ruf=.5, prof="round", tooth=True,
                               az=(i + .5 * (r % 2)) * TAU / n, base_r=br, t=r / 3))
    elif name == "lisi":
        for r, (L, W, th, cu) in enumerate([(.85, .85, 55, 25), (.7, .75, 38, 18), (.55, .6, 22, 5)]):
            for i in range(5):
                sp.append(dict(L=L, W=W, th0=rad(th), curl=rad(cu), cup=.3, ruf=.3, prof="round",
                               az=(i + .4 * r) * TAU / 5, base_r=.05 + .04 * (2 - r), t=1 - r / 2.5))
    elif name == "orchid":
        for az, L, W, th in [(90, .8, .45, 68), (210, .8, .4, 80), (330, .8, .4, 80), (0, .85, .9, 85), (180, .85, .9, 85)]:
            sp.append(dict(L=L, W=W, th0=rad(th), curl=rad(-5), cup=.2, prof="wide" if W > .5 else "pointed",
                           az=rad(az), base_r=.05, t=.7))
        sp.append(dict(L=.45, W=.4, th0=rad(60), curl=rad(40), cup=.3, prof="round", az=rad(270), base_r=.04, t=.3))
    elif name == "bud":
        for i in range(5):
            sp.append(dict(L=.4, W=.24, th0=rad(4), curl=rad(6), cup=.6, prof="pointed", az=i * TAU / 5, base_r=.05, t=.6))
    return sp

SPECIES_KIND = {"rose": "rose", "peony": "peony", "tulip": "tulip", "gerbera": "gerbera", "daisy": "daisy",
                "carn": "carn", "lisi": "lisi", "orchid": "orchid", "bud": "bud"}

# (loài, bảng màu, phi°, theta°, r, tỉ lệ)
MAIN = [
    ("peony", "peony_pink", 6, 30, 5.2, 1.0), ("rose", "rose_coral", 20, 165, 4.9, .95), ("tulip", "tulip_pink", 22, 300, 5.3, .9),
    ("rose", "rose_wine", 30, 95, 4.7, .95), ("rose", "rose_blush", 31, 225, 4.7, .95), ("tulip", "tulip_cream", 36, 355, 5.0, .85),
    ("lisi", "lisi_cream", 33, 40, 4.5, .9), ("gerbera", "gerb_coral", 35, 260, 4.5, .95),
    ("gerbera", "gerb_peach", 48, 10, 4.1, .9), ("peony", "peony_cream", 46, 70, 4.3, .9), ("lisi", "lisi_lav", 50, 130, 4.0, .95),
    ("carn", "carn_pink", 48, 190, 4.1, .9), ("orchid", "orchid", 53, 280, 3.9, .9), ("carn", "carn_white", 50, 330, 4.0, .85),
    ("daisy", "daisy", 56, 45, 3.6, .85), ("daisy", "daisy", 57, 160, 3.6, .85), ("daisy", "daisy", 56, 215, 3.6, .85),
    ("daisy", "daisy", 58, 305, 3.5, .85),
]

class Bouquet:
    def __init__(self, dens, seed=11):
        self.rng = np.random.default_rng(seed); self.dens = dens; self.us = []
        self._build(); self._finalize()

    # ---- thêm một unit ----
    def add(self, P, N, T, C, kind, ao=1.0, dirf=False, petal=False, stage=0, order=0.0, wob=0.0, pivot=None):
        n = len(P)
        if n == 0:
            return
        kv = KID[kind] if isinstance(kind, str) else kind
        self.us.append(dict(
            P=np.asarray(P, np.float32), N=np.asarray(N, np.float32), T=np.asarray(T, np.float32),
            C=np.asarray(C, np.float32), kind=np.broadcast_to(kv, (n,)).astype(np.int32),
            ao=np.broadcast_to(ao, (n,)).astype(np.float32), dirf=np.broadcast_to(dirf, (n,)).copy(),
            petal=petal, stage=stage, order=order, wob=wob, pivot=pivot))

    def _petal(self, spec, F, origin, pl, kind, stage, order, s, wob=0.035):
        sp = dict(spec); t = sp.pop("t", .5)
        for k in ("L", "W", "base_r", "h0"):
            if k in sp:
                sp[k] *= s
        d = make_surface(self.rng, self.dens, **sp)
        u = d["U"]
        col = (pl[0] + (pl[1] - pl[0]) * (u ** 1.2)[:, None]) * self.rng.uniform(.9, 1.07)
        ao = (0.5 + 0.5 * u ** 0.5) * (0.7 + 0.3 * t)
        self.add(origin + d["P"] @ F.T, d["N"] @ F.T, d["T"] @ F.T, col, kind, ao, False, True, stage, order, wob)

    def _disk(self, F, origin, R, hmax, h0, c_in, c_out, kind, order, ring=False):
        rng = self.rng
        n = max(8, int(math.pi * R * R * self.dens ** 2 * 1.2))
        r = R * np.sqrt(rng.random(n)); ph = rng.uniform(0, TAU, n); q = r / R
        P = np.column_stack([r * np.cos(ph), r * np.sin(ph), h0 + hmax * (1 - q * q)])
        N = unit(np.column_stack([.8 * q * np.cos(ph), .8 * q * np.sin(ph), np.ones(n)]))
        m = (0.5 + 0.5 * np.sin(q * 18))[:, None] if ring else q[:, None]
        col = np.array(c_in) * (1 - m) + np.array(c_out) * m
        self.add(origin + P @ F.T, N @ F.T, N @ F.T, col, "center", 1.0, False, False, 5, order, 0.02)

    def _stem(self, pts, tans, ca, cb, wob=0.0, stage=0, chunk=12):
        n = len(pts); rng = self.rng
        for i in range(0, n, chunk):
            sl = slice(i, min(n, i + chunk)); m = len(pts[sl])
            f = (np.arange(i, i + m) / max(1, n - 1))[:, None]
            col = (np.array(ca) + (np.array(cb) - np.array(ca)) * f) * rng.uniform(.9, 1.1)
            self.add(pts[sl], np.tile([0, 0, -1.0], (m, 1)), tans[sl], col, "stem", 0.9, True, False, stage, i / n, wob)

    def _mini(self, c, face, r, col, cc, kind, order):
        rng = self.rng
        F = make_frame(face, rng.uniform(0, TAU))
        ang = np.arange(5) * TAU / 5
        loc = np.vstack([np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(5)]), [[0, 0, .01]],
                         [[0, 0, -.01]]])
        P = c + loc @ F.T
        C = np.vstack([np.tile(col, (5, 1)), [cc], [cc]]) * rng.uniform(.9, 1.05)
        self.add(P, np.tile(face, (7, 1)), np.tile(face, (7, 1)), C, kind, 1.0, False, True, 4, order, 0.06)

    # ---- bó hoa ----
    def _build(self):
        rng = self.rng; d = self.dens
        self._paper(); self._ribbon()
        heads = []
        nF = len(MAIN)
        for rank, (sp_name, pn, phi, th, r, s) in enumerate(MAIN):
            phi, th = rad(phi), rad(th + rng.uniform(-6, 6))
            dr = np.array([math.sin(phi) * math.cos(th), math.cos(phi), math.sin(phi) * math.sin(th)])
            hz = unit([math.cos(th), 0, math.sin(th)])
            face = unit(dr * .65 + hz * .45 + rng.normal(0, .06, 3))
            head = BIND + r * dr
            heads.append((head, face, dr))
            F = make_frame(face, rng.uniform(0, TAU))
            # thân
            P0 = np.array([0.12 * math.cos(th), -3.55, 0.12 * math.sin(th)])
            P1 = BIND + rng.normal(0, .12, 3)
            P3 = head - face * .12; P2 = P3 - face * 1.5
            ln = np.linalg.norm(head - P0) * 1.15
            t = np.linspace(0, 1, max(10, int(ln * d * .85)))
            pts, tans = bez(P0, P1, P2, P3, t)
            self._stem(pts, tans, (45, 90, 42), (90, 150, 80))
            # cánh hoa
            kind = SPECIES_KIND[sp_name]; pl = pal(pn)
            for spc in species_specs(sp_name):
                self._petal(spc, F, head, pl, kind, 3, .5 * rank / nF + .5 * spc.get("t", .5), s)
            # nhụy
            od = .5 * rank / nF + .6
            if sp_name == "gerbera":
                self._disk(F, head, .24 * s, .1 * s, .02, (70, 35, 28), (240, 190, 50), "center", od, True)
            elif sp_name == "daisy":
                self._disk(F, head, .16 * s, .08 * s, .02, (250, 205, 60), (225, 160, 30), "center", od)
            elif sp_name == "peony":
                self._disk(F, head, .13 * s, .05, .22 * s, (250, 215, 90), (230, 170, 60), "center", od)
            elif sp_name in ("lisi", "carn"):
                self._disk(F, head, .08 * s, .05, .15 * s, (240, 230, 150), (220, 190, 90), "center", od)
            elif sp_name == "orchid":
                self._disk(F, head, .07 * s, .08, .1, (255, 250, 245), (230, 200, 220), "center", od)
            # nụ nhỏ
            if sp_name in ("lisi", "rose") and rng.random() < .9:
                for _ in range(2):
                    side = unit(np.cross(face, rng.normal(size=3)))
                    bp = head - face * 1.0 + side * rng.uniform(.5, .9)
                    bf = unit(face + side * .6)
                    self._petal_group_bud(bp, bf, pn, rank, nF)
                    t2 = np.linspace(0, 1, 10)
                    p2, tn2 = bez(head - face * 1.0, head - face * .9 + side * .3, bp - bf * .4, bp - bf * .05, t2)
                    self._stem(p2, tn2, (60, 110, 55), (90, 150, 80), 0.0, 1)
            # lá trên thân
            if rank % 2 == 0:
                tl = rng.uniform(.6, .78)
                lp, ltn = bez(P0, P1, P2, P3, np.array([tl]))
                phi_w = math.atan2(lp[0, 2], lp[0, 0]) + rng.uniform(-.4, .4)
                self._leaf(lp[0], phi_w, rad(rng.uniform(40, 70)), rng.uniform(1.3, 2.1), rng.uniform(.45, .7),
                           rad(rng.uniform(25, 55)), rng.integers(0, 4), 1, rng.random())
        # lá viền quanh miệng giấy
        for i in range(10):
            ph = TAU * i / 10 + rng.uniform(-.2, .2)
            self._leaf(np.array([1.1 * math.cos(ph), -1.0, 1.1 * math.sin(ph)]), ph, rad(rng.uniform(62, 82)),
                       rng.uniform(2.0, 2.9), rng.uniform(.7, .95), rad(rng.uniform(30, 55)), rng.integers(0, 4), 1, i / 10)
        # hoa phụ
        self._spray("baby", 6, rad(60), 4.8, (245, 245, 238), .06, (250, 235, 150), 12)
        for ph_, th_, rr in [(22, 20, 5.3), (48, 120, 4.6), (35, 210, 5.0), (52, 255, 4.4), (30, 330, 5.2), (58, 80, 4.0)]:
            self._spray("baby", ph_, rad(th_), rr, (245, 245, 238), .06, (250, 235, 150), 12)
        for ph_, th_, rr in [(40, 160, 4.9), (45, 300, 4.6), (26, 60, 5.4)]:
            self._spray("wax", ph_, rad(th_), rr, (248, 175, 195), .09, (150, 40, 60), 8)
        for ph_, th_, rr in [(38, 195, 4.8), (30, 275, 5.0)]:
            self._spray("tweedia", ph_, rad(th_), rr, (140, 190, 235), .11, (240, 245, 255), 6)

    def _petal_group_bud(self, c, face, pn, rank, nF):
        F = make_frame(face, self.rng.uniform(0, TAU)); pl = pal(pn)
        for spc in species_specs("bud"):
            self._petal(spc, F, c, pl, "bud", 4, rank / nF, 1.0, 0.05)

    def _leaf(self, origin, phi, tilt, L, W, curl, pi, stage, order):
        rng = self.rng
        F = make_frame(np.array([0, 1.0, 0]), 0)
        d = make_surface(rng, self.dens, L=L, W=W, th0=tilt, curl=curl, cup=.3, prof="lance", az=math.pi / 2 - phi)
        u, v = d["U"], d["V"]
        mid = np.abs(v) * d["w"] * W / 2 < 0.02
        lat = (((u * 9 - np.abs(v) * 1.6) % 1.0) < .1) & (u > .12) & (~mid) & (np.abs(v) > .1)
        T = np.where(lat[:, None], unit(d["T"] * .75 + np.sign(v)[:, None] * d["et"] * .65), d["T"])
        dk, lt = np.array(LEAF_PALS[pi][0], float), np.array(LEAF_PALS[pi][1], float)
        col = (dk + (lt - dk) * (u ** .9)[:, None]) * rng.uniform(.9, 1.1)
        dirf = mid | lat
        col = np.where(dirf[:, None], np.minimum(col * 1.3 + 18, 255), col)
        ao = 0.55 + 0.45 * u ** .6
        self.add(origin + d["P"] @ F.T, d["N"] @ F.T, T @ F.T, col, "leaf", ao, dirf, False, stage, order, 0.03)

    def _spray(self, name, phi_d, th, r, col, rb, cc, nbl):
        rng = self.rng; d = self.dens
        phi = rad(phi_d) if phi_d > 3 else phi_d
        dr = np.array([math.sin(phi) * math.cos(th), math.cos(phi), math.sin(phi) * math.sin(th)])
        tip = BIND + r * dr
        P0 = np.array([0.1 * math.cos(th), -3.5, 0.1 * math.sin(th)])
        t = np.linspace(0, 1, max(10, int(np.linalg.norm(tip - P0) * d * .8)))
        pts, tans = bez(P0, BIND + rng.normal(0, .1, 3), tip - dr * 1.3, tip, t)
        green = ((70, 120, 65), (120, 165, 100))
        self._stem(pts, tans, *green, 0.0, 0)
        kindn = name if name in KID else "baby"
        n_br = max(3, nbl // 3); made = 0
        blossoms = [(tip, dr)]
        for _ in range(n_br):
            tb = rng.uniform(.68, .95)
            B, tg = bez(P0, BIND, tip - dr * 1.3, tip, np.array([tb])); B = B[0]
            bd = unit(tg[0] + rng.normal(0, .9, 3)); ln = rng.uniform(.4, .8)
            bt = np.linspace(0, 1, max(4, int(ln * d * .8)))
            e = B + bd * ln
            bp, btn = bez(B, B + bd * ln * .4, e - bd * .1 + np.array([0, .05, 0]), e, bt)
            self._stem(bp, btn, *green, 0.0, 1, 10)
            blossoms.append((e, bd))
            for q in (.45, .75):
                blossoms.append((B + bd * ln * q + rng.normal(0, .04, 3), unit(bd + rng.normal(0, .5, 3))))
        for c, fd in blossoms[:nbl + 2]:
            self._mini(c, fd, rb * rng.uniform(.8, 1.2), np.array(col, float), np.array(cc, float), kindn, rng.random())

    def _paper(self):
        rng = self.rng; d = self.dens * .8
        Y0, Y1 = -3.7, -0.95
        sheets = [(-math.pi / 2, rad(78), (205, 128, 150), (236, 176, 192)),
                  (-math.pi / 2 + TAU / 3, rad(100), (48, 42, 92), (86, 76, 150)),
                  (-math.pi / 2 - TAU / 3, rad(100), (228, 216, 196), (255, 246, 232))]
        for k, (c0, span, cd, cl) in enumerate(sheets):
            nA = int(4 * span * d) + 4; nS = int((Y1 - Y0 + .9) * d) + 4
            A, S = np.meshgrid(np.arange(nA), np.arange(nS))
            a = (-1 + 2 * (A + rng.random(A.shape)) / nA).ravel(); s = ((S + rng.random(S.shape)) / nS).ravel()
            th = c0 + a * span
            top = Y1 + .55 * np.abs(a) ** 2.2
            y = Y0 + s * (top - Y0)
            sn = np.clip((y - Y0) / (Y1 - Y0), 0, 1.3)
            rp = np.sin(9 * th + 3 * sn + k)
            r = (0.18 + 1.7 * sn ** 1.25 + k * .05) * (1 + .08 * rp)
            P = np.column_stack([r * np.cos(th), y, r * np.sin(th)])
            slope = 1.7 * 1.25 * np.clip(sn, .02, 1.3) ** .25 / (Y1 - Y0)
            ct, st_ = np.cos(th), np.sin(th)
            N = unit(np.column_stack([ct, -slope, st_]) + .4 * np.cos(9 * th + 3 * sn + k)[:, None] *
                     np.column_stack([-st_, 0 * th, ct]))
            T = unit(np.column_stack([ct * slope, np.ones_like(th), st_ * slope]))
            fold = np.abs(rp) > .985
            col = (np.array(cd) + (np.array(cl) - np.array(cd)) * (sn ** 1.2)[:, None])
            ao = 0.5 + 0.5 * np.clip(sn, 0, 1) ** .7
            pid = np.minimum(((a + 1) / 2 * 5).astype(int), 4) * 4 + np.minimum((s * 4).astype(int), 3)
            for q in np.unique(pid):
                m = pid == q
                self.add(P[m], N[m], T[m], col[m], "paper", ao[m], fold[m], False, 2, rng.random(), 0.0)

    def _ribbon(self):
        rng = self.rng; d = self.dens
        rr = lambda y: (0.18 + 1.7 * np.clip((y + 3.7) / 2.75, 0, 1) ** 1.25) * 1.12 + .17
        yb = -1.55; rb = float(rr(yb))
        rc, rd = np.array([235, 165, 175], float), np.array([250, 215, 200], float)
        nA = int(TAU * rb * d * .85); nV = 3
        A, V = np.meshgrid(np.arange(nA), np.arange(nV))
        th = ((A + rng.random(A.shape)) / nA * TAU).ravel(); y = yb + ((V + rng.random(V.shape)) / nV - .5).ravel() * .22
        P = np.column_stack([rb * np.cos(th), y, rb * np.sin(th)])
        N = np.column_stack([np.cos(th), np.zeros_like(th), np.sin(th)])
        T = np.column_stack([-np.sin(th), np.zeros_like(th), np.cos(th)])
        pid = (th / TAU * 8).astype(int)
        for q in range(8):
            m = pid == q
            self.add(P[m], N[m], T[m], rc + (rd - rc) * rng.random((m.sum(), 1)), "ribbon", 1.0, True, False, 2, rng.random())
        K = np.array([0, yb, -rb - .05])
        n = max(12, int(.5 * d * d * .06 * 8))
        kp = K + rng.normal(size=(n, 3)) * np.array([.07, .07, .05])
        self.add(kp, np.tile([0, 0, -1.0], (n, 1)), np.tile([0, 1.0, 0], (n, 1)), np.tile(rc * .85, (n, 1)), "ribbon", 1.0, False, False, 2, .5)
        for sx in (-1, 1):                                # hai vòng nơ
            m = max(14, int(2.4 * d * .8)); ph = rng.uniform(0, TAU, m); rw = rng.uniform(-1, 1, m) * .06
            lp = np.column_stack([sx * (.42 + (.4 + rw) * np.cos(ph)), .08 + (.2 + rw) * np.sin(ph), 0 * ph - .03 * np.cos(ph)]) + K
            ltn = unit(np.column_stack([-sx * np.sin(ph) * .4, np.cos(ph) * .2, 0 * ph]))
            self.add(lp, np.tile([0, 0, -1.0], (m, 1)), ltn, np.tile(rc, (m, 1)) * rng.uniform(.9, 1.05, (m, 1)), "ribbon", 1.0, True, False, 2, .6, 0.04, K)
        for sx, ln in ((-1, 1.45), (1, 1.15)):            # hai dải rủ xuống (đung đưa)
            nU = int(ln * d * .85); nW = 3
            U_, W_ = np.meshgrid(np.arange(nU), np.arange(nW))
            u = ((U_ + rng.random(U_.shape)) / nU).ravel(); v = (((W_ + rng.random(W_.shape)) / nW) - .5).ravel()
            ctr = K + np.column_stack([sx * (.2 * u + .15 * np.sin(3 * u)), -ln * u, .9 * u * u * 0.5])
            P = ctr + np.column_stack([v * .17 * np.cos(2 * u), 0 * u, v * .17 * np.sin(2 * u)])
            self.add(P, np.tile([0, 0, -1.0], (len(u), 1)), np.tile([0, -1.0, 0], (len(u), 1)),
                     rc + (rd - rc) * u[:, None], "ribbon", 0.5 + .5 * (1 - u), True, False, 2, .7, 0.18, K)

    # ---- gộp mảng ----
    def _finalize(self):
        us = self.us; rng = self.rng; U = len(us); self.U = U
        counts = [len(u["P"]) for u in us]
        self.uidx = np.repeat(np.arange(U), counts).astype(np.int32)
        cat = lambda k: np.concatenate([u[k] for u in us])
        P = cat("P")
        self.HP = np.array([u["pivot"] if u["pivot"] is not None else u["P"].mean(0) for u in us], np.float32)
        self.local = (P - self.HP[self.uidx]).astype(np.float32)
        self.nrm = cat("N"); self.tan = cat("T"); self.col = cat("C"); self.kind = cat("kind")
        self.ao = cat("ao"); self.dirf = cat("dirf")
        self.N = len(P); self.phase = rng.random(self.N).astype(np.float32)
        self.is_petal = np.array([u["petal"] for u in us]); self.stage = np.array([u["stage"] for u in us])
        self.order = np.array([u["order"] for u in us], float); self.wob = np.array([u["wob"] for u in us])
        self.Vt = np.tile(np.eye(3), (U, 1, 1)); off = 0
        for i, u in enumerate(us):                       # hệ trục chính của từng cánh (để định hướng trong trái tim)
            n = counts[i]
            if u["petal"] and n >= 4:
                try:
                    vt = np.linalg.svd(self.local[off:off + n].astype(np.float64), full_matrices=False)[2]
                    if np.linalg.det(vt) < 0:
                        vt[2] *= -1
                    self.Vt[i] = vt
                except np.linalg.LinAlgError:
                    pass
            off += n
        # lịch hoạt ảnh mở đầu theo từng ký tự
        st = {0: (.8, 1.2), 1: (1.4, 1.1), 2: (1.9, 1.0), 3: (2.3, 2.0), 4: (3.6, 1.0), 5: (4.0, .7)}
        b = np.array([st[s][0] for s in self.stage]); sp = np.array([st[s][1] for s in self.stage])
        self.i_t0 = (b + sp * self.order)[self.uidx] + rng.random(self.N) * .35
        self.i_dur = rng.uniform(1.0, 1.5, self.N)
        self.intro_total = float((self.i_t0 + self.i_dur).max())
        dd = rng.normal(size=(self.N, 3)); dd /= np.linalg.norm(dd, axis=1, keepdims=True)
        self.off0 = (dd * rng.uniform(7, 20, (self.N, 1))).astype(np.float32)
        self.swirl = rng.uniform(-1.8, 1.8, self.N).astype(np.float32)

# ----------------------------------------------------------------------------
# UnitMotion: chuyển động của từng unit (đoạn Bezier + easing + xoay + trôi nổi)
# ----------------------------------------------------------------------------
class UnitMotion:
    def __init__(self, bq, rng):
        U = bq.U; self.U = U; self.HP = bq.HP.astype(np.float64); self.eye = np.tile(np.eye(3), (U, 1, 1))
        z3 = lambda: np.zeros((U, 3))
        self.active = np.zeros(U, bool)
        self.Pa = self.HP.copy(); self.Ra = self.eye.copy(); self.Pb = self.HP.copy(); self.C = self.HP.copy()
        self.t0 = np.zeros(U); self.dur = np.ones(U); self.ease = np.zeros(U, int)
        self.sax = unit(rng.normal(size=(U, 3))); self.spin = np.zeros(U)
        self.rax = np.tile([0, 0, 1.0], (U, 1)); self.rang = np.zeros(U)
        self.amp = z3(); self.fw = np.ones(U); self.fph = np.zeros(U); self.drift = z3()
        self.wax = unit(rng.normal(size=(U, 3))); self.wamp = bq.wob.astype(float)
        self.ww = rng.uniform(.8, 1.9, U); self.wph = rng.uniform(0, TAU, U); self.wob_t0 = np.full(U, -100.0)
        self.rng = rng

    def evaluate(self, t, wgain=1.0):
        if self.active.any():
            s = np.clip((t - self.t0) / self.dur, 0, 1)
            e = np.where(self.ease == 0, 1 - (1 - s) ** 3, np.where(s < .5, 4 * s ** 3, 1 - (-2 * s + 2) ** 3 / 2))
            o = 1 - e
            P = (o * o)[:, None] * self.Pa + (2 * o * e)[:, None] * self.C + (e * e)[:, None] * self.Pb
            tau = np.maximum(t - (self.t0 + self.dur), 0)
            P = P + self.amp * (np.sin(self.fw * tau + self.fph) - np.sin(self.fph))[:, None] + self.drift * tau[:, None]
            R = rodrigues(self.sax, self.spin * e) @ rodrigues(self.rax, self.rang * e) @ self.Ra
            a = self.active
            P = np.where(a[:, None], P, self.HP); R = np.where(a[:, None, None], R, self.eye)
        else:
            P = self.HP.copy(); R = self.eye.copy()
        g = smoothstep((t - self.wob_t0 - .3) / .7) * wgain
        R = rodrigues(self.wax, self.wamp * g * np.sin(self.ww * t + self.wph)) @ R
        return P, R

    def begin(self, t, idx, Pb, Rb, C, delay, dur, ease, spin, amp, fw, drift):
        P, R = self.evaluate(t)
        self.Pa[idx] = P[idx]; self.Ra[idx] = R[idx]; self.Pb[idx] = Pb; self.C[idx] = C
        ax, ang = rot_between(R[idx], Rb)
        self.rax[idx] = ax; self.rang[idx] = ang
        self.t0[idx] = t + delay; self.dur[idx] = dur; self.ease[idx] = ease; self.spin[idx] = spin
        self.amp[idx] = amp; self.fw[idx] = fw; self.fph[idx] = self.rng.uniform(0, TAU, len(idx)); self.drift[idx] = drift
        self.active[idx] = True; self.wob_t0[idx] = t

    def set_home(self):
        self.active[:] = False; self.spin[:] = 0; self.amp[:] = 0; self.drift[:] = 0

# ----------------------------------------------------------------------------
# Hạt nền và cánh hoa trôi nổi
# ----------------------------------------------------------------------------
class Dust:
    COLS = np.array([(255, 248, 235), (255, 200, 220), (225, 150, 215), (205, 185, 255),
                     (190, 170, 240), (170, 200, 255), (255, 255, 255)], np.float32)

    def __init__(self, n, rng):
        self.n = n
        self.p = np.column_stack([rng.uniform(-11, 11, n), rng.uniform(-6.5, 6.5, n), rng.uniform(-9, 10, n)]).astype(np.float32)
        self.mode = rng.integers(0, 4, n); v = np.zeros((n, 3), np.float32)
        v[:, 1] = np.where(self.mode == 0, rng.uniform(.08, .4, n), 0)
        v[:, 0] = np.where(self.mode == 1, rng.choice([-1, 1], n) * rng.uniform(.3, 1.1, n), 0)
        v[:, 1] += np.where(self.mode == 3, rng.normal(0, .08, n), 0); v[:, 0] += np.where(self.mode == 3, rng.normal(0, .08, n), 0)
        self.v = v; self.w = np.where(self.mode == 2, rng.uniform(.08, .45, n) * rng.choice([-1, 1], n), 0).astype(np.float32)
        self.col = self.COLS[rng.integers(0, len(self.COLS), n)]; self.ph = rng.uniform(0, TAU, n).astype(np.float32)
        self.fr = rng.uniform(.8, 3.0, n).astype(np.float32); self.big = rng.random(n) < .18
        self.kind = np.where(self.big, KID["spark"], KID["dust"]).astype(np.int32)
        self.z3 = np.zeros((n, 3), np.float32); self.zb = np.zeros(n, bool)

    def update(self, dt, t):
        p = self.p; p += self.v * dt
        a = self.w * dt; c, s = np.cos(a), np.sin(a); x, z = p[:, 0].copy(), p[:, 2].copy()
        p[:, 0] = x * c + z * s; p[:, 2] = -x * s + z * c
        p[:, 0] += 0.12 * np.sin(t * .7 + self.ph) * dt
        for ax, lim in ((0, 11), (1, 6.8), (2, 10)):
            p[:, ax] = (p[:, ax] + lim) % (2 * lim) - lim

    def batch(self, t, gain=1.0):
        tw = .5 + .5 * np.sin(t * self.fr + self.ph)
        al = (.18 + .82 * tw) * (.45 + .4 * self.big) * gain
        return dict(pos=self.p, nrm=self.z3, tan=self.z3, col=self.col, kind=self.kind, ph=self.ph, ao=1.0,
                    alpha=al.astype(np.float32), dirf=self.zb, Rs=None, scr=None)

class Floaters:
    """Cánh hoa trang trí bay quanh (không thuộc bó hoa)."""
    def __init__(self, n, dens, rng):
        self.n = n; self.rng = rng; loc = []; nl = []; col = []; ui = []
        sizes = rng.choice([.14, .26, .45, .8], n, p=[.3, .35, .25, .1])
        pl = pal("floater")
        for i in range(n):
            L = sizes[i]
            d = make_surface(rng, dens * .8, L=L, W=L * rng.uniform(.5, .8), th0=rad(rng.uniform(30, 80)),
                             curl=rad(rng.uniform(-20, 50)), cup=.4, prof="round")
            P = d["P"] - d["P"].mean(0); loc.append(P); nl.append(d["N"])
            tint = np.array([1, rng.uniform(.75, 1.05), rng.uniform(.8, 1.1)])
            base = np.array(pl[0]) + (np.array(pl[1]) - np.array(pl[0])) * rng.random()
            col.append(np.tile(base * tint, (len(P), 1)) * (0.7 + .3 * d["U"][:, None])); ui.append(np.full(len(P), i))
        self.loc = np.concatenate(loc).astype(np.float32); self.nl = np.concatenate(nl).astype(np.float32)
        self.col = np.minimum(np.concatenate(col), 255).astype(np.float32); self.ui = np.concatenate(ui)
        self.N = len(self.ui); self.ph = rng.random(self.N).astype(np.float32)
        self.fb = (sizes > .4) & (rng.random(n) < .6)
        self.P = np.zeros((n, 3)); self.V = np.zeros((n, 3))
        for i in range(n):
            self.respawn(i, True)
        self.eu = rng.uniform(0, TAU, (n, 3)); self.om = rng.normal(0, 1.0, (n, 3))
        self.sw = rng.uniform(.5, 1.5, n); self.sph = rng.uniform(0, TAU, n)
        self.kind = np.full(self.N, KID["floater"], np.int32); self.z3 = np.zeros(self.N, bool)

    def respawn(self, i, first=False):
        r = self.rng
        self.P[i] = [r.uniform(-10, 10), r.uniform(-6, 8) if first else r.uniform(5, 8), r.uniform(-8, 10)]
        if self.fb[i]:
            self.V[i] = [r.uniform(-.4, .4), -.15, -1.6]
            if not first:
                self.P[i, 2] = 11
        else:
            self.V[i] = [r.uniform(-.3, .3), -r.uniform(.15, .5), r.uniform(-.2, .2)]

    def update(self, dt, t):
        self.P += (self.V + np.column_stack([np.sin(t * self.sw + self.sph) * .35, np.cos(t * self.sw * .7) * .12,
                                             np.zeros(self.n)])) * dt
        self.eu += self.om * dt
        bad = (self.P[:, 1] < -7.5) | (np.abs(self.P[:, 0]) > 13) | (self.P[:, 2] < -CAM_DIST + 2.2) | (self.P[:, 2] > 13)
        for i in np.nonzero(bad)[0]:
            self.respawn(i)

    def batch(self, t, gain=1.0):
        n = self.n; e = np.eye(3)
        R = (rodrigues(np.tile(e[2], (n, 1)), self.eu[:, 2]) @ rodrigues(np.tile(e[1], (n, 1)), self.eu[:, 1]) @
             rodrigues(np.tile(e[0], (n, 1)), self.eu[:, 0])).astype(np.float32)
        Rs = R[self.ui]
        pos = np.einsum("nij,nj->ni", Rs, self.loc) + self.P[self.ui].astype(np.float32)
        nrm = np.einsum("nij,nj->ni", Rs, self.nl)
        return dict(pos=pos, nrm=nrm, tan=nrm, col=self.col, kind=self.kind, ph=self.ph, ao=1.0,
                    alpha=np.float32(.62 * gain), dirf=self.z3, Rs=None, scr=None)

class HeartHalo:
    """Hạt sáng bay quanh đường viền trái tim."""
    def __init__(self, n, rng):
        self.n = n; self.s = rng.random(n) * HEART_CUM[-1]; self.sp = rng.uniform(.15, .4, n); self.off = rng.random(n)
        self.jz = rng.uniform(-.4, .4, n).astype(np.float32); self.rd = rng.uniform(.3, 1.0, n)
        self.col = Dust.COLS[rng.integers(0, len(Dust.COLS), n)]; self.ph = rng.random(n).astype(np.float32)
        self.kind = np.full(n, KID["spark"], np.int32); self.z3 = np.zeros((n, 3), np.float32); self.zb = np.zeros(n, bool)

    def batch(self, t, gain):
        life = (t * self.sp + self.off) % 1.0
        p, _, nr = heart_at(self.s)
        q = p + nr * (.15 + self.rd * life)[:, None]
        pos = np.column_stack([q, self.jz]).astype(np.float32)
        return dict(pos=pos, nrm=self.z3, tan=self.z3, col=self.col, kind=self.kind, ph=self.ph, ao=1.0,
                    alpha=(np.sin(np.pi * life) * gain * .9).astype(np.float32), dirf=self.zb, Rs=None, scr=None)

# ----------------------------------------------------------------------------
# ASCIIRenderer
# ----------------------------------------------------------------------------
class ASCIIRenderer:
    LV = np.array([-.35, .55, -.75], np.float32) / np.linalg.norm([-.35, .55, -.75])

    def __init__(self, size, rows):
        self.rows_target = rows; self.resize(*size)

    def resize(self, W, H):
        self.W, self.H = W, H
        chh = max(8, int(H / self.rows_target))
        size = max(8, int(chh * .85))
        names = "consolas,lucidaconsole,dejavusansmono,couriernew,menlo,monospace"
        self.font = pygame.font.SysFont(names, size)
        self.sym = pygame.font.SysFont("segoeuisymbol,dejavusans,arialunicodems,notosanssymbols,symbola", size)
        self.hint_font = pygame.font.SysFont(names, 14)
        self.cw = max(4, self.font.size("M")[0]); self.chh = chh
        self.cols = max(1, W // self.cw); self.rows = max(1, H // chh)
        self.focal = SCALE_PER_H * H * CAM_DIST; self.cx = W / 2; self.cy = H * .53
        self.cache = {}
        self.draw_char = []
        for c in CHARS:
            use, fnt = c, self.font
            if not self._has(self.font, c):
                if self._has(self.sym, c):
                    fnt = self.sym
                else:
                    use = FALLBACK.get(c, "*")
            self.draw_char.append((fnt, use))

    @staticmethod
    def _has(font, c):
        if ord(c) < 128:
            return True
        try:
            m = font.metrics(c)
            return bool(m) and m[0] is not None
        except Exception:
            return False

    def glyph(self, key):
        s = self.cache.get(key)
        if s is None:
            ci, q = key >> 12, key & 4095
            col = (((q >> 8) & 15) * 17, ((q >> 4) & 15) * 17, (q & 15) * 17)
            fnt, ch = self.draw_char[ci]
            g = fnt.render(ch, True, col)
            s = pygame.Surface((self.cw, self.chh), pygame.SRCALPHA)
            s.blit(g, ((self.cw - g.get_width()) // 2, (self.chh - g.get_height()) // 2))
            self.cache[key] = s
        return s

    @staticmethod
    def sel(x, idx):
        return x[idx] if getattr(x, "ndim", 0) else x

    def process(self, cam_RT, b, t):
        pc = b["pos"] @ cam_RT
        z = pc[:, 2] + CAM_DIST
        ok = z > 1.0
        inv = self.focal / np.where(ok, z, 1.0)
        c = np.floor((self.cx + pc[:, 0] * inv) / self.cw); r = np.floor((self.cy - pc[:, 1] * inv) / self.chh)
        ok &= (c >= 0) & (c < self.cols) & (r >= 0) & (r < self.rows)
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            return None
        kind = b["kind"][idx]; lit = LIT[kind]
        n_w = np.einsum("nij,nj->ni", b["Rs"][idx], b["nrm"][idx]) if b["Rs"] is not None else b["nrm"][idx]
        nc = n_w @ cam_RT
        ndl = np.abs(nc @ self.LV)
        zi = z[idx]
        fog = np.clip(1.08 - .045 * (zi - (CAM_DIST - 4.0)), .35, 1.12)
        al = self.sel(b["alpha"], idx)
        bl = np.where(lit, .28 + .78 * ndl + .22 * (1 - np.abs(nc[:, 2])), 1.0) * self.sel(b["ao"], idx) * al * fog
        ph = b["ph"][idx]
        li = np.clip(((bl + .05 * np.sin(t * 1.6 + ph * TAU) * lit) / 1.05 * RL).astype(np.int32), 0, RL - 1)
        if b["scr"] is not None:
            sc = b["scr"][idx]
            rr = np.sin(idx * 12.9898 + np.floor(t * 14) * 78.233) * 43758.5453; rr = rr - np.floor(rr)
            li = np.where(rr < sc, (rr * 977 % 1 * RL).astype(np.int32) % RL, li)
        ch = RAMP_TBL[kind, li]
        df = self.sel(b["dirf"], idx)
        if np.any(df):
            tc = b["tan"][idx] @ cam_RT
            ang = np.mod(np.arctan2(tc[:, 1], tc[:, 0]), np.pi)
            ch = np.where(df, DIR_IDX[(np.floor(ang / (np.pi / 4) + .5).astype(np.int32)) % 4], ch)
        col = b["col"][idx] * np.clip(bl, 0, 1.25)[:, None] + (np.clip(bl - .95, 0, .4) * 230)[:, None]
        keep = bl > .06
        cell = (r[idx] * self.cols + c[idx]).astype(np.int64)
        return cell[keep], zi[keep], ch[keep], np.clip(col[keep], 0, 255)

    def render(self, screen, cam_R, batches, t):
        RT = cam_R.T.copy()
        res = [x for x in (self.process(RT, b, t) for b in batches) if x is not None]
        screen.fill(BG)
        if not res:
            return
        cell = np.concatenate([x[0] for x in res]); z = np.concatenate([x[1] for x in res])
        ch = np.concatenate([x[2] for x in res]); rgb = np.concatenate([x[3] for x in res])
        order = np.argsort(-z, kind="stable")                    # xa trước, gần ghi sau cùng (z-buffer)
        buf = np.full(self.rows * self.cols, -1, np.int64); buf[cell[order]] = order
        cells = np.nonzero(buf >= 0)[0]; w = buf[cells]
        q = np.minimum((rgb[w].astype(np.int32) + 8) >> 4, 15)
        qk = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
        m = qk > 0
        cells, w, qk = cells[m], w[m], qk[m]
        keys = ch[w].astype(np.int64) * 4096 + qk
        for k in np.unique(keys).tolist():
            if k not in self.cache:
                self.glyph(k)
        cache = self.cache
        xs = ((cells % self.cols) * self.cw).tolist(); ys = ((cells // self.cols) * self.chh).tolist()
        screen.blits([(cache[k], (x, y)) for k, x, y in zip(keys.tolist(), xs, ys)], False)

    def put(self, screen, x, y, c, rgb):
        q = [min(15, (v + 8) >> 4) for v in rgb]
        screen.blit(self.glyph(CIDX[c] * 4096 + q[0] * 256 + q[1] * 16 + q[2]),
                    ((x // self.cw) * self.cw, (y // self.chh) * self.chh))

# ----------------------------------------------------------------------------
# AnimationManager: máy trạng thái
# ----------------------------------------------------------------------------
IDLE_OK = ("BOUQUET_IDLE", "MANUAL_ROTATION")
LOCK_STATES = ("EXPLODING", "FREE_FLY", "HEART_FORMING", "HEART_IDLE", "HEART_DISSOLVING")

class AnimationManager:
    def __init__(self, app):
        self.app = app; self.rec = GestureRecognizer(); self.reset()

    def reset(self):
        self.state = "INTRO"; self.ts = 0.0; self.intro_t0 = 0.0; self.seg_end = 0.0
        self.halo = 0.0; self.wgain = 1.0; self.paused = False; self.dragging = False
        self.stroke = []; self.trail = []; self.drag_vel = 0.0
        self.ualpha = np.ones(self.app.bq.U, np.float32)

    def go(self, s):
        self.state = s; self.ts = 0.0

    # ---- đầu vào chuột ----
    def press(self, pos):
        if self.state in IDLE_OK and not self.dragging:
            self.dragging = True; self.stroke = [pos]; self.drag_vel = 0.0; self.state = "MANUAL_ROTATION"
            self.app.cam.pitch_rest = None

    def drag(self, rel, pos, dt):
        if not self.dragging:
            return
        cam = self.app.cam
        dy = -rel[0] * 0.0085
        cam.yaw += dy; cam.pitch = float(np.clip(cam.pitch + rel[1] * 0.005, -.5, .75))
        self.drag_vel = .7 * self.drag_vel + .3 * dy / max(dt, 1e-3)
        self.stroke.append(pos)

    def release(self, t):
        if not self.dragging:
            return
        self.dragging = False
        self.app.cam.vel = float(np.clip(self.drag_vel, -4, 4))
        was = self.state == "MANUAL_ROTATION"
        if was:
            self.state = "BOUQUET_IDLE"
        self.trail = [(p, t) for p in self.stroke[::2]]
        if was and self.rec.recognize(self.stroke):
            self.begin_explode(t)
        self.stroke = []

    # ---- cập nhật mỗi khung hình ----
    def update(self, dt, t):
        a = self.app; bq = a.bq; st = self.state; self.ts += dt
        if st == "INTRO" and self.ts > .9:
            self.go("ASSEMBLING"); self.intro_t0 = t
        elif st == "ASSEMBLING" and t - self.intro_t0 > bq.intro_total + .25:
            self.go("BOUQUET_IDLE")
        elif st == "EXPLODING" and t >= self.seg_end:
            self.go("FREE_FLY")
        elif st == "FREE_FLY" and self.ts > 2.0:
            self.begin_heart(t)
        elif st == "HEART_FORMING" and t >= self.seg_end:
            self.go("HEART_IDLE")
        elif st == "HEART_IDLE" and self.ts > 3.4:
            self.begin_dissolve(t)
        elif st == "HEART_DISSOLVING" and t >= self.seg_end:
            self.begin_reassemble(t)
        elif st == "REASSEMBLING" and t >= self.seg_end:
            a.motion.set_home(); self.go("BOUQUET_IDLE")
        st = self.state
        # camera
        gain = 1.0
        if self.paused or self.dragging:
            gain = 0.0
        elif st == "ASSEMBLING" or st == "INTRO":
            gain = .5
        elif st == "REASSEMBLING":
            gain = 1.0 if self.ts > 1.6 else 0.0
        a.cam.update(dt, gain, st in LOCK_STATES)
        # độ sáng phụ
        fade_t = .5 if st in ("HEART_FORMING", "HEART_IDLE", "HEART_DISSOLVING") else 1.0
        tgt = np.where(bq.is_petal, 1.0, fade_t).astype(np.float32)
        self.ualpha += (tgt - self.ualpha) * (1 - math.exp(-3 * dt))
        self.halo += ((1.0 if (st == "HEART_IDLE" and self.ts > .3) else 0.0) - self.halo) * (1 - math.exp(-2.5 * dt))
        wt = {"HEART_IDLE": 2.5, "FREE_FLY": 1.5}.get(st, 1.0)
        self.wgain += (wt - self.wgain) * (1 - math.exp(-2 * dt))

    # ---- bắt đầu các giai đoạn ----
    def begin_explode(self, t):
        a = self.app; bq = a.bq; m = a.motion; rng = a.rng; U = bq.U
        d = unit(bq.HP - np.array([0, .2, 0]) + rng.normal(size=(U, 3)) * .6); d[:, 2] -= .25 * rng.random(U); d = unit(d)
        dist = np.where(bq.is_petal, rng.uniform(2.2, 7.5, U), rng.uniform(1.2, 4.5, U))
        Pb = bq.HP + d * dist[:, None]; Pb[:, 1] -= rng.uniform(0, 1.5, U)
        mid = (bq.HP + Pb) / 2 + unit(rng.normal(size=(U, 3))) * rng.uniform(.5, 2.0, U)[:, None]
        delay = rng.uniform(0, .55, U); dur = rng.uniform(1.7, 2.5, U)
        spin = rng.uniform(-9, 9, U) * np.where(bq.is_petal, 1, .5)
        drift = np.column_stack([rng.normal(0, .05, U), -rng.uniform(.05, .22, U), rng.normal(0, .05, U)])
        m.begin(t, np.arange(U), Pb, m.eye, mid, delay, dur, 0, spin, rng.normal(size=(U, 3)) * .18,
                rng.uniform(.6, 1.5, U), drift)
        self.seg_end = t + float((delay + dur).max()); self.go("EXPLODING")

    def begin_heart(self, t):
        a = self.app; bq = a.bq; m = a.motion; rng = a.rng
        pidx = np.nonzero(bq.is_petal)[0]; n = len(pidx)
        P, R = m.evaluate(t)
        T, Tg = heart_targets(n, rng)
        op = np.argsort(np.arctan2(P[pidx, 1] - .2, P[pidx, 0])); ot = np.argsort(np.arctan2(T[:, 1] - .2, T[:, 0]))
        tgt = np.empty((n, 3)); tan = np.empty((n, 3)); tgt[op] = T[ot]; tan[op] = Tg[ot]
        W = np.zeros((n, 3, 3)); W[:, :, 0] = tan; W[:, 0, 1] = -tan[:, 1]; W[:, 1, 1] = tan[:, 0]; W[:, 2, 2] = 1
        s1 = rng.choice([-1.0, 1.0], n); s2 = rng.choice([-1.0, 1.0], n)
        D = np.zeros((n, 3, 3)); D[:, 0, 0] = s1; D[:, 1, 1] = s2; D[:, 2, 2] = s1 * s2
        Rt = rodrigues(unit(rng.normal(size=(n, 3))), rng.normal(0, .3, n))
        Rb = Rt @ W @ D @ bq.Vt[pidx]
        C = (P[pidx] + tgt) / 2 + unit(rng.normal(size=(n, 3))) * rng.uniform(1.0, 3.0, n)[:, None]
        delay = rng.uniform(0, 1.3, n); dur = rng.uniform(1.5, 2.1, n)
        m.begin(t, pidx, tgt, Rb, C, delay, dur, 1, TAU * rng.choice([-1, 0, 0, 1], n), rng.normal(size=(n, 3)) * .03,
                rng.uniform(1.2, 2.5, n), np.zeros((n, 3)))
        self.seg_end = t + float((delay + dur).max()) + .1; self.go("HEART_FORMING")

    def begin_dissolve(self, t):
        a = self.app; bq = a.bq; m = a.motion; rng = a.rng
        pidx = np.nonzero(bq.is_petal)[0]; n = len(pidx)
        P, R = m.evaluate(t); p = P[pidx]
        d = unit(p - np.array([0, .2, 0]) + rng.normal(size=(n, 3)) * .4); d[:, 2] += rng.uniform(-.4, .4, n); d = unit(d)
        Pb = p + d * rng.uniform(3, 8, n)[:, None]
        perp = unit(np.cross(d, [0, 0, 1.0])) * rng.uniform(-1.5, 1.5, n)[:, None]
        delay = rng.uniform(0, .7, n); dur = rng.uniform(1.7, 2.4, n)
        drift = np.column_stack([rng.normal(0, .05, n), -rng.uniform(.05, .2, n), rng.normal(0, .05, n)])
        m.begin(t, pidx, Pb, R[pidx], (p + Pb) / 2 + perp, delay, dur, 1, rng.uniform(-9, 9, n),
                rng.normal(size=(n, 3)) * .2, rng.uniform(.6, 1.4, n), drift)
        self.seg_end = t + float((delay + dur).max()); self.go("HEART_DISSOLVING")

    def begin_reassemble(self, t):
        a = self.app; bq = a.bq; m = a.motion; rng = a.rng; U = bq.U
        P, R = m.evaluate(t)
        base = {0: 0.0, 1: .5, 2: .2, 3: 1.0, 4: 2.4, 5: 1.4}; spr = {0: .6, 1: .7, 2: .5, 3: 1.8, 4: .8, 5: .8}
        delay = np.array([base[s] + spr[s] * o for s, o in zip(bq.stage, bq.order)]) + rng.random(U) * .25
        dur = rng.uniform(1.6, 2.4, U)
        C = (P + bq.HP) / 2 + unit(rng.normal(size=(U, 3))) * rng.uniform(.8, 2.2, U)[:, None]
        m.begin(t, np.arange(U), bq.HP.astype(np.float64), m.eye, C, delay, dur, 1,
                TAU * rng.choice([-1, 0, 0, 1], U), np.zeros((U, 3)), np.ones(U), np.zeros((U, 3)))
        a.cam.pitch_rest = 0.30
        self.seg_end = t + float((delay + dur).max()) + .05; self.go("REASSEMBLING")

# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
class App:
    def __init__(self, quality="MEDIUM"):
        pygame.init(); pygame.display.set_caption("ASCII Flower Bouquet")
        self.windowed = (1280, 800)
        self.screen = pygame.display.set_mode(self.windowed, pygame.RESIZABLE)
        self.clock = pygame.time.Clock(); self.fullscreen = False
        self.quality = quality if quality in QUALITY else "MEDIUM"
        self.build()

    def build(self):
        q = QUALITY[self.quality]
        self.rng = np.random.default_rng(5)
        self.bq = Bouquet(q["dens"])
        self.motion = UnitMotion(self.bq, self.rng)
        self.dust = Dust(q["dust"], self.rng); self.floaters = Floaters(q["floaters"], q["dens"], self.rng)
        self.halo = HeartHalo(160, self.rng)
        self.renderer = ASCIIRenderer(self.screen.get_size(), q["rows"])
        self.cam = Camera3D(); self.anim = AnimationManager(self)
        self.t = 0.0; self.last_input = 0.0; self.label_until = 3.0

    def restart(self):
        self.motion = UnitMotion(self.bq, self.rng); self.cam = Camera3D(); self.anim.reset(); self.last_input = self.t

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.windowed = self.screen.get_size()
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(self.windowed, pygame.RESIZABLE)
        self.renderer.resize(*self.screen.get_size())

    def bouquet_batch(self, t):
        bq = self.bq; an = self.anim
        P, R = self.motion.evaluate(t, an.wgain)
        Rs = R.astype(np.float32)[bq.uidx]
        pos = np.einsum("nij,nj->ni", Rs, bq.local) + P.astype(np.float32)[bq.uidx]
        alpha = an.ualpha[bq.uidx]; scr = None
        if an.state in ("INTRO", "ASSEMBLING"):
            ti = (t - an.intro_t0) if an.state == "ASSEMBLING" else -1.0
            s = (ti - bq.i_t0) / bq.i_dur
            e = 1 - (1 - np.clip(s, 0, 1)) ** 3
            o = (1 - e) ** 1.0
            a = bq.swirl * (1 - e) ** 1.5; c, sn = np.cos(a), np.sin(a)
            off = bq.off0 * o[:, None]
            off = np.column_stack([off[:, 0] * c + off[:, 2] * sn, off[:, 1], -off[:, 0] * sn + off[:, 2] * c])
            pos = pos + off.astype(np.float32)
            alpha = alpha * (np.where(s > 0, np.clip(s * 4, 0, 1), 0) * (.3 + .7 * e)).astype(np.float32)
            scr = ((1 - e) ** .8).astype(np.float32)
        return dict(pos=pos, nrm=bq.nrm, tan=bq.tan, col=bq.col, kind=bq.kind, ph=bq.phase, ao=bq.ao,
                    alpha=alpha, dirf=bq.dirf, Rs=Rs, scr=scr)

    def draw_hints(self, t):
        idle = t - self.last_input
        al = 1.0 if idle < 6 else max(0.0, 1 - (idle - 6) / 3)
        if t < self.label_until:
            al = max(al, 1.0)
        if al <= .02:
            return
        r = self.renderer; c = (int(120 * al), int(108 * al), int(135 * al))
        lines = ["i love u so "]
        y = self.screen.get_height() - 14 - len(lines) * 18
        for ln in lines:
            self.screen.blit(r.hint_font.render(ln, True, c), (14, y)); y += 18

    async def run(self):
        run = True
        while run:
            dt = min(.05, self.clock.tick(60) / 1000.0); self.t += dt; t = self.t
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    run = False
                elif e.type == pygame.VIDEORESIZE and not self.fullscreen:
                    self.screen = pygame.display.set_mode((e.w, e.h), pygame.RESIZABLE); self.renderer.resize(e.w, e.h)
                elif e.type == pygame.KEYDOWN:
                    self.last_input = t
                    if e.key == pygame.K_ESCAPE:
                        run = False
                    elif e.key == pygame.K_SPACE:
                        self.anim.paused = not self.anim.paused
                    elif e.key == pygame.K_r:
                        self.restart()
                    elif e.key == pygame.K_F11:
                        self.toggle_fullscreen()
                    elif e.key == pygame.K_q:
                        self.quality = QORDER[(QORDER.index(self.quality) + 1) % 4]; self.build(); self.label_until = self.t + 3
                    elif e.key == pygame.K_h and self.anim.state in IDLE_OK:
                        self.anim.dragging = False; self.anim.begin_explode(t)
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    self.last_input = t; self.anim.press(e.pos)
                elif e.type == pygame.MOUSEMOTION:
                    self.last_input = t
                    if e.buttons[0]:
                        self.anim.drag(e.rel, e.pos, dt)
                elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                    self.anim.release(t)
            self.anim.update(dt, t); self.dust.update(dt, t); self.floaters.update(dt, t)
            R = self.cam.matrix(t)
            batches = [self.dust.batch(t, 1.0), self.floaters.batch(t, 1.0), self.bouquet_batch(t)]
            if self.anim.halo > .01:
                batches.append(self.halo.batch(t, self.anim.halo))
            self.renderer.render(self.screen, R, batches, t)
            # vệt chuột khi vẽ
            an = self.anim; r = self.renderer
            if an.dragging and len(an.stroke) > 1:
                for p in an.stroke[::3]:
                    r.put(self.screen, p[0], p[1], "*", (255, 170, 210))
            elif an.trail:
                an.trail = [(p, tt) for p, tt in an.trail if t - tt < .8]
                for p, tt in an.trail[::2]:
                    f = 1 - (t - tt) / .8
                    r.put(self.screen, p[0], p[1], "·" if "·" in CIDX else ".", (int(255 * f), int(170 * f), int(210 * f)))
            self.draw_hints(t)
            pygame.display.flip()
            await asyncio.sleep(0)
        pygame.quit()

async def main():
    quality = sys.argv[1].upper() if len(sys.argv) > 1 else "MEDIUM"
    await App(quality).run()

if __name__ == "__main__":
    asyncio.run(main())
