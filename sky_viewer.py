# -*- coding: utf-8 -*-
"""
M31 盘内任意位置的天空预览器 / 烘焙器（交互式 GUI + 命令行）
================================================================

站在仙女座星系（M31）盘面内的任意位置、任意高度看向全天：
程序化生成 600 万颗恒星 + 银河系 / 本星系群 / 远景星系层，可实时预览，
也可导出线性 HDR 天空贴图：全天区 equirect EXR、六面 cubemap、分档天区块（64x / 128x）。

左侧：盘面俯视 2D 地图（XY 平面，+Z 朝你眼睛），点击选位置，高度用输入框给。
右侧：从该位置看出去的球面全景（equirect）；切到"望远镜"页可以用小视场看
      银河系、M33、M32 这些河外星系。

坐标约定与 bake_galaxy_sky.py 完全一致，别改：
    星系系右手系，中心原点，盘面 XY，+Z = 星系北极（地图上的"正高度"方向）。
    相机局部系：+X 右、+Y 上、+Z 后，朝 -Z 看。
    equirect：u=0.5 是正前方，u 向右递增，v 向下递增。
    方位角 az 从"指向星系中心"起算，绕 +Z 逆时针；仰角 el 向上为正。
        此时 u = 0.5 + az/360，v = 0.5 - el/180
    （望远镜页的视场中心可以直接用 az/el 指定。）

首次运行生成 600 万颗恒星缓存 catalog_*.npy（约 20 秒），之后秒开。

命令行：
    python sky_viewer.py --png sky.png --x 8 --y 0 --z 0 --yaw 0
    python sky_viewer.py --zoom --png m33.png --zoom-az 64 --zoom-el 17 --fov 8
    python sky_viewer.py --map map.png
    python sky_viewer.py --exr out.exr --w 8192 --h 4096 --cube 2048 --x 3 --y -10 --z 0.5 --yaw 74
    python sky_viewer.py --tiles-tex 64 --tiles-out tiles --x 3 --y -10 --z 0.5 --yaw 74
    python sky_viewer.py --selftest
"""

import math
import os
import sys
import threading
import time
import argparse

import numpy as np
from PIL import Image

import bake_galaxy_sky as B

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261205
N_STARS = 6_000_000

BAND_LEVEL = 0.50
OUTPUT_GAIN = 0.25             # 所有线性 HDR 输出统一压到原来的 25%
BACKGROUND = np.array([0.0018, 0.0038, 0.0085], np.float32)
PEDESTAL = 0.35
S_MAX = 34.0
TONE_EXPOSURE = 1.0

# 盘面配色：整体冷蓝，只有核球附近偏暖；尘埃靠"挡光变暗"出结构，不靠染色
SCAT_K = 0.05
GLOW_SAT = 1.30
SAT_REF = 0.55
SCAT_COLOR = np.array([0.55, 0.62, 0.95], np.float32)
COOL_DISK = np.array([0.34, 0.56, 1.00], np.float32)
WARM_DISK = np.array([1.00, 0.84, 0.74], np.float32)


# ---------------------------------------------------------------------------
# 星表
# ---------------------------------------------------------------------------
def catalog_paths():
    return (os.path.join(HERE, "catalog_pos.npy"),
            os.path.join(HERE, "catalog_mv.npy"),
            os.path.join(HERE, "catalog_rgb.npy"))


def build_catalog(n=N_STARS, log=print):
    p, m, c = catalog_paths()
    if all(os.path.exists(x) for x in (p, m, c)):
        return
    t0 = time.time()
    log(f"生成星表 {n / 1e6:.1f}M …")
    rng = np.random.default_rng(SEED)
    B.init_noise(SEED)
    pos, mv, rgb = B.sample_stars(n, np.zeros(3, np.float32), rng)
    np.save(p, np.asarray(pos, np.float32))
    np.save(m, np.asarray(mv, np.float32))
    np.save(c, (np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    log(f"星表完成 {time.time() - t0:.1f}s")


def load_catalog():
    global _CAT
    if _CAT is None:
        p, m, c = catalog_paths()
        _CAT = (np.load(p), np.load(m), np.load(c))
    return _CAT


_CAT = None


# ---------------------------------------------------------------------------
# 河外星系目录
# ---------------------------------------------------------------------------
class Galaxy:
    def __init__(self, name, az, el, dist, radius, incl, pa, peak, sprite, note=""):
        self.name = name
        self.pos = B._sky_dir_from_galactic(az, el) * dist
        self.radius = radius
        self.incl = incl
        self.pa = pa
        self.peak = peak
        self.sprite = sprite
        self.note = note


def _saturate(img, k):
    lum = (img * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=-1, keepdims=True)
    return np.clip(lum + (img - lum) * k, 0, None)


def _contrast_sprite(sp, gamma=1.0, sat=1.0):
    """提饱和 + 压暗中间调（gamma<1 提亮云絮质感）后重新归一化峰值。"""
    sp = _saturate(sp, sat)
    sp = np.power(np.clip(sp / max(float(sp.max()), 1e-6), 0, None), gamma)
    return (sp / max(float(sp.max()), 1e-6)).astype(np.float32)




def galaxy_catalog():
    # 精灵都是峰值归一化的高细节版：核球+宏规旋臂+尘埃暗带+HII 区+蓝星团
    sp_mw = _saturate(B.galaxy_sprite(1024, pitch_deg=13.0, seed=11, arms=2, arm_contrast=1.05,
                                      dust=0.80, bulge=1.0, hii=0.9, blue=1.0, warp=0.20), 1.08)
    sp_m33 = _contrast_sprite(B.triangulum_sprite(1024, seed=23), gamma=0.74, sat=1.42)
    sp_m32 = _saturate(B.elliptical_sprite(640, re_frac=0.46, sersic=2.6, tint=(1.00, 0.83, 0.58),
                                           seed=7, core=0.80, mottling=0.12, dust_patch=0.35,
                                           dust_band=0.50, shells=0.25, halo=0.14,
                                           outer_tint=(1.00, 0.86, 0.66)), 1.10)
    sp_m110 = _saturate(B.elliptical_sprite(640, re_frac=0.36, sersic=2.6, tint=(1.00, 0.86, 0.66),
                                            seed=9, core=0.25, dust_band=0.75, shells=0.22,
                                            halo=0.14, mottling=0.05), 1.08)
    sp_ngc185 = _saturate(B.elliptical_sprite(384, re_frac=0.34, sersic=2.2, tint=(1.00, 0.85, 0.66),
                                              seed=13, dust_patch=0.55, mottling=0.12, halo=0.10), 1.08)
    sp_ngc147 = _saturate(B.elliptical_sprite(384, re_frac=0.36, sersic=3.0, tint=(1.00, 0.86, 0.70),
                                              seed=15, mottling=0.07, halo=0.10), 1.08)
    sp_ic10 = _saturate(B.irregular_sprite(512, seed=41, tint=(0.76, 0.86, 1.00), hii=1.5,
                                           clumps=10, spread=0.50, dust=0.35), 1.08)
    sp_leo = _saturate(B.irregular_sprite(384, seed=47, tint=(0.78, 0.87, 1.00), hii=0.5,
                                          clumps=7, spread=0.45, dust=0.15), 1.08)

    return [
        # 名字, 方位角, 仰角, 距离(kpc), 半长轴(kpc), 倾角, 位置角, 峰值亮度
        Galaxy("银河系", 48.0, 26.0, 780.0, 15.0, 62.0, 34.0, 1.15, sp_mw, "直径 30 kpc，这里只有 2.2°"),
        Galaxy("M33", 64.0, 17.0, 200.0, 9.0, 55.0, -20.0, 1.80, sp_m33, "离得近，张角 5°"),
        Galaxy("M32", 2.0, 2.0, 8.0, 1.0, 35.0, 0.0, 1.85, sp_m32, "M31 的致密椭圆伴星系"),
        Galaxy("M110", -2.0, -4.0, 8.6, 2.6, 70.0, 15.0, 0.80, sp_m110, "NGC 205"),
        Galaxy("NGC 185", 30.0, -26.0, 200.0, 1.4, 45.0, 10.0, 0.14, sp_ngc185, ""),
        Galaxy("NGC 147", 26.0, -29.0, 220.0, 1.5, 55.0, -30.0, 0.11, sp_ngc147, ""),
        Galaxy("IC 10", 76.0, 9.0, 210.0, 1.6, 60.0, 0.0, 0.16, sp_ic10, "本星系群里的星暴矮星系"),
        Galaxy("狮子A", 12.0, 40.0, 240.0, 1.2, 50.0, 0.0, 0.09, sp_leo, ""),
    ]


DISTANT = None


def ensure_distant():
    """更远的一层背景星系（本星系群外），避开近邻大星系与银盘。"""
    global DISTANT
    if DISTANT is None:
        if not GALAXIES:
            GALAXIES.extend(galaxy_catalog())
        ex = []
        for gx in GALAXIES:
            dist = float(np.linalg.norm(gx.pos))
            ex.append((gx.pos / dist, math.degrees(math.atan2(gx.radius, dist))))
        DISTANT = B.distant_galaxy_field(excludes=ex)
    return DISTANT


# ---------------------------------------------------------------------------
# 投影
# ---------------------------------------------------------------------------
def dirs_equirect(W, H):
    lam = ((np.arange(W, dtype=np.float64) + 0.5) / W * 2.0 - 1.0) * math.pi
    phi = (0.5 - (np.arange(H, dtype=np.float64) + 0.5) / H) * math.pi
    L, P = np.meshgrid(lam, phi)
    return np.stack([np.cos(P) * np.sin(L), np.sin(P), -np.cos(P) * np.cos(L)]).astype(np.float32)


def rect_basis(center_w, roll_deg=0.0):
    """世界系小视场基：返回 (c, ex, ey)，c 是视场中心方向。"""
    c = B.normalize(np.asarray(center_w, np.float64)).astype(np.float32)
    tmp = np.array([0.0, 0.0, 1.0], np.float32)
    if abs(float(c @ tmp)) > 0.95:
        tmp = np.array([1.0, 0.0, 0.0], np.float32)
    ex = B.normalize(np.cross(tmp, c)).astype(np.float32)
    ey = B.normalize(np.cross(c, ex)).astype(np.float32)
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    return c, ex * cr + ey * sr, -ex * sr + ey * cr


def dirs_rectilinear(W, H, center_w, fov_deg, roll_deg=0.0):
    c, ex, ey = rect_basis(center_w, roll_deg)
    th = math.tan(math.radians(fov_deg) * 0.5)
    s = (np.arange(W, dtype=np.float32) + 0.5) / W * 2.0 - 1.0
    t = (np.arange(H, dtype=np.float32) + 0.5) / H * 2.0 - 1.0
    S, T = np.meshgrid(s, -t)
    d = (c[:, None, None] + ex[:, None, None] * (S * th)[None]
         + ey[:, None, None] * (T * th)[None])
    return (d / np.linalg.norm(d, axis=0, keepdims=True)).astype(np.float32)


def project_eq(dw, basis):
    """世界方向 (3,N) -> equirect (u,v)，与烘焙脚本同一套约定。"""
    dl = B.world_to_local(dw, basis)
    lon = np.arctan2(dl[0], -dl[2])
    lat = np.arcsin(np.clip(dl[1], -1, 1))
    return ((lon / (2 * math.pi) + 0.5) % 1.0, 0.5 - lat / math.pi,
            np.ones(dw.shape[1], bool))


def project_rect(dw, center_w, fov_deg, roll_deg=0.0, clip=True):
    c, ex, ey = rect_basis(center_w, roll_deg)
    th = math.tan(math.radians(fov_deg) * 0.5)
    zg = c[0] * dw[0] + c[1] * dw[1] + c[2] * dw[2]
    xg = ex[0] * dw[0] + ex[1] * dw[1] + ex[2] * dw[2]
    yg = ey[0] * dw[0] + ey[1] * dw[1] + ey[2] * dw[2]
    ok = zg > 1e-6
    den = np.where(ok, zg, 1.0)
    u = 0.5 + 0.5 * (xg / den) / th
    v = 0.5 - 0.5 * (yg / den) / th
    if not clip:
        return u, v, ok
    return u, v, ok & (np.abs(u - 0.5) <= 0.5) & (np.abs(v - 0.5) <= 0.5)


def resize_field(a, W, H, wrap=False):
    if wrap:
        p = np.concatenate([a[:, -3:], a, a[:, :3]], axis=1)
        im = Image.fromarray(np.ascontiguousarray(p, np.float32), mode="F").resize((W + 6, H), Image.BICUBIC)
        return np.asarray(im, np.float32)[:, 3:3 + W]
    im = Image.fromarray(np.ascontiguousarray(a, np.float32), mode="F").resize((W, H), Image.BICUBIC)
    return np.asarray(im, np.float32)


# ---------------------------------------------------------------------------
# 体积积分与标定
# ---------------------------------------------------------------------------
def march(obs, dl, steps=96, smax=S_MAX):
    N = dl.shape[1]
    I_d = np.zeros(N, np.float32)
    I_b = np.zeros(N, np.float32)
    tau = np.zeros(N, np.float32)
    I_h = np.zeros(N, np.float32)
    I_r = np.zeros(N, np.float32)
    ds = smax / steps
    d0, d1, d2 = dl[0], dl[1], dl[2]
    # 抖动采样点：固定中点采样时，正好穿过盘面的那些视线会漏进一整格薄盘，
    # 在天球上留下一条一像素宽的高亮线（斜穿盘面时尤其明显）
    rng = np.random.default_rng(20261205)
    for k in range(steps):
        s = (k + rng.random(N, dtype=np.float32)) * ds
        a, b, c, h, r = B.density(obs[0] + s * d0, obs[1] + s * d1, obs[2] + s * d2)
        I_d += a
        I_b += b
        tau += c
        I_h += h
        I_r += r
    return I_d * ds, I_b * ds, tau * ds * B.DUST_KAPPA, I_h * ds, I_r * ds


def glow_rgb(I_d, I_b, tau, scatter=True, I_h=None, I_r=None):
    """盘面辉光：整体冷蓝，核球附近偏暖；尘埃主要靠挡光变暗出结构。"""
    warm = np.clip(I_b * 1.6, 0.0, 0.80)[..., None]
    disk_col = COOL_DISK[None, None, :] * (1 - warm) + WARM_DISK[None, None, :] * warm
    rgb = (I_d[..., None] * disk_col
           + I_b[..., None] * B.BULGE_COLOR[None, None, :])
    # 近中性消光：尘埃带是"变暗"，不是"变橙"
    ext = np.stack([np.exp(-tau * 0.95), np.exp(-tau), np.exp(-tau * 1.02)], axis=-1)
    rgb = rgb * ext
    if scatter:
        # 只留一点冷色散射，让被尘埃挡住的边缘不至于死黑
        rgb = rgb + ((1.0 - np.exp(-tau)) * I_d * SCAT_K)[..., None] * SCAT_COLOR[None, None, :]
    if I_h is not None and I_r is not None:
        # 星云自发光：也在盘内，按半程光深衰减；只在盘面够亮的地方显色，
        # 否则贴盘发射层在低仰角的长路径上会把整片天染成紫底
        ext_e = np.exp(-tau * 0.55)[..., None]
        gate = np.clip(I_d / 0.35, 0.0, 1.0)[..., None]
        rgb = rgb + (I_h * B.EMIS_HII_K)[..., None] * B.EMIS_HII_COLOR[None, None, :] * ext_e * gate
        rgb = rgb + (I_r * B.EMIS_REF_K)[..., None] * B.EMIS_REF_COLOR[None, None, :] * ext_e * gate
    return rgb


def texture_layers(g, obs, dwc, ref):
    """把近场云絮与尘埃剪影按盘面亮度加权叠到辉光上：只有光带本身才有结构。

    不加权的话，高纬度那点微弱弥散光也会被纹理铺满，整片天看上去像云海。
    """
    lum = g.mean(axis=2, keepdims=True)
    w = np.clip(lum / max(0.45 * ref, 1e-9), 0.0, 1.0) ** 1.5
    m = B.band_mottle(obs, dwc).reshape(w.shape[0], w.shape[1], 1)
    v = B.band_dust_veil(obs, dwc).reshape(w.shape[0], w.shape[1], 1)
    return g * (1.0 + (m - 1.0) * w) * (1.0 + (v - 1.0) * w)


class Calib:
    glow_floor = 0.0
    glow_norm = 1.0
    star_scale = 1.0


CAL = Calib()
GALAXIES = []


def compute_calibration():
    B.init_noise(SEED)
    obs = np.array([8.0, 0.0, 0.0], np.float32)
    dl = dirs_equirect(96, 48).reshape(3, -1)
    I_d, I_b, tau, _I_h, _I_r = march(obs, dl, 96)
    g = glow_rgb(I_d.reshape(48, 96), I_b.reshape(48, 96), tau.reshape(48, 96), scatter=False)
    CAL.glow_floor = float(np.percentile(g[..., 1], 3.0))
    CAL.glow_norm = float(np.percentile(g[..., 1], 99.6))

    pos, mv, _ = load_catalog()
    d = np.asarray(pos[:2_000_000], np.float32) - obs
    dist = np.linalg.norm(d, axis=1)
    m_app = np.asarray(mv[:2_000_000]) + 5.0 * np.log10(np.maximum(dist, 1e-3) * 100.0)
    CAL.star_scale = 6.0 / max(float(np.percentile(10.0 ** (-0.4 * m_app), 99.9)), 1e-12)


# ---------------------------------------------------------------------------
# 点渲染
# ---------------------------------------------------------------------------
def splat(img, u, v, cols, valid, wrap):
    H, W = img.shape[:2]
    px = u * W - 0.5
    py = v * H - 0.5
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    fx, fy = (px - x0).astype(np.float32), (py - y0).astype(np.float32)
    ok = valid & (y0 >= 0) & (y0 < H - 1) & (x0 >= -1) & (x0 < W)
    if not ok.any():
        return
    x0, y0, fx, fy, cols = x0[ok], y0[ok], fx[ok], fy[ok], cols[ok]
    if wrap:
        x1 = (x0 + 1) % W
        x0 = x0 % W
    else:
        x1 = np.clip(x0 + 1, 0, W - 1)
        x0 = np.clip(x0, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    x1, y1 = np.clip(x1, 0, W - 1), np.clip(y1, 0, H - 1)

    gx0, gx1 = (1 - fx) ** 2, fx ** 2
    gy0, gy1 = (1 - fy) ** 2, fy ** 2
    nrm = 1.0 / np.maximum(gx0 * gy0 + gx1 * gy0 + gx0 * gy1 + gx1 * gy1, 1e-6)
    ws = (gx0 * gy0 * nrm, gx1 * gy0 * nrm, gx0 * gy1 * nrm, gx1 * gy1 * nrm)
    idx = (y0 * W + x0, y0 * W + x1, y1 * W + x0, y1 * W + x1)

    flat = img.reshape(-1, 3)
    size = W * H
    for c in range(3):
        val = cols[:, c]
        acc = np.zeros(size, np.float32)
        for i in range(4):
            acc += np.bincount(idx[i], weights=val * ws[i], minlength=size).astype(np.float32)
        flat[:, c] += acc


def splat_halo(img, u, v, cols, valid, wrap, gain=0.30):
    """给最亮的星加一圈 3×3 彩色光晕：单像素的点在缩略图里看不出颜色。"""
    H, W = img.shape[:2]
    px = u * W - 0.5
    py = v * H - 0.5
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    ok = valid & (y0 >= 1) & (y0 < H - 2) & (x0 >= -1) & (x0 < W + 1)
    if not ok.any():
        return
    x0, y0, cols = x0[ok], y0[ok], cols[ok]
    tap = np.array([0.22, 0.56, 0.22], np.float32)
    flat = img.reshape(-1, 3)
    size = W * H
    for dy in range(3):
        yy = np.clip(y0 - 1 + dy, 0, H - 1)
        for dx in range(3):
            xx = (x0 - 1 + dx) % W
            w = tap[dy] * tap[dx] * gain
            idx = yy * W + xx
            for c in range(3):
                flat[:, c] += np.bincount(idx, weights=cols[:, c] * w,
                                          minlength=size).astype(np.float32)


def paint_galaxy(img, dl, valid, g, obs):
    d = g.pos - obs
    dist = float(np.linalg.norm(d))
    if dist < 1e-6:
        return
    c = (d / dist).astype(np.float32)
    half = math.degrees(math.atan2(g.radius, dist))
    if half < 0.003:
        return
    tmp = np.array([0.0, 0.0, 1.0], np.float32)
    if abs(float(c @ tmp)) > 0.95:
        tmp = np.array([1.0, 0.0, 0.0], np.float32)
    e1 = B.normalize(np.cross(tmp, c)).astype(np.float32)
    e2 = B.normalize(np.cross(c, e1)).astype(np.float32)
    pa = math.radians(g.pa)
    e1r, e2r = e1 * math.cos(pa) + e2 * math.sin(pa), -e1 * math.sin(pa) + e2 * math.cos(pa)
    ci = max(math.cos(math.radians(g.incl)), 0.06)
    th = math.tan(math.radians(half))

    zg = c[0] * dl[0] + c[1] * dl[1] + c[2] * dl[2]
    m = (zg > math.cos(math.radians(half) * 1.8)) & valid
    if not m.any():
        return
    xg = e1r[0] * dl[0] + e1r[1] * dl[1] + e1r[2] * dl[2]
    yg = e2r[0] * dl[0] + e2r[1] * dl[1] + e2r[2] * dl[2]
    sx = 0.5 + 0.5 * (xg[m] / np.maximum(zg[m], 1e-4)) / th
    sy = 0.5 - 0.5 * (yg[m] / np.maximum(zg[m], 1e-4)) / (th * ci)
    inside = (sx >= 0) & (sx <= 1) & (sy >= 0) & (sy <= 1)
    if not inside.any():
        return
    n = g.sprite.shape[0]
    # 双线性采样：最近邻在缩略尺度下会把细节切成硬块 / 锯齿
    fx = np.clip(sx[inside], 0.0, 1.0) * (n - 1)
    fy = np.clip(sy[inside], 0.0, 1.0) * (n - 1)
    ix = np.clip(np.floor(fx).astype(np.int32), 0, n - 2)
    iy = np.clip(np.floor(fy).astype(np.int32), 0, n - 2)
    wx = (fx - ix).astype(np.float32)[:, None]
    wy = (fy - iy).astype(np.float32)[:, None]
    sp = g.sprite
    rgb = ((sp[iy, ix] * (1 - wx) + sp[iy, ix + 1] * wx) * (1 - wy)
           + (sp[iy + 1, ix] * (1 - wx) + sp[iy + 1, ix + 1] * wx) * wy) * g.peak
    lum = rgb.mean(axis=1, keepdims=True)
    rgb = np.clip(lum + (rgb - lum) * 1.10, 0, None)
    img.reshape(-1, 3)[np.flatnonzero(m)[inside]] += rgb


def tonemap(img, exposure=TONE_EXPOSURE, sat=1.30):
    """保色相的色调映射：按亮度压高光，色度按比例还原，避免亮星一律糊成白点。"""
    x = np.clip(img * exposure, 0, None)
    y = x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722
    yt = y / (1.0 + y)
    s = yt / np.maximum(y, 1e-8)
    rgb = x * s[..., None]
    g = rgb.mean(axis=-1, keepdims=True)
    # 只给够亮的像素加饱和，否则微弱背景会被推成脏棕色
    w = np.clip(yt * 3.0, 0.0, 1.0)[..., None]
    rgb = g + (rgb - g) * (1.0 + (sat - 1.0) * w)
    return (np.clip(rgb, 0, 1) ** (1 / 2.2) * 255.0 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------
# 主渲染
# ---------------------------------------------------------------------------
def camera_basis_yaw(obs, yaw_deg):
    az = math.radians(yaw_deg)
    f = np.array([-math.cos(az), math.sin(az), 0.0], np.float64)
    return B.camera_basis(obs, obs + f, up=(0, 0, 1))


def render_sky(obs, yaw_deg, mode="eq", W=1024, H=512, fov=12.0, center_w=None,
               show_stars=True, show_galaxies=True, star_step=None, steps=96,
               cw=None, ch=None, band_scale=1.0, exposure=TONE_EXPOSURE):
    obs = np.asarray(obs, np.float32)
    basis = camera_basis_yaw(obs, yaw_deg)
    wrap = mode == "eq"

    if wrap:
        dl = dirs_equirect(W, H)
        dw = B.local_to_world(dl.reshape(3, -1), basis).reshape(3, H, W)
        cw, ch = cw or max(192, min(1024, W // 4)), ch or max(192, min(1024, W // 4)) // 2
        dwc = B.local_to_world(dirs_equirect(cw, ch).reshape(3, -1), basis).reshape(3, ch, cw)

        def proj(d):
            return project_eq(d, basis)
        proj_all = proj
    else:
        center_w = B.normalize(np.asarray(center_w, np.float64)).astype(np.float32)
        dw = dirs_rectilinear(W, H, center_w, fov)
        cw, ch = cw or 200, ch or 200
        dwc = dirs_rectilinear(cw, ch, center_w, fov)

        def proj(d):
            return project_rect(d, center_w, fov)

        def proj_all(d):
            return project_rect(d, center_w, fov, clip=False)

    valid = proj(dw.reshape(3, -1))[2].reshape(H, W)

    I_d, I_b, tau, I_h, I_r = march(obs, dwc.reshape(3, -1), steps)
    g = glow_rgb(I_d.reshape(ch, cw), I_b.reshape(ch, cw), tau.reshape(ch, cw),
                 I_h=I_h.reshape(ch, cw), I_r=I_r.reshape(ch, cw))
    g = texture_layers(g, obs, dwc.reshape(3, -1), CAL.glow_norm)
    g = np.clip(g - PEDESTAL * CAL.glow_floor, 0.0, None)
    g *= (BAND_LEVEL * band_scale) / max(CAL.glow_norm, 1e-9)
    # 盘面提饱和：只作用在够亮的区域，否则微弱的弥散光会被染成一片紫底
    lum = (0.2126 * g[:, :, 0] + 0.7152 * g[:, :, 1] + 0.0722 * g[:, :, 2])[:, :, None]
    w = np.clip(lum / SAT_REF, 0.0, 1.0)
    g = np.clip(lum + (g - lum) * (1.0 + (GLOW_SAT - 1.0) * w), 0.0, None)

    img = np.empty((H, W, 3), np.float32)
    for c in range(3):
        img[:, :, c] = resize_field(g[:, :, c], W, H, wrap)
    tau_full = resize_field(tau.reshape(ch, cw), W, H, wrap)

    labels = {}
    if show_galaxies:
        # 更远的一层背景星系（固定在天球上，无近场视差），先画在近邻星系下面
        B.paint_distant_galaxies(img, dw, valid, proj_all, wrap, ensure_distant())
        for gx in GALAXIES:
            d = gx.pos - obs
            dist = float(np.linalg.norm(d))
            if dist < 1.0:
                continue
            uu, vv, ok = proj((d / dist).astype(np.float32)[:, None])
            if ok[0]:
                labels[gx.name] = (float(uu[0]) % 1.0, float(vv[0]), gx.peak)
            paint_galaxy(img, dw, valid, gx, obs)

    if show_stars:
        pos, mv, rgb = load_catalog()
        if star_step is None:
            # 按像素预算抽稀：一张图大约每像素 0.45 颗星，才有"星点"而不是"一锅粥"
            budget = 0.45 * W * H if wrap else 0.45 * W * H * 3.0
            star_step = max(1, int(round(len(pos) / max(budget, 1.0))))
        d = np.asarray(pos[::star_step], np.float32) - obs
        dist = np.linalg.norm(d, axis=1)
        good = dist > 1e-4
        d, dist = d[good], dist[good]
        u, v, vld = proj((d / dist[:, None]).T.astype(np.float32))
        m_app = np.asarray(mv[::star_step])[good] + 5.0 * np.log10(np.maximum(dist, 1e-3) * 100.0)
        flux = np.minimum(10.0 ** (-0.4 * m_app) * CAL.star_scale, B.STAR_CLIP)
        ti = (np.clip((np.nan_to_num(v, nan=0.5) * H).astype(np.int32), 0, H - 1) * W
              + (np.clip((np.nan_to_num(u, nan=0.5) * W).astype(np.int32), 0, W - 1) % W))
        tf = tau_full.ravel()[ti] * np.clip(dist / S_MAX, 0.0, 1.0)
        ext = np.stack([np.exp(-tf * 0.75), np.exp(-tf), np.exp(-tf * 1.35)], axis=1)
        col = np.asarray(rgb[::star_step])[good].astype(np.float32) / 255.0
        # 恒星色度提纯：往远离灰的方向推一点，不然一堆浅色小点在缩略图里看不出颜色
        lum = (col * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=1, keepdims=True)
        col = np.clip(lum + (col - lum) * 1.45, 0, 1)
        cols = (flux[:, None] * col) * ext
        splat(img, u, v, cols, vld, wrap)
        hi = flux > 2.5
        if hi.any():
            splat_halo(img, u[hi], v[hi], cols[hi], vld[hi], wrap)

    img += BACKGROUND
    # 线性 HDR 输出整体压到原来的 OUTPUT_GAIN（25%）；预览按 1/OUTPUT_GAIN 补偿曝光，
    # 所以截图观感不变，但 EXR / 天区块里的线性数值已经是压暗后的
    img *= OUTPUT_GAIN
    return tonemap(img, exposure / OUTPUT_GAIN), labels, img


# ---------------------------------------------------------------------------
# EXR 输出（有 OpenEXR 就用 ZIP，没有就退回自带的未压缩写入器）
# ---------------------------------------------------------------------------
def _write_exr_plain(path, img):
    import struct
    h, w = img.shape[:2]
    a = np.ascontiguousarray(img, np.float32)
    line_bytes = w * 3 * 4
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", 20000630, 2))

        def attr(name, typ, data):
            f.write(name.encode() + b"\0" + typ.encode() + b"\0" +
                    struct.pack("<i", len(data)) + data)

        chl = b""
        for c in ("B", "G", "R"):
            chl += c.encode() + b"\0" + struct.pack("<iB3xii", 2, 0, 1, 1)
        chl += b"\0"
        attr("channels", "chlist", chl)
        attr("compression", "compression", b"\0")
        attr("dataWindow", "box2i", struct.pack("<4i", 0, 0, w - 1, h - 1))
        attr("displayWindow", "box2i", struct.pack("<4i", 0, 0, w - 1, h - 1))
        attr("lineOrder", "lineOrder", b"\0")
        attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
        attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
        attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
        f.write(b"\0")

        table_at = f.tell()
        f.write(b"\0" * (8 * h))
        offs = []
        for y in range(h):
            offs.append(f.tell())
            row = a[y]
            f.write(struct.pack("<ii", y, line_bytes))
            f.write(row[:, 2].tobytes())
            f.write(row[:, 1].tobytes())
            f.write(row[:, 0].tobytes())
        f.seek(table_at)
        f.write(struct.pack("<%dq" % h, *offs))


def write_exr(path, img):
    try:
        import OpenEXR  # noqa: F401
        B.write_exr(path, img)
        return "zip"
    except Exception:
        _write_exr_plain(path, img)
        return "plain"


def equirect_to_cube(eq, size):
    """把 equirect 重采样成立方体六面（GL 约定，面序 px,nx,py,ny,pz,nz）。"""
    H, W = eq.shape[:2]
    dirs = B.face_dirs(size).reshape(6, 3, -1)
    lon = np.arctan2(dirs[:, 0], -dirs[:, 2])
    lat = np.arcsin(np.clip(dirs[:, 1], -1, 1))
    u = (lon / (2 * math.pi) + 0.5) % 1.0 * W - 0.5
    v = (0.5 - lat / math.pi) * H - 0.5
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    fx = (u - x0)[..., None].astype(np.float32)
    fy = (v - y0)[..., None].astype(np.float32)
    x0 %= W
    x1 = (x0 + 1) % W
    y0 = np.clip(y0, 0, H - 2)
    y1 = y0 + 1
    out = np.empty((6, size, size, 3), np.float32)
    for f in range(6):
        a = eq[y0[f], x0[f]]
        b = eq[y0[f], x1[f]]
        c = eq[y1[f], x0[f]]
        d = eq[y1[f], x1[f]]
        out[f] = ((a * (1 - fx[f]) + b * fx[f]) * (1 - fy[f])
                  + (c * (1 - fx[f]) + d * fx[f]) * fy[f]).reshape(size, size, 3)
    return out


# ---------------------------------------------------------------------------
# 位姿标签与统一命名（后续所有贴图都带：位置六轴 x/y/z/yaw/pitch/roll + 模式）
# ---------------------------------------------------------------------------
def pose_tag(x, y, z, yaw, pitch=0.0, roll=0.0):
    """六轴位姿标签：x/y/z（kpc）+ yaw/pitch/roll（度）。"""
    def _f(v, p):
        v = float(v)
        if abs(v) < 0.5 * 10.0 ** (-p):
            v = 0.0
        return f"{v:+.{p}f}"

    def _d(v):
        v = float(v)
        if abs(v) < 0.5:
            v = 0.0
        return f"{v:.0f}"

    return (f"x{_f(x, 3)}_y{_f(y, 3)}_z{_f(z, 3)}"
            f"_yaw{_d(yaw)}_pit{_d(pitch)}_rol{_d(roll)}")


def equirect_name(tag, W, H, ext=".exr"):
    """全天区（equirect）文件名：模式_六轴_分辨率。"""
    return f"全天区_{tag}_{W}x{H}{ext}"


def export_view(obs, yaw_deg, W, H, cube_size=0, outdir=None, tag="", eq_path=None):
    """导出当前视角：equirect EXR（+ 可选六面 cubemap）。返回写出的文件列表。"""
    outdir = outdir or HERE
    os.makedirs(outdir, exist_ok=True)
    _, _, raw = render_sky(np.asarray(obs, np.float32), yaw_deg, "eq", W, H,
                           show_stars=True, show_galaxies=True, star_step=None)
    files = []
    p = eq_path or os.path.join(outdir, f"全天区{tag}_{W}x{H}.exr")
    mode = write_exr(p, raw)
    files.append(p)
    if cube_size:
        cb = os.path.join(outdir, f"六面{tag}_{cube_size}")
        os.makedirs(cb, exist_ok=True)
        faces = equirect_to_cube(raw, cube_size)
        for i, n in enumerate(B.FACE_NAMES):
            fp = os.path.join(cb, f"{n}_{cube_size}.exr")
            write_exr(fp, faces[i])
            files.append(fp)
    return files, mode


# ---------------------------------------------------------------------------
# 天区块（放大档超高清贴图）离线烘焙
# ---------------------------------------------------------------------------
TILE_U = 12
TILE_V = 6
TILE_TEX_PER_DEG = (42.0, 64.0, 128.0)


def tile_dirs(u0, u1, v0, v1, W, H):
    """equirect 子矩形内的方向场，和 dirs_equirect 同一套公式（相机局部系）。"""
    lam = (((np.arange(W, dtype=np.float64) + 0.5) / W) * (u1 - u0) + u0 - 0.5) * 2.0 * math.pi
    phi = (0.5 - (((np.arange(H, dtype=np.float64) + 0.5) / H) * (v1 - v0) + v0)) * math.pi
    L, P = np.meshgrid(lam, phi)
    return np.stack([np.cos(P) * np.sin(L), np.sin(P), -np.cos(P) * np.cos(L)]).astype(np.float32)


def write_exr_half(path, img):
    """半精度 EXR（体积约 32F 的一半）。"""
    a = np.clip(np.asarray(img, np.float32), 0.0, None).astype(np.float16)
    try:
        import OpenEXR
        OpenEXR.File(
            header={"compression": OpenEXR.ZIP_COMPRESSION},
            channels={"R": np.ascontiguousarray(a[..., 0]),
                      "G": np.ascontiguousarray(a[..., 1]),
                      "B": np.ascontiguousarray(a[..., 2])},
        ).write(path)
        return "ZIP16"
    except ImportError:
        return write_exr(path, img)


## 8 位 PNG 用的对数编码：enc = log2(1 + 线性×128) × 255/14，
## 解码：linear = (2^(enc×14/255) - 1) / 128（enc 为 0..255 的 8 位值）。
_PNG_LUT = None


def tile_png_lut():
    global _PNG_LUT
    if _PNG_LUT is None:
        half = np.arange(65536, dtype=np.uint16).view(np.float16)
        lin = np.clip(np.nan_to_num(half.astype(np.float32), nan=0.0), 0.0, 128.0)
        _PNG_LUT = np.rint(np.log2(1.0 + lin * 128.0) * (255.0 / 14.0)).clip(0, 255).astype(np.uint8)
    return _PNG_LUT


def write_tile_png(path, img, level=6):
    """写 8 位对数编码 PNG（线性值 → 8 位对数编码，适合直接当 LOD 贴图采样）。"""
    a = np.clip(np.asarray(img, np.float32), 0.0, None).astype(np.float16)
    enc = tile_png_lut()[a.view(np.uint16)]
    Image.fromarray(np.ascontiguousarray(enc)).save(path, compress_level=level)
    return "PNG8"


def tile_star_uv(obs, basis, pos):
    d = np.asarray(pos, np.float32) - obs
    dist = np.linalg.norm(d, axis=1)
    dn = d / np.maximum(dist, 1e-4)[:, None]
    u, v, _ = project_eq(dn.T.astype(np.float32), basis)
    return u, v, dist


## 暗星尘的亮度范围（splat 后的峰值）：比星表里最暗的还暗一截，
## 全景 22.8 纹素/度放大后糊成看不见的灰点，只有 64 / 128 档才是一颗颗星
FAINT_FLUX_MIN = 0.008
FAINT_FLUX_MAX = 0.22
FAINT_PER_DEG2 = 30.0

## 暗星尘的颜色：按光谱型给一组线性光配色（蓝白/白/黄/橙/红），
## 不按灰白随机，放大后才有一颗颗彩星的样子
FAINT_COLORS = np.array([
    (0.42, 0.58, 1.00),   # O/B 深蓝白
    (0.62, 0.76, 1.00),   # A 淡蓝
    (1.00, 1.00, 1.00),   # F 白
    (1.00, 0.86, 0.58),   # G 黄
    (1.00, 0.62, 0.30),   # K 橙
    (1.00, 0.44, 0.26),   # M 偏红
], np.float32)
FAINT_COLOR_P = np.array([0.12, 0.20, 0.22, 0.20, 0.16, 0.10], np.float32)
FAINT_SAT = 1.7


def faint_tile_stars(iu, iv, tiles_u, tiles_v, per_deg2=FAINT_PER_DEG2, seed=SEED + 31):
    """给一块天区预生成一批“只有放大能见”的暗星点。

    位置只由 (iu, iv) 和 seed 决定，和分辨率无关 —— 所以 64 档和 128 档烘出来的
    是同一批星、同一个位置，切档时不会跳。按立体角均匀撒（v 用 sin 反变换）。
    """
    area_deg2 = (360.0 / tiles_u) * (180.0 / tiles_v)
    n = int(round(area_deg2 * per_deg2))
    if n <= 0:
        return None
    rng = np.random.default_rng([int(seed), int(iu), int(iv)])
    lam0 = (iu / tiles_u - 0.5) * 2.0 * math.pi
    lam1 = ((iu + 1) / tiles_u - 0.5) * 2.0 * math.pi
    phi0 = (0.5 - (iv + 1) / tiles_v) * math.pi
    phi1 = (0.5 - iv / tiles_v) * math.pi
    lam = rng.uniform(lam0, lam1, n)
    phi = np.arcsin(rng.uniform(math.sin(phi0), math.sin(phi1), n))
    u = lam / (2.0 * math.pi) + 0.5
    v = 0.5 - phi / math.pi
    ul = (u * tiles_u - iu).astype(np.float32)
    vl = (v * tiles_v - iv).astype(np.float32)
    # 亮度按幂律偏暗：t**2.2 让绝大多数落在下限附近
    t = rng.uniform(0.0, 1.0, n) ** 2.2
    flux = (FAINT_FLUX_MIN * (FAINT_FLUX_MAX / FAINT_FLUX_MIN) ** t).astype(np.float32)
    # 颜色按光谱型抽，再抖一点色偏、顺手提饱和，放大后是一颗颗彩星
    ci = rng.choice(len(FAINT_COLORS), size=n, p=FAINT_COLOR_P / FAINT_COLOR_P.sum())
    col = FAINT_COLORS[ci] * np.exp(rng.normal(0.0, 0.07, (n, 3))).astype(np.float32)
    lum = col @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    col = lum[:, None] + (col - lum[:, None]) * FAINT_SAT
    col = np.clip(col, 0.0, 1.4).astype(np.float32)
    return ul, vl, flux, col


def render_tile(u0, u1, v0, v1, W, H, obs, yaw_deg, stars, steps=96, cw=192, ch=192,
                band_scale=1.0, show_galaxies=True, faint=None):
    """烘一块天区：辉光按粗网格积分再放大，星点全量落位。"""
    obs = np.asarray(obs, np.float32)
    basis = camera_basis_yaw(obs, yaw_deg)
    dl = tile_dirs(u0, u1, v0, v1, W, H)
    dw = B.local_to_world(dl.reshape(3, -1), basis).reshape(3, H, W)
    dlc = tile_dirs(u0, u1, v0, v1, cw, ch)
    dwc = B.local_to_world(dlc.reshape(3, -1), basis).reshape(3, ch, cw)

    I_d, I_b, tau, I_h, I_r = march(obs, dwc.reshape(3, -1), steps)
    g = glow_rgb(I_d.reshape(ch, cw), I_b.reshape(ch, cw), tau.reshape(ch, cw),
                 I_h=I_h.reshape(ch, cw), I_r=I_r.reshape(ch, cw))
    g = texture_layers(g, obs, dwc.reshape(3, -1), CAL.glow_norm)
    g = np.clip(g - PEDESTAL * CAL.glow_floor, 0.0, None)
    g *= (BAND_LEVEL * band_scale) / max(CAL.glow_norm, 1e-9)
    lum = (0.2126 * g[:, :, 0] + 0.7152 * g[:, :, 1] + 0.0722 * g[:, :, 2])[:, :, None]
    w = np.clip(lum / SAT_REF, 0.0, 1.0)
    g = np.clip(lum + (g - lum) * (1.0 + (GLOW_SAT - 1.0) * w), 0.0, None)

    img = np.empty((H, W, 3), np.float32)
    for c in range(3):
        img[:, :, c] = resize_field(g[:, :, c], W, H, wrap=False)
    tau_full = resize_field(tau.reshape(ch, cw), W, H, wrap=False)

    valid = np.ones((H, W), bool)
    if show_galaxies:
        def proj_tile(d):
            uu, vv, okt = project_eq(d, basis)
            return (uu - u0) / (u1 - u0), (vv - v0) / (v1 - v0), okt
        B.paint_distant_galaxies(img, dw, valid, proj_tile, False, ensure_distant())
        for gx in GALAXIES:
            paint_galaxy(img, dw, valid, gx, obs)

    pos, mv, rgb, u_all, v_all, dist_all = stars
    uc = 0.5 * (u0 + u1)
    uu = u_all + np.where(u_all - uc > 0.5, -1.0, np.where(uc - u_all > 0.5, 1.0, 0.0))
    ins = (uu >= u0) & (uu < u1) & (v_all >= v0) & (v_all < v1)
    if ins.any():
        idx = np.flatnonzero(ins)
        ul = (uu[idx] - u0) / (u1 - u0)
        vl = (v_all[idx] - v0) / (v1 - v0)
        dist_sel = dist_all[idx]
        m_app = np.asarray(mv, np.float32)[idx] + 5.0 * np.log10(np.maximum(dist_sel, 1e-3) * 100.0)
        flux = np.minimum(10.0 ** (-0.4 * m_app) * CAL.star_scale, B.STAR_CLIP)
        ix = np.clip((ul * W).astype(np.int32), 0, W - 1)
        iy = np.clip((vl * H).astype(np.int32), 0, H - 1)
        tf = tau_full[iy, ix] * np.clip(dist_sel / S_MAX, 0.0, 1.0)
        ext = np.stack([np.exp(-tf * 0.75), np.exp(-tf), np.exp(-tf * 1.35)], axis=1)
        col = np.asarray(rgb, np.float32)[idx] / 255.0
        lum = (col * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=1, keepdims=True)
        col = np.clip(lum + (col - lum) * 1.45, 0, 1)
        cols = (flux[:, None] * col) * ext
        vld = np.ones(len(idx), bool)
        splat(img, ul, vl, cols, vld, False)
        hi = flux > 2.5
        if hi.any():
            splat_halo(img, ul[hi], vl[hi], cols[hi], vld[hi], False)

    # 暗星尘：只在 64 / 128 纹素/度的块里画，全景根本分辨不出来
    if faint is not None:
        ful, fvl, fflux, fcol = faint
        if len(fflux):
            ix = np.clip((ful * W).astype(np.int32), 0, W - 1)
            iy = np.clip((fvl * H).astype(np.int32), 0, H - 1)
            tf = tau_full[iy, ix]
            ext = np.stack([np.exp(-tf * 0.75), np.exp(-tf), np.exp(-tf * 1.35)], axis=1)
            splat(img, ful, fvl, (fflux[:, None] * fcol) * ext,
                  np.ones(len(fflux), bool), False)
    img += BACKGROUND
    return np.clip(img * OUTPUT_GAIN, 0.0, None)


def bake_tiles(obs, yaw_deg, tex_per_deg=64.0, tiles_u=TILE_U, tiles_v=TILE_V,
               out_dir=None, steps=96, gain=1.0, min_stars=200, min_glow=2.0e-3,
               only=None, force=False, show_galaxies=True, dry=False,
               faint_per_deg2=FAINT_PER_DEG2, fmt="png", log=print, tag=None):
    """按天区烘放大档贴图。辉光太弱且没有星点的块直接跳过。返回写出的文件列表。"""
    out_dir = out_dir or os.path.join(HERE, "tiles")
    os.makedirs(out_dir, exist_ok=True)
    obs = np.asarray(obs, np.float32)
    if tag is None:
        tag = pose_tag(obs[0], obs[1], obs[2], yaw_deg)
    mode = f"{float(tex_per_deg):g}x"
    if not GALAXIES:
        GALAXIES.extend(galaxy_catalog())
    if CAL.glow_norm <= 0.0:
        compute_calibration()

    pos, mv, rgb = load_catalog()
    basis = camera_basis_yaw(obs, yaw_deg)
    u_all, v_all, dist_all = tile_star_uv(obs, basis, pos)
    stars = (pos, mv, rgb, u_all, v_all, dist_all)

    W = int(round(360.0 / tiles_u * tex_per_deg))
    H = int(round(180.0 / tiles_v * tex_per_deg))
    log(f"天区 {tiles_u}x{tiles_v}，每块 {W}x{H}（{tex_per_deg:.0f} 纹素/度），机位 "
        f"R{math.hypot(obs[0], obs[1]):.2f} z{obs[2]:+.2f} yaw{yaw_deg:.0f}")

    plan = []
    for iv in range(tiles_v):
        for iu in range(tiles_u):
            if only and (iu, iv) != tuple(only):
                continue
            u0, u1 = iu / tiles_u, (iu + 1) / tiles_u
            v0, v1 = iv / tiles_v, (iv + 1) / tiles_v
            uc = 0.5 * (u0 + u1)
            uu = np.where(u_all - uc > 0.5, u_all - 1.0, np.where(uc - u_all > 0.5, u_all + 1.0, u_all))
            n_star = int(np.count_nonzero((uu >= u0) & (uu < u1) & (v_all >= v0) & (v_all < v1)))
            dlc = tile_dirs(u0, u1, v0, v1, 48, 48)
            dwc = B.local_to_world(dlc.reshape(3, -1), basis).reshape(3, 48, 48)
            I_d, I_b, tau, I_h, I_r = march(obs, dwc.reshape(3, -1), 48)
            g = glow_rgb(I_d.reshape(48, 48), I_b.reshape(48, 48), tau.reshape(48, 48),
                         I_h=I_h.reshape(48, 48), I_r=I_r.reshape(48, 48))
            plan.append((iu, iv, n_star, float(np.max(g))))

    todo = [p for p in plan if p[2] >= min_stars or p[3] >= min_glow or faint_per_deg2 > 0]
    log(f"计划 {len(todo)} 块，跳过 {len(plan) - len(todo)} 块空天区，"
        f"预计 {len(todo) * W * H / 1e6:.0f} Mpx")
    if dry:
        return []

    written = []
    t_all = time.time()
    ext = ".png" if fmt == "png" else ".exr"
    log(f"输出格式 {ext[1:].upper()}"
        + ("（8 位对数编码）" if fmt == "png" else ""))
    for k, (iu, iv, n_star, _glow) in enumerate(todo, 1):
        if tag:
            name = f"tile_u{iu:02d}_v{iv:02d}_{mode}_{tag}_{W}x{H}{ext}"
        else:
            name = f"tile_u{iu:02d}_v{iv:02d}_{W}x{H}{ext}"
        path = os.path.join(out_dir, name)
        if os.path.exists(path) and not force:
            log(f"[{k}/{len(todo)}] {name} 已存在，跳过")
            continue
        t1 = time.time()
        u0, u1 = iu / tiles_u, (iu + 1) / tiles_u
        v0, v1 = iv / tiles_v, (iv + 1) / tiles_v
        img = render_tile(u0, u1, v0, v1, W, H, obs, yaw_deg, stars,
                          steps=steps, show_galaxies=show_galaxies,
                          faint=faint_tile_stars(iu, iv, tiles_u, tiles_v, faint_per_deg2)) * gain
        if fmt == "png":
            write_tile_png(path, img)
        else:
            write_exr_half(path, img)
        mb = os.path.getsize(path) / 1048576
        written.append(path)
        log(f"[{k}/{len(todo)}] {name}  星 {n_star} + 暗星尘 "
            f"{int(round((360.0 / tiles_u) * (180.0 / tiles_v) * faint_per_deg2))}  "
            f"{mb:.1f} MB  峰值 {float(np.max(img)):.1f}  {time.time() - t1:.1f}s")

    total = sum(os.path.getsize(p) for p in written) / 1048576
    log(f"完成 {len(written)} 块，共 {total:.1f} MB，用时 {time.time() - t_all:.0f}s → {out_dir}")
    return written


# ---------------------------------------------------------------------------
# 盘面俯视图 / 侧视图
# ---------------------------------------------------------------------------
def disk_map_image(n=560, extent=16.0):
    g = np.linspace(-extent, extent, n, dtype=np.float32)
    X, Y = np.meshgrid(g, -g)
    R = np.hypot(X, Y)
    th = np.arctan2(Y, X)
    arm = B.arm_profile(R, th)
    nz = B.NOISE.sample(X, Y)
    clump = 0.10 + 2.8 * nz ** 1.8
    thin_c = (1 - B.THICK_FRACTION) * 2 * B.H_Z * 0.62
    thick_c = B.THICK_FRACTION * 2 * B.THICK_HZ * 0.62
    col_d = np.exp(-R / B.H_R) * (thin_c * (0.42 + 1.55 * arm) * (0.85 + 0.3 * nz) + thick_c)
    col_b = 0.42 * B.BULGE_GAIN * 2 * B.R_BULGE * B.BULGE_FLATTEN * np.exp(-R / B.R_BULGE)
    ph_d = B._arm_phase(R, th + 0.05)
    arm_d = np.exp(-(ph_d / 0.45) ** 2) * B._arm_window(R)
    col_dust = 2 * B.H_Z_DUST * np.exp(-R / B.H_R_DUST) * (0.22 + 2.4 * arm_d) * clump

    warm = np.clip(np.exp(-R / 2.6) * 0.75, 0, 0.75)[..., None]
    disk_col = B.DISK_COLOR[None, None, :] * (1 - warm) + B.BULGE_COLOR[None, None, :] * warm
    rgb = (col_d[..., None] * disk_col
           + col_b[..., None] * B.BULGE_COLOR[None, None, :])
    tau = col_dust * B.DUST_KAPPA * 0.95
    atten = np.stack([np.exp(-tau * 0.75), np.exp(-tau), np.exp(-tau * 1.35)], axis=-1)
    rgb *= atten
    lum = np.maximum(rgb.max(axis=2), 1e-9)
    x = np.arcsinh(lum / 0.05)
    x = np.clip(x / max(np.percentile(x[R < 3.0], 99.0), 1e-6), 0, 1)[..., None]
    out = np.clip(rgb / lum[..., None] * x, 0, 1) ** (1 / 1.7)
    g = out.mean(axis=-1, keepdims=True)
    out = np.clip(g + (out - g) * 1.55, 0, 1)
    return (out * 255).astype(np.uint8)


def edge_on_image(W=520, H=150, extent=16.0, zext=6.0):
    """侧视剖面：只看厚度结构，按轴对称算（旋臂在侧视里会变成假的竖条）。"""
    xs = np.linspace(-extent, extent, W, dtype=np.float32)
    zs = np.linspace(zext, -zext, H, dtype=np.float32)
    X, Z = np.meshgrid(xs, zs)
    R = np.abs(X)
    thin = np.exp(-np.abs(Z) / B.H_Z)
    thick = np.exp(-np.abs(Z) / B.THICK_HZ)
    rho = np.exp(-R / B.H_R) * ((1 - B.THICK_FRACTION) * thin + B.THICK_FRACTION * thick)
    bul = B.BULGE_GAIN * np.exp(-np.sqrt(R ** 2 + (Z / B.BULGE_FLATTEN) ** 2) / B.R_BULGE)
    dust = np.exp(-R / B.H_R_DUST) * np.exp(-np.abs(Z) / B.H_Z_DUST) * 1.6

    rgb = (rho[..., None] * B.DISK_COLOR[None, None, :] + bul[..., None] * B.BULGE_COLOR[None, None, :])
    tau = dust * B.DUST_KAPPA * 0.55
    rgb *= np.stack([np.exp(-tau * 0.75), np.exp(-tau), np.exp(-tau * 1.35)], axis=-1)
    lum = np.maximum(rgb.max(axis=2), 1e-9)
    x = np.arcsinh(lum / 0.05)
    x = np.clip(x / max(np.percentile(x, 99.0), 1e-6), 0, 1)[..., None]
    out = np.clip(rgb / lum[..., None] * x, 0, 1) ** (1 / 1.7)
    g = out.mean(axis=-1, keepdims=True)
    out = np.clip(g + (out - g) * 1.55, 0, 1)
    return (out * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------
def cli(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default="")
    ap.add_argument("--exr", default="")
    ap.add_argument("--cube", type=int, default=0, help="同时导出 cubemap 的面尺寸")
    ap.add_argument("--map", default="")
    ap.add_argument("--edge", default="")
    ap.add_argument("--x", type=float, default=8.0)
    ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--z", type=float, default=0.0)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--w", type=int, default=2048)
    ap.add_argument("--h", type=int, default=1024)
    ap.add_argument("--zoom", action="store_true")
    ap.add_argument("--fov", type=float, default=12.0)
    ap.add_argument("--zoom-az", type=float, default=None)
    ap.add_argument("--zoom-el", type=float, default=None)
    ap.add_argument("--no-stars", action="store_true")
    ap.add_argument("--no-galaxies", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tiles-tex", type=float, default=0.0,
                    help="烘天区块：纹素/度（42 / 64 / 128），0 = 不烘")
    ap.add_argument("--tiles-out", default="")
    ap.add_argument("--tiles-only", default="", help="只烘一块，格式 u,v")
    ap.add_argument("--tiles-force", action="store_true")
    ap.add_argument("--tiles-faint", type=float, default=FAINT_PER_DEG2,
                    help="每平方度预生成的暗星尘数量（0 = 不画）")
    ap.add_argument("--tiles-format", choices=("png", "exr"), default="png",
                    help="天区块输出格式，png = 8 位对数编码（适合直接当 LOD 贴图）")
    args = ap.parse_args(argv)

    build_catalog()
    compute_calibration()
    global GALAXIES
    GALAXIES = galaxy_catalog()

    if args.tiles_tex > 0.0:
        only = None
        if args.tiles_only:
            only = tuple(int(v) for v in args.tiles_only.split(","))
        bake_tiles(np.array([args.x, args.y, args.z], np.float32), args.yaw, args.tiles_tex,
                   out_dir=args.tiles_out or None, show_galaxies=not args.no_galaxies,
                   only=only, force=args.tiles_force, faint_per_deg2=args.tiles_faint,
                   fmt=args.tiles_format)
        return 0

    if args.map:
        Image.fromarray(disk_map_image()).save(args.map)
        print("map ->", args.map)
    if args.edge:
        Image.fromarray(edge_on_image()).save(args.edge)
        print("edge ->", args.edge)

    obs = np.array([args.x, args.y, args.z], np.float32)

    if args.selftest:
        return selftest(obs)

    if args.png:
        if args.zoom:
            cw = B._sky_dir_from_galactic(args.zoom_az if args.zoom_az is not None else 48.0,
                                          args.zoom_el if args.zoom_el is not None else 26.0)
            out, labels, _ = render_sky(obs, args.yaw, "rect", args.w, args.h, fov=args.fov,
                                        center_w=np.asarray(cw, np.float32),
                                        show_stars=not args.no_stars,
                                        show_galaxies=not args.no_galaxies)
        else:
            out, labels, _ = render_sky(obs, args.yaw, "eq", args.w, args.h,
                                        show_stars=not args.no_stars,
                                        show_galaxies=not args.no_galaxies)
        Image.fromarray(out).save(args.png)
        print("png ->", args.png)
        for k, (u, v, pk) in labels.items():
            print(f"   {k}: u={u:.4f} v={v:.4f}")

    if args.exr:
        files, mode = export_view(obs, args.yaw, args.w, args.h, args.cube,
                                  os.path.dirname(os.path.abspath(args.exr)),
                                  tag="_" + pose_tag(args.x, args.y, args.z, args.yaw),
                                  eq_path=os.path.abspath(args.exr))
        print(f"exr ({mode}) -> {len(files)} 个文件")
        for fp in files:
            print("  ", fp)
    return 0


def selftest(obs):
    """方位自检：几个已知方位角/仰角的天体，投影后应落在解析位置上。"""
    print("== 视图方位自检 ==")
    ok = True
    cases = [(0.0, 0.0), (48.0, 26.0), (90.0, 0.0), (-90.0, 0.0), (180.0, 45.0), (270.0, -20.0)]
    W, H = 720, 360
    basis = camera_basis_yaw(obs, 0.0)
    for az, el in cases:
        c = B._sky_dir_from_galactic(az, el)
        u, v, _ = project_eq(np.asarray(c, np.float32)[:, None], basis)
        eu, ev = 0.5 + az / 360.0, 0.5 - el / 180.0
        du = abs(float(u[0]) - (eu % 1.0))
        du = min(du, 1 - du)
        dv = abs(float(v[0]) - ev)
        px = du * W
        py = dv * H
        flag = "OK " if max(px, py) < 1.0 else "FAIL"
        if max(px, py) >= 1.0:
            ok = False
        print(f"  {flag} az={az:6.1f} el={el:5.1f}  投影 u={float(u[0]):.4f} v={float(v[0]):.4f}"
              f"  解析 u={eu % 1.0:.4f} v={ev:.4f}  偏差 {max(px, py):.2f}px")

    # 光带是否落在 v=0.5
    img, _, raw = render_sky(obs, 0.0, "eq", 512, 256, show_stars=False, show_galaxies=False)
    rows = np.argmax(raw[..., 1], axis=0)
    med = float(np.median(rows)) / 256
    print(f"  光带逐列最亮行中位数 v={med:.3f}（期望 0.500，偏差 {abs(med - 0.5) * 180:.2f}°）")
    if abs(med - 0.5) > 0.02:
        ok = False
    print("== 结果:", "PASS" if ok else "FAIL", "==")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
def run_gui():
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    build_catalog()
    compute_calibration()
    global GALAXIES
    GALAXIES = galaxy_catalog()

    EXT = 16.0
    ZMAX = 6.0

    root = tk.Tk()
    root.title("M31 天空预览器 · 盘面 2D 选点")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    WIN_W, WIN_H = min(1480, sw - 80), min(910, sh - 140)
    root.geometry(f"{WIN_W}x{WIN_H}+{(sw - WIN_W) // 2}+{max(10, (sh - WIN_H) // 2 - 20)}")
    root.configure(bg="#14161c")

    state = dict(x=8.0, y=0.0, z=0.0, yaw=0.0, fov=12.0, cz_az=48.0, cz_el=26.0,
                 bx=8.0, by=0.0, bz=0.0, byaw=0.0,
                 stars=True, galaxies=True, busy=False, pending=False, seq=0)

    left = tk.Frame(root, bg="#14161c", width=470)
    left.pack(side="left", fill="y", padx=(10, 6), pady=10)
    left.pack_propagate(False)

    right = tk.Frame(root, bg="#14161c")
    right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)

    MAP = 440
    map_canvas = tk.Canvas(left, width=MAP, height=MAP, bg="#0b0d12", highlightthickness=1,
                           highlightbackground="#2a2f3a")
    map_canvas.pack()

    edge_canvas = tk.Canvas(left, width=MAP, height=120, bg="#0b0d12", highlightthickness=1,
                            highlightbackground="#2a2f3a")
    edge_canvas.pack(pady=(6, 0))

    ctrl = tk.Frame(left, bg="#14161c")
    ctrl.pack(fill="x", pady=(8, 0))

    def label(parent, text, row, col=0, span=1):
        w = tk.Label(parent, text=text, bg="#14161c", fg="#9aa4b2", font=("Microsoft YaHei UI", 9))
        w.grid(row=row, column=col, columnspan=span, sticky="w", pady=2)

    label(ctrl, "高度 z（kpc，正 = 星系北极方向）", 0)
    z_var = tk.DoubleVar(value=0.0)
    z_scale = tk.Scale(ctrl, from_=-ZMAX, to=ZMAX, resolution=0.05, orient="horizontal",
                       variable=z_var, bg="#14161c", fg="#d7dde6", troughcolor="#2a2f3a",
                       highlightthickness=0, length=MAP, showvalue=False)
    z_scale.grid(row=1, column=0, sticky="we")
    z_entry_var = tk.StringVar(value="0.00")
    z_entry = tk.Entry(ctrl, textvariable=z_entry_var, width=8, bg="#1c2028", fg="#e6ebf2",
                       insertbackground="#e6ebf2", relief="flat")
    z_entry.grid(row=1, column=1, padx=(6, 0))

    label(ctrl, "朝向 yaw（0° = 面向星系中心）", 2)
    yaw_var = tk.DoubleVar(value=0.0)
    tk.Scale(ctrl, from_=0, to=360, resolution=1, orient="horizontal", variable=yaw_var,
             bg="#14161c", fg="#d7dde6", troughcolor="#2a2f3a", highlightthickness=0,
             length=MAP, showvalue=True).grid(row=3, column=0, columnspan=2, sticky="we")

    opt = tk.Frame(ctrl, bg="#14161c")
    opt.grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
    v_stars = tk.BooleanVar(value=True)
    v_gal = tk.BooleanVar(value=True)
    for text, var in (("恒星", v_stars), ("河外星系", v_gal)):
        tk.Checkbutton(opt, text=text, variable=var, bg="#14161c", fg="#c9d1dc",
                       selectcolor="#232833", activebackground="#14161c",
                       activeforeground="#fff", highlightthickness=0).pack(side="left", padx=(0, 10))

    expf = tk.Frame(ctrl, bg="#14161c")
    expf.grid(row=5, column=0, columnspan=2, sticky="we", pady=(6, 0))
    tk.Label(expf, text="导出", bg="#14161c", fg="#9aa4b2").pack(side="left")
    res_var = tk.StringVar(value="8192x4096")
    ttk.Combobox(expf, textvariable=res_var, width=11, state="readonly",
                 values=["2048x1024", "4096x2048", "8192x4096"]).pack(side="left", padx=(4, 8))
    cube_on = tk.BooleanVar(value=True)
    tk.Checkbutton(expf, text="六面", variable=cube_on, bg="#14161c", fg="#c9d1dc",
                   selectcolor="#232833", activebackground="#14161c",
                   highlightthickness=0).pack(side="left")
    cube_var = tk.StringVar(value="2048")
    ttk.Combobox(expf, textvariable=cube_var, width=6, state="readonly",
                 values=["1024", "2048", "3072"]).pack(side="left", padx=(2, 0))

    btns = tk.Frame(ctrl, bg="#14161c")
    btns.grid(row=6, column=0, columnspan=2, sticky="we", pady=(6, 0))
    info = tk.Label(ctrl, text="", bg="#14161c", fg="#7f8a99", font=("Consolas", 9), justify="left")
    info.grid(row=7, column=0, columnspan=2, sticky="w", pady=(6, 0))

    bake_bar = tk.Frame(right, bg="#14161c")
    bake_bar.pack(side="bottom", fill="x", pady=(6, 0))

    nb = ttk.Notebook(right)
    nb.pack(fill="both", expand=True)
    tab1 = tk.Frame(nb, bg="#0b0d12")
    tab2 = tk.Frame(nb, bg="#0b0d12")
    nb.add(tab1, text="  全景 equirect  ")
    nb.add(tab2, text="  望远镜（小视场）  ")

    SKY_W, SKY_H = 980, 490
    sky_canvas = tk.Canvas(tab1, width=SKY_W, height=SKY_H, bg="#0b0d12", highlightthickness=0)
    sky_canvas.pack(padx=8, pady=(10, 4))
    sky_hint = tk.Label(tab1, text="点击天空可把望远镜对准该点", bg="#0b0d12", fg="#5d6673",
                        font=("Microsoft YaHei UI", 9))
    sky_hint.pack(anchor="w", padx=10)

    ZW = 700
    zoom_canvas = tk.Canvas(tab2, width=ZW, height=ZW, bg="#0b0d12", highlightthickness=0)
    zoom_canvas.pack(padx=8, pady=(10, 4))
    zbar = tk.Frame(tab2, bg="#0b0d12")
    zbar.pack(fill="x", padx=10)
    tk.Label(zbar, text="视场角", bg="#0b0d12", fg="#9aa4b2").pack(side="left")
    fov_var = tk.DoubleVar(value=12.0)
    fov_lbl = tk.Label(zbar, text="12.0°", bg="#0b0d12", fg="#d7dde6", width=7)
    fov_scale = tk.Scale(zbar, from_=1.0, to=60.0, resolution=0.5, orient="horizontal",
                         variable=fov_var, bg="#0b0d12", fg="#d7dde6", troughcolor="#2a2f3a",
                         highlightthickness=0, length=360, showvalue=False)
    fov_scale.pack(side="left", padx=6)
    fov_lbl.pack(side="left")
    zoom_info = tk.Label(tab2, text="", bg="#0b0d12", fg="#7f8a99", font=("Consolas", 9))
    zoom_info.pack(anchor="w", padx=10, pady=(2, 0))

    # --- 地图图元 ---
    map_img = Image.fromarray(disk_map_image(560, EXT)).resize((MAP, MAP), Image.LANCZOS)
    map_photo = ImageTk.PhotoImage(map_img)
    map_canvas.create_image(0, 0, anchor="nw", image=map_photo)

    def w2m(x, y):
        return (x / EXT * 0.5 + 0.5) * MAP, (0.5 - y / EXT * 0.5) * MAP

    for r in (5, 10, 15):
        x0, y0 = w2m(-r, r)
        x1, y1 = w2m(r, -r)
        map_canvas.create_oval(x0, y0, x1, y1, outline="#39414f", dash=(2, 6))
        map_canvas.create_text(x1 - 2, y1 - 8, text=f"{r} kpc", fill="#4d5665", anchor="e",
                               font=("Consolas", 8))
    sx0, sy0 = w2m(-8, 8)
    sx1, sy1 = w2m(8, -8)
    map_canvas.create_oval(sx0, sy0, sx1, sy1, outline="#6ea8ff", dash=(5, 4), width=1)
    map_canvas.create_text(*w2m(0, 8.6), text="太阳圈 8 kpc", fill="#6ea8ff",
                           font=("Microsoft YaHei UI", 8))
    # 银河系方向（在盘面上的投影）
    mwx, mwy = w2m(0, 0)
    ax, ay = w2m(14 * math.cos(math.radians(48)), 14 * math.sin(math.radians(48)))
    map_canvas.create_line(mwx, mwy, ax, ay, fill="#ffb454", dash=(6, 4), width=1)
    map_canvas.create_text(ax - 4, ay, text="→ 银河系\n(仰角 26°)", fill="#ffb454", anchor="e",
                           font=("Microsoft YaHei UI", 8), justify="right")
    map_canvas.create_text(8, MAP - 8, text="+X →", fill="#4d5665", anchor="sw", font=("Consolas", 8))
    map_canvas.create_text(MAP - 8, MAP - 8, text="+Y ↑", fill="#4d5665", anchor="se", font=("Consolas", 8))

    marker = {"ids": []}

    def draw_marker():
        for i in marker["ids"]:
            map_canvas.delete(i)
        marker["ids"].clear()
        px, py = w2m(state["x"], state["y"])
        marker["ids"].append(map_canvas.create_oval(px - 9, py - 9, px + 9, py + 9,
                                                    outline="#4de1a8", width=2))
        marker["ids"].append(map_canvas.create_line(px - 3, py, px + 3, py, fill="#4de1a8"))
        marker["ids"].append(map_canvas.create_line(px, py - 3, px, py + 3, fill="#4de1a8"))
        az = math.radians(state["yaw"])
        fx, fy = -math.cos(az), math.sin(az)
        marker["ids"].append(map_canvas.create_line(px, py, px + fx * 34, py - fy * 34,
                                                    fill="#4de1a8", width=1, arrow="last"))

    bake_marker = {"ids": []}

    def refresh_bake_marker():
        for i in bake_marker["ids"]:
            map_canvas.delete(i)
        bake_marker["ids"].clear()
        px, py = w2m(state["bx"], state["by"])
        s = 13
        bake_marker["ids"].append(map_canvas.create_polygon(
            px, py - s, px + s, py, px, py + s, px - s, py,
            outline="#ff9f43", fill="", width=2))
        az = math.radians(state["byaw"])
        fx, fy = -math.cos(az), math.sin(az)
        bake_marker["ids"].append(map_canvas.create_line(
            px, py, px + fx * 30, py - fy * 30, fill="#ff9f43", width=1, arrow="last"))
        bake_marker["ids"].append(map_canvas.create_text(
            px + 16, py - 16, text="烘焙", fill="#ff9f43", anchor="w",
            font=("Microsoft YaHei UI", 8)))

    # --- 侧视图 ---
    edge_img = Image.fromarray(edge_on_image(520, 150, EXT, ZMAX)).resize((MAP, 120), Image.LANCZOS)
    edge_photo = ImageTk.PhotoImage(edge_img)
    edge_canvas.create_image(0, 0, anchor="nw", image=edge_photo)
    edge_canvas.create_line(0, 60, MAP, 60, fill="#3a4250", dash=(3, 5))
    edge_marker = {}

    def draw_edge():
        for k in ("a", "b", "c"):
            if k in edge_marker:
                edge_canvas.delete(edge_marker[k])
        x = state["x"]
        px = (x / EXT * 0.5 + 0.5) * MAP
        py = (0.5 - state["z"] / ZMAX * 0.5) * 120
        edge_marker["a"] = edge_canvas.create_line(px, 0, px, 120, fill="#4de1a8")
        edge_marker["b"] = edge_canvas.create_oval(px - 4, py - 4, px + 4, py + 4,
                                                   outline="#4de1a8", width=2)
        edge_marker["c"] = edge_canvas.create_text(6, 8, anchor="nw", fill="#6b7686",
                                                   text=f"侧视  z={state['z']:+.2f} kpc",
                                                   font=("Consolas", 8))

    # --- 渲染线程 ---
    latest = {"eq": None, "zoom": None}
    lock = threading.Lock()

    def worker():
        while True:
            req = None
            with cond:
                while not queue_items:
                    cond.wait()
                req = queue_items.pop()
            try:
                do_render(req)
            except Exception as e:  # noqa
                print("render error:", e)

    from collections import deque
    queue_items = deque()
    cond = threading.Condition()

    def push(req):
        with cond:
            queue_items.clear()
            queue_items.append(req)
            cond.notify()

    def do_render(req):
        kind = req["kind"]
        obs = np.array([req["x"], req["y"], req["z"]], np.float32)
        t0 = time.time()
        if kind == "eq":
            Wp, Hp = (512, 256) if req["fast"] else (1280, 640)
            img, labels, _ = render_sky(obs, req["yaw"], "eq", Wp, Hp,
                                        show_stars=req["stars"], show_galaxies=req["galaxies"],
                                        star_step=None)
            dt = time.time() - t0
            root.after(0, lambda: apply_eq(img, labels, dt))
        else:
            c = np.asarray(B._sky_dir_from_galactic(req["az"], req["el"]), np.float32)
            Wp = 440 if req["fast"] else 760
            img, labels, _ = render_sky(obs, req["yaw"], "rect", Wp, Wp, fov=req["fov"],
                                        center_w=c, show_stars=req["stars"],
                                        show_galaxies=req["galaxies"], star_step=None)
            dt = time.time() - t0
            root.after(0, lambda: apply_zoom(img, labels, dt, req))

    sky_photo_holder = {}
    zoom_photo_holder = {}

    def apply_eq(img, labels, dt):
        pil = Image.fromarray(img).resize((SKY_W, SKY_H), Image.LANCZOS)
        ph = ImageTk.PhotoImage(pil)
        sky_photo_holder["p"] = ph
        sky_canvas.delete("all")
        sky_canvas.create_image(0, 0, anchor="nw", image=ph)
        placed = []
        for name, (u, v, pk) in sorted(labels.items(), key=lambda kv: -kv[1][2]):
            if v < 0.04 or v > 0.96:
                continue
            x, y = u * SKY_W, v * SKY_H
            if any(abs(x - px) < 52 and abs(y - py) < 16 for px, py in placed):
                continue
            if pk < 0.04 and len(placed) >= 4:
                continue
            placed.append((x, y))
            sky_canvas.create_text(x, y - 8, text=name, fill="#ffd79a",
                                   font=("Microsoft YaHei UI", 8))
            sky_canvas.create_line(x - 4, y, x + 4, y, fill="#ffd79a")
        sky_canvas.create_text(8, 8, anchor="nw", fill="#6b7686",
                               text=f"{dt:.1f}s  u=0.5 指向星系中心", font=("Consolas", 8))

    def apply_zoom(img, labels, dt, req):
        pil = Image.fromarray(img).resize((ZW, ZW), Image.LANCZOS)
        ph = ImageTk.PhotoImage(pil)
        zoom_photo_holder["p"] = ph
        zoom_canvas.delete("all")
        zoom_canvas.create_image(0, 0, anchor="nw", image=ph)
        for name, (u, v, pk) in labels.items():
            if 0 <= u <= 1 and 0 <= v <= 1:
                x, y = u * ZW, v * ZW
                zoom_canvas.create_text(x, y - 10, text=name, fill="#ffd79a",
                                        font=("Microsoft YaHei UI", 9))
        zoom_info.configure(text=f"{dt:.1f}s   中心 az={req['az']:.1f}° el={req['el']:.1f}°  视场 {req['fov']:.1f}°")

    def request(step=1, immediate=False):
        state["seq"] += 1
        kind = "eq" if nb.index(nb.select()) == 0 else "zoom"
        req = dict(kind=kind, x=state["x"], y=state["y"], z=state["z"], yaw=state["yaw"],
                   stars=v_stars.get(), galaxies=v_gal.get(), fast=(step >= 2),
                   fov=fov_var.get(), az=state["cz_az"], el=state["cz_el"])
        push(req)
        update_info()
        # 先用低分辨率顶一下，停手后再补一张清晰的
        if step >= 2:
            if slow_job["id"] is not None:
                root.after_cancel(slow_job["id"])
            slow_job["id"] = root.after(500, lambda: (slow_job.update(id=None), request(step=1)))

    slow_job = {"id": None}

    def update_info():
        r = math.hypot(state["x"], state["y"])
        info.configure(text=f"R = {r:5.2f} kpc    z = {state['z']:+5.2f} kpc\n"
                            f"x = {state['x']:5.2f}  y = {state['y']:5.2f}\n"
                            f"yaw = {state['yaw']:.0f}°  (0° = 朝星系中心)")

    def set_pos_from_canvas(ev):
        x = (ev.x / MAP - 0.5) * 2 * EXT
        y = -(ev.y / MAP - 0.5) * 2 * EXT
        r = math.hypot(x, y)
        if r > EXT * 1.02:
            return
        state["x"], state["y"] = x, y
        draw_marker()
        draw_edge()
        request(step=3)

    map_canvas.bind("<Button-1>", set_pos_from_canvas)
    map_canvas.bind("<B1-Motion>", set_pos_from_canvas)

    def set_bake_from_canvas(ev):
        x = (ev.x / MAP - 0.5) * 2 * EXT
        y = -(ev.y / MAP - 0.5) * 2 * EXT
        if math.hypot(x, y) > EXT * 1.02:
            return
        state["bx"], state["by"] = x, y
        state["byaw"] = math.degrees(math.atan2(-y, x)) % 360.0
        bake_pose_sync()

    map_canvas.bind("<Button-3>", set_bake_from_canvas)

    def on_z(*_):
        try:
            state["z"] = max(-ZMAX, min(ZMAX, float(z_var.get())))
        except Exception:
            return
        z_entry_var.set(f"{state['z']:.2f}")
        draw_edge()
        request(step=2)

    def on_z_entry(*_):
        try:
            v = float(z_entry_var.get())
        except ValueError:
            return
        state["z"] = max(-ZMAX, min(ZMAX, v))
        z_var.set(state["z"])
        draw_edge()
        request(step=2)

    z_var.trace_add("write", on_z)
    z_entry_var.trace_add("write", on_z_entry)

    def on_yaw(*_):
        state["yaw"] = yaw_var.get()
        draw_marker()
        request(step=2)

    yaw_var.trace_add("write", on_yaw)
    v_stars.trace_add("write", lambda *_: request(step=1))
    v_gal.trace_add("write", lambda *_: request(step=1))
    fov_var.trace_add("write", lambda *_: (fov_lbl.configure(text=f"{fov_var.get():.1f}°"), request(step=2)))

    def on_tab(_=None):
        request(step=2)

    nb.bind("<<NotebookTabChanged>>", on_tab)

    def sky_click(ev):
        u = ev.x / SKY_W
        v = ev.y / SKY_H
        lam = (u - 0.5) * 2 * math.pi
        phi = (0.5 - v) * math.pi
        d = np.array([math.cos(phi) * math.sin(lam), math.sin(phi),
                      -math.cos(phi) * math.cos(lam)], np.float32)
        obs = np.array([state["x"], state["y"], state["z"]], np.float32)
        basis = camera_basis_yaw(obs, state["yaw"])
        dw = B.local_to_world(d, basis)
        # 换算成 az/el（世界系，az 从 -X 起逆时针）
        az = math.degrees(math.atan2(dw[1], -dw[0]))
        el = math.degrees(math.asin(max(-1, min(1, dw[2]))))
        state["cz_az"], state["cz_el"] = az, el
        nb.select(tab2)
        request(step=1)

    sky_canvas.bind("<Button-1>", sky_click)

    export_state = {"busy": False}
    bake_state = {"busy": False}

    # --- 烘焙位置（六轴 x/y/z/yaw/pitch/roll）与一键烘焙 ---
    def _bake_entry(col, text, var, w):
        tk.Label(bake_bar, text=text, bg="#14161c", fg="#9aa4b2",
                 font=("Microsoft YaHei UI", 9)).grid(row=0, column=col, sticky="e", padx=(10, 2))
        e = tk.Entry(bake_bar, textvariable=var, width=w, bg="#1c2028", fg="#e6ebf2",
                     insertbackground="#e6ebf2", relief="flat", justify="right")
        e.grid(row=0, column=col + 1, sticky="w")
        return e

    tk.Label(bake_bar, text="烘焙位置", bg="#14161c", fg="#9aa4b2",
             font=("Microsoft YaHei UI", 9)).grid(row=0, column=0, sticky="w")
    bx_var = tk.StringVar(value=f"{state['bx']:+.3f}")
    by_var = tk.StringVar(value=f"{state['by']:+.3f}")
    bz_var = tk.StringVar(value=f"{state['bz']:+.2f}")
    byaw_var = tk.StringVar(value=f"{state['byaw']:.0f}")
    bx_e = _bake_entry(1, "x", bx_var, 7)
    by_e = _bake_entry(3, "y", by_var, 7)
    bz_e = _bake_entry(5, "z", bz_var, 6)
    byaw_e = _bake_entry(7, "yaw", byaw_var, 4)
    tk.Label(bake_bar, text="pitch 0°  roll 0°", bg="#14161c", fg="#6b7686",
             font=("Consolas", 9)).grid(row=0, column=9, sticky="w", padx=(12, 0))

    def bake_pose_sync():
        bx_var.set(f"{state['bx']:+.3f}")
        by_var.set(f"{state['by']:+.3f}")
        bz_var.set(f"{state['bz']:.2f}")
        byaw_var.set(f"{state['byaw']:.0f}")
        refresh_bake_marker()

    def on_bake_entry(*_):
        try:
            x = float(bx_var.get()); y = float(by_var.get())
            z = float(bz_var.get()); yw = float(byaw_var.get())
        except Exception:
            return
        state["bx"], state["by"] = x, y
        state["bz"] = max(-ZMAX, min(ZMAX, z))
        state["byaw"] = yw % 360.0
        bake_pose_sync()

    for _e in (bx_e, by_e, bz_e, byaw_e):
        _e.bind("<Return>", on_bake_entry)
        _e.bind("<FocusOut>", on_bake_entry)

    def bake_from_current():
        state["bx"], state["by"] = state["x"], state["y"]
        state["bz"], state["byaw"] = state["z"], state["yaw"] % 360.0
        bake_pose_sync()

    def do_bake_all():
        if bake_state["busy"]:
            return
        on_bake_entry()
        try:
            W, H = (int(v) for v in res_var.get().split("x"))
        except Exception:
            return
        bx, by, bz, byaw = state["bx"], state["by"], state["bz"], state["byaw"]
        ob = np.array([bx, by, bz], np.float32)
        tag = pose_tag(bx, by, bz, byaw)
        root_dir = os.path.join(HERE, "烘焙", tag)
        gal = bool(v_gal.get())
        bake_state["busy"] = True
        btn_bake.configure(state="disabled", text="一键烘焙中…")
        status.configure(text=f"一键烘焙 → 烘焙\\{tag}")

        def log(msg):
            print(msg, flush=True)
            root.after(0, lambda m=msg: status.configure(text=m))

        def job():
            try:
                os.makedirs(root_dir, exist_ok=True)
                eq = os.path.join(root_dir, equirect_name(tag, W, H))
                export_view(ob, byaw, W, H, 0, root_dir, eq_path=eq)
                log("全天区完成 → 64x 天区块…")
                bake_tiles(ob, byaw, 64.0, out_dir=os.path.join(root_dir, "64x"),
                           show_galaxies=gal, force=True, tag=tag, log=log)
                log("64x 完成 → 128x 天区块…")
                bake_tiles(ob, byaw, 128.0, out_dir=os.path.join(root_dir, "128x"),
                           show_galaxies=gal, force=True, tag=tag, log=log)
                msg = f"一键烘焙完成 → 烘焙\\{tag}"
            except Exception as e:  # noqa
                msg = f"烘焙失败：{e}"
            root.after(0, lambda: (bake_state.update(busy=False),
                                   btn_bake.configure(state="normal", text="一键烘焙（全天区 + 64x + 128x）"),
                                   status.configure(text=msg)))

        threading.Thread(target=job, daemon=True).start()

    tk.Button(bake_bar, text="取当前位置", command=bake_from_current, bg="#232833", fg="#cfd8e3",
              relief="flat", padx=8, pady=3).grid(row=0, column=10, sticky="w", padx=(16, 6))
    btn_bake = tk.Button(bake_bar, text="一键烘焙（全天区 + 64x + 128x）", command=do_bake_all,
                         bg="#232833", fg="#cfd8e3", relief="flat", padx=10, pady=3)
    btn_bake.grid(row=0, column=11, sticky="w")
    tk.Label(bake_bar, text="右键 2D 盘面可直接点选烘焙位置（朝向星系中心）",
             bg="#14161c", fg="#5d6673", font=("Microsoft YaHei UI", 8)).grid(
        row=1, column=0, columnspan=12, sticky="w", pady=(2, 0))

    def do_export_exr():
        if export_state["busy"]:
            return
        try:
            W, H = (int(v) for v in res_var.get().split("x"))
        except Exception:
            return
        cs = int(cube_var.get()) if cube_on.get() else 0
        ob = np.array([state["x"], state["y"], state["z"]], np.float32)
        yaw = state["yaw"]
        tag = pose_tag(state["x"], state["y"], state["z"], yaw)
        outdir = os.path.join(HERE, "烘焙", tag)
        os.makedirs(outdir, exist_ok=True)
        export_state["busy"] = True
        btn_exr.configure(state="disabled", text="导出中…")
        status.configure(text=f"渲染 {W}x{H} …")
        root.update_idletasks()

        def job():
            try:
                files, mode = export_view(ob, yaw, W, H, cs, outdir, tag="_" + tag)
                msg = f"已存 {os.path.basename(files[0])}（{mode}）+{len(files)-1} 面"
            except Exception as e:  # noqa
                msg = f"失败：{e}"
            root.after(0, lambda: (export_state.update(busy=False),
                                   btn_exr.configure(state="normal", text="导出 EXR"),
                                   status.configure(text=msg)))

        threading.Thread(target=job, daemon=True).start()

    def export_png():
        obs = np.array([state["x"], state["y"], state["z"]], np.float32)
        img, _, _ = render_sky(obs, state["yaw"], "eq", 4096, 2048)
        tag = pose_tag(state["x"], state["y"], state["z"], state["yaw"])
        outdir = os.path.join(HERE, "烘焙", tag)
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, equirect_name(tag, 4096, 2048, ".png"))
        Image.fromarray(img).save(path)
        info.configure(text=info.cget("text").split("\n")[0] + f"\n已导出 {os.path.basename(path)}")

    btn_exr = tk.Button(btns, text="导出 EXR", command=do_export_exr, bg="#232833", fg="#cfd8e3",
                        relief="flat", padx=8, pady=3)
    btn_exr.pack(side="left")
    tk.Button(btns, text="导出 PNG", command=export_png, bg="#232833", fg="#cfd8e3",
              relief="flat", padx=8, pady=3).pack(side="left", padx=6)
    tk.Button(btns, text="回太阳位置", command=lambda: (set_pos(8, 0), None), bg="#232833",
              fg="#cfd8e3", relief="flat", padx=8, pady=3).pack(side="left")

    status = tk.Label(ctrl, text="", bg="#14161c", fg="#4de1a8",
                      font=("Microsoft YaHei UI", 8), justify="left")
    status.grid(row=8, column=0, columnspan=2, sticky="w", pady=(2, 0))

    def set_pos(x, y):
        state["x"], state["y"] = x, y
        z_var.set(0.0)
        draw_marker()
        draw_edge()
        request(step=1)

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    draw_marker()
    refresh_bake_marker()
    draw_edge()
    update_info()
    root.after(120, lambda: request(step=1))
    root.mainloop()
    return 0


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gui", action="store_true")
    known, _ = ap.parse_known_args()
    if len(sys.argv) == 1 or known.gui:
        return run_gui()
    return cli()


if __name__ == "__main__":
    sys.exit(main())
