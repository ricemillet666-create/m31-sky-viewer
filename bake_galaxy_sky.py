# -*- coding: utf-8 -*-
"""
M31 视角 · 程序化银河系外星空全景烘焙器
================================================

用途
    站在仙女座星系（M31）盘面内、距星系中心 8 kpc 处的一颗虚构行星轨道上，
    向全天烘焙一张 HDR 星空球面贴图：6 面 cubemap + equirect，线性空间，EXR 浮点。

坐标与朝向约定（重要，不要改）
    星系坐标系：右手系，星系中心在原点，盘面 = XY 平面，+Z = 星系北极。
    相机：位于 (R0, 0, 0)，朝向星系中心 (-X)，+Y 为相机右侧，+Z 为相机上方。
    相机局部系（与 Godot 一致）：+X 右，+Y 上，+Z 后（相机看向 -Z）。
    cubemap：OpenGL / DDS / Godot 标准约定，面序 +X -X +Y -Y +Z -Z，
             每面 texel 的 s 轴向右、t 轴向下，方向由 GL 规范公式给出。
    equirect：2:1，u=0.5 / v=0.5 对应相机正前方（局部 -Z），
              u 向右递增（+X），v 向下递增（-Y），两极在 v=0 / v=1。

    自检：python bake_galaxy_sky.py --selftest
"""

import argparse
import math
import os
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------
# 星系模型参数（单位：kpc）
# ----------------------------------------------------------------------------
H_R = 3.0            # 薄盘标长
H_Z = 0.42           # 薄盘标高
THICK_FRACTION = 0.36    # 厚盘恒星占比
THICK_HZ = 1.20          # 厚盘标高
H_R_DUST = 3.4       # 尘埃盘标长
H_Z_DUST = 0.16      # 尘埃盘标高
R_BULGE = 0.55       # 核球标长
BULGE_FLATTEN = 0.62

ARM_PITCH = math.radians(13.0)   # 旋臂倾角
ARM_STRENGTH = 1.0               # 臂间对比
ARM_WIDTH = 0.80                 # 臂宽（弧度）
ARM_REF_R = 8.0                  # 旋臂相位参考半径

BULGE_FRACTION = 0.14            # 核球恒星占比
DUST_KAPPA = 1.6                # 尘埃消光系数
BULGE_GAIN = 1.9                 # 核球亮度增益
STAR_CLIP = 60.0                 # 单星亮度上限，防止极亮星在泛光里炸成白斑
OUTPUT_GAIN = 0.25               # 所有线性 HDR 输出统一压到原来的 25%


class Noise2D:
    """便宜的二维 fBm，用来做尘埃团块与恒星分布的不均匀性。"""

    def __init__(self, seed=1, res=512, extent=26.0, octaves=5, decay=0.55):
        rng = np.random.default_rng(seed)
        acc = np.zeros((res, res), np.float32)
        amp = 1.0
        tot = 0.0
        for o in range(octaves):
            n = 8 * (2 ** o)
            g = rng.random((n, n)).astype(np.float32)
            acc += bilinear_resize(g[..., None], res, res)[..., 0] * amp
            tot += amp
            amp *= decay
        acc /= tot
        acc -= acc.min()
        acc /= max(acc.max(), 1e-6)
        self.field = acc
        self.res = res
        self.extent = extent
        self.mean = float(acc.mean())
        self.sd = float(acc.std()) or 1.0

    def sample(self, x, y):
        u = (x / self.extent * 0.5 + 0.5) * (self.res - 1)
        v = (y / self.extent * 0.5 + 0.5) * (self.res - 1)
        u = np.clip(u, 0, self.res - 1.001)
        v = np.clip(v, 0, self.res - 1.001)
        x0 = u.astype(np.int32)
        y0 = v.astype(np.int32)
        fx = u - x0
        fy = v - y0
        f = self.field
        return (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x0 + 1] * fx * (1 - fy) +
                f[y0 + 1, x0] * (1 - fx) * fy + f[y0 + 1, x0 + 1] * fx * fy)


NOISE = None
NOISE_FINE = None
NOISE_CLOUD = None


def init_noise(seed):
    global NOISE, NOISE_FINE, NOISE_CLOUD
    NOISE = Noise2D(seed=seed)
    # 高频噪声：发射星云结块用，最细 0.05 kpc（8 kpc 处约 0.4°）
    NOISE_FINE = Noise2D(seed=seed + 7, extent=26.0, octaves=7)
    # 云絮用的湍流场：各频段等能量，才有一层层的絮状结构（普通 fBm 能量全在低频，看着是平滑渐变）
    # 半径 3 kpc 内生效，坐标相对观测者，这样任意视场都能采到同样尺度的絮状结构
    NOISE_CLOUD = Noise2D(seed=seed + 11, extent=6.0, octaves=6, decay=1.05)


# ----------------------------------------------------------------------------
# 星系密度场
# ----------------------------------------------------------------------------
def _arm_phase(R, theta):
    """对数螺旋相位，返回 [-pi, pi]。R 做下限保护，避免星系中心处相位无限细分。"""
    R = np.maximum(R, 0.9)
    ph = 2.0 * (theta - np.log(R / ARM_REF_R) / math.tan(ARM_PITCH))
    return (ph + math.pi) % (2.0 * math.pi) - math.pi


def _arm_window(R):
    """旋臂只存在于盘上，核心区平滑淡出。"""
    x = np.clip((R - 0.8) / 1.4, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def arm_profile(R, theta, width=ARM_WIDTH):
    ph = _arm_phase(R, theta)
    return np.exp(-(ph / width) ** 2) * _arm_window(R)


def density(x, y, z):
    """返回 (恒星盘, 核球, 尘埃, HII 发射, 反射星云)，均已归一化到 O(1)。"""
    R = np.hypot(x, y)
    th = np.arctan2(y, x)
    arm = arm_profile(R, th)

    n = NOISE.sample(x + 0.55 * z, y + 0.32 * z) if NOISE is not None else 0.5
    clump = 0.10 + 2.8 * n ** 1.8          # 团块（沿 z 错切，避免形成竖直柱）

    # 小尺度噪声：把发射区打成一团一团的（用高频场，避免坐标越界被钳住）
    n2 = NOISE_FINE.sample(x + 0.7 * z, y - 0.5 * z) if NOISE_FINE is not None else 0.5
    knot = np.clip((n2 - 0.45) / 0.35, 0.0, 1.0) ** 1.6
    # 大团（1-3° 尺度）：宽视场下还能看出来的亮块，高频细节只做点缀
    echo = np.clip((n - 0.50) / 0.32, 0.0, 1.0) ** 1.2

    thin = np.exp(-np.abs(z) / H_Z)
    thick = np.exp(-np.abs(z) / THICK_HZ)
    # 旋臂只调制薄盘，厚盘保持光滑，否则旋臂会以"竖条"形式延伸到全天
    rho_disk = np.exp(-R / H_R) * (
        (1.0 - THICK_FRACTION) * thin * (0.55 + ARM_STRENGTH * arm) * (0.55 + 0.75 * n) +
        THICK_FRACTION * thick * 0.62)
    rb = np.sqrt(R ** 2 + (z / BULGE_FLATTEN) ** 2)
    rho_bulge = BULGE_GAIN * np.exp(-rb / R_BULGE)

    # 尘埃：更薄、更团块，且偏向旋臂（相位偏移 0.5 rad）
    ph_d = _arm_phase(R, th + 0.05)
    arm_d = np.exp(-(ph_d / 0.45) ** 2) * _arm_window(R)
    rho_dust = np.exp(-R / H_R_DUST) * np.exp(-np.abs(z) / H_Z_DUST) * \
        (0.22 + 2.4 * arm_d) * clump

    # 发射星云（HII 区）：贴盘、偏旋臂、成串的亮结
    rho_hii = np.exp(-R / 2.8) * np.exp(-np.abs(z) / 0.26) * \
        (0.18 + arm ** 2.0) * echo * (0.20 + 0.80 * knot)
    # 反射星云 / 年轻蓝星团：比 HII 稍厚、更散，避开最亮的发射结
    rho_ref = np.exp(-R / 3.6) * np.exp(-np.abs(z) / 0.34) * \
        (0.20 + arm_d ** 1.2) * (0.35 + 0.65 * n) * np.clip(1.0 - 0.8 * knot, 0.0, 1.0)
    return rho_disk, rho_bulge, rho_dust, rho_hii, rho_ref

DISK_COLOR = np.array([0.80, 0.88, 1.00], dtype=np.float32)
BULGE_COLOR = np.array([1.00, 0.88, 0.76], dtype=np.float32)
# 盘面配色：整体冷蓝，核球附近偏暖；尘埃靠"挡光变暗"出结构，不靠染色
COOL_DISK = np.array([0.34, 0.56, 1.00], dtype=np.float32)
WARM_DISK = np.array([1.00, 0.84, 0.74], dtype=np.float32)
SCAT_K = 0.05
SCAT_COLOR = np.array([0.55, 0.62, 0.95], dtype=np.float32)
# 星云彩：HII 区偏玫瑰紫，反射星云偏蓝
EMIS_HII_COLOR = np.array([0.94, 0.52, 0.64], dtype=np.float32)
EMIS_REF_COLOR = np.array([0.52, 0.68, 1.00], dtype=np.float32)
EMIS_HII_K = 4.0
EMIS_REF_K = 1.20
GLOW_SAT = 1.30
SAT_REF = 0.55

# 光谱型：IMF 权重、绝对星等均值/散布、线性 sRGB 颜色
SPECTRAL = [
    # name, weight,  Mv,   sigma, r,     g,     b
    ("O", 0.00003, -5.6, 1.0, 0.62, 0.72, 1.00),
    ("B", 0.00130, -2.4, 1.2, 0.72, 0.80, 1.00),
    ("A", 0.00600,  1.0, 1.2, 0.90, 0.94, 1.00),
    ("F", 0.03000,  2.7, 1.0, 1.00, 0.97, 0.93),
    ("G", 0.07600,  4.8, 0.9, 1.00, 0.94, 0.85),
    ("K", 0.12100,  6.5, 0.9, 1.00, 0.82, 0.62),
    ("M", 0.76600,  9.5, 1.6, 1.00, 0.67, 0.44),
]


# ----------------------------------------------------------------------------
# 基础向量工具
# ----------------------------------------------------------------------------
def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def camera_basis(cam, target=(0.0, 0.0, 0.0), up=(0.0, 0.0, 1.0)):
    """返回 (right, up, back)，满足 Godot 习惯：+X 右，+Y 上，+Z 后。"""
    cam = np.asarray(cam, dtype=np.float64)
    f = normalize(np.asarray(target, dtype=np.float64) - cam)   # forward
    u = normalize(np.asarray(up, dtype=np.float64))
    r = normalize(np.cross(f, u))
    u = normalize(np.cross(r, f))
    b = -f
    return r.astype(np.float32), u.astype(np.float32), b.astype(np.float32)


def local_to_world(dl, basis):
    r, u, b = basis
    shp = dl.shape
    d = dl.reshape(3, -1)
    out = r[:, None] * d[0][None, :] + u[:, None] * d[1][None, :] + b[:, None] * d[2][None, :]
    return out.reshape(shp)


def world_to_local(dw, basis):
    r, u, b = basis
    shp = dw.shape
    d = dw.reshape(3, -1)
    out = np.stack([r @ d, u @ d, b @ d], axis=0)
    return out.reshape(shp)


# ----------------------------------------------------------------------------
# cubemap 方向场
# ----------------------------------------------------------------------------
def face_dirs(size):
    """按 GL 约定生成 6 面局部方向，返回 (6,3,H,W)。面序 +X -X +Y -Y +Z -Z。"""
    s = (np.arange(size, dtype=np.float32) + 0.5) * (2.0 / size) - 1.0   # -1..1
    sc, tc = np.meshgrid(s, s)          # sc 向右, tc 向下
    ones = np.ones_like(sc)
    dirs = [
        np.stack([ones, -tc, -sc]),     # +X
        np.stack([-ones, -tc, sc]),     # -X
        np.stack([sc, ones, tc]),       # +Y
        np.stack([sc, -ones, -tc]),     # -Y
        np.stack([sc, -tc, ones]),      # +Z
        np.stack([-sc, -tc, -ones]),    # -Z
    ]
    out = np.stack(dirs).astype(np.float32)
    # 单位化（面心处已接近 1，边角需归一）
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


FACE_NAMES = ["px", "nx", "py", "ny", "pz", "nz"]


def dir_to_face_index(d):
    """d: (3,N) 局部单位方向 -> (face, sc, tc)，遵循 GL 约定。"""
    ax, ay, az = np.abs(d[0]), np.abs(d[1]), np.abs(d[2])
    face = np.empty(d.shape[1], dtype=np.int8)
    ma = np.empty(d.shape[1], dtype=np.float32)
    sc = np.empty(d.shape[1], dtype=np.float32)
    tc = np.empty(d.shape[1], dtype=np.float32)

    m = (ax >= ay) & (ax >= az)
    face[m] = np.where(d[0, m] > 0, 0, 1)
    ma[m] = ax[m]
    pos = m & (d[0] > 0)
    neg = m & (d[0] <= 0)
    sc[pos] = -d[2, pos] / ma[pos]
    tc[pos] = -d[1, pos] / ma[pos]
    sc[neg] = d[2, neg] / ma[neg]
    tc[neg] = -d[1, neg] / ma[neg]

    m = (ay > ax) & (ay >= az)
    face[m] = np.where(d[1, m] > 0, 2, 3)
    ma[m] = ay[m]
    pos = m & (d[1] > 0)
    neg = m & (d[1] <= 0)
    sc[pos] = d[0, pos] / ma[pos]
    tc[pos] = d[2, pos] / ma[pos]
    sc[neg] = d[0, neg] / ma[neg]
    tc[neg] = -d[2, neg] / ma[neg]

    m = (az > ax) & (az > ay)
    face[m] = np.where(d[2, m] > 0, 4, 5)
    ma[m] = az[m]
    pos = m & (d[2] > 0)
    neg = m & (d[2] <= 0)
    sc[pos] = d[0, pos] / ma[pos]
    tc[pos] = -d[1, pos] / ma[pos]
    sc[neg] = -d[0, neg] / ma[neg]
    tc[neg] = -d[1, neg] / ma[neg]

    return face, sc, tc


def sample_cubemap(faces, dl):
    """faces: (6,H,W,3)；dl: (3,N) 局部方向；返回 (N,3) 值（双线性）。"""
    H, W = faces.shape[1], faces.shape[2]
    face, sc, tc = dir_to_face_index(dl)
    px = (sc + 1.0) * 0.5 * W - 0.5
    py = (tc + 1.0) * 0.5 * H - 0.5
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    fx = (px - x0).astype(np.float32)
    fy = (py - y0).astype(np.float32)
    x0 = np.clip(x0, 0, W - 2)
    y0 = np.clip(y0, 0, H - 2)
    out = np.zeros((dl.shape[1], 3), dtype=np.float32)
    for f in range(6):
        m = face == f
        if not m.any():
            continue
        img = faces[f]
        xa, ya, fxa, fya = x0[m], y0[m], fx[m], fy[m]
        c00 = img[ya, xa]
        c10 = img[ya, xa + 1]
        c01 = img[ya + 1, xa]
        c11 = img[ya + 1, xa + 1]
        out[m] = (c00 * ((1 - fxa) * (1 - fya))[:, None] +
                  c10 * (fxa * (1 - fya))[:, None] +
                  c01 * ((1 - fxa) * fya)[:, None] +
                  c11 * (fxa * fya)[:, None])
    return out


def bilinear_resize(img, W2, H2):
    """双线性放大 (H,W,C) -> (H2,W2,C)。"""
    H, W = img.shape[:2]
    x = (np.arange(W2, dtype=np.float32) + 0.5) * (W / W2) - 0.5
    y = (np.arange(H2, dtype=np.float32) + 0.5) * (H / H2) - 0.5
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0)[None, :, None]
    fy = (y - y0)[:, None, None]
    x0 = np.clip(x0, 0, W - 2)
    y0 = np.clip(y0, 0, H - 2)
    a = img[np.ix_(y0, x0)]
    b = img[np.ix_(y0, x0 + 1)]
    c = img[np.ix_(y0 + 1, x0)]
    d = img[np.ix_(y0 + 1, x0 + 1)]
    return (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) +
            c * (1 - fx) * fy + d * fx * fy).astype(np.float32)


# ----------------------------------------------------------------------------
# 恒星采样
# ----------------------------------------------------------------------------
def sample_stars(n, cam, rng, chunk=2_000_000):
    """在整个星系内采样 n 颗恒星，返回 pos(kpc), Mv, rgb。"""
    n_bulge = int(n * BULGE_FRACTION)
    n_disk = n - n_bulge

    pos_list, mv_list, cls_list = [], [], []
    weights = np.array([s[1] for s in SPECTRAL], dtype=np.float64)
    weights /= weights.sum()
    mv_mu = np.array([s[2] for s in SPECTRAL], dtype=np.float32)
    mv_sd = np.array([s[3] for s in SPECTRAL], dtype=np.float32)
    cols = np.array([[s[4], s[5], s[6]] for s in SPECTRAL], dtype=np.float32)

    def draw_classes(m):
        return rng.choice(len(SPECTRAL), size=m, p=weights)

    # --- 盘星：R ~ Gamma(2, H_R)，按旋臂强度做接受-拒绝 ---
    got = 0
    while got < n_disk:
        m = min(chunk, int((n_disk - got) * 1.9) + 1000)
        R = rng.gamma(2.0, H_R, size=m) * 1.0
        th = rng.uniform(-math.pi, math.pi, size=m)
        arm = arm_profile(R, th)
        p = (1.0 + ARM_STRENGTH * arm) / (1.0 + ARM_STRENGTH)
        keep = rng.random(m) < p
        R, th = R[keep], th[keep]
        if R.size > n_disk - got:
            R, th = R[:n_disk - got], th[:n_disk - got]
        z = np.where(rng.random(R.size) < THICK_FRACTION,
                     rng.laplace(0.0, THICK_HZ, size=R.size),
                     rng.laplace(0.0, H_Z, size=R.size))
        p3 = np.stack([R * np.cos(th), R * np.sin(th), z], axis=1)
        pos_list.append(p3.astype(np.float32))
        c = draw_classes(R.size)
        cls_list.append(c)
        mv_list.append(rng.normal(mv_mu[c], mv_sd[c]).astype(np.float32))
        got += R.size

    # --- 核球星：r ~ Gamma(3, R_BULGE)，方向各向同性 ---
    r = rng.gamma(3.0, R_BULGE, size=n_bulge)
    u = rng.normal(size=(n_bulge, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    p3 = u * r[:, None]
    p3[:, 2] *= BULGE_FLATTEN
    pos_list.append(p3.astype(np.float32))
    c = draw_classes(n_bulge)
    cls_list.append(c)
    mv_list.append(rng.normal(mv_mu[c], mv_sd[c]).astype(np.float32))

    pos = np.concatenate(pos_list, axis=0)
    cls = np.concatenate(cls_list)
    mv = np.concatenate(mv_list)
    rgb = cols[cls]
    return pos, mv, rgb


# ----------------------------------------------------------------------------
# 尘埃 / 辉光积分
# ----------------------------------------------------------------------------
def _shell_z(obs, dwc, radius, field, sx=0.40, sy=-0.30):
    """在观测者周围半径 radius 的球壳上采样噪声，返回标准化值（均值 0、方差 1）。"""
    p = np.asarray(obs, np.float32)[:, None] + dwc * radius
    v = field.sample(p[0] - obs[0] + sx * (p[2] - obs[2]),
                     p[1] - obs[1] + sy * (p[2] - obs[2]))
    return (v - field.mean) / field.sd


def band_mottle(obs, dwc):
    """近场云絮：在观测者附近三层球壳上采样噪声，给光带加斑驳质感。

    体积积分会把沿视线的团块平均掉，光带看上去是一条平滑的带子；
    真实照片里的斑驳主要来自观测者附近（一两 kpc 内）的尘埃与星云，
    所以这里按"射线撞到球壳的位置"重新采纹理，乘到辉光上。
    """
    if NOISE is None:
        return np.ones(dwc.shape[1], np.float32)
    z1 = _shell_z(obs, dwc, 1.00, NOISE_CLOUD, 0.40, -0.30)
    z2 = _shell_z(obs, dwc, 2.40, NOISE_CLOUD, -0.30, 0.40)
    m = (1.0 + 0.16 * z1) * (1.0 + 0.10 * z2)
    return np.clip(m, 0.25, 2.10).astype(np.float32)


def band_dust_veil(obs, dwc):
    """近场尘埃剪影：一两 kpc 内的尘埃云从盘内看是成片的大暗块。

    体积积分里这部分被平均掉了，表现出来只是一条细黑线；
    这里按射线穿过近场球壳的位置再造一层消光，让暗带变成有形状的云。
    三层球壳分别给 5°/3°/2° 左右的尺度，叠起来才不像一整块色斑。
    """
    if NOISE is None:
        return np.ones(dwc.shape[1], np.float32)
    z1 = np.clip(_shell_z(obs, dwc, 0.60, NOISE_CLOUD, 0.30, -0.25), 0.0, 2.2)
    z2 = np.clip(_shell_z(obs, dwc, 1.30, NOISE_CLOUD, -0.35, 0.45), 0.0, 2.2)
    z3 = np.clip(_shell_z(obs, dwc, 2.40, NOISE_CLOUD, 0.30, -0.25), 0.0, 2.2)
    tau = 0.45 * z1 + 0.35 * z2 ** 1.2 + 0.25 * z3
    return np.exp(-tau).astype(np.float32)


def march(faces_dirs_world, cam, n_steps=110, s_max=26.0):
    N = faces_dirs_world.shape[1]
    I_d = np.zeros(N, dtype=np.float32)
    I_b = np.zeros(N, dtype=np.float32)
    tau = np.zeros(N, dtype=np.float32)
    I_h = np.zeros(N, dtype=np.float32)
    I_r = np.zeros(N, dtype=np.float32)
    ds = s_max / n_steps
    rng = np.random.default_rng(20261205)

    for k in range(n_steps):
        s = (k + rng.random(N, dtype=np.float32)) * ds
        x = cam[0] + s * faces_dirs_world[0]
        y = cam[1] + s * faces_dirs_world[1]
        z = cam[2] + s * faces_dirs_world[2]
        rho_d, rho_b, rho_dust, rho_h, rho_r = density(x, y, z)
        I_d += rho_d
        I_b += rho_b
        tau += rho_dust
        I_h += rho_h
        I_r += rho_r
    return I_d * ds, I_b * ds, tau * ds * DUST_KAPPA, I_h * ds, I_r * ds


# ----------------------------------------------------------------------------
# 恒星点渲染
# ----------------------------------------------------------------------------
def splat_stars(faces, cam, basis, pos, mv, rgb, flux_scale, tau_faces):
    H, W = faces.shape[1], faces.shape[2]
    d = pos - cam[None, :]
    dist = np.linalg.norm(d, axis=1)
    ok = dist > 1e-3
    d, dist, mv, rgb = d[ok], dist[ok], mv[ok], rgb[ok]

    m_app = mv + 5.0 * np.log10(np.maximum(dist, 1e-3) * 1000.0 / 10.0)
    flux = (10.0 ** (-0.4 * m_app)).astype(np.float32) * flux_scale
    # 单星封顶：极亮星会压成上千倍的萤火虫点，开泛光后炸成一片白斑
    flux = np.minimum(flux, STAR_CLIP)

    dl = world_to_local((d / dist[:, None]).T.astype(np.float32), basis)

    # 按视线方向取尘埃光深（近似：按距离占比缩放）
    tau_dir = sample_cubemap(tau_faces, dl)[:, 0]
    tau_s = tau_dir * np.clip(dist / 12.0, 0.0, 1.0)
    ext = np.stack([np.exp(-tau_s * 0.75), np.exp(-tau_s * 1.00), np.exp(-tau_s * 1.35)], axis=1)

    face, sc, tc = dir_to_face_index(dl)
    px = (sc + 1.0) * 0.5 * W - 0.5
    py = (tc + 1.0) * 0.5 * H - 0.5
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    fx = (px - x0).astype(np.float32)
    fy = (py - y0).astype(np.float32)

    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    x0 = np.clip(x0, 0, W - 1)
    y0 = np.clip(y0, 0, H - 1)

    col = flux[:, None] * rgb * ext

    order = np.argsort(face, kind="stable")
    face_s, x0s, x1s, y0s, y1s, fxs, fys = face[order], x0[order], x1[order], y0[order], y1[order], fx[order], fy[order]
    cols = col[order]
    bounds = np.searchsorted(face_s, np.arange(7))

    for f in range(6):
        a, b = bounds[f], bounds[f + 1]
        if b <= a:
            continue
        idx00 = y0s[a:b] * W + x0s[a:b]
        idx10 = y0s[a:b] * W + x1s[a:b]
        idx01 = y1s[a:b] * W + x0s[a:b]
        idx11 = y1s[a:b] * W + x1s[a:b]
        # 二次权重：把能量压向最近的像素，避免亮星拉成"短横线"
        gx0, gx1 = (1 - fxs[a:b]) ** 2, fxs[a:b] ** 2
        gy0, gy1 = (1 - fys[a:b]) ** 2, fys[a:b] ** 2
        norm = 1.0 / np.maximum(gx0 * gy0 + gx1 * gy0 + gx0 * gy1 + gx1 * gy1, 1e-6)
        w00 = gx0 * gy0 * norm
        w10 = gx1 * gy0 * norm
        w01 = gx0 * gy1 * norm
        w11 = gx1 * gy1 * norm
        img = faces[f]
        size = W * H
        for c in range(3):
            v = cols[a:b, c]
            img[:, :, c] += (
                np.bincount(idx00, weights=v * w00, minlength=size).reshape(H, W) +
                np.bincount(idx10, weights=v * w10, minlength=size).reshape(H, W) +
                np.bincount(idx01, weights=v * w01, minlength=size).reshape(H, W) +
                np.bincount(idx11, weights=v * w11, minlength=size).reshape(H, W)
            ).astype(np.float32)
    return faces


# ----------------------------------------------------------------------------
# 远景星系（银河系 / M33）
# ----------------------------------------------------------------------------
def _smooth_noise(rng, n, cells, amp=1.0):
    a = rng.random((cells, cells), dtype=np.float32)
    out = bilinear_resize(a[..., None], n, n)[..., 0]
    return (out - 0.5) * 2.0 * amp


def _fbm(rng, n, octaves):
    acc = np.zeros((n, n), np.float32)
    for cells, w in octaves:
        acc += _smooth_noise(rng, n, cells, w)
    return acc


def _splat_knots(out, xs, ys, sig, amp, color):
    n = out.shape[0]
    col = np.asarray(color, np.float32)
    for i in range(len(xs)):
        s = float(sig[i])
        r = int(math.ceil(2.8 * s)) + 1
        x0, x1 = max(0, int(xs[i]) - r), min(n, int(xs[i]) + r + 1)
        y0, y1 = max(0, int(ys[i]) - r), min(n, int(ys[i]) + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        g = np.exp(-(((xx - xs[i]) ** 2 + (yy - ys[i]) ** 2) / (2.0 * s * s))).astype(np.float32)
        out[y0:y1, x0:x1] += (g * float(amp[i]))[..., None] * col


def _sample_knots(rng, weight, count):
    p = weight.ravel().astype(np.float64)
    p = p / max(p.sum(), 1e-30)
    idx = rng.choice(p.size, size=count, p=p)
    iy, ix = np.divmod(idx, weight.shape[1])
    return (ix.astype(np.float32) + rng.uniform(-0.5, 0.5, count).astype(np.float32),
            iy.astype(np.float32) + rng.uniform(-0.5, 0.5, count).astype(np.float32))


def _normalize_sprite(rgb):
    rgb = np.clip(rgb, 0.0, None)
    peak = float(rgb.max())
    if peak > 0.0:
        rgb = rgb / peak
    return rgb.astype(np.float32)


def galaxy_sprite(n=768, pitch_deg=13.0, arm_contrast=1.0, dust=0.65, seed=11, arms=2,
                  bulge=1.0, floc=0.0, hii=1.0, blue=1.0, edge_r=0.86, warp=0.18,
                  core_size=0.070, bar=0.0):
    """面朝向的螺旋星系精灵，返回 (n,n,3) 线性 RGB，峰值归一化到 1。"""
    rng = np.random.default_rng(seed)
    lin = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    x, y = np.meshgrid(lin, lin)
    r = np.hypot(x, y)
    rr = np.maximum(r, 1e-3)
    th = np.arctan2(y, x)
    k = n / 768.0
    area = k * k

    n_big = _fbm(rng, n, ((3, 0.55), (5, 0.30), (9, 0.15)))
    n_mid = _fbm(rng, n, ((8, 0.36), (16, 0.30), (32, 0.22), (64, 0.12)))
    n_fine = _fbm(rng, n, ((32, 0.35), (64, 0.35), (96, 0.30)))
    clump = np.clip(0.62 + 1.9 * n_fine + 0.9 * n_mid, 0.15, 2.4)

    pitch = math.radians(pitch_deg)
    th_w = th + warp * 3.0 * n_big + 0.05 * np.sin(rr * 9.0 + 1.7)
    ln_r = np.log(np.maximum(rr, 0.032))
    ph = arms * (th_w - ln_r / math.tan(pitch))
    ph = (ph + math.pi) % (2.0 * math.pi) - math.pi

    width = 0.90 + 0.55 * floc
    arm = np.exp(-(ph / width) ** 2)
    arm_tex = arm * np.clip(0.72 + 0.55 * clump, 0.25, 2.2)
    soft_arm = np.exp(-(ph / (width * 1.45)) ** 2) * np.exp(-rr / 0.50) * (0.22 + 0.16 * arm_contrast)

    compact = np.exp(-(rr / core_size) ** 1.5)
    bulge_prof = bulge * (1.20 * compact + 0.50 * np.exp(-(rr / 0.15) ** 1.2)
                          + 0.16 * np.exp(-(rr / 0.36) ** 1.8))
    disk_s = (0.42 * np.exp(-rr / 0.38) + 0.10 * np.exp(-rr / 0.72)) * (0.85 + 0.30 * (0.5 + n_mid))
    young = (np.exp(-rr / 0.46) * arm_tex * np.clip((rr - 0.030) / 0.055, 0.0, 1.0)
             * (0.55 + 0.45 * arm_contrast))
    bar_prof = (bar * np.exp(-((np.hypot(x / 0.30, y / 0.075)) ** 2.2) * 2.0)).astype(np.float32) \
        if bar > 0.0 else np.zeros((n, n), np.float32)

    c_bulge = np.array([1.00, 0.79, 0.54], np.float32)
    c_disk = np.array([0.58, 0.77, 1.00], np.float32)
    c_young = np.array([0.52, 0.74, 1.00], np.float32)
    c_bar = np.array([1.00, 0.85, 0.64], np.float32)

    rgb = (bulge_prof[..., None] * c_bulge + (bar_prof * 0.5)[..., None] * c_bar
           + (disk_s + soft_arm)[..., None] * c_disk
           + young[..., None] * c_young * (1.15 * blue)
           + (bulge_prof * 0.20 * np.exp(-rr / 0.18))[..., None] * np.array([1.0, 0.9, 0.8], np.float32))

    # 尘埃：旋臂内侧凹边的窄暗带（偏到臂外侧，不把旋臂切成两条）+ 核周尘埃，偏红吸收
    ph_d = (ph - 0.95 + math.pi) % (2.0 * math.pi) - math.pi
    lane = np.exp(-(ph_d / (0.30 + 0.10 * floc)) ** 2)
    lane *= np.exp(-rr / 0.44) * np.clip((rr - 0.045) / 0.07, 0.0, 1.0)
    lane *= np.clip(0.50 + 1.15 * (0.5 + n_mid) + 0.5 * n_fine, 0.0, 1.9)
    nucleus_dust = (0.30 * np.exp(-((rr - 0.07) / 0.05) ** 2)
                    * np.clip(0.4 + 1.0 * (0.5 + n_big), 0.0, 1.4))
    d_att = 1.0 - np.exp(-dust * (2.4 * lane + nucleus_dust))
    rgb *= np.stack([1.0 - 0.80 * d_att, 1.0 - 0.92 * d_att, 1.0 - 1.0 * d_att], axis=-1)

    weight = (np.exp(-rr / 0.44) * (0.25 + 0.75 * arm)
              * np.clip((rr - 0.05) / 0.06, 0.0, 1.0)).astype(np.float64)
    if weight.sum() <= 0.0:
        weight = np.ones((n, n), np.float64)
    n_hii = int(round(55 * hii * (0.40 + 0.60 * arm_contrast + 0.40 * floc) * area))
    if n_hii > 0:
        kx, ky = _sample_knots(rng, weight, n_hii)
        _splat_knots(rgb, kx, ky, rng.uniform(1.8, 4.0, n_hii).astype(np.float32) * k,
                    rng.uniform(0.50, 1.30, n_hii).astype(np.float32), (1.00, 0.42, 0.66))
    n_blue = int(round(110 * blue * area))
    if n_blue > 0:
        kx, ky = _sample_knots(rng, weight, n_blue)
        _splat_knots(rgb, kx, ky, rng.uniform(0.9, 2.2, n_blue).astype(np.float32) * k,
                    rng.uniform(0.30, 0.90, n_blue).astype(np.float32), (0.60, 0.80, 1.00))

    edge_rr = edge_r * (1.0 + 0.10 * n_big)
    cut = np.exp(-((rr / np.maximum(edge_rr, 0.1)) ** 10)) * np.clip((0.975 - r) / 0.05, 0.0, 1.0)
    rgb *= cut[..., None]
    return _normalize_sprite(rgb)


def triangulum_sprite(n=1024, seed=23):
    """M33 式絮状螺旋：小核、无棒、松散多臂、大量粉红 HII 与蓝星团，外缘不规则。"""
    rng = np.random.default_rng(seed)
    lin = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    x, y = np.meshgrid(lin, lin)
    r = np.hypot(x, y)
    rr = np.maximum(r, 1e-3)
    th = np.arctan2(y, x)
    k = n / 1024.0
    area = k * k

    n_big = _fbm(rng, n, ((2, 0.5), (4, 0.3), (7, 0.2)))
    n_mid = _fbm(rng, n, ((6, 0.3), (12, 0.26), (24, 0.24), (48, 0.2)))
    n_fine = _fbm(rng, n, ((24, 0.3), (48, 0.35), (96, 0.35)))

    pitch = math.radians(26.0)
    th_w = th + 0.80 * 3.0 * n_big
    ph = 2.0 * (th_w - np.log(np.maximum(rr, 0.04)) / math.tan(pitch))
    ph = (ph + math.pi) % (2.0 * math.pi) - math.pi
    arm = np.exp(-(ph / 1.05) ** 2)
    th_w2 = -th + 0.65 * 3.0 * n_big
    ph2 = 3.0 * (th_w2 + np.log(np.maximum(rr, 0.04)) / math.tan(math.radians(34.0))) + 1.3
    ph2 = (ph2 + math.pi) % (2.0 * math.pi) - math.pi
    arm2 = np.exp(-(ph2 / 1.20) ** 2)

    patch = np.clip(0.80 + 1.25 * n_mid + 0.75 * n_fine, 0.30, 2.0)
    floc = (0.42 + 0.50 * arm + 0.34 * arm2) * patch
    floc *= np.clip((rr - 0.015) / 0.08, 0.0, 1.0)
    edge_r = 0.88 * (1.0 + 0.12 * n_big)
    cut = np.clip(1.0 - (r / np.maximum(edge_r, 0.1)) ** 6, 0.0, 1.0)
    cut *= np.clip((0.975 - r) / 0.05, 0.0, 1.0)
    disk = np.exp(-rr / 0.40) * floc * cut
    outer = 0.055 * np.exp(-rr / 0.62) * np.clip(0.9 + 1.2 * n_mid, 0.3, 2.2) * cut
    nucleus = 0.55 * np.exp(-(rr / 0.032) ** 1.6) + 0.20 * np.exp(-(rr / 0.10) ** 1.3)

    rgb = (nucleus[..., None] * np.array([1.00, 0.86, 0.68], np.float32) * 0.85
           + ((disk * 1.35 + outer) * 1.15)[..., None] * np.array([0.60, 0.80, 1.04], np.float32))

    dust_tex = np.clip(0.65 + 1.3 * n_fine + 0.9 * n_mid, 0.0, 1.8) * np.clip(0.25 + arm + 0.4 * arm2, 0.0, 1.5)
    d_att = 1.0 - np.exp(-0.55 * dust_tex * np.exp(-rr / 0.5) * np.clip((rr - 0.04) / 0.06, 0.0, 1.0))
    rgb *= np.stack([1.0 - 0.72 * d_att, 1.0 - 0.88 * d_att, 1.0 - 1.0 * d_att], axis=-1)

    w = (np.exp(-rr / 0.46) * (0.45 + 0.55 * np.clip(arm + 0.5 * arm2, 0.0, 1.0))
         * np.clip((rr - 0.03) / 0.05, 0.0, 1.0) * cut).astype(np.float64)
    if w.sum() <= 0.0:
        w = cut.astype(np.float64)
    nh = max(4, int(round(55 * area)))
    kx, ky = _sample_knots(rng, w, nh)
    _splat_knots(rgb, kx, ky, rng.uniform(3.0, 6.5, nh).astype(np.float32) * k,
                rng.uniform(0.55, 1.35, nh).astype(np.float32), (1.00, 0.38, 0.60))
    nb = max(6, int(round(180 * area)))
    kx, ky = _sample_knots(rng, w, nb)
    _splat_knots(rgb, kx, ky, rng.uniform(1.2, 2.8, nb).astype(np.float32) * k,
                rng.uniform(0.30, 0.85, nb).astype(np.float32), (0.62, 0.82, 1.00))

    rgb *= np.exp(-((rr / 1.0) ** 16))[..., None]
    return _normalize_sprite(rgb)


def elliptical_sprite(n=512, re_frac=0.30, sersic=4.0, tint=(1.00, 0.84, 0.62), seed=5,
                      core=0.0, mottling=0.05, halo=0.10, dust_band=0.0, dust_patch=0.0,
                      dust_ring=0.0, shells=0.0, outer_tint=(0.80, 0.86, 1.00)):
    rng = np.random.default_rng(seed)
    lin = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    x, y = np.meshgrid(lin, lin)
    rr = np.maximum(np.hypot(x, y), 1e-3)
    n_big = _fbm(rng, n, ((3, 0.5), (6, 0.3), (12, 0.2)))
    n_mid = _fbm(rng, n, ((10, 0.35), (22, 0.35), (44, 0.30)))

    re = max(re_frac, 1e-3)
    expo = 1.0 + 0.06 * float(sersic)
    body = np.exp(-((rr / re) ** expo))
    inner = 0.60 * np.exp(-((rr / (0.55 * re)) ** 1.7))
    I = body + inner + halo * np.exp(-((rr / 0.52) ** 1.7))
    if core > 0.0:
        I = I + core * np.exp(-(rr / 0.05) ** 1.6)
    if shells > 0.0:
        I = I * (1.0 + shells * 0.08 * np.cos(rr * 46.0 + 5.0 * n_big) * np.clip((rr - 0.15) / 0.2, 0.0, 1.0))
    I = np.clip(I * (1.0 + mottling * (2.0 * n_mid + 1.0 * n_big) * 1.4), 0.0, None)

    w_out = (np.clip((rr - 0.10) / 0.50, 0.0, 1.0) ** 1.2)[..., None] * 0.60
    col = (np.array(tint, np.float32)[None, None, :] * (1.0 - w_out)
           + np.array(outer_tint, np.float32)[None, None, :] * w_out)
    rgb = I[..., None] * col

    d_att = np.zeros((n, n), np.float32)
    if dust_band > 0.0:
        yb = y - 0.16 * x * x + 0.015 * np.sin(x * 9.0)
        band = np.exp(-(yb / (0.045 + 0.03 * (0.5 + n_big))) ** 2)
        band *= np.exp(-(x / 0.50) ** 2) * np.clip(0.35 + 1.5 * (0.5 + n_mid), 0.0, 2.0)
        d_att += dust_band * band
    if dust_patch > 0.0:
        patch = np.exp(-(rr / 0.24) ** 2) * np.clip(1.4 * n_mid + 1.0 * n_big + 0.15, 0.0, 2.0)
        d_att += dust_patch * patch
    if dust_ring > 0.0:
        ring = np.exp(-((rr - 0.075) / 0.03) ** 2) * np.clip(0.5 + 1.4 * (0.5 + n_mid), 0.0, 1.8)
        d_att += dust_ring * ring
    if float(np.max(d_att)) > 0.0:
        da = 1.0 - np.exp(-1.5 * d_att)
        rgb *= np.stack([1.0 - 0.78 * da, 1.0 - 0.90 * da, 1.0 - 1.00 * da], axis=-1)

    rgb *= np.exp(-((rr / 0.985) ** 12))[..., None]
    return _normalize_sprite(rgb)


def irregular_sprite(n=384, seed=31, tint=(0.78, 0.88, 1.00), hii=1.0, dust=0.25,
                     clumps=9, spread=0.50):
    rng = np.random.default_rng(seed)
    lin = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    x, y = np.meshgrid(lin, lin)
    rr = np.maximum(np.hypot(x, y), 1e-3)
    k = n / 384.0
    area = k * k

    base = np.zeros((n, n), np.float32)
    for _ in range(clumps):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rad = spread * rng.uniform(0.0, 0.75) ** 0.8
        cx, cy = rad * math.cos(ang), rad * math.sin(ang)
        sx_ = rng.uniform(0.10, 0.24)
        sy_ = rng.uniform(0.08, 0.20)
        ca, sa = math.cos(rng.uniform(0.0, math.pi)), math.sin(rng.uniform(0.0, math.pi))
        u = (x - cx) * ca + (y - cy) * sa
        v = -(x - cx) * sa + (y - cy) * ca
        base += rng.uniform(0.35, 0.9) * np.exp(-0.5 * ((u / sx_) ** 2 + (v / sy_) ** 2))
    n_mid = _fbm(rng, n, ((5, 0.35), (11, 0.33), (23, 0.32)))
    n_fine = _fbm(rng, n, ((24, 0.35), (48, 0.35), (96, 0.30)))
    base *= np.clip(0.85 + 0.9 * n_mid + 0.45 * n_fine, 0.35, 1.8)
    base *= np.exp(-((rr / 0.92) ** 8)) * np.clip((0.975 - rr) / 0.05, 0.0, 1.0)
    base = np.clip(base / max(float(np.percentile(base, 99.7)), 1e-6), 0.0, 1.25)

    rgb = (base * 1.30)[..., None] * np.array(tint, np.float32)
    warm = (0.35 * np.exp(-(rr / 0.30) ** 1.5))[..., None]
    rgb = rgb * (1.0 - warm) + rgb * np.array([1.15, 1.0, 0.80], np.float32) * warm

    if dust > 0.0:
        fil = np.clip(0.80 + 1.2 * n_fine + 0.9 * n_mid, 0.0, 1.8) * np.exp(-((rr / 0.45) ** 2))
        da = 1.0 - np.exp(-dust * 1.5 * fil)
        rgb *= np.stack([1.0 - 0.78 * da, 1.0 - 0.92 * da, 1.0 - 1.0 * da], axis=-1)

    w = np.clip(base - 0.10, 0.0, None).astype(np.float64)
    if w.sum() <= 0.0:
        w = base.astype(np.float64)
    nb = max(4, int(round(70 * area)))
    kx, ky = _sample_knots(rng, w, nb)
    _splat_knots(rgb, kx, ky, rng.uniform(1.4, 3.0, nb).astype(np.float32) * k,
                rng.uniform(0.22, 0.62, nb).astype(np.float32), (0.62, 0.82, 1.00))
    nh = max(2, int(round(24 * hii * area)))
    kx, ky = _sample_knots(rng, w, nh)
    _splat_knots(rgb, kx, ky, rng.uniform(2.2, 4.6, nh).astype(np.float32) * k,
                rng.uniform(0.35, 0.85, nh).astype(np.float32), (1.00, 0.38, 0.60))

    rgb *= np.exp(-((rr / 0.98) ** 14))[..., None]
    return _normalize_sprite(rgb)


def paint_galaxy(faces, dirs_world, ctr, size_deg, incl_deg, pa_deg, sprite, peak, spin=0.0):
    ctr = normalize(ctr).astype(np.float32)
    # 构造星系盘基向量
    tmp = np.array([0.0, 0.0, 1.0], np.float32)
    if abs(float(ctr @ tmp)) > 0.95:
        tmp = np.array([1.0, 0.0, 0.0], np.float32)
    e1 = normalize(np.cross(tmp, ctr)).astype(np.float32)
    e2 = normalize(np.cross(ctr, e1)).astype(np.float32)
    pa = math.radians(pa_deg)
    e1r = e1 * math.cos(pa) + e2 * math.sin(pa)
    e2r = -e1 * math.sin(pa) + e2 * math.cos(pa)
    ci = math.cos(math.radians(incl_deg))
    half = math.radians(size_deg) * 0.5
    th = math.tan(half)

    for f in range(6):
        d = dirs_world[f].reshape(3, -1)
        denom = ctr @ d
        m = denom > 0.5
        if not m.any():
            continue
        dd = d[:, m]
        den = denom[m]
        # 先判断角距，省算力
        ang = np.arccos(np.clip(den, -1, 1))
        m2 = ang < half * 1.4
        if not m2.any():
            continue
        dd, den, ang = dd[:, m2], den[m2], ang[m2]
        xg = (e1r @ dd) / (den * th)
        yg = (e2r @ dd) / (den * th * ci)
        if spin:
            cs, sn = math.cos(spin), math.sin(spin)
            xg, yg = cs * xg - sn * yg, sn * xg + cs * yg
        u = (0.5 + 0.5 * xg)
        v = (0.5 - 0.5 * yg)
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        if not inside.any():
            continue
        n = sprite.shape[0]
        fx = np.clip(u[inside], 0.0, 1.0) * (n - 1)
        fy = np.clip(v[inside], 0.0, 1.0) * (n - 1)
        ix = np.clip(np.floor(fx).astype(np.int32), 0, n - 2)
        iy = np.clip(np.floor(fy).astype(np.int32), 0, n - 2)
        wx = (fx - ix).astype(np.float32)[:, None]
        wy = (fy - iy).astype(np.float32)[:, None]
        rgb = ((sprite[iy, ix] * (1 - wx) + sprite[iy, ix + 1] * wx) * (1 - wy)
               + (sprite[iy + 1, ix] * (1 - wx) + sprite[iy + 1, ix + 1] * wx) * wy) * peak
        idx = np.flatnonzero(m)[m2][inside]
        flat = faces[f].reshape(-1, 3)
        flat[idx] += rgb
    return faces


# ----------------------------------------------------------------------------
# 更远的一层背景星系（本星系群之外，各向同性撒满整片天球）
# ----------------------------------------------------------------------------
DISTANT_COUNT = 840
_DISTANT_POOL = None
_DISTANT_FIELD = None


def distant_galaxy_pool():
    """8 种远景星系小精灵（128px）：3 种螺旋、2 种椭圆、1 种侧向盘、2 种不规则。"""
    global _DISTANT_POOL
    if _DISTANT_POOL is None:
        n = 128
        _DISTANT_POOL = [
            galaxy_sprite(n, pitch_deg=16.0, arm_contrast=1.00, dust=0.55, seed=101),
            galaxy_sprite(n, pitch_deg=22.0, arm_contrast=0.90, dust=0.45, seed=102, warp=0.30, bulge=0.7),
            galaxy_sprite(n, pitch_deg=30.0, arm_contrast=0.70, dust=0.35, seed=103, arms=3, floc=0.45, bulge=0.5),
            elliptical_sprite(n, re_frac=0.30, sersic=3.2, tint=(1.00, 0.86, 0.70), seed=104),
            elliptical_sprite(n, re_frac=0.22, sersic=4.0, tint=(1.00, 0.90, 0.78), seed=105, halo=0.08),
            galaxy_sprite(n, pitch_deg=14.0, arm_contrast=0.80, dust=0.65, seed=106, bulge=1.25),
            irregular_sprite(n, seed=107, hii=1.0, clumps=6, spread=0.45),
            irregular_sprite(n, seed=108, hii=0.5, clumps=5, spread=0.40, tint=(0.82, 0.90, 1.00)),
        ]
    return _DISTANT_POOL


def distant_galaxy_field(excludes=None, ex_scale=1.15, count=DISTANT_COUNT, seed=20261222):
    """生成远景星系场（方向固定在天球上，按立体角均匀分布）。

    excludes: [(方向, 角半径°), ...]，避开近邻大星系与其周围一圈。
    银盘 |el| < 7° 视为被尘埃遮蔽不撒点；7°~18° 逐渐淡出。
    """
    global _DISTANT_FIELD
    if _DISTANT_FIELD is not None:
        return _DISTANT_FIELD
    rng = np.random.default_rng(seed)
    pool = distant_galaxy_pool()
    ex = []
    for d, deg in (excludes or []):
        d = np.asarray(d, np.float64)
        d = d / np.linalg.norm(d)
        ex.append((d.astype(np.float32), float(np.cos(math.radians(max(deg * ex_scale, 1.5))))))
    probs = np.array([0.16, 0.15, 0.13, 0.12, 0.08, 0.14, 0.12, 0.10], np.float64)
    probs /= probs.sum()
    cols, halfs, incls, pas, peaks, tints, spids = [], [], [], [], [], [], []
    zmin = math.sin(math.radians(7.0))
    guard = 0
    while len(cols) < count and guard < count * 50:
        guard += 1
        el = math.degrees(math.asin(rng.uniform(zmin, 1.0)))
        if rng.random() < 0.5:
            el = -el
        az = rng.uniform(0.0, 360.0)
        d = _sky_dir_from_galactic(az, el).astype(np.float32)
        if ex and any(float(d @ ec) > cth for ec, cth in ex):
            continue
        if rng.random() < 0.88:
            half = 10.0 ** rng.uniform(math.log10(0.12), math.log10(0.55))
        else:
            half = 10.0 ** rng.uniform(math.log10(0.55), math.log10(1.15))
        t = int(rng.choice(len(pool), p=probs))
        if t in (3, 4):
            incl = rng.uniform(12.0, 70.0)
            peakb = 0.17
            base = np.array([1.04, 0.94, 0.82], np.float32)
        elif t == 5:
            incl = rng.uniform(62.0, 78.0)
            peakb = 0.30
            base = np.array([0.96, 0.94, 0.92], np.float32)
        elif t >= 6:
            incl = rng.uniform(20.0, 65.0)
            peakb = 0.16
            base = np.array([0.80, 0.92, 1.08], np.float32)
        else:
            incl = rng.uniform(18.0, 68.0)
            peakb = 0.22
            base = np.array([0.88, 0.95, 1.06], np.float32)
        pa = rng.uniform(0.0, 180.0)
        peak = peakb * math.exp(rng.normal(0.0, 0.45)) * (0.18 / (half + 0.06)) ** 0.30
        peak *= float(np.clip((abs(el) - 7.0) / 11.0, 0.0, 1.0)) ** 0.6
        peak = float(np.clip(peak, 0.040, 0.65))
        tint = base * np.exp(rng.normal(0.0, 0.07, 3)).astype(np.float32)
        cols.append(d)
        halfs.append(half)
        incls.append(incl)
        pas.append(pa)
        peaks.append(peak)
        tints.append(tint)
        spids.append(t)

    M = len(cols)
    c = np.array(cols, np.float32).T                                   # (3,M)
    e1r = np.empty((3, M), np.float32)
    e2r = np.empty((3, M), np.float32)
    for i in range(M):
        cc = c[:, i]
        tmp = np.array([0.0, 0.0, 1.0], np.float32)
        if abs(float(cc @ tmp)) > 0.95:
            tmp = np.array([1.0, 0.0, 0.0], np.float32)
        e1 = normalize(np.cross(tmp, cc)).astype(np.float32)
        e2 = normalize(np.cross(cc, e1)).astype(np.float32)
        pa = math.radians(pas[i])
        e1r[:, i] = e1 * math.cos(pa) + e2 * math.sin(pa)
        e2r[:, i] = -e1 * math.sin(pa) + e2 * math.cos(pa)
    halfs = np.array(halfs, np.float32)
    _DISTANT_FIELD = dict(
        c=c, e1r=e1r, e2r=e2r, half=halfs,
        th=np.tan(np.radians(halfs)).astype(np.float32),
        ci=np.maximum(np.cos(np.radians(np.array(incls, np.float32))), 0.06).astype(np.float32),
        peak=np.array(peaks, np.float32), tint=np.array(tints, np.float32).T,   # tint: (3,M)
        sprid=np.array(spids, np.int32), sprites=pool,
    )
    return _DISTANT_FIELD


def _distant_tangent(c):
    tmp = np.array([0.0, 0.0, 1.0], np.float32)
    if abs(float(c @ tmp)) > 0.95:
        tmp = np.array([1.0, 0.0, 0.0], np.float32)
    e1 = normalize(np.cross(tmp, c)).astype(np.float32)
    e2 = normalize(np.cross(c, e1)).astype(np.float32)
    return e1, e2


def paint_distant_galaxies(img, dirs_w, valid, proj, wrap, field):
    """把远景星系场画到当前视图 img 上。

    img: (H,W,3) 线性图；dirs_w: (3,H,W) 像素方向；valid: (H,W) 或 None；
    proj(d[3,N]) -> (u,v,ok)，u 横向 0..1、v 纵向 0..1（与 img 像素对齐），ok 只表示朝向（前方）。
    每颗星系只在其屏幕包围盒内采样，几百颗也很快。
    """
    H, W = img.shape[:2]
    C, E1, E2 = field["c"], field["e1r"], field["e2r"]
    TH, CI, HALF = field["th"], field["ci"], field["half"]
    PEAK, TINT, SPR = field["peak"], field["tint"], field["sprid"]
    sprites = field["sprites"]
    for i in range(C.shape[1]):
        c = C[:, i]
        uc, vc, okc = proj(c[:, None])
        if not okc[0]:
            continue
        u0, v0 = float(uc[0]), float(vc[0])
        hrad = math.radians(float(HALF[i]))
        eps = max(hrad * 0.4, 3e-4)
        e1, e2 = E1[:, i], E2[:, i]
        p1 = c + eps * e1
        p1 = p1 / np.linalg.norm(p1)
        p2 = c + eps * e2
        p2 = p2 / np.linalg.norm(p2)
        u1, _v1, _ = proj(p1[:, None])
        _u2, v2, _ = proj(p2[:, None])
        du = float(u1[0]) - u0
        if wrap:
            du = (du + 0.5) % 1.0 - 0.5
        pxr_x = abs(du) * W / eps
        pxr_y = abs(float(v2[0]) - v0) * H / eps
        if pxr_x <= 0.0 or pxr_y <= 0.0:
            continue
        rx = int(math.ceil(hrad * pxr_x * 1.15)) + 2
        ry = int(math.ceil(hrad * pxr_y * 1.15)) + 2
        if rx >= W // 2 or ry >= H // 2:
            continue
        cx, cy = u0 * W - 0.5, v0 * H - 0.5
        xs = np.arange(int(math.floor(cx)) - rx, int(math.floor(cx)) + rx + 1)
        ys = np.arange(int(math.floor(cy)) - ry, int(math.floor(cy)) + ry + 1)
        ys = ys[(ys >= 0) & (ys < H)]
        if ys.size == 0:
            continue
        if wrap:
            xm = xs % W
        else:
            xs = xs[(xs >= 0) & (xs < W)]
            if xs.size == 0:
                continue
            xm = xs
        sub = dirs_w[:, ys[:, None], xm[None, :]]
        zg = c[0] * sub[0] + c[1] * sub[1] + c[2] * sub[2]
        den = np.maximum(zg, 1e-4)
        xg = e1[0] * sub[0] + e1[1] * sub[1] + e1[2] * sub[2]
        yg = e2[0] * sub[0] + e2[1] * sub[1] + e2[2] * sub[2]
        th = float(TH[i])
        sx = 0.5 + 0.5 * (xg / den) / th
        sy = 0.5 - 0.5 * (yg / den) / (th * float(CI[i]))
        m = (zg > 1e-4) & (sx >= 0.0) & (sx <= 1.0) & (sy >= 0.0) & (sy <= 1.0)
        if valid is not None and not wrap:
            m &= valid[np.ix_(ys, xm)]
        if not m.any():
            continue
        sp = sprites[SPR[i]]
        n = sp.shape[0]
        fx = np.clip(sx[m], 0.0, 1.0) * (n - 1)
        fy = np.clip(sy[m], 0.0, 1.0) * (n - 1)
        ix = np.clip(np.floor(fx).astype(np.int32), 0, n - 2)
        iy = np.clip(np.floor(fy).astype(np.int32), 0, n - 2)
        wx = (fx - ix).astype(np.float32)[:, None]
        wy = (fy - iy).astype(np.float32)[:, None]
        rgb = ((sp[iy, ix] * (1 - wx) + sp[iy, ix + 1] * wx) * (1 - wy)
               + (sp[iy + 1, ix] * (1 - wx) + sp[iy + 1, ix + 1] * wx) * wy)
        rgb = rgb * (float(PEAK[i]) * TINT[:, i][None, :])
        region = img[np.ix_(ys, xm)]
        region[m] += rgb
        img[np.ix_(ys, xm)] = region
    return img


def paint_distant_cubemap(faces, basis, field):
    """把远景星系场画到 cubemap 六面（面边缘越界处按延拓的 gnomonic 平面算方向）。"""
    F = faces.shape[1]
    C, E1, E2 = field["c"], field["e1r"], field["e2r"]
    TH, CI, HALF = field["th"], field["ci"], field["half"]
    PEAK, TINT, SPR = field["peak"], field["tint"], field["sprid"]
    sprites = field["sprites"]
    dl = world_to_local(C, basis).astype(np.float32)          # (3,M)
    face, sc, tc = dir_to_face_index(dl)
    for i in range(C.shape[1]):
        f = int(face[i])
        hrad = math.radians(float(HALF[i]))
        cx = (float(sc[i]) + 1.0) * 0.5 * F - 0.5
        cy = (float(tc[i]) + 1.0) * 0.5 * F - 0.5
        r = int(math.ceil(hrad * F * 0.62)) + 3
        xs = np.arange(int(math.floor(cx)) - r, int(math.floor(cx)) + r + 1)
        ys = np.arange(int(math.floor(cy)) - r, int(math.floor(cy)) + r + 1)
        xs = xs[(xs >= 0) & (xs < F)]
        ys = ys[(ys >= 0) & (ys < F)]
        if xs.size == 0 or ys.size == 0:
            continue
        sg = ((xs + 0.5) * 2.0 / F - 1.0)[None, :].astype(np.float32) * np.ones((len(ys), 1), np.float32)
        tg = ((ys + 0.5) * 2.0 / F - 1.0)[:, None].astype(np.float32) * np.ones((1, len(xs)), np.float32)
        if f == 0:
            lx, ly, lz = np.ones_like(sg), -tg, -sg
        elif f == 1:
            lx, ly, lz = -np.ones_like(sg), -tg, sg
        elif f == 2:
            lx, ly, lz = sg, np.ones_like(sg), tg
        elif f == 3:
            lx, ly, lz = sg, -np.ones_like(sg), -tg
        elif f == 4:
            lx, ly, lz = sg, -tg, np.ones_like(sg)
        else:
            lx, ly, lz = -sg, -tg, -np.ones_like(sg)
        ln = np.sqrt(lx * lx + ly * ly + lz * lz)
        loc = np.stack([lx / ln, ly / ln, lz / ln]).astype(np.float32).reshape(3, -1)
        dw = local_to_world(loc, basis).reshape(3, len(ys), len(xs)).astype(np.float32)
        c = C[:, i]
        e1, e2 = E1[:, i], E2[:, i]
        zg = c[0] * dw[0] + c[1] * dw[1] + c[2] * dw[2]
        den = np.maximum(zg, 1e-4)
        xg = e1[0] * dw[0] + e1[1] * dw[1] + e1[2] * dw[2]
        yg = e2[0] * dw[0] + e2[1] * dw[1] + e2[2] * dw[2]
        th = float(TH[i])
        sx = 0.5 + 0.5 * (xg / den) / th
        sy = 0.5 - 0.5 * (yg / den) / (th * float(CI[i]))
        m = (zg > 1e-4) & (sx >= 0.0) & (sx <= 1.0) & (sy >= 0.0) & (sy <= 1.0)
        if not m.any():
            continue
        sp = sprites[SPR[i]]
        n = sp.shape[0]
        fx = np.clip(sx[m], 0.0, 1.0) * (n - 1)
        fy = np.clip(sy[m], 0.0, 1.0) * (n - 1)
        ix = np.clip(np.floor(fx).astype(np.int32), 0, n - 2)
        iy = np.clip(np.floor(fy).astype(np.int32), 0, n - 2)
        wx = (fx - ix).astype(np.float32)[:, None]
        wy = (fy - iy).astype(np.float32)[:, None]
        rgb = ((sp[iy, ix] * (1 - wx) + sp[iy, ix + 1] * wx) * (1 - wy)
               + (sp[iy + 1, ix] * (1 - wx) + sp[iy + 1, ix + 1] * wx) * wy)
        rgb = rgb * (float(PEAK[i]) * TINT[:, i][None, :])
        region = faces[f][np.ix_(ys, xs)]
        region[m] += rgb
        faces[f][np.ix_(ys, xs)] = region
    return faces


# ----------------------------------------------------------------------------
# cubemap -> equirect
# ----------------------------------------------------------------------------
def cubemap_to_equirect(faces, eqw, eqh, block=128):
    out = np.empty((eqh, eqw, 3), dtype=np.float32)
    lam = (np.arange(eqw, dtype=np.float32) + 0.5) / eqw * 2.0 * math.pi - math.pi
    for y0 in range(0, eqh, block):
        y1 = min(y0 + block, eqh)
        v = (np.arange(y0, y1, dtype=np.float32) + 0.5) / eqh
        phi = (0.5 - v) * math.pi
        cp = np.cos(phi)[:, None]
        sp = np.sin(phi)[:, None]
        dx = cp * np.sin(lam)[None, :]
        dy = np.broadcast_to(sp, (y1 - y0, eqw))
        dz = -cp * np.cos(lam)[None, :]
        d = np.stack([dx, dy, dz]).reshape(3, -1)
        out[y0:y1] = sample_cubemap(faces, d).reshape(y1 - y0, eqw, 3)
    return out


# ----------------------------------------------------------------------------
# 输出
# ----------------------------------------------------------------------------
def write_exr(path, img):
    import OpenEXR, Imath
    h, w = img.shape[:2]
    hdr = OpenEXR.Header(w, h)
    hdr["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    hdr["channels"] = {c: Imath.Channel(pt) for c in "RGB"}
    a = np.ascontiguousarray(img, dtype=np.float32)
    f = OpenEXR.OutputFile(path, hdr)
    f.writePixels({"R": a[:, :, 0].tobytes(),
                   "G": a[:, :, 1].tobytes(),
                   "B": a[:, :, 2].tobytes()})
    f.close()


def tonemap(img, exposure=1.0):
    x = np.clip(img * exposure, 0, None)
    x = x / (1.0 + x)                      # Reinhard
    x = np.clip(x, 0, 1) ** (1 / 2.2)
    return (x * 255.0 + 0.5).astype(np.uint8)


def save_preview(path, img, exposure=1.0, max_w=4096):
    from PIL import Image
    h, w = img.shape[:2]
    im = tonemap(img, exposure)
    pil = Image.fromarray(im)
    if w > max_w:
        pil = pil.resize((max_w, int(h * max_w / w)), Image.LANCZOS)
    pil.save(path, quality=92)


# ----------------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------------
def selftest():
    print("== 方位自检 ==")
    ok = True
    size = 65          # 奇数，保证存在精确面心像素：s = (32+0.5)*2/65-1 = 0
    faces = face_dirs(size)
    # 1) 面心方向
    expect = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for i, e in enumerate(expect):
        c = faces[i][:, size // 2, size // 2]
        err = np.abs(c - np.array(e, np.float32)).max()
        if err > 1e-5:
            ok = False
            print(f"  [FAIL] 面 {FACE_NAMES[i]} 面心 {c} != {e}")
    print("  面心方向: " + ("PASS" if ok else "FAIL"))

    # 2) 方向编码 -> cubemap -> equirect -> 解码，逐像素比对
    size2 = 256
    enc = ((face_dirs(size2) + 1.0) * 0.5).transpose(0, 2, 3, 1).copy()
    eqw, eqh = 1024, 512
    eq = cubemap_to_equirect(enc, eqw, eqh)
    lam = (np.arange(eqw) + 0.5) / eqw * 2 * math.pi - math.pi
    phi = (0.5 - (np.arange(eqh) + 0.5) / eqh) * math.pi
    L, P = np.meshgrid(lam, phi)
    ref = np.stack([np.cos(P) * np.sin(L), np.sin(P), -np.cos(P) * np.cos(L)], -1)
    ref = (ref + 1.0) * 0.5
    err = np.abs(eq - ref).max()
    print(f"  立方->球面 最大方向误差: {err:.5f} （对应约 {err*180:.2f}°）")
    if err > 0.01:
        ok = False
        print("  [FAIL] cubemap/equirect 映射不一致")

    # 3) 单星定位：渲染结果 vs 解析公式，逐个方向比对
    basis = camera_basis((8, 0, 0))
    r_, u_, b_ = basis

    def expect_uv(p):
        d = np.asarray(p, np.float64) - np.array([8.0, 0, 0])
        d /= np.linalg.norm(d)
        lx, ly, lz = d @ r_, d @ u_, d @ b_
        phi = math.asin(max(-1.0, min(1.0, ly)))
        lam = math.atan2(lx, -lz)
        uu = (lam / (2 * math.pi) + 0.5) % 1.0
        vv = 0.5 - phi / math.pi
        return uu * 512 - 0.5, vv * 256 - 0.5

    def star_at(p):
        f6 = np.zeros((6, 64, 64, 3), np.float32)
        splat_stars(f6, np.array([8.0, 0, 0], np.float32), basis,
                    np.array([p], np.float32), np.array([0.0], np.float32),
                    np.array([[1, 1, 1]], np.float32), 1.0,
                    np.zeros((6, 8, 8, 3), np.float32))
        e = cubemap_to_equirect(f6, 512, 256)
        iy, ix = np.unravel_index(np.argmax(e[..., 0]), e.shape[:2])
        return ix, iy

    for label, p in [("正前方", (7.0, 0.0, 0.0)),
                     ("右上前方", (7.0, 1.0, 1.0)),
                     ("左后方", (9.0, -1.0, 0.0)),
                     ("右下后方", (9.0, -1.0, -1.0))]:
        ex, ey = expect_uv(p)
        ix, iy = star_at(p)
        dx = min(abs(ix - ex), 512 - abs(ix - ex))
        err = max(dx, abs(iy - ey))
        flag = "OK " if err <= 2.0 else "FAIL"
        print(f"  {flag} {label}: 渲染 ({ix},{iy})  解析 ({ex:.1f},{ey:.1f})  偏差 {err:.1f}px")
        if err > 2.0:
            ok = False

    print("== 结果:", "PASS" if ok else "FAIL", "==")
    return 0 if ok else 1


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def build(args):
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    init_noise(args.seed)
    cam = np.array([args.cam_r, 0.0, 0.0], np.float32)
    basis = camera_basis(cam)

    F = args.face
    G = args.glow

    print(f"[1/6] 生成 cubemap 方向场 {F}x{F} / 积分网格 {G}x{G}")
    dirs = face_dirs(F)                       # (6,3,F,F) 局部
    dirs_w = np.stack([local_to_world(dirs[f], basis) for f in range(6)])
    dirs_g = face_dirs(G)
    dirs_gw = [local_to_world(dirs_g[f], basis) for f in range(6)]

    print("[2/6] 视线积分（恒星辉光 + 尘埃光深 + 星云发射）")
    I_d = np.zeros((6, G * G), np.float32)
    I_b = np.zeros((6, G * G), np.float32)
    tau = np.zeros((6, G * G), np.float32)
    I_h = np.zeros((6, G * G), np.float32)
    I_r = np.zeros((6, G * G), np.float32)
    for f in range(6):
        a, b, c, h, r = march(dirs_gw[f].reshape(3, -1), cam, n_steps=args.steps, s_max=26.0)
        I_d[f], I_b[f], tau[f] = a, b, c
        I_h[f], I_r[f] = h, r
        print(f"      面 {FACE_NAMES[f]} 完成  ({time.time() - t0:.1f}s)")

    # 合成辉光颜色
    glow = np.empty((6, G * G, 3), np.float32)
    for f in range(6):
        tf = tau[f]
        warm = np.clip(I_b[f] * 1.6, 0.0, 0.80)[:, None]
        disk_col = COOL_DISK[None, :] * (1 - warm) + WARM_DISK[None, :] * warm
        rgb = (I_d[f][:, None] * disk_col +
               I_b[f][:, None] * BULGE_COLOR[None, :])
        # 近中性消光：尘埃带是"变暗"，不是"变橙"
        ext = np.stack([np.exp(-tf * 0.95),
                        np.exp(-tf),
                        np.exp(-tf * 1.02)], axis=1)
        # 只留一点冷色散射，让被尘埃挡住的边缘不至于死黑
        rgb = rgb * ext + ((1.0 - np.exp(-tf)) * I_d[f] * SCAT_K)[:, None] * SCAT_COLOR[None, :]
        # 星云自发光：也在盘内，按半程光深衰减；只在盘面够亮的地方显色，
        # 否则贴盘发射层在低仰角的长路径上会把整片天染成紫底
        ext_e = np.exp(-tf * 0.55)[:, None]
        gate = np.clip(I_d[f] / 0.35, 0.0, 1.0)[:, None]
        rgb = rgb + (I_h[f] * EMIS_HII_K)[:, None] * EMIS_HII_COLOR[None, :] * ext_e * gate
        rgb = rgb + (I_r[f] * EMIS_REF_K)[:, None] * EMIS_REF_COLOR[None, :] * ext_e * gate
        glow[f] = rgb
    # 近场云絮：给光带加斑驳质感（按方向固定）
    for f in range(6):
        dg = dirs_gw[f].reshape(3, -1)
        glow[f] *= band_mottle(cam, dg)[:, None]
    # 去掉一部分"盘面正看"的均匀底光，避免整片天空发灰（美术参数，非物理）
    floor = np.percentile(glow[..., 1], 3.0)
    glow = np.clip(glow - args.pedestal * floor, 0.0, None)
    p = np.percentile(glow[..., 1], 99.6)
    glow *= (args.band_level / max(p, 1e-9))
    # 盘面提饱和：只作用在够亮的区域，否则微弱的弥散光会被染成一片紫底
    lum = (0.2126 * glow[..., 0] + 0.7152 * glow[..., 1] + 0.0722 * glow[..., 2])[..., None]
    wgt = np.clip(lum / SAT_REF, 0.0, 1.0)
    glow = np.clip(lum + (glow - lum) * (1.0 + (GLOW_SAT - 1.0) * wgt), 0.0, None)
    glow = glow.reshape(6, G, G, 3)

    tau_img = np.repeat(tau.reshape(6, G, G)[..., None], 3, axis=3).astype(np.float32)

    print("[3/6] 上采样到面分辨率")
    faces = np.empty((6, F, F, 3), np.float32)
    tau_faces = np.empty((6, F, F, 3), np.float32)
    for f in range(6):
        faces[f] = bilinear_resize(glow[f], F, F)
        tau_faces[f] = bilinear_resize(tau_img[f], F, F)

    print(f"[4/6] 采样恒星并点渲染（{args.stars/1e6:.1f}M）")
    pos, mv, rgb = sample_stars(args.stars, cam, rng)
    # 标定：让最亮的一批星落在合理 HDR 区间
    d = pos - cam[None, :]
    dist = np.linalg.norm(d, axis=1)
    m_app = mv + 5.0 * np.log10(np.maximum(dist, 1e-3) * 100.0)
    flux = 10.0 ** (-0.4 * m_app)
    scale = args.star_peak / max(np.percentile(flux, 99.9), 1e-12)
    splat_stars(faces, cam, basis, pos, mv, rgb, scale, tau_faces)
    print(f"      恒星完成  ({time.time() - t0:.1f}s)")

    print("[5/6] 绘制近邻与远景星系")
    mw_dir = _sky_dir_from_galactic(az_deg=args.mw_az, el_deg=args.mw_el)
    sprite = galaxy_sprite(768, pitch_deg=13.0, seed=11)
    paint_galaxy(faces, dirs_w, mw_dir, args.mw_size, 62.0, 34.0, sprite, args.mw_peak)
    ex = [(mw_dir, args.mw_size * 0.5)]
    if args.companion:
        # 近邻星系直接用预览器的同一份目录（M33 / M32 / M110 / NGC 185 / NGC 147 / IC 10 / 狮子 A），
        # 方位、张角、精灵、峰值都按相机位置从目录里的位置现算
        import sky_viewer as SV
        for gx in SV.galaxy_catalog():
            if gx.name == "银河系":
                continue
            d = np.asarray(gx.pos, np.float64) - cam
            dist = float(np.linalg.norm(d))
            ctr = (d / dist).astype(np.float32)
            size_deg = 2.0 * math.degrees(math.atan2(gx.radius, dist))
            paint_galaxy(faces, dirs_w, ctr, size_deg, gx.incl, gx.pa, gx.sprite, gx.peak)
            ex.append((ctr, size_deg * 0.5))
    print("      远景星系层 …")
    paint_distant_cubemap(faces, basis, distant_galaxy_field(excludes=ex))

    faces += args.background
    faces = np.clip(faces, 0, None) * OUTPUT_GAIN

    print("[6/6] 转换 equirect 并写盘")
    eq = cubemap_to_equirect(faces, args.eqw, args.eqh)

    os.makedirs(args.out, exist_ok=True)
    cb_dir = os.path.join(args.out, "cubemap")
    os.makedirs(cb_dir, exist_ok=True)

    for f in range(6):
        write_exr(os.path.join(cb_dir, f"{FACE_NAMES[f]}_{F}.exr"), faces[f])
    write_exr(os.path.join(args.out, f"equirect_{args.eqw}x{args.eqh}.exr"), eq)

    # 线性 HDR 已整体乘 OUTPUT_GAIN（0.25），预览曝光同步放大 1/OUTPUT_GAIN 保持观感
    save_preview(os.path.join(args.out, "preview_equirect.jpg"), eq,
                 args.preview_exposure / OUTPUT_GAIN, 4096)
    save_preview(os.path.join(args.out, "preview_cubemap_pz.jpg"),
                 np.concatenate([faces[i] for i in range(6)], axis=1)[:, :, :],
                 args.preview_exposure / OUTPUT_GAIN, 4096)
    print(f"完成，用时 {time.time() - t0:.1f}s")
    return 0


def _sky_dir_from_galactic(az_deg, el_deg):
    """星系系内：方位角（从 -X 即星系中心方向起，绕 +Z 逆时针）、仰角。"""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    # 相机位于 +X，朝 -X；以 -X 为 0 方位，+Y 为 90°
    d = np.array([-math.cos(el) * math.cos(az),
                  math.cos(el) * math.sin(az),
                  math.sin(el)], np.float64)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--face", type=int, default=3072)
    ap.add_argument("--eqw", type=int, default=10240)
    ap.add_argument("--eqh", type=int, default=5120)
    ap.add_argument("--glow", type=int, default=512)
    ap.add_argument("--steps", type=int, default=110)
    ap.add_argument("--stars", type=int, default=20_000_000)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--cam-r", type=float, default=8.0)
    ap.add_argument("--band-level", type=float, default=0.22)
    ap.add_argument("--star-peak", type=float, default=6.0)
    ap.add_argument("--pedestal", type=float, default=0.55)
    ap.add_argument("--background", type=float, default=0.0004)
    ap.add_argument("--mw-az", type=float, default=48.0)
    ap.add_argument("--mw-el", type=float, default=26.0)
    ap.add_argument("--mw-size", type=float, default=3.6)
    ap.add_argument("--mw-peak", type=float, default=0.85)
    ap.add_argument("--companion", action="store_true", default=True)
    ap.add_argument("--no-companion", dest="companion", action="store_false")
    ap.add_argument("--preview-exposure", type=float, default=1.0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
