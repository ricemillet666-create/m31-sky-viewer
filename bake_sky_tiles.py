"""按天区烘焙放大档贴图（命令行壳，实现搬进了 sky_viewer.bake_tiles）。

真正干活的是 `sky_viewer.bake_tiles()`，GUI 的「一键烘焙」按钮走的也是它，
所以命令行烘出来的块和预览器看到的是同一套。
输出文件名自动带上位姿六轴与档位：tile_uNN_vNN_<64x|128x>_<x/y/z/yaw/pit/rol>_<W>x<H>.png

用法：
    python bake_sky_tiles.py --list                  # 只列哪些天区会被烘
    python bake_sky_tiles.py --tex-per-deg 64        # 全烘 64 纹素/度
    python bake_sky_tiles.py --tex-per-deg 128       # 全烘 128 纹素/度
    python bake_sky_tiles.py --u 5 --v 3 --tex-per-deg 64
    python bake_sky_tiles.py --tex-per-deg 64 --x 3.1423 --y -10.9584 --obs-z 0.5 --yaw 74
"""

import argparse
import os
import sys

import numpy as np

import sky_viewer as V

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DEFAULT = os.path.join(HERE, "tiles")

OBS = np.array([8.0, 0.0, 0.4], np.float32)   # R8.0 / z+0.4
YAW = 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles-u", type=int, default=V.TILE_U)
    ap.add_argument("--tiles-v", type=int, default=V.TILE_V)
    ap.add_argument("--tex-per-deg", type=float, default=64.0)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--x", type=float, default=OBS[0])
    ap.add_argument("--y", type=float, default=OBS[1])
    ap.add_argument("--obs-z", type=float, default=OBS[2])
    ap.add_argument("--yaw", type=float, default=YAW)
    ap.add_argument("--u", type=int, default=-1)
    ap.add_argument("--v", type=int, default=-1)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--faint-per-deg2", type=float, default=V.FAINT_PER_DEG2,
                    help="每平方度预生成的暗星尘数量（0 = 不画）")
    ap.add_argument("--format", choices=("png", "exr"), default="png",
                    help="块输出格式，png = 8 位对数编码（适合直接当 LOD 贴图）")
    ap.add_argument("--min-stars", type=int, default=200)
    ap.add_argument("--min-glow", type=float, default=2.0e-3)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    obs = np.array([args.x, args.y, args.obs_z], np.float32)
    only = (args.u, args.v) if args.u >= 0 and args.v >= 0 else None
    V.build_catalog()
    V.compute_calibration()
    V.GALAXIES.extend(V.galaxy_catalog())
    V.bake_tiles(obs, args.yaw, args.tex_per_deg, tiles_u=args.tiles_u, tiles_v=args.tiles_v,
                 out_dir=args.out, steps=args.steps, gain=args.gain,
                 min_stars=args.min_stars, min_glow=args.min_glow, only=only,
                 faint_per_deg2=args.faint_per_deg2, fmt=args.format, dry=args.list)
    return 0


if __name__ == "__main__":
    sys.exit(main())
