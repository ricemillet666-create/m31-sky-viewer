# M31 天空预览器 / 烘焙器

站在仙女座星系（M31）盘面内的任意位置、任意高度看向全天：程序化生成 600 万颗恒星 + 盘面辉光/尘埃 + 河外星系层，实时预览，并可导出线性 HDR 天空贴图（全天区 equirect EXR / 六面 cubemap / 64x·128x 天区块）。

纯 Python + numpy + Pillow，渲染在 CPU 上完成，无 GPU 依赖。

> 本仓库代码由 **AI 生成**，只经过实际使用验证（能出图、能烘焙），未做正式的工程级测试与审计。许可见文末「许可」。

## 特性

- **任意机位**：左侧 2D 盘面地图点选 X/Y，高度 z（kpc，±6）用输入框/滑条指定；`yaw` 控制朝向（0° = 正对星系中心）。
- **程序化星空**：薄盘 + 厚盘 + 核球 + 两条主旋臂 + 尘埃带 + HII 区/反射星云发射 + 600 万颗按光谱型配色的恒星（首次运行生成 `catalog_*.npy` 缓存，约 20 秒）。
- **河外星系（带视差）**：银河系、M33、M32、M110、NGC 185、NGC 147、IC 10、狮子 A，外加两层程序化远景星系场。
- **两个视图**：`全景 equirect`（全天，点画面任意处可把望远镜对准那里）与 `望远镜`（1°–60° 小视场）。
- **导出线性 HDR**：equirect EXR（2048×1024 / 4096×2048 / 8192×4096，可同时出 1024/2048/3072 六面 cubemap）、8 位对数编码 PNG 预览。
- **分档天区块 LOD**：把 equirect 按 12×6 切块（每块 30°×30°），64 纹素/度（1920×1920）与 128 纹素/度（3840×3840）。
- **一键烘焙**：一个按钮依次烘全天区 EXR + 64x + 128x，全部落到同一机位目录。
- **统一命名**：所有贴图文件名都带位姿六轴（x/y/z/yaw/pitch/roll）与模式（全天区 / 64x / 128x）。

## 安装

需要 Python 3.9+（Windows 下用带 tkinter 的官方 Python）。

```bash
pip install -r requirements.txt
```

- `numpy`、`pillow` 必需。
- `OpenEXR` 可选：装了会写成 ZIP 压缩 EXR；没装则退回内置的未压缩 EXR 写入器（文件约 3 倍大，仍可正常读取）。

## 快速开始

```bash
python sky_viewer.py              # 打开交互式预览器（GUI）
python sky_viewer.py --selftest   # 方位自检（投影位置 + 光带是否在 v=0.5）
python bake_galaxy_sky.py --selftest
```

Windows 也可以双击 `run_viewer.bat`。

## GUI

- **左侧**：盘面俯视 2D 地图（XY 平面，+Z 朝你眼睛）。点击/拖拽设置 2D 位置，绿圈是当前位置、箭头是朝向；下面是侧视剖面图，绿线标出当前高度 z。
- **右侧页签 1「全景 equirect」**：当前位置看到的天球全景，`u=0.5` 中线正对星系中心。
- **右侧页签 2「望远镜」**：可调视场的小窗，用来细看别的星系。
- **导出**（左下面板）：选分辨率与是否出六面 cubemap，`导出 EXR` / `导出 PNG` 把当前机位存到 `烘焙/<六轴标签>/`。
- **烘焙位置**（右下面板）：
  - 直接填 x / y / z / yaw（kpc、度），回车或失焦生效；
  - 在 2D 地图上**右键**选取烘焙点（朝向自动指向星系中心，橙色菱形+箭头标记）；
  - `取当前位置`：把当前预览机位复制给烘焙位置；
  - `一键烘焙（全天区 + 64x + 128x）`：按当前烘焙位置和所选分辨率，依次写出全天区 EXR、64x 天区块、128x 天区块（已存在则覆盖）。

## 输出与命名

所有产物落在 `烘焙/<六轴标签>/`：

```
烘焙/x+3.142_y-10.958_z+0.500_yaw74_pit0_rol0/
├── 全天区_x+3.142_y-10.958_z+0.500_yaw74_pit0_rol0_8192x4096.exr
├── 六面_x+3.142_y-10.958_z+0.500_yaw74_pit0_rol0_2048/     # 勾选「六面」时
│   └── px_2048.exr  nx_2048.exr  py_2048.exr  ny_2048.exr  pz_2048.exr  nz_2048.exr
├── 64x/
│   └── tile_u05_v02_64x_x+3.142_y-10.958_z+0.500_yaw74_pit0_rol0_1920x1920.png
└── 128x/
    └── tile_u05_v02_128x_x+3.142_y-10.958_z+0.500_yaw74_pit0_rol0_3840x3840.png
```

- **六轴标签** `x+3.142_y-10.958_z+0.500_yaw74_pit0_rol0`：x/y/z 单位 kpc（3 位小数），yaw/pitch/roll 单位度。本程序相机始终水平、+Z 朝上，所以 pitch / roll 恒为 0，仅作为六轴字段保留。
- **天区块**：equirect 均分 12×6 块，`u` 从左到右、`v` 从上到下编号；64x 每块 1920×1920，128x 每块 3840×3840。
- **天区块 PNG 是 8 位对数编码**（单通道），解码：
  `linear = (2^(enc * 14 / 255) - 1) / 128`，其中 `enc` 为 0..255 像素值，`linear` 上限约 128。
- EXR 为 float32 线性 HDR（无 gamma / 无色调映射），可直接作为环境贴图使用。
- 线性输出统一乘了 `OUTPUT_GAIN = 0.25`（压暗到原始的 25%，给游戏/引擎里的后处理留高光余量）。

## 命令行

`sky_viewer.py`（不带参数或 `--gui` 启动 GUI，带其他参数走命令行）：

```bash
# 全景 PNG（色调映射预览）
python sky_viewer.py --png sky.png --x 8 --y 0 --z 0 --yaw 0 --w 2048 --h 1024

# 望远镜 PNG（小视场，按 az/el 指定中心方向）
python sky_viewer.py --zoom --png m33.png --zoom-az 64 --zoom-el 17 --fov 8

# 盘面图 / 侧视图
python sky_viewer.py --map map.png
python sky_viewer.py --edge edge.png

# 全天区 EXR（可同时出六面 cubemap），输出路径自定
python sky_viewer.py --exr out.exr --w 8192 --h 4096 --cube 2048 \
       --x 3.142 --y -10.958 --z 0.5 --yaw 74

# 天区块（64 / 128 纹素/度；--tiles-only u,v 只烘一块）
python sky_viewer.py --tiles-tex 64 --tiles-out tiles --x 3.142 --y -10.958 --z 0.5 --yaw 74
python sky_viewer.py --tiles-tex 128 --tiles-only 5,2 --tiles-force --tiles-format png

# 关闭恒星 / 河外星系；格式 png|exr
--no-stars  --no-galaxies  --tiles-format exr
```

`bake_sky_tiles.py` 是天区块的命令行壳（同样调用 `sky_viewer.bake_tiles()`）：

```bash
python bake_sky_tiles.py --list                   # 只列哪些天区会被烘
python bake_sky_tiles.py --tex-per-deg 64         # 全烘 64 纹素/度
python bake_sky_tiles.py --tex-per-deg 128        # 全烘 128 纹素/度
python bake_sky_tiles.py --u 5 --v 3 --tex-per-deg 64
python bake_sky_tiles.py --tex-per-deg 64 --x 3.1423 --y -10.9584 --obs-z 0.5 --yaw 74
```

`bake_galaxy_sky.py` 同时是程序化星系模型库（密度场、恒星采样、星系精灵、远景星系场）和一个旧版 cubemap 全景烘焙器：

```bash
python bake_galaxy_sky.py --face 3072 --eqw 10240 --eqh 5120 --out .   # 旧版整张 cubemap+equirect 烘焙
```

## 坐标与朝向约定

- **星系坐标系**：右手系，原点在星系中心，盘面 = XY 平面，+Z = 星系北极。
- **相机局部系**：+X 右、+Y 上、+Z 后（看向 −Z）；世界系里 +Z 永远朝上，相机不翻滚。
- **yaw**：`yaw = 0°` 正对星系中心；yaw 增大时视线向 +Y 转（地图上方）。
- **equirect**：2:1，`u = 0.5, v = 0.5` 是相机正前方；u 向右、v 向下递增；左右接缝在正后方，两极在 v = 0 / 1。
  方位角 az 从「指向星系中心」起算、绕 +Z 逆时针，仰角 el 向上为正：`u = 0.5 + az/360`，`v = 0.5 − el/180`。
- **cubemap**：GL / DDS 约定，面序 `px, nx, py, ny, pz, nz`，每面 +u 向右、+v 向上（图像首行在顶部）。方向公式（`sc = 2u−1, tc = 2v−1`）：

```
+X: ( 1, -tc, -sc)    -X: (-1, -tc,  sc)
+Y: ( sc,  1,  tc)    -Y: ( sc, -1, -tc)
+Z: ( sc, -tc,  1)    -Z: (-sc, -tc, -1)
```

## 文件结构

| 文件 | 说明 |
|---|---|
| `sky_viewer.py` | 主程序：交互式预览器（GUI）+ 命令行出图 / 导出 EXR / 天区块烘焙 |
| `bake_galaxy_sky.py` | 程序化星系模型核心（密度场、恒星采样、星系精灵、远景星系场、坐标工具）+ 旧版 cubemap 全景烘焙器 |
| `bake_sky_tiles.py` | 天区块命令行壳（调用 `sky_viewer.bake_tiles`） |
| `run_viewer.bat` | Windows 双击启动预览器 |
| `requirements.txt` | Python 依赖 |
| `LICENSE` | Unlicense（公有领域） |

运行后会在同目录生成：`catalog_pos.npy / catalog_mv.npy / catalog_rgb.npy`（星表缓存）、`烘焙/` 或 `tiles/`（烘焙产物）。这些都在 `.gitignore` 里，不需要提交。

## 说明

- 星系结构是按 M31 形态参数（盘标长 3 kpc、旋臂倾角 13°、核球/尘埃/发射区强度等）**程序化生成**的，不是真实巡天数据；恒星、尘埃带和星系精灵均为合成结果。
- 常用可调参数：
  - `bake_galaxy_sky.py` 顶部：`H_R / H_Z / R_BULGE / ARM_PITCH / DUST_KAPPA / BULGE_GAIN / OUTPUT_GAIN` 等；
  - `sky_viewer.py` 顶部：`OUTPUT_GAIN`、`BAND_LEVEL`、`BACKGROUND`、`SCAT_K`、`GLOW_SAT`、`FAINT_PER_DEG2` 等；
  - 河外星系目录在 `sky_viewer.galaxy_catalog()` 的 `Galaxy(...)` 行（`az, el, dist, radius, incl, pa, peak`）。

## 许可

- **公有领域（Unlicense）**，全文见 [LICENSE](LICENSE)：不署名、不收费、无任何要求，可自由复制、修改、发布、商用，无需保留任何版权声明。
- 代码由 **AI 生成**，只经过实际使用验证（能正常预览与烘焙），未经过正式的工程级测试与安全审计。
- 按「现状」提供，不附带任何明示或暗示的担保，使用风险自负。
