# User guide / 使用指南

## English

### Input contract

One record describes one rectangular subcube at a snapshot. Supply eight **XYZ-order** arrays of the same shape within that record. Shapes may vary across records.

| Key | Meaning |
|---|---|
| `rho` | Nonnegative gas density |
| `vx`, `vy`, `vz` | Cartesian velocity components |
| `Bx`, `By`, `Bz` | Cartesian magnetic components |
| `mask` | Boolean or 0/1 object membership |

Each record also needs an integer snapshot ID, simulation time in Myr and an integer XYZ `origin`. `origin` indexes the center of the first voxel. The AABB covers indices `[origin, origin + shape)`. `spacing_pc` is the common isotropic voxel size in parsecs. Optional `periodic_shape` sets the full domain in XYZ voxels. Omit it for already unwrapped or nonperiodic coordinates. With periodic unwrapping enabled, consecutive frames should move less than half a period, and simultaneous components should have an unambiguous compact placement. Supply unwrapped positions yourself if these assumptions do not hold.

Repeated snapshot IDs group components into one frame and must share a time. Distinct snapshot times must increase with the snapshot ID. Masks limit displayed density and seed candidates. The vector fields cover the entire input AABB, including cells outside the mask. Overlapping components must agree on density where both masks are true, and on vectors throughout their overlapping boxes. Missing space is transparent in the volume and blocks magnetic integration. The pipeline places subcubes internally, so input arrays need no global zero padding.

The default velocity convention is km/s and uses `velocity_to_pc_per_myr = 1.0227121650537077` for advection. Use `1.0` for velocities already in pc/Myr. Set the number of pc/Myr per input velocity unit for other units. Density and B are displayed in their input units. `density_units` and `magnetic_units` change only the labels.

### NumPy files and Python arrays

Save each record with `np.savez` or `np.savez_compressed` using the eight keys above. Write a UTF-8 manifest next to the input files. Relative paths are interpreted from the manifest's directory. For example:

```json
{
  "schema_version": 1,
  "spacing_pc": 0.005,
  "periodic_shape": [960, 960, 960],
  "velocity_to_pc_per_myr": 1.0227121650537077,
  "density_units": "code units",
  "magnetic_units": "µG",
  "frames": [
    {"path": "a.npz", "snapshot": 40, "time_myr": 8.0, "origin": [949, 420, 100]},
    {"path": "b.npz", "snapshot": 41, "time_myr": 8.02, "origin": [1, 421, 100]},
    {"path": "c.npz", "snapshot": 41, "time_myr": 8.02, "origin": [18, 437, 111]}
  ]
}
```

The example assumes that the B arrays are already in µG. NumPy files are read with `allow_pickle=False`. Run `ivr bake --numpy series.json --output bundle`. In Python, the same input can come from arrays already in memory:

```python
from interactive_volume_renderer import Series, Subcube, bake, pack

# arrays is a dict with rho, vx, vy, vz, Bx, By, Bz and mask NumPy arrays.
first = Subcube(snapshot=40, time_myr=8.0, origin=(949, 420, 100), **arrays)
series = Series([first], spacing_pc=0.005, periodic_shape=(960, 960, 960))
bake(series, "bundle", backend="cpu")
pack("bundle", "standalone.html")
```

Add more `Subcube` records for a time series. A `Series` can also contain repeatable zero-argument loader functions that return `Subcube`s. Loaders may be called several times and must return the same data and metadata each time.

### CoreFinder pickles

Both plain `.pickle` and gzip-compressed `.pickle.gz` files are supported. The [bundled samples](../examples/corefinder/README.md) use gzip.

CoreFinder is installed as a required dependency with IVR. Its PyPI distribution is named `corefinder3d`, while the Python import is `corefinder`. Use `python -m pip install .` to install IVR and its dependencies, then run `ivr bake --corefinder data/*.pickle --threshold -2 --output bundle` or `corefinder_series(paths, threshold=-2)`. The adapter reads the chosen threshold's density and ROI/mask from `CoreCube.data`, and reads `Vx`, `Vy`, `Vz`, `Bx`, `By`, `Bz` through the same public API. Snapshot time, origin, spacing and periodic dimensions come from the pickle. Use only trusted pickles, since loading one can execute code. Convert density-only `MaskCube` files to the NumPy format with vectors from your simulation before using them here.

### Browser FITS viewer

Run `ivr fits-viewer` once after installing IVR. The default output is `fits-viewer.html`. To keep an older build, choose a fresh filename with `--output dist/fits-viewer.html`. Open the generated file in a desktop browser supporting WebGL 2, Web Workers and OffscreenCanvas. The HTML under `web/fits/` is a build template.

To reproduce the [VolVis PPV page](https://s-yuan137.github.io/volvis/PPV.html), embed the supplied observation and its display preset. The example is baked when a visitor chooses **View example**. Local FITS files can be opened from the same page.

```bash
ivr fits-viewer --example-fits examples/NGC2264_L_acorns_idx_32463_maksed_cube.fits --example-settings examples/NGC2264_L_acorns_idx_32463_viewer_settings.json --output dist/PPV.html
```

1. Optionally enter the measured instrument FWHM in km/s **before** choosing a file. Leave it blank if unknown. Select or drop an uncompressed FITS image. Only the selected file is read. Cancel stops the worker. The browser cannot scan arbitrary local paths.
2. The reader selects the first supported image HDU. It accepts three dimensions plus an optional length-one STOKES axis and one separable linear VELO, VRAD, VOPT or FREQ axis. FREQ requires RESTFRQ or RESTFREQ in Hz and uses radio velocity. Use the Python reader for explicit HDU selection or other supported Doppler conventions.
3. The browser starts paused at the finest allowed resolution. Scrub or press Space to loop. Click −/+ to adjust the dwell interval. The same V extent is used throughout. FITS box height equals the geometric mean of the two displayed sky-plane lengths. This changes display geometry only. The velocity grid, km/s labels and sky-plane aspect are preserved.
4. Save PNG captures the 3D canvas without the HTML controls or text overlays. Export offline HTML includes the display atlases, selected header metadata, opacity, viewpoint and resolution nodes. It reopens paused on the selected node. The atlases are quantized to 8 bits using one intensity range. Keep the original FITS for analysis. Sharing an exported HTML shares the displayed observation.

Browser baking limits the input to 16,777,216 voxels, the atlas edge to the lesser of 8192 and the GPU texture limit, and the ray marcher to 1024 steps. The node count is capped at 24 and reduced on larger inputs to bound memory. The sample has 24 nodes from 57 to 3 bins. For larger data, select a smaller region or use the Python pipeline, which shares the renderer limits.

### PPV cubes

Observed PPV supports FITS and NPZ. FITS data uses its WCS spectral axis and is normalized into **XYZ array order**, with velocity on Z. The reader supports separable, linear velocity or frequency axes, converts frequency through the selected Doppler convention, and flips descending axes so velocity increases along Z. NPZ data contains `intensity[X,Y,V]`, `v_start_kms` and positive `bin_width_kms` scalars. Bin zero is centered at `v_start_kms`. `systemic_velocity_kms` is an optional display reference. `scalar_units` labels the intensity color bar, and `bin_quantity` accepts `per_bin` or `integrated`.

For FITS data, IVR reads the spectral line, brightness unit, rest frequency, beam, spectral frame and channel spacing from the header when present. Channel spacing is a sampling interval, not an instrumental spectral FWHM. The bundled `NGC2264_L_acorns_idx_32463_maksed_cube.fits` header has no instrumental FWHM, so IVR uses its channel spacing as a clearly labeled minimum bin-width assumption. Supply the measured instrument FWHM with `--native-resolution-kms` when known. Observed data does not use MHD emitter or thermal-motion settings. Coarser nodes apply Gaussian convolution as needed, then rebin over the full spectral window while preserving invalid-pixel masks. Each resolution is stored as an atlas PNG for direct scrubbing.

```bash
python examples/read_fits.py
ivr bake-ppv --fits examples/NGC2264_L_acorns_idx_32463_maksed_cube.fits --output observed-ppv
```

The PPV timeline marks each resolution node. Playback loops through nodes using the selected dwell interval, and pause holds the current node. The plus/minus controls change dwell time in 0.5-second steps with a 0.5-second minimum. Use `--systemic-velocity-kms VALUE` to set the v-center reference.

```bash
ivr bake-ppv --ppv-npz observed.npz --output ppv-bundle
```

For a single MHD snapshot, supply `rho` and `vz` arrays in XYZ order and an optional boolean or 0/1 `mask` in an NPZ. MHD has no intrinsic velocity-bin width. Choose the output `--bin-width-kms` and `--bins` for the PPV conversion. The converter integrates `rho` along Z and linearly deposits each cell between neighboring velocity bins. Unless overridden, the viewer uses the density-weighted mean LOS velocity as its v-center reference. `--systemic-velocity-kms` sets another reference when needed.

```bash
ivr bake-ppv --mhd-npz snapshot.npz --v-min-kms -0.15 --bin-width-kms 0.02 --bins 46 --output ppv-bundle
ivr bake-ppv --corefinder snapshot.pickle.gz --v-min-kms -0.15 --bin-width-kms 0.02 --bins 46 --output ppv-bundle
```

`--velocity-scale-to-kms` converts an MHD NPZ velocity field, while `--velocity-to-pc-per-myr` uses the CoreFinder adapter's velocity convention. `--los-spacing` multiplies the density integral by the cell length along Z. MHD PPV uses the 0.02 km/s grid and interactive thermal broadening. The temperature slider runs from 0 to 20 K in 1 K steps, and its numeric input accepts higher temperatures. Thermal width is computed from \(\sigma_v=\sqrt{k_B T/m}\). The default emitter presets are 12CO and HI, with custom molecular mass entered in amu. These controls apply to MHD-derived PPV. Observed FITS cubes use header metadata and optional instrument resolution. The v-axis is labeled relative to the systemic-velocity reference. For MHD conversions the default reference is density-weighted mean LOS velocity. Linear intensity is the default. Signed-log companding is available with `--log-intensity` for display, but should not be used for quantitative thermal convolution.

In Python, `load_ppv_npz(path)` and `load_ppv_fits(path)` read observed cubes, `mhd_to_ppv(rho, vz, ...)` converts one MHD array cube, and `bake_ppv(cube, output)` writes a viewer bundle. The third array axis is always the velocity axis.

### Bake, view and share

### Repository layout and cleanup

The source tree is intentionally split by role without moving files into separate installable packages. Backend and data processing live in `src/interactive_volume_renderer/inputs.py`, `ppv.py`, `_geometry.py`, `_coverage.py`, `_lines.py`, `_bake.py`, `_cache.py`, `pipeline.py`, and `cli.py`. Serving and standalone packaging are middleware in `_serve.py` and `_pack.py`. The static browser frontend is under `web/`. Regression tests are under `tests/`, and user-facing examples and documentation are under `examples/` and `docs/`.

There are no source directories that should be removed for a simpler installation. Local directories such as `.ivr-cache/`, `.pytest_cache/`, `__pycache__/`, `src/interactive_volume_renderer.egg-info/`, `test-cache-*`, `test-cf-public-api/`, `test-corefinder-bundle/`, `test-mhd-*`, and `test-ppv-*` are generated validation artifacts and can be deleted after testing. They are ignored by Git. Keep `examples/corefinder/`, `docs/images/`, and `src/interactive_volume_renderer/web/vendor/`, since they are published fixtures or runtime assets. Reinstall the editable package after deleting `egg-info` with `python -m pip install -e .`.

- `ivr bake --help` lists the options. CPU works without a GPU. For CUDA, install a CuPy build compatible with your driver and CUDA runtime, and specify `--backend cuda`. `--workers` applies to CPU baking.
- `--density-range MIN MAX` sets the common scalar range in input density units. The default is zero to the maximum masked density across the series. Values at or below the lower endpoint map to the transparent zero code. `--linear-density` disables the default signed-log companding. `--dense` selects a dense atlas.
- Open a local bundle with `ivr serve bundle`. The bundle contains scientific data and metadata, while the installed viewer and Three.js stay in the package. A gallery can host its own viewer and point it at `?bundle=URL`, where the URL names the bundle directory. `ivr pack bundle --output standalone.html` embeds the package viewer and scientific assets together. `--max-embed-mib` controls the raw payload budget (default 256 MiB), before base64 expansion. Large bundles work better over HTTP with byte-range requests.
- Baking reuses intermediate results in `.ivr-cache` by default. Use `--cache-dir PATH` to choose another location or `--force-recompute` to recompute cached intermediates.
- Drag to orbit, scroll to zoom, and use the timeline or Space for playback. Toggle panels with H, field lines with F, seeds with S, and canvas or component bounds with B/K. The opacity curve and colormaps are editable and saved by the browser. Labels use source simulation time when available. FPS governs video timestamps and playback, independently of the physical interval used for magnetic tracking.
- PPV bundles use the timeline slider to choose spectral bin width. The velocity-axis ticks show the selected bins and thermal width. Opacity editing remains available for PPV intensity.

## 中文

### 输入约定

每条记录表示一个 snapshot 中的一个矩形子块。每条记录内的八个数组都使用 **XYZ 轴顺序**，且形状相同。不同子块的形状可以不同。

| 键 | 含义 |
|---|---|
| `rho` | 非负气体密度 |
| `vx`、`vy`、`vz` | 笛卡尔速度分量 |
| `Bx`、`By`、`Bz` | 笛卡尔磁场分量 |
| `mask` | 表示目标区域的布尔或 0/1 mask |

每条记录还需提供整数 snapshot 编号、单位为 Myr 的模拟时间，以及整数 XYZ `origin`。`origin` 指向第一个体素中心的格点编号，AABB 的下标范围为 `[origin, origin + shape)`。`spacing_pc` 是公用的各向同性格距，单位 pc。可选的 `periodic_shape` 声明整个周期域的 XYZ 尺寸。坐标已经展开或模拟域非周期时，省略该字段。启用周期展开时，相邻帧位移应小于半个周期，同一帧多个子块应有明确的紧凑摆放方式。若不满足这些条件，建议直接提供已经展开的坐标。

重复的 snapshot 编号表示同一帧中的多个目标，时间必须相同。不同 snapshot 的时间应随编号递增。Mask 决定可见密度以及 seed 候选范围，矢量场须覆盖整个输入 AABB，包括 mask 外的格点。子块重叠时，共同 mask 内的密度必须一致，重叠盒子内的矢量也必须一致。缺数据处在体渲染中透明，同时阻止流线积分跨越该区域。程序负责全局摆放，输入无需零填充。

速度默认单位为 km/s，平流换算使用 `velocity_to_pc_per_myr = 1.0227121650537077`。若速度已使用 pc/Myr，设置为 `1.0`。其他单位请设置每单位输入速度对应的 pc/Myr 数值。密度和磁场保留输入数值，`density_units` 和 `magnetic_units` 只修改色标标签。

### NumPy 文件和 Python 数组

用 `np.savez` 或 `np.savez_compressed` 将每个子块按上述八个键存为 NPZ，再写一份 UTF-8 JSON 清单。相对路径以清单所在目录为基准。清单示例见上面的 **NumPy files and Python arrays** 部分，示例的 µG 标签假定磁场数组已经是 µG。数组通过 `allow_pickle=False` 读取。

运行 `ivr bake --numpy series.json --output bundle`，或在 Python 中把内存数组传入 `Subcube`，将多条记录组成 `Series` 后调用 `bake`。`Series` 也接受返回 `Subcube` 的无参数加载函数，可按需从磁盘读入。程序可能多次调用同一个加载函数，因此它必须返回一致的数据和元数据。

### CoreFinder pickle

支持原始 `.pickle` 和 gzip 压缩的 `.pickle.gz`。[随附样本](../examples/corefinder/README.md)使用 gzip。

CoreFinder 随 IVR 一并作为必需依赖安装。PyPI 包名为 `corefinder3d`，Python 导入名为 `corefinder`。运行 `python -m pip install .` 安装 IVR 和依赖后，可用 `ivr bake --corefinder data/*.pickle --threshold -2 --output bundle` 或 `corefinder_series(paths, threshold=-2)`。适配器通过 `CoreCube.data` 公开接口读取所选阈值的密度、ROI、mask，以及同一子块的 `Vx`、`Vy`、`Vz`、`Bx`、`By`、`Bz`。snapshot 时间、起点、格距和周期域尺寸来自 pickle。请只加载可信 pickle，因为反序列化可以执行代码。只有密度的 `MaskCube` 可以从模拟数据补齐矢量场，再按 NumPy 格式输入。

### 浏览器 FITS 查看器

安装 IVR 后执行一次 `ivr fits-viewer`，默认输出 `fits-viewer.html`。已有同名文件时可指定新路径，例如 `--output dist/fits-viewer.html`。用支持 WebGL 2、Web Worker 和 OffscreenCanvas 的桌面浏览器打开生成文件。`web/fits/` 内的 HTML 是构建模板。

下面的命令可重建 [VolVis PPV 页面](https://s-yuan137.github.io/volvis/PPV.html)，把观测样例和显示预设嵌入 HTML。用户点 **查看示例** 时在本机烘焙，也可直接打开自己的 FITS。

```bash
ivr fits-viewer --example-fits examples/NGC2264_L_acorns_idx_32463_maksed_cube.fits --example-settings examples/NGC2264_L_acorns_idx_32463_viewer_settings.json --output dist/PPV.html
```

1. 已知仪器谱线 FWHM 时，在选择文件前填入 km/s 数值。未知时留空。选择或拖入未压缩的 FITS 文件，浏览器只读取你选中的文件，不能直接遍历本机路径。点取消可终止后台任务。
2. 默认读取首个支持的图像 HDU。支持三维数据以及额外带单一 STOKES 的四维数据。光谱轴需为可分离的线性 VELO、VRAD、VOPT 或 FREQ。频率轴需要 RESTFRQ 或 RESTFREQ（Hz），采用射电速度约定。指定 HDU 或其他受支持的多普勒约定请用 Python 入口。
3. 初始停在允许的最高分辨率。拖动选择节点，空格循环播放或暂停，−/+ 调整停留时间。FITS 的 V 轴显示高度取天球平面两边显示长度的几何平均值，切换节点时高度不变。此设置只影响显示，保留原始速度网格、km/s 标定和天球平面的宽高比。
4. 保存 PNG 会截取三维画布，不含 HTML 控件与文字浮层。导出离线 HTML 会带上显示图集、部分表头元数据、当前不透明度、视角与全部分辨率节点，重开时停在所选节点。图集用统一的强度范围量化至 8 位。定量分析请保留原始 FITS，分享导出 HTML 时请注意其中包含观测内容。

浏览器入口限制为 16,777,216 个体素，图集边长上限取 8192 与 GPU 纹理上限中的较小值，光线步进上限为 1024。最多生成 24 档，大数据会进一步减少节点以控制内存。随附样例从 57 到 3 个 bin 共 24 档。更大数据可先裁出感兴趣区域或用 Python 管线处理，两者受相同的渲染器限制。

### PPV 数据立方体

观测 PPV 可使用 FITS 或 NPZ。FITS 根据 WCS 光谱轴转换为 **XYZ 数组顺序**，Z 轴是速度。当前读取器支持可分离的线性速度/频率光谱轴，并可将降序速度轴翻转为递增。NPZ 包含 `intensity[X,Y,V]`、`v_start_kms` 与正值 `bin_width_kms` 标量。第 0 个 bin 中心对应 `v_start_kms`。`systemic_velocity_kms` 是可选的显示参考，`scalar_units` 标记强度色标，`bin_quantity` 可为 `per_bin` 或 `integrated`。

FITS 的谱线、亮度单位、静止频率、beam、光谱参考系和通道间距会从头文件读取。通道间距是采样间隔，不代表仪器光谱 FWHM。随附的 `NGC2264_L_acorns_idx_32463_maksed_cube.fits` 没有仪器 FWHM 信息，因此 IVR 会明确将通道间距作为最低 bin width 假设。已知仪器响应时用 `--native-resolution-kms` 提供实测 FWHM。观测数据不会套用 MHD 的 emitter 或 thermal-motion 模型。调粗分辨率时按需高斯卷积后，在全谱范围内重分箱，并保留无效像素 mask。每个分辨率存为独立的 atlas PNG，拖动时直接显示对应节点。

```bash
python examples/read_fits.py
ivr bake-ppv --fits examples/NGC2264_L_acorns_idx_32463_maksed_cube.fits --output observed-ppv
```

PPV 时间轴显示每个分辨率节点。播放按设定停留时间逐档循环，暂停时停在当前节点。加减按钮每次调整 0.5 秒，最短停留时间为 0.5 秒。用 `--systemic-velocity-kms VALUE` 设置 v-center 参考速度。

```bash
ivr bake-ppv --ppv-npz observed.npz --output ppv-bundle
```

单帧 MHD NPZ 使用 XYZ 顺序的 `rho` 和 `vz`，可选布尔或 0/1 `mask`。MHD 没有固有速度 bin 宽度，由转换参数指定输出 `--bin-width-kms` 和 `--bins`。转换器沿 Z 积分密度，并把格点线性分配到相邻速度 bins。若未指定系统速度参考，查看器使用密度加权的视线平均速度作为 v-center。

```bash
ivr bake-ppv --mhd-npz snapshot.npz --v-min-kms -0.15 --bin-width-kms 0.02 --bins 46 --output ppv-bundle
ivr bake-ppv --corefinder snapshot.pickle.gz --v-min-kms -0.15 --bin-width-kms 0.02 --bins 46 --output ppv-bundle
```

`--velocity-scale-to-kms` 用于 MHD NPZ，`--velocity-to-pc-per-myr` 使用 CoreFinder 速度约定。`--los-spacing` 是 Z 方向格距，会乘到密度积分上。MHD PPV 使用 0.02 km/s 网格与交互热展宽。温度滑块范围为 0 至 20 K，步长 1 K，数字输入可填写更高温度。热宽使用 \(\sigma_v=\sqrt{k_B T/m}\)。默认发射体为 12CO 和 HI，也可输入 amu 单位的自定义分子质量。这些控制仅对 MHD 转换 PPV 显示，观测 FITS 使用读到的头信息和可选仪器分辨率。v 轴相对 systemic velocity 标记，MHD 转换默认使用密度加权的视线平均速度作为参考。PPV 默认线性强度，`--log-intensity` 仅供显示，不适合定量热卷积。

Python API 提供 `load_ppv_npz(path)`、`load_ppv_fits(path)`、`mhd_to_ppv(rho, vz, ...)` 和 `bake_ppv(cube, output)`。数组第三轴固定为速度轴。

### 烘焙、查看和分享

- `ivr bake --help` 列出参数。默认直接用 CPU。使用 CUDA 时，安装与驱动和运行时匹配的 CuPy 并指定 `--backend cuda`。`--workers` 控制 CPU 的帧处理线程数。
- `--density-range MIN MAX` 按输入密度单位设置全时段范围，默认从零到所有帧 mask 内的峰值。低于或等于下限的密度映射为透明零值。`--linear-density` 关闭默认的 signed-log 压扩，`--dense` 使用稠密图集。
- `ivr serve bundle` 在本地组合数据 bundle 与已安装查看器。Bundle 只包含科学数据和元数据，查看器及 Three.js 保留在安装包内。Gallery 可以独立部署查看器，并通过 `?bundle=URL` 指向 bundle 目录。`ivr pack bundle --output standalone.html` 将安装包查看器和科学数据一起嵌入 HTML。`--max-embed-mib` 控制 Base64 编码前的嵌入体积上限，默认 256 MiB。大体积建议通过支持 HTTP Range 的服务器查看。
- 烘焙默认把可复用的中间结果缓存到 `.ivr-cache`。可用 `--cache-dir PATH` 指定位置，或用 `--force-recompute` 强制重新计算。
- 拖动旋转，滚轮缩放，用时间轴或空格控制播放。H 控制面板显隐，F 控制磁感线，S 控制 seed，B/K 控制画布和子块边界。Opacity 和色图可调并由浏览器保存。时间轴显示模拟时间。视频 FPS 决定视频时间戳和播放速度，磁感线匹配使用实际的模拟时间间隔。
- PPV bundle 使用时间轴滑块选择速度通道分箱宽度。速度轴刻度显示分箱和热展宽范围。PPV 强度仍可通过 opacity curve 定制。
