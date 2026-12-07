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

Install `.[corefinder]`. The PyPI distribution is `corefinder3d` and the import name is `corefinder`. Use `ivr bake --corefinder data/*.pickle --threshold -2 --output bundle` or `corefinder_series(paths, threshold=-2)`. The adapter reads the chosen threshold's density and ROI/mask from `CoreCube.data`, and reads `Vx`, `Vy`, `Vz`, `Bx`, `By`, `Bz` from the same subcube. Snapshot time, origin, spacing and periodic dimensions come from the pickle. Use only trusted pickles, since loading one can execute code. Convert density-only `MaskCube` files to the NumPy format with vectors from your simulation before using them here.

### Bake, view and share

- `ivr bake --help` lists the options. CPU works without a GPU. For CUDA, install a CuPy build compatible with your driver and CUDA runtime, and specify `--backend cuda`. `--workers` applies to CPU baking.
- `--density-range MIN MAX` sets the common scalar range in input density units. The default is zero to the maximum masked density across the series. Values at or below the lower endpoint map to the transparent zero code. `--linear-density` disables the default signed-log companding. `--dense` selects a dense atlas.
- Open a hosted viewer with `ivr serve bundle`. Deploy the complete bundle directory for HTTP viewing. `ivr pack bundle --output standalone.html` embeds the same scientific assets and JavaScript. `--max-embed-mib` controls the raw payload budget (default 256 MiB), before base64 expansion. Large bundles work better over HTTP with byte-range requests.
- Drag to orbit, scroll to zoom, and use the timeline or Space for playback. Toggle panels with H, field lines with F, seeds with S, and canvas or component bounds with B/K. The opacity curve and colormaps are editable and saved by the browser. Labels use source simulation time when available. FPS governs video timestamps and playback, independently of the physical interval used for magnetic tracking.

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

安装 `.[corefinder]`。PyPI 包名是 `corefinder3d`，Python 导入名是 `corefinder`。运行 `ivr bake --corefinder data/*.pickle --threshold -2 --output bundle`，或使用 `corefinder_series(paths, threshold=-2)`。适配器通过 `CoreCube.data` 获取所选阈值的密度、ROI、mask，以及同一子块的 `Vx`、`Vy`、`Vz`、`Bx`、`By`、`Bz`。snapshot 时间、起点、格距和周期域尺寸来自 pickle。请只加载可信 pickle，因为反序列化可以执行代码。只有密度的 `MaskCube` 可以从模拟数据补齐矢量场，再按 NumPy 格式输入。

### 烘焙、查看和分享

- `ivr bake --help` 列出参数。默认直接用 CPU。使用 CUDA 时，安装与驱动和运行时匹配的 CuPy 并指定 `--backend cuda`。`--workers` 控制 CPU 的帧处理线程数。
- `--density-range MIN MAX` 按输入密度单位设置全时段范围，默认从零到所有帧 mask 内的峰值。低于或等于下限的密度映射为透明零值。`--linear-density` 关闭默认的 signed-log 压扩，`--dense` 使用稠密图集。
- `ivr serve bundle` 启动查看器。部署时保留整个 bundle 文件夹。`ivr pack bundle --output standalone.html` 将同一份科学数据和 JavaScript 嵌入 HTML。`--max-embed-mib` 控制 Base64 编码前的嵌入体积上限，默认 256 MiB。大体积建议通过支持 HTTP Range 的服务器查看。
- 拖动旋转，滚轮缩放，用时间轴或空格控制播放。H 控制面板显隐，F 控制磁感线，S 控制 seed，B/K 控制画布和子块边界。Opacity 和色图可调并由浏览器保存。时间轴显示模拟时间。视频 FPS 决定视频时间戳和播放速度，磁感线匹配使用实际的模拟时间间隔。
