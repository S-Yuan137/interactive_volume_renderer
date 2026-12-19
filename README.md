# Interactive Volume Renderer / 交互式体积渲染器

[English](#english) · [中文](#中文) · [Gallery / 在线展示](https://s-yuan137.github.io/volvis/)

[![VolVis: Explore in 3D / VolVis 三维可视化宣传视频预览](docs/images/volvis-video-preview.webp)](https://s-yuan137.github.io/volvis/assets/VolVis_Explore_in_3D.mp4)

[Watch the 20-second video / 播放 20 秒宣传视频](https://s-yuan137.github.io/volvis/assets/VolVis_Explore_in_3D.mp4) · [MP4 source / 视频文件](docs/videos/VolVis_Explore_in_3D.mp4) · [Explore Clump in 3D / 打开交互演示](https://s-yuan137.github.io/volvis/Clump.html)

## Highlights / 亮点

| Feature | 特点 |
| --- | --- |
| **Interactive 3D and time playback.** Rotate and zoom freely, scrub through snapshots, and inspect magnetic field lines alongside the density. | **交互式三维与时间演化。** 自由旋转、缩放和拖动时间轴，同步查看密度与磁感线。 |
| **PPV cube rendering.** View observed FITS/NPZ or MHD-derived cubes, scrub through convolved spectral-resolution nodes, and apply interactive thermal broadening to MHD data. | **PPV 数据立方体。** 查看观测 FITS/NPZ 或 MHD 转换数据，浏览卷积后的光谱分辨率节点，并对 MHD 数据调节热展宽。 |
| **English and Chinese UI.** Switch languages in the viewer, with the preference shared with the VolVis gallery. | **中英文界面。** 查看器可切换语言，并与 VolVis gallery 共用语言偏好。 |
| **Real-time opacity editing.** Drag the density–opacity curve and change colormaps in the browser. Changes appear immediately without rebaking. | **实时自定义不透明度。** 在浏览器拖动密度–不透明度曲线，实时查看效果，也可随时切换色图，无需重新烘焙。 |
| **Bake once for faster browsing.** Precompute volume atlases, lookup textures and magnetic streamlines. The browser streams the WebM and renders the volume from your chosen viewpoint. Sparse bricks reduce atlas size for sparsely occupied volumes. | **预烘焙减少浏览端开销。** 提前生成体数据图集、查找纹理和磁感线。浏览器流式解码 WebM，并按当前视角渲染。稀疏砖块可缩小低占据率数据的图集。 |
| **Portable and easy to share.** Host the bundle on a static site or pack the viewer and data into one HTML file that opens offline. | **便携易分享。** 可部署到静态网站，也可把查看器和数据打包成一个 HTML 文件，离线打开。 |

## English

### Open a local FITS cube

[Try the NGC 2264 example or open your own FITS in VolVis](https://s-yuan137.github.io/volvis/PPV.html).

Double-click **`fits-viewer.html`** in a recent desktop browser. Drop in `examples/NGC2264_L_acorns_idx_32463_maksed_cube.fits` or choose your own observation. A background worker prepares the resolution nodes locally. Inspect the 3D volume, save a PNG or export the interactive observation as one offline HTML file. The observer needs no Python installation or server.

Thank you to Mr. Zhuangzi for providing the example FITS cube `NGC2264_L_acorns_idx_32463_maksed_cube.fits`.

To build the reusable viewer from a checkout, run the following once. You can distribute the resulting file directly or serve it on a static site. See [FITS support and limits](docs/guide.md#browser-fits-viewer).

```bash
python -m pip install -e .
python -m interactive_volume_renderer fits-viewer
```

### MHD and PPV bundles

Turn a time series of MHD subcubes into a data bundle for the interactive browser viewer. Supply native-size NumPy subcubes or CoreFinder `CoreCube` pickles. The pipeline aligns them in a common XYZ canvas, computes field lines, and writes a VP9 WebM scalar atlas, PNG lookup textures, JSON metadata, and a streamline sidecar. The installed static viewer supports playback, timeline scrubbing, camera controls, editable opacity, and density and magnetic colormaps. Point a gallery-hosted viewer at a bundle with `?bundle=URL`.

The source code is in this repository. The live examples are maintained separately in the [volvis gallery repository](https://github.com/S-Yuan137/volvis).

Single-snapshot PPV bundles can be created from observed FITS/NPZ cubes or from MHD `rho` and `vz` arrays. Observed cubes keep their FITS velocity sampling and only degrade spectral resolution by convolution and rebinning. MHD input has no built-in velocity-bin width, so the conversion command chooses it explicitly. See the [PPV input contract](docs/guide.md#ppv-cubes) for velocity-axis metadata and commands.

### Quick start

Requires Python 3.10+ and `ffmpeg` with `libvpx-vp9` on `PATH`. CPU is the default. The CUDA backend uses CuPy for volume processing and still encodes VP9 with FFmpeg on the CPU.

```bash
python -m pip install .
python examples/make_demo.py demo-input
ivr bake --numpy demo-input/series.json --output bundle
ivr serve bundle
```

Open `http://127.0.0.1:8000/` in a browser with WebGL 2 and VP9 playback. The bundle contains data only. The installed viewer and Three.js are served separately, and a gallery-hosted viewer can load a bundle through `?bundle=URL`. To make a single HTML file that opens offline, run this in another terminal:

```bash
ivr pack bundle --output standalone.html
```

The repository includes three consecutive real CoreFinder pickles from one evolution track for testing:

```bash
python -m pip install .
ivr bake --corefinder examples/corefinder/*.pickle.gz --threshold -2 --output core-bundle
```

For your own data, prepare the subcubes, mask, vector fields and metadata before running `ivr`. The [user guide](docs/guide.md) specifies the input format, Python API, units, periodic domains, multi-target frames and deployment. See [implementation notes](docs/architecture.md) for the renderer and its limits.

## 中文

### 直接打开本地 FITS

[在 VolVis 查看 NGC 2264 观测示例或打开自己的 FITS](https://s-yuan137.github.io/volvis/PPV.html)。

双击 **`fits-viewer.html`**，拖入 `examples/NGC2264_L_acorns_idx_32463_maksed_cube.fits` 或自己的观测文件。浏览器在本机后台烘焙分辨率节点，完成后可旋转体数据、编辑不透明度，保存 PNG 或导出含全部节点的离线交互 HTML。观测者无需安装 Python 或启动服务。

感谢 Mr. Zhuangzi 提供 FITS 示例数据立方体 `NGC2264_L_acorns_idx_32463_maksed_cube.fits`。

从源码构建时，在仓库根目录执行一次以下命令。生成的文件可以单独分发，也可以放在静态网站上。详见[支持范围和限制](docs/guide.md#浏览器-fits-查看器)。

```bash
python -m pip install -e .
python -m interactive_volume_renderer fits-viewer
```

### MHD 和 PPV 数据包

把 MHD 子块时间序列生成供交互式浏览器查看器加载的数据 bundle。输入是原始大小的 NumPy 子块或 CoreFinder `CoreCube` pickle。程序把数据对齐到统一 XYZ 画布，积分磁感线，生成 VP9 WebM 标量图集、PNG 查找纹理、JSON 元数据和流线侧车。已安装的静态查看器支持播放、逐帧拖动、视角控制、自定义不透明度，以及密度和磁场色图。Gallery 中的查看器可用 `?bundle=URL` 指向 bundle。

单帧 PPV 也可从观测强度 cube 或 MHD 的 `rho`、`vz` 转换生成，支持速度分箱与交互热展宽。详见[PPV 输入约定](docs/guide.md#ppv-数据立方体)。

本仓库维护实现代码。在线示例由独立的 [volvis 展示仓库](https://github.com/S-Yuan137/volvis)维护。

### 快速开始

需要 Python 3.10 或更新版本，以及 `PATH` 上支持 `libvpx-vp9` 的 `ffmpeg`。默认用 CPU。CUDA 后端使用 CuPy 处理体数据，VP9 编码仍由 FFmpeg 在 CPU 上完成。

```bash
python -m pip install .
python examples/make_demo.py demo-input
ivr bake --numpy demo-input/series.json --output bundle
ivr serve bundle
```

在支持 WebGL 2 和 VP9 的浏览器打开 `http://127.0.0.1:8000/`。Bundle 只包含数据，查看器和 Three.js 由安装包单独提供。Gallery 中的查看器可用 `?bundle=URL` 加载 bundle。如需双击即可离线打开的单文件，在另一终端运行：

```bash
ivr pack bundle --output standalone.html
```

仓库附带同一条演化轨迹的三个连续真实 CoreFinder pickle，可直接测试：

```bash
python -m pip install .
ivr bake --corefinder examples/corefinder/*.pickle.gz --threshold -2 --output core-bundle
```

使用自己的数据时，请先准备好子块、mask、矢量场及元数据。NumPy 格式、Python API、单位、周期域、多目标帧和部署方式见[使用指南](docs/guide.md)。渲染实现及限制见[架构说明](docs/architecture.md)。

## License / 许可证

Apache-2.0. Bundled Three.js is MIT licensed. / 项目代码使用 Apache-2.0，随附的 Three.js 使用 MIT 许可证。[LICENSE](LICENSE) · [NOTICE](NOTICE)
