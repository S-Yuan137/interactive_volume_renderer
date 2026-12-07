# Interactive Volume Renderer / 交互式体积渲染器

[English](#english) · [中文](#中文) · [Gallery / 在线展示](https://s-yuan137.github.io/volvis/)

[![MHD clump with magnetic streamlines in the VolVis viewer / VolVis 中的 MHD 团块与磁感线](docs/images/clump-preview.webp)](https://s-yuan137.github.io/volvis/Clump.html)

**Rotate the clump, play its evolution, and edit opacity in your browser.** 旋转团块、播放演化、实时调整不透明度。[Explore Clump in 3D / 打开交互演示](https://s-yuan137.github.io/volvis/Clump.html)

## Highlights / 亮点

| Feature | 特点 |
| --- | --- |
| **Interactive 3D and time playback.** Rotate and zoom freely, scrub through snapshots, and inspect magnetic field lines alongside the density. | **交互式三维与时间演化。** 自由旋转、缩放和拖动时间轴，同步查看密度与磁感线。 |
| **Real-time opacity editing.** Drag the density–opacity curve and change colormaps in the browser. Changes appear immediately without rebaking. | **实时自定义不透明度。** 在浏览器拖动密度–不透明度曲线，实时查看效果，也可随时切换色图，无需重新烘焙。 |
| **Bake once for faster browsing.** Precompute volume atlases, lookup textures and magnetic streamlines. The browser streams the WebM and renders the volume from your chosen viewpoint. Sparse bricks reduce atlas size for sparsely occupied volumes. | **预烘焙减少浏览端开销。** 提前生成体数据图集、查找纹理和磁感线。浏览器流式解码 WebM，并按当前视角渲染。稀疏砖块可缩小低占据率数据的图集。 |
| **Portable and easy to share.** Host the bundle on a static site or pack the viewer and data into one HTML file that opens offline. | **便携易分享。** 可部署到静态网站，也可把查看器和数据打包成一个 HTML 文件，离线打开。 |

## English

Turn a time series of MHD subcubes into a browser viewer with interactive density rendering and magnetic streamlines. Supply native-size NumPy subcubes or CoreFinder `CoreCube` pickles. The pipeline aligns them in a common XYZ canvas, computes field lines, and writes a VP9 WebM scalar atlas, PNG lookup textures, JSON metadata, and a WebGL 2 viewer. The viewer supports playback, timeline scrubbing, camera controls, editable opacity, and density and magnetic colormaps.

The source code is in this repository. The live examples are maintained separately in the [volvis gallery repository](https://github.com/S-Yuan137/volvis).

### Quick start

Requires Python 3.10+ and `ffmpeg` with `libvpx-vp9` on `PATH`. CPU is the default. The CUDA backend uses CuPy for volume processing and still encodes VP9 with FFmpeg on the CPU.

```bash
python -m pip install .
python examples/make_demo.py demo-input
ivr bake --numpy demo-input/series.json --output bundle
ivr serve bundle
```

Open `http://127.0.0.1:8000/` in a browser with WebGL 2 and VP9 playback. The bundle includes Three.js and can be hosted by a static server with HTTP Range support. To make a single HTML file that opens offline, run this in another terminal:

```bash
ivr pack bundle --output standalone.html
```

The repository includes three consecutive real CoreFinder pickles from one evolution track for testing:

```bash
python -m pip install '.[corefinder]'
ivr bake --corefinder examples/corefinder/*.pickle.gz --threshold -2 --output core-bundle
```

For your own data, prepare the subcubes, mask, vector fields and metadata before running `ivr`. The [user guide](docs/guide.md) specifies the input format, Python API, units, periodic domains, multi-target frames and deployment. See [implementation notes](docs/architecture.md) for the renderer and its limits.

## 中文

把 MHD 子块的时间序列生成可在浏览器交互查看的体积渲染和磁感线。输入是原始大小的 NumPy 子块或 CoreFinder `CoreCube` pickle。程序把它们对齐到统一的 XYZ 画布，积分磁感线，生成 VP9 WebM 标量图集、PNG 查找纹理、JSON 元数据和 WebGL 2 查看器。前端支持播放、逐帧拖动、视角控制、自定义不透明度，以及密度和磁场色图。

本仓库维护实现代码。在线示例由独立的 [volvis 展示仓库](https://github.com/S-Yuan137/volvis)维护。

### 快速开始

需要 Python 3.10 或更新版本，以及 `PATH` 上支持 `libvpx-vp9` 的 `ffmpeg`。默认用 CPU。CUDA 后端使用 CuPy 处理体数据，VP9 编码仍由 FFmpeg 在 CPU 上完成。

```bash
python -m pip install .
python examples/make_demo.py demo-input
ivr bake --numpy demo-input/series.json --output bundle
ivr serve bundle
```

在支持 WebGL 2 和 VP9 的浏览器打开 `http://127.0.0.1:8000/`。产物已包含 Three.js，可部署到支持 HTTP Range 的静态服务器。如需双击即可离线打开的单文件，在另一终端运行：

```bash
ivr pack bundle --output standalone.html
```

仓库附带同一条演化轨迹的三个连续真实 CoreFinder pickle，可直接测试：

```bash
python -m pip install '.[corefinder]'
ivr bake --corefinder examples/corefinder/*.pickle.gz --threshold -2 --output core-bundle
```

使用自己的数据时，请先准备好子块、mask、矢量场及元数据。NumPy 格式、Python API、单位、周期域、多目标帧和部署方式见[使用指南](docs/guide.md)。渲染实现及限制见[架构说明](docs/architecture.md)。

## License / 许可证

Apache-2.0. Bundled Three.js is MIT licensed. / 项目代码使用 Apache-2.0，随附的 Three.js 使用 MIT 许可证。[LICENSE](LICENSE) · [NOTICE](NOTICE)
