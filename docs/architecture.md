# Architecture / 架构

## English

`ivr fits-viewer` packages the shared renderer, its lookup textures, vendored modules and `web/fits/` into one distributable HTML. The browser passes the selected File to a worker. `reader.js` decodes FITS, `spectral.js` computes masked convolution and weighted bin overlaps, and `worker.js` packs schema 7 PNG atlases. A single guard cell disables empty-space skipping for these dense atlases. The launcher previews object URLs in the regular viewer and only converts the atlases to data URLs for HTML export. The intensity scale comes from finite native samples and stays fixed across nodes. Python determines its scale from all generated frames, so the two scales can differ with masks or an explicit instrument response.

The browser viewer is a static frontend in `src/interactive_volume_renderer/web`. It reads a `volume_config.json` manifest and the assets it references. The `?bundle=URL` query parameter points the viewer at a data-bundle directory, so a gallery can host the frontend independently from MHD or PPV processing. `ivr serve` combines the installed frontend with a data bundle for local inspection. `ivr pack` embeds the frontend and bundle assets into one offline HTML file.

MHD and PPV inputs use separate adapters. MHD records become native XYZ subcubes. The evolution builder places simultaneous subcubes in a common frame, unwraps periodic origins, fingerprints the source arrays, and caches density volumes and magnetic streamline sidecars. FITS PPV loading resolves the WCS spectral coordinate, converts it to increasing velocity samples and stores header metadata with the cube. Observed PPV nodes convolve and rebin the spectral axis only toward lower resolution, then bake to lossless PNG atlases for direct scrub and slide playback. MHD PPV conversion still deposits density along the line-of-sight velocity field using an explicitly selected output-bin width and preserves the 0.02 km/s viewer grid. Only MHD-derived PPV uses the viewer's thermal-motion control. Systemic velocity labels v=0 without changing the data coordinates.

The volume baker quantizes scalar data to an 8-bit atlas and encodes the atlas video as lossless VP9. It writes transfer-function PNGs and JSON layout metadata. MHD bundles also reference a streamline JSON sidecar. A content-and-options fingerprint selects reusable intermediate artifacts in `.ivr-cache`. `--force-recompute` bypasses those cache entries. Final bundle files are rebuilt so each bundle receives its own manifest and assets.

WebGL 2 ray marching reconstructs the scalar field from the decoded atlas. Sparse trilinear sampling resolves neighbors across brick boundaries for MHD data. PPV uses a dense full-range atlas so thermal broadening can draw signal into channels whose original intensity was zero. The frontend keeps opacity curves, colormaps, camera controls and playback independent from the input adapter.

### Regression tests / 回归测试

Run from the checkout after an editable install. The JavaScript tests use Node.js 22+ built-ins. No npm install is needed.

在仓库根目录完成可编辑安装后运行。JavaScript 测试使用 Node.js 22+ 内置模块，无需安装 npm 依赖。

```bash
python -m unittest discover -s tests
node --test tests/fits-reader.test.js tests/fits-spectral.test.js tests/fits-worker.test.js
```

## 中文

`ivr fits-viewer` 将共用渲染器、查找纹理、随附模块和 `web/fits/` 打成一个可分发的 HTML。浏览器将用户选择的文件交给后台 Worker。`reader.js` 读取 FITS，`spectral.js` 按有效样本计算卷积和重叠加权分箱，`worker.js` 生成 schema 7 PNG 图集。稠密图集使用单个覆盖全域的保护单元，关闭空域跳步。入口用对象 URL 在原查看器中预览，仅导出 HTML 时才把图集转成数据 URL。所有节点使用原生有限样本的强度范围。Python 按全部输出帧统计强度范围，有掩码或指定仪器响应时，两者的色标范围可能不同。

浏览器查看器是位于 `src/interactive_volume_renderer/web` 的静态前端，读取 `volume_config.json` 清单及其引用的资产。可以通过 `?bundle=URL` 指定数据 bundle 目录，让 gallery 与 MHD/PPV 处理管线分开部署。`ivr serve` 在本地把已安装的前端与数据 bundle 组合提供服务。`ivr pack` 则将前端和 bundle 资产嵌入一个离线 HTML。

MHD 与 PPV 使用独立的输入适配器。MHD 记录转换成原生 XYZ 子块，演化构建器将同时刻子块放入统一坐标系，展开周期域起点，并按输入内容指纹缓存密度体和磁感线侧车。观测 FITS PPV 从 WCS 解析速度轴并读取头文件元数据。观测分辨率节点只沿光谱轴向较低分辨率退化，按需高斯卷积后重分箱，并编码为可直接切换的无损 PNG 图集。MHD 转 PPV 时仍由用户指定输出 bin 宽度，根据视线速度把密度投影到 bins，并使用 0.02 km/s 显示网格。只有 MHD-derived PPV 使用查看器内 thermal-motion 控制。Systemic velocity 作为 v=0 的参考标记，不修改 PPV 数据坐标。

体数据烘焙器将标量量化为 8 位图集，并用 VP9 无损编码图集视频，同时输出传递函数 PNG 和 JSON 布局元数据。MHD bundle 还引用磁感线 JSON 侧车。`.ivr-cache` 使用输入内容与计算参数指纹查找可复用中间产物。`--force-recompute` 会跳过缓存。最终 bundle 文件仍会重新生成，因此每份 bundle 都有自己的清单和资产。

WebGL 2 光线步进从解码后的图集重建标量场。MHD 的稀疏三线性采样可跨砖块读取相邻体素。PPV 使用覆盖完整速度范围的稠密图集，以便热展宽将信号扩散到原先强度为零的通道。Opacity 曲线、色图、相机和播放控制均由前端管理，与输入适配器分离。
