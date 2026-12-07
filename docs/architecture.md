# Architecture / 架构

## English

1. **Align inputs.** The two input adapters produce the same native XYZ `Subcube` records. Periodic placement finds a compact image for simultaneous components and unwraps the frame origins over time. Rendering coordinates are relative to one fixed evolution canvas. The scalar canvas is written one frame at a time to temporary float32 NumPy files which the baker accesses as memory maps. Isolated components share the same frame and video clock.
2. **Trace magnetic lines.** A seed starts inside a target mask. Bidirectional integration follows the interpolated instantaneous B field up to the available domain or integration limit. The next frame predicts the line with V and searches for a nearby line integrated in the new B. Failed matches can fade the old geometry briefly while new lines appear. Those retiring lines are display aids. Per-component candidate pools supplement underrepresented targets in multi-target frames, using the combined instantaneous field with no interpolation through missing space. Field strength colors use a common linear P1–P99.5 display range.
3. **Bake scalar data.** Quantize the masked density to an 8-bit scalar once, using a shared range and optional logarithmic mapping. Union occupancy determines the sparse brick layout. The baker packs density and helper textures into a scalar atlas and encodes it as lossless VP9 relative to the quantized atlas. The original float arrays require separate storage. PNG lookup tables and indirection, plus JSON metadata and field lines, describe how to render the atlas.
4. **Render in the browser.** WebGL 2 ray marching reconstructs density from the decoded atlas. Sparse trilinear sampling resolves neighbors across brick boundaries. Transfer curves and colormaps can change interactively. The displayed video frame determines which magnetic geometry to draw. The CPU path and the CUDA helper path generate the same bundle format. Three.js is bundled for local serving and offline packing.

Memory mapping limits how many padded density arrays must reside in RAM at once. Disk usage during baking scales with `4 × canvas voxels × snapshots`, and frame helpers, encoding and field integration add working memory. Sparse bricks reduce the video atlas when occupancy is low; a large dense box can exceed typical laptop video or GPU limits. Bundles report coded atlas dimensions and playback budget warnings. This workflow uses the existing subcubes as input; a full background volume needs its own raw density data. It preserves input time samples and does not interpolate the simulation in time.

## 中文

1. **对齐输入。** 两种输入转换成公用的原始 XYZ `Subcube` 记录。周期摆放为同一帧的多个子块选择紧凑的周期像，然后沿时间展开帧起点。渲染坐标相对同一个固定演化画布。密度画布逐帧写入临时 float32 NumPy 文件，烘焙时采用内存映射读取。同一帧的各目标共享视频时钟。
2. **积分磁感线。** Seed 从目标 mask 内选出，沿插值后的当帧 B 双向积分，直到可用域边界或步数上限。下一帧先用 V 预测，再在新的 B 场中搜索附近的磁感线。匹配失败时，短暂淡出旧线并显示新线。淡出的旧几何用于视觉过渡。对同帧多个目标，按每个目标自己的候选池补足覆盖，在合并后的瞬时 B 场中积分，遇到缺数据区即终止。磁场强度色标采用统一的线性 P1–P99.5 显示范围。
3. **烘焙标量场。** 用全时段统一范围和可选的对数映射，将 mask 内密度量化为 8 位标量。各帧占据区域的并集决定稀疏砖块布局。密度和辅助场打包为图集，用 VP9 无损保存量化后的图集；原始浮点数组需另存。PNG 查找表、砖块索引以及 JSON 元数据和流线提供渲染所需信息。
4. **浏览器渲染。** WebGL 2 光线步进从解码图集重建密度。稀疏三线性采样能跨砖块边界取相邻格点。Opacity 和色图可实时修改，流线与当前显示的视频帧同步。CPU 和 CUDA 辅助运算生成同一格式。Three.js 随 bundle 提供，也可嵌入独立 HTML。

内存映射减少同时占用 RAM 的全画布数组数量。烘焙期间的临时磁盘占用约为 `4 × 画布体素数 × 帧数` 字节，辅助场、编码和流线积分还需要工作内存。占据率较低时稀疏砖块可以缩小图集，过大的稠密盒子可能超出笔记本的解码或 GPU 能力。产物记录图集尺寸和播放开销提示。本流程使用提供的子块，完整背景需要另行提供原始密度。模拟时间点按输入保留，程序不构造中间模拟帧。
