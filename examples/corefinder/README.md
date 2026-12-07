# CoreFinder test data / 测试数据

Three consecutive real `corefinder.core_finder.CoreCube` pickles from the `7028-cluster6` evolution track, forward core ID 7 at snapshots 83, 84 and 85. The three gzip files total about 8.8 MiB and decompress to the original pickle bytes. Each stores density, the six vector fields, a `-2` mask and grid metadata. The renderer reads these arrays from the pickle itself.

三个连续的真实 `CoreCube` pickle，来自 `7028-cluster6` 演化轨迹，前向 core ID 为 7，对应 snapshot 83、84、85。三份 gzip 共约 8.8 MiB，解压后即原始 pickle。各文件包含密度、六个矢量分量、`-2` mask 和网格元数据。渲染器直接从 pickle 中读取这些数组。

| Snapshot | XYZ origin / 起点 | XYZ shape / 尺寸 | Time / Myr |
| --- | --- | --- | --- |
| 83 | `(267, 141, 282)` | `(36, 60, 51)` | 12.576964 |
| 84 | `(267, 144, 285)` | `(36, 60, 48)` | 12.596931 |
| 85 | `(267, 144, 288)` | `(36, 60, 48)` | 12.616959 |

```bash
python -m pip install '.[corefinder]'
ivr bake --corefinder examples/corefinder/*.pickle.gz --output core-bundle
ivr pack core-bundle --output core-standalone.html
```
