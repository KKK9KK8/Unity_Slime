# Unity_Slime

A simple slime simulation with Position Based Fluid

Explanation video <https://www.bilibili.com/video/BV1ddxKzbEJn>

Inspired by <https://www.bilibili.com/video/BV19pqPYPEUm> from Asher

## 切换史莱姆表面

打开 `Assets/Slime/Slime.unity`，运行时按 **F2** 在 GPU 与 CPU Marching Cubes 之间切换。编辑器或开发版按 **F1** 打开 GM 面板，在「渲染模式」里也可选粒子基线。切换在下一个物理步生效，保留粒子位置、速度和控制权，气泡重新生成。

| Slime_PBF.renderMode | 播放器启动参数 | 表面处理 |
| --- | --- | --- |
| GpuSurface（默认） | `-slime-surface=gpu` | Compute Shader 构建稀疏密度场，间接绘制表面块，在像素着色器里沿视线找等值面 |
| Surface（兼容旧预设） | `-slime-surface=mc` | 原有 CPU Jobs 和 Marching Cubes，生成 Mesh |
| Particles | `-slime-surface=particles` | 只绘制粒子，跳过建场、网格、气泡和眼睛 |

三种模式共用 CPU PBF、粒子连通分析和角色控制。GPU 模式上传粒子位置、速度和脸的朝向，在 GPU 完成邻域平滑、各向异性、密度投射、模糊、液滴补偿、气泡和眼睛贴面。光线步进采样的是密度场。CPU 只计算绘制包围盒，并在支持异步回读时每 10 次重建读取 16 字节统计数据。GPU 不生成可供 CPU 使用的 Mesh，Scene 中的网格块调试仅适用于 Surface。

当前 2,048 个粒子按每粒子最多 8 块预留，GPU 专用缓冲及 RHalf 体纹理约 30 MiB。需要 Compute Shader、可随机写入的 RHalf 三维纹理、实例化和间接绘制。初始化不支持时回退到 Surface，控制台和 GM 状态区显示实际模式。两条路径的表面轮廓、眼睛位置和气泡分布会有细微差别。

## 对比性能

在相同分辨率、镜头、子步和重建间隔下分别观察完整、打散和聚拢状态。GM 的 CPU 数值每 30 个物理步更新，切换后跳过首组以排除初始化开销。用独立播放器采样时可在上述启动参数后追加 `-perfprobe -perf-uncap -perf-warmup=120 -perf-frames=912`，结束后自动退出，CSV 默认写入 `Application.persistentDataPath`。

- 按 CSV 的 `renderMode` 区分实际模式。统计物理步时选择 `fixedSteps > 0` 的行，并按步数加权。统计整帧时保留所有帧。
- `FixedTotal` 为史莱姆每步的 CPU 总耗时，包含 `Simulate`、`SurfaceTotal`、`Cca`、控制和特效。连通分析现单独计入 `Cca`，已从 `SurfaceTotal` 移出。
- GPU 模式的 `SurfaceTotal` 包含包围盒、上传和提交，`GpuSubmit` 是其中的 GPU 命令提交部分。GPU 实际执行和像素着色开销需结合整帧时间与 GPU Profiler 判断。近景、大面积覆盖和投影会增加像素工作量。
