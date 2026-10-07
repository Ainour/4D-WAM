# Image / Spatial 五种融合消融

这组实现以 `future_anticollapse` 为共同基线。五个 task 每次只启用一种新机制；旧
model config、factory 和 checkpoint 均不修改。新增分支的最终投影为零初始化，因而
从旧 checkpoint warm-start 时第一步前向与原模型一致。

| task 后缀 | 主要假设 | 额外开销 |
|---|---|---|
| `fusion_tokens` | 少量共享 token 能形成跨模态信息瓶颈 | 低 |
| `bilinear_fusion` | 和、差及低秩乘积可显式表示互补与冲突 | 低 |
| `bidirectional_coattention` | image→spatial 与 spatial→image 应在 action 读取前同时发生 | 中 |
| `multiscale_deformable_fusion` | spatial context 应指导 action 在 head image 多尺度稀疏取样 | 中 |
| `point_aligned_3d_fusion` | 深度、相机 FoV 与 image cell 对齐可减少二维歧义 | 较高 |

所有方法只修正 action 输出。image 使用首帧 composite grid 的 head 区域（8×10），
不把 wrist token 错当成 Ω head patch；spatial 使用 current Perceiver latents。3D 变体
额外运行冻结的 VGGT-Omega dense head 和 camera head，将深度按预测 FoV 反投影为
相机坐标 `(x*z, y*z, z)`，再对齐到 8×10 head grid。

训练示例：

```bash
python scripts/yrc_train.py task=robotwin_uncond_3cam_384_1e-4_select_yrc_fusion_tokens
python scripts/yrc_train.py task=robotwin_uncond_3cam_384_1e-4_select_yrc_bilinear_fusion
python scripts/yrc_train.py task=robotwin_uncond_3cam_384_1e-4_select_yrc_bidirectional_coattention
python scripts/yrc_train.py task=robotwin_uncond_3cam_384_1e-4_select_yrc_multiscale_deformable_fusion
python scripts/yrc_train.py task=robotwin_uncond_3cam_384_1e-4_select_yrc_point_aligned_3d_fusion
```

建议保持同一个 warm-start、seed、task 集与评测预算。除成功率外，至少比较 action
loss、`metric_ifr_<method>_rms`、clean/randomized 差值、失败阶段分布及推理延迟。
