# AS-copy 以来模型的独立分层 Attention 图（2026-10-23）

本轮整理了 21 个已有 checkpoint 的 `action→video` 与 `action→spatial` 图。
固定输入为 `hanging_mug` 演示 episode 0 中间帧的三路相机、denoise step 9；
每个模型均检查 30 层原始 attention，并给 video / spatial **分别**按早、中、晚阶段的质量选层。
共生成 127 张独立 PNG，不再把 30 层缩在一张图里。逐图入口、checkpoint 步数和数据字段见
[本地图片索引](../diag_out/selected_action_attention_20261023/README.md)，
机器可读明细见 [manifest.json](../diag_out/selected_action_attention_20261023/manifest.json)。

## 口径与配置核对

- Video 每图分 head、left wrist、right wrist 展示，标题给出各相机绝对 attention mass；相机内的热图颜色单独调节，不能只比颜色深浅。
- 原生 spatial 模型画 MoT `action→spatial`；AS-copy 画**实际复制生效路径**，不是被 mask 的原生 A→S；Direct 画有效 raw-Ω 读取路径。后两者来自 head-video，不能与 video mass 相加，也不等于最终 value/gate 贡献。
- AS-copy grid-middle 的 checkpoint 保存了 `as_copy_middle_layers=6–15`，当前 task YAML 却只列 `6,7,8,11,12`。本轮完整重采时显式覆盖为训练设置，采集摘要记录了该 override；旧五层结果不作为本报告依据。
- multiscale-deformable-fusion 的旧 recorder 未把 MoT layer index 传进基础 attention，30 层记录全写作 layer 0。修复元数据转发后重新采集，已核实有 0–29 共 30 层文件。这里画的是 MoT action attention，**不是** deformable sampler 的采样权重；后者需看专属诊断。
- checkpoint 步数并不一致：grid-all-preserve-mass 是 70k，raw-Ω current/no-VS 是 20k，Direct+future-anti 是 40k，head-RoPE 是 50k，spatial-query 是 10k；其他本轮模型为 118005。不可把这些图当成同等训练阶段的性能对比。

## 这张固定观测上值得看的现象

- [AS-copy grid-middle 第 7 层的 spatial 图](../diag_out/selected_action_attention_20261023/as_copy_grid_middle/hanging_mug_step09_layer07_spatial.png) 是复制生效层里质量最高的一层，但复制质量只有 **0.0669**。它的热图看起来可以很亮，因为颜色按图内范围显示；实际路由强度仍小。第 20 层的原生 A→S 质量为 **0.2934**，两图不是同一机制，需分别看。
- [AS-copy Perceiver 第 25 层 spatial 图](../diag_out/selected_action_attention_20261023/as_copy_perceiver/hanging_mug_step09_layer25_spatial.png) 的复制质量为 **0.4217**，明显高于 grid-middle 上述生效层；但 24×32 patch 图仍分散在多处，仅凭质量高不能判断读取是否落在正确的接触区域。
- [Direct 第 6 层 raw-Ω 图](../diag_out/selected_action_attention_20261023/video_guided_raw_omega_direct/hanging_mug_step09_layer06_spatial.png) 的 routing mass 为 **0.6801**，它与 head-video 来源重叠，不是额外的 MoT spatial softmax 份额；应结合 gate 和 contribution norm 再判断是否真正使用 Ω 信息。

这些是**单个离线演示观测**的机制诊断，不是闭环成功/失败轨迹，也不能推出哪个模型成功率更高。做效果关联时，应对齐同任务、同场景、相同 checkpoint 阶段，并联合成功率与分支贡献统计。8×10 图只是 token 网格投影，不保证 Wan patch 与 Ω pooling 感受野逐像素一致。
