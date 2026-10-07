# FastWAM Code Standard

本文件是 FastWAM 仓库的默认代码规范。任何新对话、代码代理或协作者在读取、诊断、修改、训练、评测前都必须遵守。用户当前请求优先于本文；若两者冲突，应明确指出冲突，不得静默绕过。

## 1. 首要原则

1. **保护已有实验。** 不改变现有 baseline、历史 variant、配置默认值、checkpoint 语义或评测路径，除非用户明确要求。
2. **新想法用新 variant。** 优先新增独立的 `yrc_fastwam_*` 模块、runtime factory、model config、task config 和测试；不要把实验逻辑塞进共享 baseline。
3. **一次实验只验证一个主要假设。** 表示方式、融合方式、loss、数据和推理策略尽量拆成消融，不把多个未经验证的改动焊成一个 hybrid。
4. **训练与推理必须等价。** 新模块必须同时检查 joint training、cached inference、replan、episode reset、attention collect 和 checkpoint resume 路径。
5. **证据优先。** 区分已确认 bug、可视化口径问题、设计风险和猜测；不把漂亮 heatmap 当作性能证据。

## 2. 开始工作前

- 阅读当前目录及父目录适用的 `AGENTS.md`。
- 阅读并遵守 `.cursor/rules/` 中的 always-on 约束。空间注意力相关任务至少阅读：
  - `.cursor/docs/seeker-ava-code-and-usage.md`
  - `.cursor/docs/action-spatial-attn-transfer.md`
  - `.cursor/docs/pipeline-improvement-directions.md`
  - `.cursor/docs/eval-oss-staging.md`
- 先运行 `git status --short`。工作区中的既有修改属于用户，不得覆盖、回滚、格式化或顺手提交。
- 修改前定位真实调用链：factory → model → encoder/DiT/MoT → train/infer → policy/eval。不得只改训练路径或只改可视化路径。
- 搜索优先使用 `rg` / `rg --files`。

## 3. 实验隔离

- 新实验命名应体现机制，例如：
  - Python：`yrc_fastwam_vggt_mot_dit_<mechanism>.py`
  - Model config：`configs/model/fastwam_yrc_<mechanism>.yaml`
  - Task config：`configs/task/robotwin_<mechanism>.yaml`
  - Test：`tests/test_<mechanism>.py`
- runtime 中只增加独立 factory，不改变旧 factory 的参数默认值或导入目标。
- 禁止通过全局 monkey patch 改变所有模型实例。若必须升级类，只能对新 variant 的单个实例生效。
- Seeker、AVA 和五个 `as_*` bridge 默认保持独立，不自动组合。
- 不引入 bbox、gaze、YOLO/检测框等“直接标注重要物体”的监督，除非用户明确改变研究约束。
- 新 variant 的开关默认不得影响旧配置；旧命令在不添加新 override 时行为必须不变。

## 4. Python 与模块设计

- 遵循 PEP 8；公共类、复杂函数和关键 tensor 变换需要 docstring。
- 新增代码使用类型标注，尤其是 tensor shape、返回 tuple、配置字段和 Optional state。
- 函数保持单一职责。编码、路由、融合、loss、记录和可视化应尽量分开。
- 不复制大段 baseline 实现；优先使用小型 mixin、hook、独立 module 或受控 override。但不得为了复用形成隐藏的跨 variant 副作用。
- 新参数必须：
  1. 在构造函数中有明确类型和默认值；
  2. 由 runtime factory 显式转发；
  3. 出现在对应 YAML；
  4. 在日志或文档中说明单位、范围与语义；
  5. 对非法范围 fail loudly。
- 不吞异常，不用宽泛 `except Exception: pass` 隐藏数据或 shape 问题。
- 对预期固定的几何、token 数量或 camera layout 做显式校验；宁可报错，也不要静默猜测。

## 5. Tensor、shape 与数值规范

- 在关键边界注明 shape，例如 `[B, H, A, D]`、`[B, N, C]`。
- 使用有语义的变量名：`video_seq_len`、`spatial_curr_len`、`tokens_per_frame`，避免只有 `n/m/l`。
- reshape/rearrange 后检查 token 顺序是否仍与 mask、cache、可视化一致。
- softmax 前的大矩阵或不稳定运算优先使用 fp32，输出再转回 value dtype。
- 分母、归一化和 log 使用合理的 `clamp_min`；不得用极大 epsilon 掩盖真实退化。
- 新 residual、adapter、融合分支优先零初始化或近 identity 初始化，并说明初始化时是否保持旧模型函数一致。
- “新分支零初始化”不等于“整个新模型与旧模型一致”；若同时替换 encoder/tokenization，必须明确说明。
- 避免在每层 `.item()` 造成 GPU 同步；训练 metric 尽量只在必要层或汇总后记录。

## 6. Image / Video / Spatial 融合规范

- 明确每个模态的视野和坐标系。当前 RoboTwin 常见布局：Wan video 是 head + left/right wrist 复合画面；Ω 通常只编码 head camera。
- 不得把 head-only Ω 当成 wrist 的对应空间证据。
- 不得用 flat 1-D interpolation 代替二维网格或跨相机对应；必须显式保留 `(H, W)` 和 camera region。
- 跨模态融合必须保留 private information，避免一个模态无条件成为另一个模态的 teacher。
- 分离并记录：
  - base/joint attention；
  - 独立 modality attention；
  - gate/router；
  - 各分支实际 contribution norm；
  - 映射前后 attention。
- 不以低 entropy 等同于正确。尖锐 attention 可能自信地看错；可靠性应结合 action loss、稳定性、agreement 和反事实移除结果。
- 对齐或 agreement 只在真实共享视野内计算；head 与 wrist 不做伪像素对齐。

## 7. Mask、cache 与状态生命周期

- 修改 attention 时必须覆盖：
  - joint forward；
  - video/spatial prefill；
  - action-only cached forward；
  - CFG/denoise steps（如适用）；
  - attention recorder。
- mask 的 query/key slice 必须来自明确 layout，不允许凭长度模糊推断多个可能布局。
- 任何跨调用缓存必须定义生命周期：每 step、每 replan、每 episode，还是全局。
- 动态图像相关状态（L2P、AVA recurrent、cached geometry 等）不得跨 episode 残留。
- policy `reset()`、model `infer_action()` 和训练 step 都要检查 reset/update 行为。
- cached inference 的结果语义应与非 cached 路径一致；至少提供小 tensor 单元测试。

## 8. Loss 与训练

- 每个新增 loss 都要说明：优化对象、梯度流向、detach 点、权重默认值和可能退化解。
- auxiliary loss 默认从小权重开始，并记录未加权 metric。
- 不用 attention entropy 单独充当正确性监督。
- modality dropout 必须说明粒度（sample/token/camera）、两支是否可能同时丢弃以及推理行为。
- 训练新模块时优先考虑分阶段解冻和不同 learning-rate group，避免随机分支立即破坏预训练 backbone。
- 对组合改动提供消融开关或独立 variant，能回答“收益来自表示、融合还是 loss”。

## 9. Checkpoint 兼容

- 保存所有可训练新模块及必要 metadata。
- 加载时区分：
  - 同 variant 精确 resume；
  - 旧 variant warm-start；
  - 结构不兼容。
- 精确 resume 应严格检查关键模块；warm-start 可 `strict=False`，但必须打印 missing/unexpected 的可解释摘要。
- 新增参数后不要盲目加载旧 optimizer state；参数组不一致时应跳过并明确 warning。
- 不静默丢弃用户指定的 pretrained component。若不支持，直接报清晰错误。

## 10. 配置与命令

- YAML 中路径、grid、token 数、dropout、loss 权重等必须显式。
- Hydra override 示例必须使用正确层级，例如 `model.foo=...`，并实际 compose 验证。
- shell 脚本使用 `set -euo pipefail`，路径基于脚本自身解析，不假设调用者 cwd。
- 不在代码中写新的个人临时绝对路径；数据/模型固定公共路径需集中放在 config。
- 新训练脚本应只选择新 task config，并透传额外 Hydra overrides。

## 11. 可观测性与结果

- 指标命名区分 `loss_*` 与 `metric_*`。
- attention collector 保存的字段必须与模型实际使用的分支一致；被 mask 的 base attention 不得冒充最终 bridge/fusion attention。
- 对新融合模块至少记录：gate 均值/方差、每分支 contribution RMS、attention entropy/top-k mass，以及按 layer 的变化。
- success rate 报告同时包含 episode 数、clean/randomized、task 和 checkpoint step。
- 不只挑成功可视化；同 task 同时比较 success/fail、相同 step/layer。

## 12. 测试与验证

任何代码修改按风险至少执行以下适用项：

1. `python -m py_compile`；
2. `bash -n`（shell）；
3. YAML 解析和 Hydra compose；
4. 小 tensor 单元测试：shape、mask、layout、zero-init、train/infer path；
5. checkpoint save/load 或 legacy warm-start 测试；
6. `git diff --check`；
7. 在真实项目 conda 环境做 import 测试。

测试应覆盖失败情况，例如错误 grid、非法 dropout、缺失字段，而不只覆盖 happy path。没有运行完整 GPU smoke test 时，交付说明必须明确写出。

## 13. 文件与 Git 安全

- 使用 `apply_patch` 做手工源码修改；不以覆盖式脚本重写用户文件。
- 不执行 `git reset --hard`、`git checkout --`、批量删除或 blanket undo，除非用户明确授权。
- 不修改或提交与当前任务无关的 dirty files。
- 新文件不得为空或只含换行。编辑前若目标文件异常为空，先按仓库恢复流程处理。
- 提交前检查 `git diff --cached --name-status` 和 `git diff --cached --check`。
- commit 只包含当前任务文件；commit message 描述机制，不写模糊的 “update/fix stuff”。

## 14. RoboTwin 评测与落盘

- 正式结果根使用 `/mnt/data/oss/data/evaluate_results/robotwin`。
- 视频、attention dump 和轨迹诊断先写 NAS 临时目录，再 flush/copy 到 OSS。
- 禁止让 ffmpeg 直接 finalize 到 ossfs。
- 多实验并发使用独立 `mkdtemp`/UUID 和不同 `ckpt_tag`。
- 不因测试新 variant 改写旧结果目录。

## 15. 完成交付检查表

交付前确认：

- [ ] 旧配置和旧 factory 默认行为未改变；
- [ ] 新代码位于独立 variant；
- [ ] train 与 cached inference 都覆盖；
- [ ] state/reset 生命周期明确；
- [ ] checkpoint resume/warm-start 行为明确；
- [ ] recorder 记录的是实际生效分支；
- [ ] 测试、compose、diff check 已执行；
- [ ] 未夹带用户已有修改；
- [ ] 给出启动命令、已验证项和未验证项。

## 16. 项目上下文索引

- `.cursor/README.md`
- `.cursor/docs/seeker-ava-code-and-usage.md`
- `.cursor/docs/action-spatial-attn-transfer.md`
- `.cursor/docs/pipeline-improvement-directions.md`
- `.cursor/docs/eval-oss-staging.md`
- `.cursor/docs/traj-process-diagnostics.md`

本文中的硬约束应直接执行；索引文档用于了解设计历史和具体命令。
