# FastWAM RoboTwin 测试 / 评估命令汇总

环境与公共设置：

```bash
cd /mnt/data/nas/yangrc/project/FastWAM
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-eval-robotwin-fix-clone-vggt-omega
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
unset SAVE_VIDEO_DIR
```

- **5 任务**：`hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch`
- **结果目录**：`evaluate_results/robotwin/<ckpt_tag>/.../_result_{clean,random}.txt`
- **batch log**：`evaluate_results/robotwin/_batch_logs/`
- **VGGT**：`/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt`
- **text embed cache**：配置仍写 `./data/text_embeds_cache/robotwin_test`（本地副本已删；训练前需自备或改路径）

---

## 1. 入口脚本

| 脚本 | 用途 |
|------|------|
| `experiments/robotwin/run_robotwin_manager.py` | 纯 FastWAM：一 task 自动跑 clean + random |
| `experiments/robotwin/run_robotwin_manager_yrc.py` | YRC/VGGT 系列：一 task 自动跑 clean + random |
| `experiments/robotwin/eval_robotwin_single_yrc.py` | 单 phase（指定 `demo_clean` / `demo_randomized` / `*_novideo`） |

`*_novideo`：与 clean/random 环境相同，只是 `eval_video_log: false`（不存 episode mp4，省盘）。

---

## 2. 成功率 SR（无 attn）

### 2.1 一键补跑队列（spot + attn + mix5 + gate）

```bash
bash run_owed_experiments.sh
# 或 nohup：
nohup bash run_owed_experiments.sh > evaluate_results/robotwin/_batch_logs/nohup_owed_experiments.out 2>&1 &
```

顺序：spot SR → perc64 attn → register attn → `fastwam_mix5` full5 → gate 续跑。

### 2.2 Spot 重评 perc64 / perc128

```bash
bash run_eval_spot_perc64_128.sh
```

- perc64 `open_microwave` clean+random  
- perc128 `place_can_basket` clean+random  
- perc64 `place_can_basket` clean only  

### 2.3 新训三点 full5

```bash
bash run_eval_new3_gate_mix5_future128.sh
```

- `fastwam_perceiver_gate_mix5`（3dmix, lat=128）  
- `fastwam_mix5`（`2026-09-08_16-25-34/step_029505.pt`）  
- `future_anticollapse` lat=128  

### 2.4 perceiver 128/256 + future + register 系列

```bash
bash run_eval_noattn_128_256_future_register.sh
```

### 2.5 纯 FastWAM mix5 baseline full5

```bash
bash run_eval_fastwam_mix5_full5.sh
```

注意：脚本里默认 ckpt 可能是旧 `fastwam-mix5.pt`；新训请用：

```bash
CKPT=/mnt/data/oss/data/ckpt/fastwam/final_robotwin_uncond_3cam_384_1e-4/2026-09-08_16-25-34/checkpoints/weights/step_029505.pt
STATS=/mnt/data/oss/data/ckpt/fastwam/final_robotwin_uncond_3cam_384_1e-4/2026-09-08_16-25-34/dataset_stats.json
TAG=fastwam_mix5

for TASK in hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch; do
  python experiments/robotwin/run_robotwin_manager.py \
    task=robotwin_uncond_3cam_384_1e-4_select \
    ckpt="${CKPT}" \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy \
    +EVALUATION.ckpt_tag="${TAG}"
done
```

> Manager 按 `ckpt` 路径推断结果目录名时，可能写成 `step_029505/` 而不是 `ckpt_tag`。若要用固定 tag，注意结果落盘路径。

### 2.6 单模型 full5 模板（YRC / perceiver）

```bash
VGGT=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt
CKPT=.../step_118005.pt
STATS=.../dataset_stats.json
TASK_CFG=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver
TAG=omega_perceiver_64_mix5_re
LAT=64

for TASK in hanging_mug move_stapler_pad open_microwave place_can_basket turn_switch; do
  python experiments/robotwin/run_robotwin_manager_yrc.py \
    task="${TASK_CFG}" \
    ckpt="${CKPT}" \
    EVALUATION.task_name="${TASK}" \
    EVALUATION.dataset_stats_path="${STATS}" \
    EVALUATION.policy_name=fastwam_policy_yrc \
    +EVALUATION.ckpt_tag="${TAG}" \
    model.vggt_pretrained_path="${VGGT}" \
    model.spatial_perceiver_num_latents="${LAT}"
done
```

常用 ckpt：

| 方法 | ckpt 目录要点 | latents |
|------|----------------|---------|
| perc64 mix5_re | `..._perceiver/2026-08-13_08-57-49/.../omega_perceiver_64_mix5_re.pt` 或 `2026-08-27_00-08-59/.../step_118005.pt` | 64 |
| perc128 mix5_re2 | `..._perceiver/2026-08-28_18-25-53/.../step_118005.pt` | 128 |
| perc256 mix5_re2 | `..._perceiver/2026-08-28_09-06-30/...` | 256 |
| register | `..._register/2026-08-29_17-23-37/.../step_118005.pt` | — |
| register_perceiver_128 | `..._register_perceiver/2026-08-29_15-42-53/...` | 128 |
| future_64 | `..._perceiver_future/2026-09-02_13-31-43/...` | 64 |
| future_anticollapse_128 | `..._future_anticollapse/2026-09-08_14-56-47/...` | 128 |
| gate / 3dmix | `..._perceiver_3dmix/2026-09-08_21-05-41/...` | 128 |

### 2.7 单 phase 续跑 / 补测

```bash
python experiments/robotwin/eval_robotwin_single_yrc.py \
  task="${TASK_CFG}" \
  ckpt="${CKPT}" \
  gpu_id=0 \
  EVALUATION.task_name=open_microwave \
  EVALUATION.task_config=demo_randomized \
  EVALUATION.dataset_stats_path="${STATS}" \
  EVALUATION.policy_name=fastwam_policy_yrc \
  EVALUATION.output_dir="$(pwd)/evaluate_results/robotwin/${TAG}/$(date +%Y%m%d_%H%M%S)" \
  +EVALUATION.ckpt_tag="${TAG}" \
  model.vggt_pretrained_path="${VGGT}" \
  model.spatial_perceiver_num_latents="${LAT}"
```

---

## 3. Attention 采集

公共环境变量：

```bash
export FASTWAM_ATTN_VIS_DIR=/path/to/attn_collect_...
export FASTWAM_ATTN_VIS_STEPS=0,2,4,6,8,9
export FASTWAM_ATTN_VIS_LAYERS=0,14,29
export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY=0   # 0=每个 replan；1=仅首个
export FASTWAM_ATTN_COLLECT_SUCC=2
export FASTWAM_ATTN_COLLECT_FAIL=2
unset FASTWAM_ATTN_VIS_MAX_CALLS
```

输出：`attn_collect_<tag>_<task>_<demo_*_novideo>_<stamp>/infer_action_epXXXX_rYYYY_{success|fail}/`

### 3.1 perc64 五任务 2 succ / 2 fail

```bash
bash run_collect_attn_perc64_5tasks_2_2.sh
# 可改：TASKS=hanging_mug TARGET_SUCC=2 TARGET_FAIL=2
```

### 3.2 register 五任务 2/2

```bash
bash run_collect_attn_register_5tasks_2_2.sh
```

### 3.3 future_anticollapse_128 五任务 2/2

```bash
bash run_collect_attn_future_anticollapse_5tasks_2_2.sh
```

### 3.4 future_64 succ/fail 10

```bash
bash run_collect_attn_future64_succ_fail_10.sh
```

### 3.4 单次手工采集模板

```bash
STAMP=$(date +%Y%m%d_%H%M%S)
TASK=hanging_mug
TASK_CONFIG=demo_clean_novideo
VIS_ROOT="$(pwd)/attn_collect_${TAG}_${TASK}_${TASK_CONFIG}_${STAMP}"
mkdir -p "${VIS_ROOT}"
export FASTWAM_ATTN_VIS_DIR="${VIS_ROOT}"
export FASTWAM_ATTN_VIS_STEPS=0,2,4,6,8,9
export FASTWAM_ATTN_VIS_LAYERS=0,14,29
export FASTWAM_ATTN_VIS_FIRST_REPLAN_ONLY=0
export FASTWAM_ATTN_COLLECT_SUCC=2
export FASTWAM_ATTN_COLLECT_FAIL=2

python experiments/robotwin/eval_robotwin_single_yrc.py \
  task="${TASK_CFG}" \
  ckpt="${CKPT}" \
  gpu_id=0 \
  EVALUATION.task_name="${TASK}" \
  EVALUATION.task_config="${TASK_CONFIG}" \
  EVALUATION.dataset_stats_path="${STATS}" \
  EVALUATION.policy_name=fastwam_policy_yrc \
  EVALUATION.eval_num_episodes=60 \
  EVALUATION.output_dir="$(pwd)/evaluate_results/robotwin/${TAG}_attn/${STAMP}" \
  +EVALUATION.ckpt_tag="${TAG}_attn" \
  model.vggt_pretrained_path="${VGGT}" \
  model.spatial_perceiver_num_latents="${LAT}"
```

---

## 4. 读结果

```bash
# 某 tag 下某任务
cat evaluate_results/robotwin/<tag>/<stamp>/<task>/_result_clean.txt
cat evaluate_results/robotwin/<tag>/<stamp>/<task>/_result_random.txt
```

格子一般为 **clean/random** 成功率（0~1）。

---

## 5. 常用脚本速查

| 脚本 | 作用 |
|------|------|
| `run_owed_experiments.sh` | 欠账批量：spot + attn + mix5 + gate |
| `run_eval_spot_perc64_128.sh` | perc64/128 spot SR |
| `run_eval_new3_gate_mix5_future128.sh` | gate / mix5 / anticollapse full5 |
| `run_eval_noattn_128_256_future_register.sh` | 128/256/future/register 系列 SR |
| `run_eval_fastwam_mix5_full5.sh` | 纯 FastWAM mix5 full5 |
| `run_collect_attn_perc64_5tasks_2_2.sh` | perc64 attn 2/2 |
| `run_collect_attn_register_5tasks_2_2.sh` | register attn 2/2 |
| `run_collect_attn_future64_succ_fail_10.sh` | future64 attn |
| `run_collect_attn_fastwam_mix5_5tasks.sh` | FastWAM mix5 attn |
