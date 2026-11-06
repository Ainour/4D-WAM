# EMA video candidate supervision — no warm-up

## Scope

Independent `candidate_ema` variant based on GridPool + predicted-clean spatial
future anti-collapse. The online video/action/spatial experts still receive all
original task losses. An additional EMA teacher supplies candidate locations;
the student always computes its own native A→S attention. No bbox, masks from a
detector, coarse-region targets, attention copying, inference masking, new
residual, or V/S key interpolation is introduced.

## Exact objective

- Spatial current: raw head-camera Omega 24×32 → adaptive pooling 8×10.
- Video: first frame 12×10, use the full-width top 8×10 head-camera region.
- Default layers: `[6,7,8,11,12]`, zero-based.
- For each head, condition its attention on current head-video / current spatial
  separately, then average heads. This is **mean of per-head conditional maps**,
  not normalization after averaging joint weights; it avoids teaching modality
  routing mass or matching individual head identities.
- Teacher candidates: minimum set of highest-probability positions whose
  cumulative mass reaches 0.8, including the threshold-crossing position.
- Student loss: `mean(relu(0.7 - sum(p_spatial[candidates])) ** 2)` over valid
  action queries and selected layers. The inside/outside rankings are free.
- Loss coefficient: **0.01 from the first batch**, constant throughout training.
  `candidate_loss_weight=0` is an ablation that disables auxiliary supervision.
- Padded action queries and samples with padded current images do not contribute.
- Future anti remains enabled: diversity 0.1, variance 0.05, target 1.0; legacy
  velocity/clean cosine loss remains disabled.

Candidate sets may be disconnected. Broad/uniform teacher maps produce weak or
inactive supervision; a confident map can still miss a geometrically important
location. This experiment tests that assumption and does not claim correctness
from low attention entropy.

## EMA and gradient flow

The EMA teacher includes MoT (all three experts and their pre-DiT projections),
GridPool normalization and proprio encoder. It is a separate training-only
object, excluded from the online optimizer/DeepSpeed module tree. Frozen Omega,
VAE and text encoders are not duplicated.

Online forward runs normally with gradients. A scoped, per-instance observer
captures the exact raw pre-DiT arguments. Teacher forward replays the same noisy
video/action/future tensors and diffusion timesteps, while recomputing its own
embeddings, current GridPool tokens, proprio token, and all MoT hidden states.
It reuses frozen raw Omega features. No second random noise sampling and no
reuse of student hidden states as EMA hidden states occurs.

`no_grad` applies only to the teacher. Online video is trainable through its
original losses. The auxiliary target is detached; the student auxiliary path
updates action queries/spatial keys and their upstream computation. Shared action
queries mean it can indirectly change later A→V attention.

Teacher weights use FP32 to avoid small EMA updates rounding away in bf16.
Teacher compute uses the online mixed-precision dtype. This consumes additional
memory (roughly four bytes per EMA parameter) and adds a teacher MoT forward;
full-model GPU capacity/performance must be measured before a long training run.

EMA decay follows a cosine schedule from `candidate_ema_initial=0.999` to
`candidate_ema_final=1.0`, indexed by successful optimizer updates. Equal initial
and final values select constant decay. This is a momentum schedule, not loss
warm-up. Updates occur after successful optimizer steps, not microbatches, and
are skipped on overflow. The dedicated trainer supports ZeRO 0/1/2 only.

**No warm-up:** auxiliary loss is full-weight from batch 1; the dedicated trainer
also disables the base trainer's automatic 5% learning-rate warm-up. The cosine
learning-rate schedule starts directly at the requested learning rate.

## Inference / state

- Joint/cached inference and native attention recorder remain unchanged. There
  is no teacher forward, candidate selection, or attention modification at infer.
- Captured tensors, maps and method observers are cleared after every training
  call, including exceptions; they do not persist across replans or episodes.
- `checkpoints/weights/step_*.pt`: student-only deployment weights, including
  candidate configuration. Loading a `.pt` for training is a weights-only new
  run: optimizer/scheduler restart and EMA resets from the loaded student.
- `checkpoints/state/step_*`: exact resume via Accelerate, including a registered
  custom EMA checkpoint (FP32 weights, update count, momentum schedule and
  candidate config), optimizer/scheduler/RNG and trainer progress. A mismatched
  EMA horizon/config fails explicitly. Do not treat `.pt` as an exact resume.
- Strict GridPool weights are required for warm-start; incompatible Perceiver
  weights are not silently ignored.

## Launch

```bash
source /mnt/data/nas/yangrc/miniconda/etc/profile.d/conda.sh
conda activate fastwam-vggt-omega
cd /mnt/data/nas/yangrc/project/FastWAM

bash scripts/train_candidate_ema.sh 8 \
  data.train.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  data.val.text_embedding_cache_dir=/mnt/data/oss/data/dataset/text_embeds_cache/robotwin_test \
  model.vggt_pretrained_path=/mnt/data/oss/data/model/vggt-omega/vggt_omega_1b_512.pt \
  wandb.mode=offline \
  > fastwam_candidate_ema_mix5.log 2>&1
```

The wrapper selects only the new task and forwards other overrides. Equivalent:
`bash scripts/train_zero1_yrc.sh 8 task=robotwin_uncond_3cam_384_1e-4_select_yrc_candidate_ema ...`.
Use `resume=/path/to/gridpool_weights.pt` for weights-only initialization or
`resume=/path/to/checkpoints/state/step_XXXXXX` for exact continuation.
No training or evaluation jobs are launched as part of code implementation.

## Diagnostics

`loss_candidate`, `metric_candidate_raw_loss`, `metric_candidate_loss_weight`,
`metric_candidate_ema_updates`, `metric_candidate_ema_momentum`; per selected layer:
`metric_candidate_l{L}_{inside_mass,support_fraction,violation_fraction,spatial_entropy,teacher_entropy}`.
These describe conditional distributions; they are not joint modality masses.
The EMA counter in a loss record is the count at that forward, before its update.

## Integration isolation

New model, capture/math module, EMA module, dedicated trainer, configs and wrapper.
Two generic opt-in plumbing additions: runtime chooses a model-provided trainer
class when present; the base trainer calls an optional post-successful-step hook.
Old models expose neither and retain their previous trainer/scheduler/forward.
No historical model config, checkpoint meaning, fusion mechanism, or eval path is changed.

## Validation

`tests/test_candidate_ema.py`: 23 CPU tests passed in the project training Python
environment. Coverage includes the threshold-crossing token, padded/all-padded
queries, native-output equivalence, online video gradients, isolated auxiliary
gradients, no teacher gradients, exact noisy-input replay, exception cleanup,
EMA weight/count restoration, strict resume metadata, student-only weight export,
no LR/loss warm-up, and accumulation/overflow behavior in the real trainer loop
with an accelerator stub. Production VideoDiT/ActionDiT/SpatialDiT classes were
also exercised at small dimensions in FP32 and BF16 with gradient checkpointing.

Hydra compose, module imports, Python compilation and shell syntax were checked.
The 21 existing tests for GridPool, predicted-future anti-collapse, AS Copy and
V/S Key Alignment also passed; `git diff --check` passed.
No full-size GPU training, multi-GPU ZeRO smoke test, or RoboTwin success-rate
evaluation has been run. CPU tests do not establish the full model's peak GPU
memory or throughput.
