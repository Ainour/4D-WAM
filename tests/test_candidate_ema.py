"""Candidate supervision, real MoT forwards, teacher replay and resume contracts."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from fastwam.models.wan22.yrc_attention_candidate import (
    candidate_hinge_loss, candidate_support, ema_momentum, upgrade_mot_candidate_capture,
)
from fastwam.models.wan22.yrc_candidate_ema_teacher import capture_pre_dit_inputs
from fastwam.models.wan22.yrc_complementary_omega import SpatialGridPoolResampler
from fastwam.models.wan22.yrc_fastwam_candidate_ema import FastWAMCandidateEMA
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import FastWAMFutureAntiCollapse
from fastwam.models.wan22.yrc_mot import MoT
from fastwam.yrc_candidate_ema_trainer import CandidateEMATrainer


class TinyAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(width, 8) for _ in range(3))
        self.o = nn.Linear(8, width)
        self.norm_q, self.norm_k = nn.LayerNorm(8), nn.LayerNorm(8)


class TinyBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.num_heads = 2
        self.self_attn = TinyAttention(width)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ffn = nn.Linear(width, width)
        modulation = torch.zeros(1, 6, width)
        modulation[:, 2] = 1
        modulation[:, 5] = 0.2
        self.modulation = nn.Parameter(modulation)

    @staticmethod
    def gate(x, gate, update):
        return x + gate * update


class TinyExpert(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        self.blocks = nn.ModuleList([TinyBlock(width) for _ in range(2)])
        self.num_heads, self.attn_head_dim = 2, 4
        self.use_gradient_checkpointing = False
        self.encoder = nn.Linear(width, width)
        self.last_inputs = None

    def pre_dit(self, tokens=None, timestep=None, context=None, context_mask=None,
                action=None, fuse_vae_embedding_in_latents=False, action_tokens=None, x=None):
        self.last_inputs = {
            "x": x, "timestep": timestep, "action_tokens": action_tokens,
            "tokens": tokens, "context": context,
        }
        if self.kind == "video":
            shape = x.shape
            tokens = x.permute(0, 2, 3, 4, 1).reshape(x.shape[0], -1, x.shape[1])
        elif self.kind == "action":
            tokens = action_tokens
        b, n, width = tokens.shape
        result = {
            "tokens": self.encoder(tokens),
            "freqs": torch.ones(n, 1, 2, dtype=torch.complex64, device=tokens.device),
            "t_mod": torch.zeros(b, 6, width, device=tokens.device, dtype=tokens.dtype),
            "context": None, "context_mask": None,
        }
        if self.kind == "video":
            result["meta"] = {"tokens_per_frame": shape[3] * shape[4], "shape": shape}
        return result

    def post_dit(self, tokens, prepared):
        if self.kind == "video":
            b, c, t, h, w = prepared["meta"]["shape"]
            return tokens.reshape(b, t, h, w, c).permute(0, 4, 1, 2, 3)
        return tokens

    @staticmethod
    def build_video_to_video_mask(video_seq_len, video_tokens_per_frame, device):
        return torch.ones(video_seq_len, video_seq_len, dtype=torch.bool, device=device)


class TinyFastWAM(FastWAMCandidateEMA):
    """Exercise the REAL inherited training_loss with small encoder substitutes."""
    def __init__(self, checkpoint_attention=False):
        nn.Module.__init__(self)
        self.text_encoder = None
        self.vae = nn.Identity()
        self.vggt = nn.Identity()
        self.video_expert = TinyExpert("video", 12)
        self.spatial_expert = TinyExpert("spatial", 8)
        self.action_expert = TinyExpert("action", 6)
        self.mot = MoT({"video": self.video_expert, "spatial": self.spatial_expert,
                        "action": self.action_expert}, checkpoint_attention)
        self.dit = self.mot
        self.spatial_perceiver = SpatialGridPoolResampler(
            dim=8, input_grid_hw=(4, 4), output_grid_hw=(2, 2),
        )
        self.proprio_encoder = nn.Linear(3, 5)
        self.device = torch.device("cpu")
        self.torch_dtype = torch.float32
        self.candidate_config = {
            "layers": (0, 1), "video_hw": (3, 2), "head_hw": (2, 2),
            "coverage": 0.45, "minimum_mass": 0.95, "loss_weight": 0.01,
            "ema_initial": 0.9, "ema_final": 1.0,
        }
        self._candidate_ema = None
        self._candidate_attention_mask = None
        upgrade_mot_candidate_capture(self.mot, layers=(0, 1), video_grid_hw=(3, 2), head_grid_hw=(2, 2))
        for name in ("video", "action", "spatial"):
            setattr(self, f"train_{name}_scheduler", WanContinuousFlowMatchScheduler())
        self.detach_spatial_future_gt = True
        self.use_spatial_future_cosine = False
        for name in ("video", "action", "spatial", "spatial_future"):
            setattr(self, f"loss_lambda_{name}", 1.0)
        self.loss_lambda_spatial_diversity = 0.1
        self.loss_lambda_spatial_variance = 0.05
        self.spatial_variance_target = 1.0
        self._set_spatial_future_anti_config(diversity_weight=0.1, variance_weight=0.05, variance_target=1.0)

    def build_inputs(self, sample, tiled=False):
        context, mask = self._append_proprio_to_context(
            sample["context"], sample["context_mask"], sample["proprio"][:, 0],
        )
        return {
            "input_latents": sample["video"], "first_frame_latents": None,
            "context": context, "context_mask": mask, "action": sample["action"],
            "action_is_pad": sample["action_is_pad"], "image_is_pad": sample["image_is_pad"],
            "fuse_vae_embedding_in_latents": False,
        }

    def _encode_vggt_spatial(self, images, return_attn=False):
        return self.spatial_perceiver(images[:, 0], return_attn=return_attn)

    def _compute_video_loss_per_sample(self, pred_video, target_video, **kwargs):
        return (pred_video - target_video).square().flatten(1).mean(1)


def sample_batch():
    return {
        "video": torch.randn(2, 12, 2, 3, 2), "action": torch.randn(2, 2, 6),
        "context": torch.randn(2, 3, 5), "context_mask": torch.ones(2, 3, dtype=torch.bool),
        "proprio": torch.randn(2, 1, 3), "vggt_image_is_pad": torch.randn(2, 2, 16, 8),
        "action_is_pad": torch.tensor([[False, True], [False, False]]),
        "image_is_pad": torch.zeros(2, 2, dtype=torch.bool),
    }


def test_support_includes_threshold_crossing_and_does_not_take_gradients():
    p = torch.tensor([[[0.4, 0.25, 0.18, 0.1, 0.07]]], requires_grad=True)
    support = candidate_support(p, 0.8)
    assert support.tolist() == [[[True, True, True, False, False]]]
    assert not support.requires_grad
    assert candidate_support(p, 1).all()
    assert candidate_support(torch.ones(1, 1, 4), 0.5).tolist() == [[[True, True, False, False]]]


@pytest.mark.parametrize("coverage", [0, -0.1, 1.1, float("nan")])
def test_bad_support_configuration_rejected(coverage):
    with pytest.raises(ValueError):
        candidate_support(torch.ones(1, 1, 4), coverage)


def test_hinge_allows_within_region_freedom_and_masks_padding():
    support = torch.tensor([[[True, True, False, False], [True, True, False, False]]])
    p = torch.tensor([[[0.1, 0.7, 0.1, 0.1], [0.01, 0.01, 0.49, 0.49]]], requires_grad=True)
    valid = torch.tensor([[True, False]])
    loss, metrics = candidate_hinge_loss(p, support, 0.7, valid)
    assert loss.item() == 0
    assert metrics["inside_mass"].item() == pytest.approx(0.8)
    loss.backward()
    assert torch.count_nonzero(p.grad) == 0
    violation, _ = candidate_hinge_loss(p, support, 0.9, valid)
    violation.backward()
    assert p.grad[0, 0, 0] < 0
    assert torch.count_nonzero(p.grad[0, 1]) == 0
    loss, metrics = candidate_hinge_loss(p, support, 0.9, torch.zeros_like(valid))
    assert loss.item() == 0 and all(value.item() == 0 for value in metrics.values())


def test_cosine_momentum_and_fixed_decay():
    assert ema_momentum(0, 101, 0.99, 1.0) == pytest.approx(0.99)
    assert ema_momentum(50, 101, 0.99, 1.0) == pytest.approx(0.995)
    assert ema_momentum(100, 101, 0.99, 1.0) == 1
    assert ema_momentum(50, 101, 0.99, 0.99) == 0.99


@pytest.mark.parametrize("checkpoint_attention", [False, True])
def test_full_loss_keeps_video_trainable_teacher_frozen_and_inputs_identical(checkpoint_attention):
    model = TinyFastWAM(checkpoint_attention)
    model.initialize_candidate_ema(100)
    batch = sample_batch()
    loss, metrics = model.training_loss(batch)
    assert torch.isfinite(loss) and metrics["loss_candidate"] > 0
    assert metrics["metric_candidate_loss_weight"] == 0.01  # No warm-up, even update=0.
    loss.backward()
    assert model.video_expert.encoder.weight.grad.abs().sum() > 0
    assert model.action_expert.encoder.weight.grad.abs().sum() > 0
    assert model.spatial_perceiver.norm.weight.grad.abs().sum() > 0
    teacher = model._candidate_ema.teacher
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    for name in ("video", "action", "spatial"):
        online_inputs = model.mot.mixtures[name].last_inputs
        teacher_inputs = teacher.mot.mixtures[name].last_inputs
        fields = {"video": ("x", "timestep"), "action": ("action_tokens", "timestep"), "spatial": ("tokens",)}[name]
        for field in fields:
            torch.testing.assert_close(online_inputs[field], teacher_inputs[field], rtol=0, atol=0)
        assert "pre_dit" not in model.mot.mixtures[name].__dict__
    assert not model.mot.candidate_maps and model.mot.candidate_capture is None
    assert not teacher.mot.candidate_maps and teacher.mot.candidate_capture is None
    assert model._candidate_ema.updates == 0  # Forward/backward never update EMA.
    assert all(not name.startswith("_candidate_ema") for name in model.state_dict())


def test_auxiliary_does_not_change_native_forward_or_task_losses():
    model = TinyFastWAM()
    model.initialize_candidate_ema(100)
    batch = sample_batch()
    torch.manual_seed(44)
    baseline_loss, baseline_metrics = FastWAMFutureAntiCollapse.training_loss(model, batch)
    torch.manual_seed(44)
    total, metrics = model.training_loss(batch)
    torch.testing.assert_close(total, baseline_loss + metrics["loss_candidate"])
    for key, value in baseline_metrics.items():
        assert metrics[key] == pytest.approx(value)


def test_ema_update_and_exact_resume_including_teacher_and_counter(tmp_path):
    model = TinyFastWAM()
    model.initialize_candidate_ema(100)
    teacher = model._candidate_ema.teacher
    before = teacher.proprio_encoder.weight.clone()
    with torch.no_grad():
        model.proprio_encoder.weight.add_(2)
    model.after_successful_optimizer_step()
    torch.testing.assert_close(teacher.proprio_encoder.weight, before + 0.2)
    assert model._candidate_ema.updates == 1
    path = tmp_path / "ema.pt"
    torch.save(model._candidate_ema.state_dict(), path)
    other = TinyFastWAM()
    other.load_state_dict(model.state_dict())
    other.initialize_candidate_ema(100)
    other._candidate_ema.load_state_dict(torch.load(path, weights_only=False))
    assert other._candidate_ema.updates == 1
    model.after_successful_optimizer_step()
    other.after_successful_optimizer_step()
    for a, b in zip(teacher.parameters(), other._candidate_ema.teacher.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    broken = torch.load(path, weights_only=False)
    broken["total_steps"] = 200
    with pytest.raises(ValueError, match="total_steps"):
        other._candidate_ema.load_state_dict(broken)


def test_student_weights_export_load_and_warmstart_reset(tmp_path):
    model = TinyFastWAM()
    model.initialize_candidate_ema(100)
    model.after_successful_optimizer_step()
    path = tmp_path / "weights.pt"
    model.save_checkpoint(path, step=1)
    inference = TinyFastWAM().eval()
    inference.load_checkpoint(path)
    assert inference._candidate_ema is None
    for a, b in zip(model.parameters(), inference.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    model.load_checkpoint(path)
    assert model._candidate_ema.updates == 0
    with pytest.raises(ValueError, match="exact EMA"):
        model.load_checkpoint(path, optimizer=object())


def test_capture_restores_methods_even_on_exception():
    model = TinyFastWAM()
    with pytest.raises(RuntimeError, match="test abort"):
        with capture_pre_dit_inputs(model):
            raise RuntimeError("test abort")
    assert all("pre_dit" not in expert.__dict__ for expert in model.mot.mixtures.values())
    assert not model.spatial_perceiver._forward_pre_hooks


def test_lr_starts_at_requested_rate_without_warmup():
    trainer = object.__new__(CandidateEMATrainer)
    trainer.learning_rate = 1e-4
    trainer.optimizer = torch.optim.AdamW([nn.Parameter(torch.ones(1))], lr=1e-4)
    scheduler = trainer._build_scheduler("cosine", 100, warmup_steps=5)
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert scheduler.get_last_lr() == [1e-4]


def test_candidate_capture_keeps_cached_attention_and_recorder_native():
    mot = TinyFastWAM().mot.eval()
    mot.set_candidate_layout(6, 4, 2, 2, 6)
    q, k, v = [torch.randn(1, 14, 8) for _ in range(3)]
    mask = torch.ones(14, 14, dtype=torch.bool)
    expected = MoT._mixed_attention(mot, q[:, -2:], k, v, mask[-2:])
    mot.enable_record(layers=[0])
    actual = mot._mixed_attention(
        q[:, -2:], k, v, mask[-2:], layer_idx=0, query_mode="action_only",
        expert_order=["action"], seq_lens=[2],
        key_expert_order=["video", "spatial", "action"], key_seq_lens=[6, 6, 2],
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert mot.get_and_reset_attention_weights()[0]["query_mode"] == "action_only"
    assert mot.candidate_maps == {}


def test_bad_grid_and_layout_fail_loudly():
    model = TinyFastWAM()
    with pytest.raises(ValueError, match="GridPool"):
        model.mot.set_candidate_layout(6, 5, 4, 2, 6)
    with pytest.raises(ValueError, match="layers"):
        upgrade_mot_candidate_capture(model.mot, layers=(2,), video_grid_hw=(3, 2), head_grid_hw=(2, 2))


def test_teacher_uses_its_own_proprio_and_does_not_modify_online_inputs():
    model = TinyFastWAM()
    model.initialize_candidate_ema(100)
    teacher = model._candidate_ema.teacher
    with torch.no_grad():
        teacher.proprio_encoder.weight.zero_()
        teacher.proprio_encoder.bias.fill_(3)
    model.training_loss(sample_batch())
    online_context = model.action_expert.last_inputs["context"]
    teacher_context = teacher.mot.mixtures["action"].last_inputs["context"]
    torch.testing.assert_close(teacher_context[:, :-1], online_context[:, :-1])
    torch.testing.assert_close(teacher_context[:, -1], torch.full_like(teacher_context[:, -1], 3))
    assert not torch.equal(online_context[:, -1], teacher_context[:, -1])


def test_auxiliary_gradient_goes_to_action_query_and_spatial_key_only_at_capture():
    mot = TinyFastWAM().mot
    mot.set_candidate_layout(6, 4, 2, 2, 6)
    mot.candidate_capture = "spatial"
    q, k, v = [torch.randn(1, 14, 8, requires_grad=True) for _ in range(3)]
    mot._mixed_attention(q, k, v, torch.ones(14, 14, dtype=torch.bool),
                         expert_order=["video", "spatial", "action"], seq_lens=[6, 6, 2])
    support = torch.zeros(1, 2, 4, dtype=torch.bool)
    support[..., 0] = True
    loss, _ = candidate_hinge_loss(mot.candidate_maps[0], support, 1)
    loss.backward()
    assert q.grad[:, -2:].abs().sum() > 0 and k.grad[:, 6:10].abs().sum() > 0
    assert k.grad[:, :6].abs().sum() == 0 and q.grad[:, :-2].abs().sum() == 0
    assert v.grad is None


def test_ema_fp32_retains_small_updates_from_bfloat_student():
    model = TinyFastWAM().to(dtype=torch.bfloat16)
    model.initialize_candidate_ema(100)
    with torch.no_grad():
        model.proprio_encoder.weight.fill_(1)
        model._candidate_ema.teacher.proprio_encoder.weight.fill_(1)
        model.proprio_encoder.weight.add_(0.0078125)
    model.after_successful_optimizer_step()
    target = model._candidate_ema.teacher.proprio_encoder.weight
    assert target.dtype == torch.float32
    torch.testing.assert_close(target, torch.full_like(target, 1.00078125))


def test_real_trainer_loop_updates_ema_only_at_non_skipped_accumulation_boundaries():
    """Simulate Accelerate's ZeRO step-in-backward behavior, with one overflow."""
    class CountingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))
            self.updates = 0

        def training_loss(self, sample):
            return self.weight.square(), {}

        def after_successful_optimizer_step(self):
            self.updates += 1

    class FakeAccelerator:
        def __init__(self):
            self.microbatch = 0
            self.sync_gradients = False
            self.optimizer_step_was_skipped = False
            self.is_main_process = False

        @contextmanager
        def accumulate(self, model):
            self.microbatch += 1
            self.sync_gradients = self.microbatch % 2 == 0
            yield

        def backward(self, loss):
            loss.backward()
            self.optimizer_step_was_skipped = self.microbatch == 2

        def clip_grad_norm_(self, parameters, max_norm):
            return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

        def unwrap_model(self, model):
            return model

        def gather(self, value):
            return value

        def autocast(self):
            return nullcontext()

    trainer = object.__new__(CandidateEMATrainer)
    trainer.model = CountingModel()
    trainer.accelerator = FakeAccelerator()
    trainer.optimizer = SimpleNamespace(
        step=lambda: None,
        zero_grad=lambda **kwargs: trainer.model.zero_grad(set_to_none=True),
        param_groups=[{"lr": 1e-4}],
    )
    scheduler_steps = []
    trainer.scheduler = SimpleNamespace(step=lambda: scheduler_steps.append(1))
    trainer.train_loader = [None] * 4
    trainer.global_step = trainer.epoch = trainer.batch_in_epoch = 0
    trainer.max_steps = 2
    trainer.max_grad_norm = 1
    trainer.save_every = trainer.log_every = 0
    trainer._set_dit_only_train_mode = lambda: None
    trainer.save_checkpoint = lambda: {}
    trainer.train()
    assert trainer.accelerator.microbatch == 4
    assert trainer.model.updates == 1
    assert len(scheduler_steps) == 1


def test_bfloat_online_with_fp32_teacher_forward_and_backward():
    model = TinyFastWAM().to(dtype=torch.bfloat16)
    model.torch_dtype = torch.bfloat16
    model.initialize_candidate_ema(100)
    batch = {key: value.to(torch.bfloat16) if value.is_floating_point() else value
             for key, value in sample_batch().items()}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, metrics = model.training_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model._candidate_ema.teacher.parameters())
    assert metrics["metric_candidate_ema_updates"] == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_video_action_spatial_experts_teacher_replay(dtype):
    """Use production experts/pre-DiT/RoPE/cross-attention at tiny dimensions."""
    from fastwam.models.wan22.wan_video_dit import WanVideoDiT
    from fastwam.models.wan22.action_dit import ActionDiT
    from fastwam.models.wan22.yrc_spatial_dit import SpatialDiT

    class RealTinyFastWAM(TinyFastWAM):
        def build_inputs(self, sample, tiled=False):
            result = super().build_inputs(sample, tiled=tiled)
            result["first_frame_latents"] = result["input_latents"][:, :, :1]
            result["fuse_vae_embedding_in_latents"] = True
            return result

    model = RealTinyFastWAM()
    common = dict(hidden_dim=16, ffn_dim=32, eps=1e-6, num_heads=2, attn_head_dim=8, num_layers=2)
    model.video_expert = WanVideoDiT(
        **common, in_dim=4, out_dim=4, text_dim=8, freq_dim=8,
        patch_size=(1, 2, 2), has_image_input=False, seperated_timestep=True,
        video_attention_mask_mode="first_frame_causal", use_gradient_checkpointing=True,
    )
    model.action_expert = ActionDiT(
        **common, action_dim=6, text_dim=8, freq_dim=8, use_gradient_checkpointing=True,
    )
    model.spatial_expert = SpatialDiT(**common, text_dim=8)
    model.mot = MoT({"video": model.video_expert, "spatial": model.spatial_expert,
                     "action": model.action_expert}, mot_checkpoint_mixed_attn=True)
    model.dit = model.mot
    model.spatial_perceiver = SpatialGridPoolResampler(
        dim=16, input_grid_hw=(4, 4), output_grid_hw=(2, 2),
    )
    model.proprio_encoder = nn.Linear(3, 8)
    upgrade_mot_candidate_capture(model.mot, layers=(0, 1), video_grid_hw=(3, 2), head_grid_hw=(2, 2))
    model.to(dtype=dtype)
    model.torch_dtype = dtype
    model.initialize_candidate_ema(100)
    batch = sample_batch()
    batch["video"] = torch.randn(2, 4, 2, 6, 4)
    batch["context"] = torch.randn(2, 3, 8)
    batch["vggt_image_is_pad"] = torch.randn(2, 2, 16, 16)
    batch = {key: value.to(dtype) if value.is_floating_point() else value
             for key, value in batch.items()}
    with torch.autocast("cpu", dtype=dtype, enabled=dtype == torch.bfloat16):
        loss, metrics = model.training_loss(batch)
    assert torch.isfinite(loss) and "loss_candidate" in metrics
    loss.backward()
    assert model.video_expert.patch_embedding.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model._candidate_ema.teacher.parameters())
