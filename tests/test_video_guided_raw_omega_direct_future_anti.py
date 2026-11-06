"""Direct behavior, future supervision and checkpoint isolation regressions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fastwam.models.wan22.yrc_fastwam_video_guided_raw_omega_direct_future_anti import (
    FastWAMVideoGuidedRawOmegaDirectFutureAnti as Model,
)
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_raw_omega_future import FastWAMRawOmegaFuture
from fastwam.models.wan22.yrc_mot import MoT
from fastwam.models.wan22.yrc_spatial_local_tokenizers import SpatialRawOmegaTokenizer
from fastwam.models.wan22.yrc_spatial_dit import SpatialDiT
from fastwam.models.wan22.yrc_video_guided_raw_omega import upgrade_mot_to_video_guided_raw_omega


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(8, 8)])
        self.num_heads = 2
        self.attn_head_dim = 4

    def build_video_to_video_mask(self, video_seq_len, video_tokens_per_frame, device):
        mask = torch.ones(video_seq_len, video_seq_len, dtype=torch.bool, device=device)
        mask[:video_tokens_per_frame, video_tokens_per_frame:] = False
        return mask


def make_model():
    model = object.__new__(Model)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.torch_dtype = torch.float32
    model.video_expert = Expert()
    model.proprio_encoder = nn.Linear(2, 8)
    model.spatial_perceiver = SpatialRawOmegaTokenizer(dim=6, input_grid_hw=(4, 4), use_norm=False)
    model.mot = MoT(
        {"video": model.video_expert, "spatial": Expert(), "action": Expert()},
        mot_checkpoint_mixed_attn=False,
    )
    upgrade_mot_to_video_guided_raw_omega(
        model.mot, omega_dim=6, omega_grid_hw=(4, 4), video_grid_hw=(3, 2),
        head_grid_hw=(2, 2), active_layers=(0,), preserve_spatial_mass=False,
        detach_video_attention=True, detach_routing_mass=True, gate_init=0.4,
        device=model.device, dtype=model.torch_dtype,
    )
    model._vgro_capture_depth = 0
    model._vgro_capture_current = False
    model._set_spatial_future_anti_config(
        diversity_weight=0.1, variance_weight=0.05, variance_target=1.0
    )
    model.train_spatial_scheduler = SimpleNamespace(num_train_timesteps=1000)
    return model


def test_mask_preserves_direct_action_and_blocks_future_leakage():
    model = make_model()
    mask = model.build_attention_mask(12, 16, 16, 2, 6, model.device)
    assert mask[-2:, :6].all()
    assert not mask[-2:, 6:44].any()
    assert mask[-2:, -2:].all()
    assert not mask[:12, 12:].any()
    assert not mask[12:28, :12].any()
    assert not mask[12:28, 28:].any()
    assert mask[28:44, :44].all()
    assert not mask[28:44, -2:].any()
    with unittest.TestCase().assertRaisesRegex(ValueError, "raw patches"):
        model.build_attention_mask(12, 8, 16, 2, 6, model.device)


def test_nonzero_readout_matches_direct_in_joint_cached_and_recording():
    torch.manual_seed(3)
    model = make_model().eval()
    mot = model.mot
    mot.set_raw_omega(torch.randn(1, 16, 6))
    q, k, v = [torch.randn(1, 46, 8) for _ in range(3)]
    mask = model.build_attention_mask(12, 16, 16, 2, 6, model.device)
    mot.enable_record(layers=[0])
    joint = mot._mixed_attention(q, k, v, mask, layer_idx=0,
                                expert_order=["video", "spatial", "action"], seq_lens=[12, 32, 2])
    record = mot.get_and_reset_attention_weights()[0]
    assert record["vgro_attn_omega_raw"].shape[-1] == 16
    torch.testing.assert_close(
        record["vgro_routing_mass"],
        record["vgro_attn_video_head"].sum(-1, keepdim=True),
    )
    cached = mot._mixed_attention(
        q[:, -2:], k, v, mask[-2:], layer_idx=0, query_mode="action_only",
        expert_order=["action"], seq_lens=[2],
        key_expert_order=["video", "spatial", "action"], key_seq_lens=[12, 32, 2],
    )
    torch.testing.assert_close(joint[:, -2:], cached)
    # Removing every spatial key/value gives the original Direct computation.
    kept = torch.cat([torch.arange(12), torch.arange(44, 46)])
    direct = mot._mixed_attention(
        q[:, kept], k[:, kept], v[:, kept], mask[kept][:, kept], layer_idx=0,
        expert_order=["video", "action"], seq_lens=[12, 2],
    )
    torch.testing.assert_close(joint[:, -2:], direct[:, -2:])
    # No current/future spatial values or keys can affect action.
    k[:, 12:44] *= 100
    v[:, 12:44] += 100
    perturbed = mot._mixed_attention(
        q, k, v, mask, layer_idx=0,
        expert_order=["video", "spatial", "action"], seq_lens=[12, 32, 2],
    )
    torch.testing.assert_close(joint[:, -2:], perturbed[:, -2:])


def test_future_flow_and_anti_backpropagate_without_target_gradients():
    model = make_model()
    q, k, v = [torch.randn(1, 46, 8, requires_grad=True) for _ in range(3)]
    mask = model.build_attention_mask(12, 16, 16, 2, 6, model.device)
    out = model.mot._mixed_attention(
        q, k, v, mask, layer_idx=0,
        expert_order=["video", "spatial", "action"], seq_lens=[12, 32, 2],
    )
    velocity = out[:, 28:44]
    noisy = torch.randn_like(velocity, requires_grad=True)
    anti, metrics = model._spatial_future_anti_loss(
        noisy_spatial_future=noisy,
        pred_spatial_future_velocity=velocity,
        timestep_spatial=torch.tensor([500.0]),
    )
    (velocity.square().mean() + anti).backward()
    assert noisy.grad is None
    assert v.grad[:, :12].abs().sum() > 0  # Future loss reaches shared video.
    assert q.grad[:, 28:44].abs().sum() > 0
    assert v.grad[:, -2:].count_nonzero() == 0
    assert set(metrics) >= {"loss_spatial_future_diversity", "loss_spatial_future_variance"}


def test_current_memory_survives_future_encoding_and_resets_after_failure():
    model = make_model()
    model.vggt = SimpleNamespace(aggregator=lambda images: ([images], 0))
    current = torch.randn(1, 1, 16, 6)
    future = torch.randn_like(current) + 5
    with unittest.TestCase().assertRaisesRegex(RuntimeError, "test failure"):
        with model._raw_observation():
            curr_tokens = model._encode_vggt_spatial(current)
            with model._raw_observation():
                fut_tokens, identity, count = model._encode_vggt_spatial(future, return_attn=True)
            torch.testing.assert_close(curr_tokens, current[:, 0])
            torch.testing.assert_close(fut_tokens, future[:, 0])
            torch.testing.assert_close(model.mot._vgro_raw_omega, current[:, 0])
            assert count == 16 and identity.shape == (1, 16, 16)
            raise RuntimeError("test failure")
    assert model.mot._vgro_raw_omega is None
    assert model._vgro_capture_depth == 0
    with model._raw_observation():
        model._encode_vggt_spatial(future)
        torch.testing.assert_close(model.mot._vgro_raw_omega, future[:, 0])


def test_inference_wrappers_capture_and_cleanup():
    model = make_model()
    model.vggt = SimpleNamespace(aggregator=lambda images: ([images], 0))
    current = torch.randn(1, 1, 16, 6)

    def parent_infer(self, **kwargs):
        self._encode_vggt_spatial(kwargs["vggt_image_is_pad"])
        assert self.mot._vgro_raw_omega is not None
        return {"action": torch.ones(1)}

    for method in ("infer_action", "infer_joint"):
        with patch.object(FastWAMRawOmegaFuture, method, parent_infer):
            assert "action" in getattr(model, method)(vggt_image_is_pad=current)
            assert model.mot._vgro_raw_omega is None


def test_checkpoint_exact_restore_direct_warmstart_and_corruption():
    with TemporaryDirectory() as directory:
        _check_checkpoint(Path(directory))


def _check_checkpoint(tmp_path):
    model = make_model()
    optimizer = torch.optim.Adam(model.mot.parameters())
    path = tmp_path / "future.pt"
    model.save_checkpoint(path, optimizer=optimizer, step=123)
    restored = make_model()
    payload = restored.load_checkpoint(path, optimizer=torch.optim.Adam(restored.mot.parameters()))
    assert payload["step"] == 123
    for key, value in model.mot.state_dict().items():
        torch.testing.assert_close(value, restored.mot.state_dict()[key])
    direct_payload = {
        "mot": {k: v for k, v in payload["mot"].items() if not k.startswith("mixtures.spatial.")},
        "proprio_encoder": payload["proprio_encoder"], "optimizer": {"invalid": "must be skipped"},
    }
    direct_path = tmp_path / "direct.pt"
    torch.save(direct_payload, direct_path)
    restored.load_checkpoint(direct_path, optimizer=optimizer)
    for key, value in direct_payload["mot"].items():
        torch.testing.assert_close(value, restored.mot.state_dict()[key])
    direct_payload["mot"].pop(next(iter(direct_payload["mot"])))
    torch.save(direct_payload, direct_path)
    with unittest.TestCase().assertRaisesRegex(ValueError, "exact original Direct"):
        restored.load_checkpoint(direct_path)
    payload["spatial_tokenizer"]["head_grid_hw"] = (1, 4)
    torch.save(payload, path)
    with unittest.TestCase().assertRaisesRegex(ValueError, "layout/variant"):
        restored.load_checkpoint(path)


def test_config_factory_forwards_future_losses_and_preserves_old_direct():
    configs = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(version_base=None, config_dir=configs):
        cfg = compose(config_name="train", overrides=[
            "task=robotwin_uncond_3cam_384_1e-4_select_yrc_video_guided_raw_omega_direct_future_anti"
        ])
        old = compose(config_name="train", overrides=[
            "task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_video_guided_raw_omega_direct"
        ])
    assert cfg.batch_size * cfg.gradient_accumulation_steps == 4
    assert "lambda_spatial_future" not in old.model.loss
    assert "spatial_dit_config" not in old.model
    with patch.object(Model, "from_wan22_pretrained", classmethod(lambda cls, **kwargs: kwargs)):
        kwargs = instantiate(cfg.model, device="cpu")
    assert kwargs["loss_lambda_spatial_future"] == 1.0
    assert kwargs["loss_lambda_spatial_future_diversity"] == 0.1
    assert kwargs["loss_lambda_spatial_future_variance"] == 0.05
    assert kwargs["loss_lambda_spatial"] == 0
    assert kwargs["spatial_raw_use_norm"] is False
    assert kwargs["vgro_layers"] == [6, 7, 8, 11, 12]


def test_rejects_mismatched_grid_normalization_and_missing_future():
    with unittest.TestCase().assertRaisesRegex(ValueError, "must equal"):
        Model.from_wan22_pretrained(vgro_omega_grid_hw=(12, 16))
    with unittest.TestCase().assertRaisesRegex(ValueError, "raw Omega targets"):
        Model.from_wan22_pretrained(spatial_raw_use_norm=True)
    with unittest.TestCase().assertRaisesRegex(ValueError, "current and last-frame"):
        make_model().training_loss({"vggt_image_is_pad": torch.zeros(1, 1, 3, 2, 2)})


def test_real_mot_checkpointed_backward_after_raw_cache_cleanup():
    """Exercise real DiT blocks and checkpoint recomputation, not only QKV math."""
    torch.manual_seed(11)
    model = make_model()
    experts = {
        name: SpatialDiT(hidden_dim=8, ffn_dim=16, eps=1e-6,
                         num_heads=2, attn_head_dim=4, num_layers=1)
        for name in ("video", "spatial", "action")
    }
    for expert in experts.values():
        expert.use_gradient_checkpointing = True
    mot = MoT(experts, mot_checkpoint_mixed_attn=True)
    upgrade_mot_to_video_guided_raw_omega(
        mot, omega_dim=6, omega_grid_hw=(4, 4), video_grid_hw=(3, 2),
        head_grid_hw=(2, 2), active_layers=(0,), preserve_spatial_mass=False,
        detach_video_attention=True, detach_routing_mass=True, gate_init=0.4,
        device=model.device, dtype=model.torch_dtype,
    )
    mot.train()
    model.mot = mot
    raw = torch.randn(1, 16, 6)
    tokens = {"video": torch.randn(1, 12, 8), "spatial": torch.randn(1, 32, 8),
              "action": torch.randn(1, 2, 8)}
    pre = {name: experts[name].pre_dit(value) for name, value in tokens.items()}
    kwargs = dict(
        embeds_all=tokens,
        attention_mask=model.build_attention_mask(12, 16, 16, 2, 6, model.device),
        freqs_all={name: value["freqs"] for name, value in pre.items()},
        t_mod_all={name: value["t_mod"] for name, value in pre.items()},
        context_all={},
    )
    with model._raw_observation():
        mot.set_raw_omega(raw)
        output = mot(**kwargs)
    assert mot._vgro_raw_value is None
    loss = output["action"].square().mean() + output["spatial"][:, 16:].square().mean()
    loss.backward()
    grads = {name: p.grad.clone() for name, p in mot.named_parameters() if p.grad is not None}
    key = "video_guided_raw_omega.to_value.weight"
    assert grads[key].abs().sum() > 0
    assert all(torch.isfinite(value).all() for value in grads.values())
    # Compare against the same real forward with checkpointing disabled.
    mot.zero_grad(set_to_none=True)
    mot.mot_checkpoint_mixed_attn = False
    for expert in experts.values():
        expert.use_gradient_checkpointing = False
    with model._raw_observation():
        mot.set_raw_omega(raw)
        reference = mot(**kwargs)
    (reference["action"].square().mean() + reference["spatial"][:, 16:].square().mean()).backward()
    for name, parameter in mot.named_parameters():
        if name in grads:
            torch.testing.assert_close(parameter.grad, grads[name])


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(function)
        for name, function in globals().items()
        if name.startswith("test_") and callable(function)
    )


if __name__ == "__main__":
    unittest.main()
