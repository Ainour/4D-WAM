import pytest
import torch
import torch.nn as nn

from fastwam.models.wan22.yrc_image_spatial_fusion_recommendations import (
    FusionRecommendationBank,
    depth_to_head_geometry,
    upgrade_mot_with_fusion_recommendation,
)
from fastwam.models.wan22.yrc_fastwam_image_spatial_fusion_recommendations import (
    FastWAMPointAligned3DFusion,
)
from fastwam.models.wan22.yrc_mot import MoT


KINDS = (
    "fusion_tokens",
    "bilinear",
    "bidirectional_coattention",
    "multiscale_deformable",
    "point3d",
)


def _inputs():
    torch.manual_seed(7)
    q = torch.randn(2, 3, 5, 8)
    video_k = torch.randn(2, 3, 80, 8)
    video_v = torch.randn_like(video_k)
    spatial_k = torch.randn(2, 3, 7, 8)
    spatial_v = torch.randn_like(spatial_k)
    geometry = torch.randn(2, 80, 4)
    return q, video_k, video_v, spatial_k, spatial_v, geometry


@pytest.mark.parametrize("kind", KINDS)
def test_legacy_warm_start_is_exact_noop(kind):
    bank = FusionRecommendationBank(
        kind=kind,
        num_layers=1,
        num_heads=3,
        head_dim=8,
        fusion_tokens=4,
        bilinear_rank=3,
        deformable_points=2,
    )
    out = bank.layers[0](*_inputs())
    assert out.shape == (2, 3, 5, 8)
    torch.testing.assert_close(out, torch.zeros_like(out))


@pytest.mark.parametrize("kind", KINDS)
def test_each_operator_becomes_nontrivial_after_residual_is_enabled(kind):
    bank = FusionRecommendationBank(
        kind=kind,
        num_layers=1,
        num_heads=3,
        head_dim=8,
        fusion_tokens=4,
        bilinear_rank=3,
        deformable_points=2,
    )
    layer = bank.layers[0]
    torch.nn.init.eye_(layer.out.weight)
    out = layer(*_inputs())
    assert torch.isfinite(out).all()
    assert out.abs().sum() > 0


def test_point3d_fails_loudly_without_geometry():
    bank = FusionRecommendationBank(
        kind="point3d",
        num_layers=1,
        num_heads=3,
        head_dim=8,
        fusion_tokens=4,
        bilinear_rank=3,
        deformable_points=2,
    )
    args = list(_inputs())
    args[-1] = None
    with pytest.raises(RuntimeError, match="requires VGGT-Omega depth"):
        bank.layers[0](*args)


def test_depth_is_converted_to_finite_aligned_8x10_geometry():
    depth = torch.rand(2, 1, 32, 48, 1) + 0.1
    confidence = torch.rand(2, 1, 32, 48) + 1.0
    fov_hw = torch.tensor([[1.0, 1.2], [0.8, 1.1]])
    geometry = depth_to_head_geometry(depth, confidence, fov_hw=fov_hw)
    assert geometry.shape == (2, 80, 4)
    assert torch.isfinite(geometry).all()


class _FakeAggregator(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4)

    def forward(self, images):
        tokens = self.norm(images.reshape(images.shape[0], 1, -1, 4))
        return [tokens], 0


class _FakeDenseHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4)

    def forward(self, aggregated, *, images, patch_token_start):
        self.norm(aggregated[-1])
        batch = images.shape[0]
        depth = torch.ones(batch, 1, 8, 10, 1, device=images.device)
        confidence = torch.ones(batch, 1, 8, 10, device=images.device)
        return depth, confidence


class _FakeCameraHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4)

    def forward(self, aggregated, *, patch_token_start):
        features = self.norm(aggregated[-1]).mean(dim=(2, 3))
        pose = torch.zeros(features.shape[0], 1, 9, device=features.device)
        pose[..., 7:9] = 1.0
        return pose


class _FakeVGGT(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = _FakeAggregator()
        self.dense_head = _FakeDenseHead()
        self.camera_head = _FakeCameraHead()


class _FakePerceiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.latents = nn.Parameter(torch.zeros(1, 4, dtype=torch.bfloat16))

    def forward(self, spatial_raw, return_attn=False):
        output = spatial_raw[:, :1].to(dtype=self.latents.dtype)
        if return_attn:
            attention = torch.ones(
                output.shape[0], 1, spatial_raw.shape[1], device=output.device
            )
            return output, attention
        return output


def test_point3d_geometry_path_restores_vggt_fp32_after_bf16_conversion():
    model = FastWAMPointAligned3DFusion.__new__(FastWAMPointAligned3DFusion)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.torch_dtype = torch.bfloat16
    model.vggt = _FakeVGGT().to(dtype=torch.bfloat16)
    model.spatial_perceiver = _FakePerceiver()
    model._fusion_capture_geometry = True
    model._fusion_geometry = None

    output = model._encode_vggt_spatial(
        torch.randn(2, 2, 5, 8, dtype=torch.bfloat16)
    )

    assert output.dtype == torch.bfloat16
    assert model._fusion_geometry.shape == (2, 80, 4)
    assert model._fusion_capture_geometry is False
    assert all(parameter.dtype == torch.float32 for parameter in model.vggt.parameters())


@pytest.mark.parametrize("kind", KINDS)
def test_joint_and_cached_action_paths_use_the_same_fusion(kind, monkeypatch):
    mot = MoT.__new__(MoT)
    nn.Module.__init__(mot)
    mot.num_layers = 1
    mot.num_heads = 2
    mot.attn_head_dim = 4
    upgrade_mot_with_fusion_recommendation(
        mot,
        kind=kind,
        fusion_tokens=4,
        bilinear_rank=3,
        deformable_points=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    mot.set_fusion_layout(
        video_len=120,
        spatial_curr_len=7,
        spatial_future_len=7,
        action_len=5,
        first_frame_len=120,
    )
    if kind == "point3d":
        mot.set_point_geometry(torch.randn(2, 80, 4))
    torch.nn.init.eye_(mot.fusion_recommendation.layers[0].out.weight)
    monkeypatch.setattr(
        MoT,
        "_mixed_attention",
        lambda self, q_cat, k_cat, v_cat, attention_mask, **kwargs: torch.zeros_like(q_cat),
    )
    total = 120 + 7 + 7 + 5
    q_joint = torch.randn(2, total, 8)
    k = torch.randn(2, total, 8)
    v = torch.randn_like(k)
    mask = torch.ones(total, total, dtype=torch.bool)
    mot._reset_ifr()
    joint = mot._mixed_attention(q_joint, k, v, mask)[:, -5:]
    mot._reset_ifr()
    cached = mot._mixed_attention(q_joint[:, -5:], k, v, mask[-5:])
    torch.testing.assert_close(joint, cached)


def test_fusion_variant_forwards_actual_layer_metadata_to_mot(monkeypatch):
    """Recorder must not collapse every fusion layer into layer zero."""
    mot = MoT.__new__(MoT)
    nn.Module.__init__(mot)
    mot.num_layers = 2
    mot.num_heads = 2
    mot.attn_head_dim = 4
    upgrade_mot_with_fusion_recommendation(
        mot,
        kind="multiscale_deformable",
        deformable_points=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    seen = []

    def fake_base(self, q_cat, k_cat, v_cat, attention_mask, **metadata):
        seen.append(metadata)
        return torch.zeros_like(q_cat)

    monkeypatch.setattr(MoT, "_mixed_attention", fake_base)
    q = torch.randn(1, 3, 8)
    mask = torch.ones(3, 3, dtype=torch.bool)
    mot._mixed_attention(
        q, q, q, mask, layer_idx=7, expert_order=["action"],
        seq_lens=[3], query_mode="action_only",
        key_expert_order=["video", "action"], key_seq_lens=[1, 2],
    )
    assert seen[0]["layer_idx"] == 7
    assert seen[0]["query_mode"] == "action_only"
    assert seen[0]["key_expert_order"] == ["video", "action"]
    assert seen[0]["key_seq_lens"] == [1, 2]
