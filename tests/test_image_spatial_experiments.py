from pathlib import Path

import torch
import torch.nn as nn
import yaml

from fastwam.models.wan22.yrc_image_spatial_experiments import (
    CommonPrivateLayer,
    CrossModalPredictionObjective,
    DisagreementRefinementLayer,
    PredictionLevelFusion,
    RawOmegaRelationEncoder,
    upgrade_common_private,
    upgrade_disagreement_refinement,
    upgrade_prediction_level,
)
from fastwam.models.wan22.yrc_mot import MoT


def test_mix5_tasks_match_the_128_latent_warm_start():
    root = Path(__file__).resolve().parents[1]
    variants = (
        "prediction_level_fusion",
        "common_private",
        "disagreement_refinement",
        "spatial_relations",
        "cross_modal_prediction",
    )
    prefix = "robotwin_uncond_3cam_384_1e-4_select_yrc_"
    for variant in variants:
        path = root / "configs" / "task" / f"{prefix}{variant}.yaml"
        config = yaml.safe_load(path.read_text())
        assert config["model"]["spatial_perceiver_num_latents"] == 128


def test_prediction_level_fusion_is_zero_init_noop():
    module = PredictionLevelFusion(hidden_dim=8, action_dim=3, expert_hidden=16).eval()
    action = torch.randn(2, 5, 8)
    video = torch.randn_like(action)
    spatial = torch.randn_like(action)
    base = torch.randn(2, 5, 3)
    out, info = module(action, video, spatial, base)
    torch.testing.assert_close(out, base)
    torch.testing.assert_close(info["prediction_weight_video"], torch.full((2, 5), 0.5))
    torch.testing.assert_close(info["prediction_weight_spatial"], torch.full((2, 5), 0.5))


def test_common_private_and_disagreement_are_zero_init_noops():
    q = torch.randn(2, 3, 5, 8)
    video = torch.randn_like(q)
    spatial = torch.randn_like(q)
    cp = CommonPrivateLayer(8).eval()
    dr = DisagreementRefinementLayer(8).eval()
    cp_out, cp_info = cp(q, video, spatial)
    dr_out, dr_info = dr(q, video, spatial)
    torch.testing.assert_close(cp_out, torch.zeros_like(cp_out))
    torch.testing.assert_close(dr_out, torch.zeros_like(dr_out))
    assert torch.isfinite(cp_info["decorrelation_loss"])
    assert torch.all((dr_info["disagreement"] >= 0) & (dr_info["disagreement"] <= 1))


def test_raw_relation_encoder_preserves_input_at_initialization():
    module = RawOmegaRelationEncoder(dim=8, grid_hw=(4, 6), hidden_dim=12).eval()
    raw = torch.randn(2, 24, 8)
    out, rms = module(raw)
    torch.testing.assert_close(out, raw)
    assert rms.item() == 0.0


def test_raw_relation_encoder_casts_vggt_float_to_model_dtype():
    module = RawOmegaRelationEncoder(dim=8, grid_hw=(4, 6), hidden_dim=12).to(
        dtype=torch.bfloat16
    )
    raw = torch.randn(1, 24, 8, dtype=torch.float32)
    out, _ = module(raw)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), raw.to(torch.bfloat16).float())


def test_cross_modal_prediction_objective_is_finite_and_differentiable():
    module = CrossModalPredictionObjective(12, 8, shared_dim=6)
    video = torch.randn(4, 10, 12, requires_grad=True)
    spatial = torch.randn(4, 7, 8, requires_grad=True)
    loss, parts = module(video, spatial, first_frame_len=5)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())
    loss.backward()
    assert video.grad is not None
    assert spatial.grad is not None


class _TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.o = nn.Linear(8, 4, bias=False)


class _TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _TinyAttention()


class _TinyExpert(nn.Module):
    def __init__(self, action=False):
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock()])
        self.num_heads = 2
        self.attn_head_dim = 4
        if action:
            self.hidden_dim = 4
            self.action_dim = 2
            self.head = nn.Linear(4, 2)


def _tiny_mot():
    return MoT(
        {
            "video": _TinyExpert(),
            "spatial": _TinyExpert(),
            "action": _TinyExpert(action=True),
        },
        mot_checkpoint_mixed_attn=False,
    )


def _exercise_joint_and_cached(mot):
    mot.eval()
    mot.set_image_spatial_layout(
        video_len=5,
        spatial_curr_len=3,
        spatial_future_len=3,
        action_len=2,
        first_frame_len=2,
    )
    total = 13
    q = torch.randn(1, total, 8)
    k = torch.randn(1, total, 8)
    v = torch.randn(1, total, 8)
    mask = torch.ones(total, total, dtype=torch.bool)
    joint = mot._mixed_attention(q, k, v, mask, layer_idx=0)
    cached = mot._mixed_attention(q[:, -2:], k, v, mask[-2:], layer_idx=0)
    assert joint.shape == (1, total, 8)
    assert cached.shape == (1, 2, 8)


def test_action_layout_variants_support_joint_and_cached_paths():
    cp = _tiny_mot()
    upgrade_common_private(cp, device=torch.device("cpu"), dtype=torch.float32)
    _exercise_joint_and_cached(cp)

    dr = _tiny_mot()
    upgrade_disagreement_refinement(dr, device=torch.device("cpu"), dtype=torch.float32)
    _exercise_joint_and_cached(dr)

    prediction = _tiny_mot()
    upgrade_prediction_level(
        prediction, expert_hidden=8, device=torch.device("cpu"), dtype=torch.float32
    )
    _exercise_joint_and_cached(prediction)
    action = prediction.mixtures["action"]
    base_tokens = torch.randn(1, 2, 4)
    base = action.head(base_tokens)
    out = action.post_dit(base_tokens, {})
    torch.testing.assert_close(out, base)
