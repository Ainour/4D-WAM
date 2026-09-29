import torch
import torch.nn as nn

from fastwam.models.wan22.yrc_complementary_omega import (
    ComplementaryBranchFusion,
    SpatialGridPoolResampler,
    upgrade_mot_to_complementary_omega,
)
from fastwam.models.wan22.yrc_mot import MoT


def test_grid_pool_keeps_2d_assignment_and_shape():
    module = SpatialGridPoolResampler(
        dim=4, input_grid_hw=(6, 8), output_grid_hw=(2, 4), use_norm=False
    )
    x = torch.arange(2 * 48 * 4, dtype=torch.float32).reshape(2, 48, 4)
    out, mapping = module(x, return_attn=True)
    assert out.shape == (2, 8, 4)
    assert mapping.shape == (2, 8, 48)
    torch.testing.assert_close(mapping.sum(dim=-1), torch.ones(2, 8))
    expected = torch.einsum("bmn,bnd->bmd", mapping, x)
    torch.testing.assert_close(out, expected)


def test_grid_pool_rejects_unknown_geometry():
    module = SpatialGridPoolResampler(
        dim=4, input_grid_hw=(6, 8), output_grid_hw=(2, 4), use_norm=False
    )
    try:
        module(torch.randn(1, 47, 4))
    except ValueError as exc:
        assert "does not match configured 2-D grid" in str(exc)
    else:
        raise AssertionError("Expected a geometry mismatch to fail loudly")


def test_complementary_branch_is_exact_zero_init_noop():
    module = ComplementaryBranchFusion(head_dim=8, dropout_p=0.0).eval()
    q = torch.randn(2, 3, 5, 8)
    kv = torch.randn(2, 3, 7, 8)
    ks = torch.randn(2, 3, 11, 8)
    correction, info = module(q, kv, kv, ks, ks)
    torch.testing.assert_close(correction, torch.zeros_like(correction))
    assert info["gate_video"].shape == (2, 3, 5)
    assert info["gate_spatial"].shape == (2, 3, 5)
    assert info["attn_video"].shape == (2, 3, 5, 7)
    assert info["attn_spatial"].shape == (2, 3, 5, 11)


class _TinyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity()])
        self.num_heads = 2
        self.attn_head_dim = 4


def test_upgraded_mot_joint_and_cached_action_shapes_are_safe():
    mot = MoT({"video": _TinyExpert(), "spatial": _TinyExpert(), "action": _TinyExpert()}, False)
    upgrade_mot_to_complementary_omega(
        mot, dropout_p=0.0, device=torch.device("cpu"), dtype=torch.float32
    )
    mot.eval()
    mot.set_complementary_layout(
        video_len=5, spatial_curr_len=3, spatial_future_len=3, action_len=2, first_frame_len=2
    )
    total = 13
    q = torch.randn(1, total, 8)
    k = torch.randn(1, total, 8)
    v = torch.randn(1, total, 8)
    mask = torch.ones(total, total, dtype=torch.bool)
    joint = mot._mixed_attention(q, k, v, mask, layer_idx=0)
    assert joint.shape == q.shape

    cached = mot._mixed_attention(q[:, -2:], k, v, mask[-2:], layer_idx=0)
    assert cached.shape == (1, 2, 8)
    assert mot._co_last_metrics["metric_co_correction_rms"] == 0.0
