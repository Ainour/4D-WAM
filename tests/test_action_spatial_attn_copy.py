import torch
import torch.nn as nn

from fastwam.models.wan22.yrc_action_spatial_attn_copy import (
    copy_head_attention_to_spatial,
    extract_head_grid_attention,
    patch_attention_to_perceiver_latents,
    resize_attention_2d_mass_preserving,
    upgrade_mot_to_action_spatial_copy,
)
from fastwam.models.wan22.yrc_action_spatial_attn_middle_copy import (
    match_video_distribution_to_spatial_mass,
    upgrade_mot_to_action_spatial_middle_copy,
)
from fastwam.models.wan22.yrc_attention_projection_v2 import _build_as_copy_validation
from fastwam.models.wan22.yrc_mot import MoT


def test_head_camera_is_top_eight_rows_of_robotwin_grid():
    full = torch.arange(120, dtype=torch.float32).reshape(1, 1, 1, 120)
    head = extract_head_grid_attention(
        full, video_grid_hw=(12, 10), head_grid_hw=(8, 10)
    )
    torch.testing.assert_close(head.flatten(), torch.arange(80, dtype=torch.float32))


def test_2d_resize_and_perceiver_transport_preserve_mass():
    head = torch.rand(2, 3, 4, 80)
    patch = resize_attention_2d_mass_preserving(
        head, source_hw=(8, 10), target_hw=(24, 32)
    )
    torch.testing.assert_close(patch.sum(-1), head.sum(-1), rtol=1e-5, atol=1e-6)

    l2p = torch.rand(2, 7, 24 * 32)
    latent = patch_attention_to_perceiver_latents(patch, l2p)
    torch.testing.assert_close(latent.sum(-1), head.sum(-1), rtol=1e-5, atol=1e-6)


def test_grid_copy_is_exact_and_perceiver_copy_has_expected_shape():
    first_frame = torch.rand(1, 2, 3, 120)
    grid, head = copy_head_attention_to_spatial(
        first_frame,
        mode="grid",
        spatial_len=80,
        video_grid_hw=(12, 10),
        head_grid_hw=(8, 10),
        omega_grid_hw=(24, 32),
        latent_to_patch=None,
    )
    torch.testing.assert_close(grid, head)

    l2p = torch.rand(1, 11, 24 * 32)
    perceiver, _ = copy_head_attention_to_spatial(
        first_frame,
        mode="perceiver",
        spatial_len=11,
        video_grid_hw=(12, 10),
        head_grid_hw=(8, 10),
        omega_grid_hw=(24, 32),
        latent_to_patch=l2p,
    )
    assert perceiver.shape == (1, 2, 3, 11)
    torch.testing.assert_close(
        perceiver.sum(-1), head.sum(-1), rtol=1e-5, atol=1e-6
    )


class _TinyExpert(nn.Module):
    def __init__(self, num_layers=1):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(num_layers)])
        self.num_heads = 2
        self.attn_head_dim = 4


def test_copy_mot_masks_native_as_and_supports_joint_and_cached_shapes():
    mot = MoT(
        {"video": _TinyExpert(), "spatial": _TinyExpert(), "action": _TinyExpert()},
        False,
    )
    upgrade_mot_to_action_spatial_copy(
        mot,
        mode="grid",
        video_grid_hw=(3, 2),
        head_grid_hw=(2, 2),
        omega_grid_hw=(4, 4),
    )
    mot.eval()
    mot.set_as_copy_layout(
        video_len=6,
        spatial_curr_len=4,
        spatial_future_len=4,
        action_len=2,
        first_frame_len=6,
        latent_to_patch=None,
    )
    total = 16
    q = torch.randn(1, total, 8)
    k = torch.randn(1, total, 8)
    v = torch.randn(1, total, 8)
    mask = torch.ones(total, total, dtype=torch.bool)
    mask[-2:, 6:10] = False
    joint = mot._mixed_attention(q, k, v, mask, layer_idx=0)
    assert joint.shape == q.shape

    cached = mot._mixed_attention(q[:, -2:], k, v, mask[-2:], layer_idx=0)
    assert cached.shape == (1, 2, 8)
    assert mot._as_copy_last_metrics["metric_as_copy_head_mass"] > 0.0


def test_copy_layout_rejects_wrong_video_grid():
    mot = MoT(
        {"video": _TinyExpert(), "spatial": _TinyExpert(), "action": _TinyExpert()},
        False,
    )
    upgrade_mot_to_action_spatial_copy(
        mot,
        mode="grid",
        video_grid_hw=(12, 10),
        head_grid_hw=(8, 10),
        omega_grid_hw=(24, 32),
    )
    try:
        mot.set_as_copy_layout(
            video_len=119,
            spatial_curr_len=80,
            spatial_future_len=80,
            action_len=2,
            first_frame_len=119,
            latent_to_patch=None,
        )
    except ValueError as exc:
        assert "tokens_per_frame" in str(exc)
    else:
        raise AssertionError("Expected camera-grid mismatch to fail loudly")


def test_grid_copy_visual_validation_is_exact():
    head = torch.rand(1, 2, 6, 80)
    info = {
        "as_copy_attn_video_head": head,
        "as_copy_attn_spatial": head.clone(),
        "as_copy_mode": "grid",
    }
    validation = _build_as_copy_validation(
        info,
        latent_to_patch=torch.rand(80, 16).numpy(),
        patch_grid_hw=(4, 4),
        head_grid_hw=(8, 10),
        head_idx=None,
    )
    assert validation is not None
    for values in validation["groups"].values():
        assert values["mass_abs_error"] < 1e-6
        assert values["max_abs_error"] < 1e-7
        assert values["agreement"]["cosine_similarity"] > 0.999999


def test_middle_copy_uses_video_distribution_and_preserves_spatial_mass():
    video = torch.rand(2, 3, 4, 6)
    native = torch.rand(2, 3, 4, 6)
    copied = match_video_distribution_to_spatial_mass(video, native)

    torch.testing.assert_close(copied.sum(-1), native.sum(-1))
    torch.testing.assert_close(
        copied / copied.sum(-1, keepdim=True),
        video / video.sum(-1, keepdim=True),
    )


def test_middle_copy_changes_only_selected_layers_for_joint_and_cached_attention():
    mot = MoT(
        {
            "video": _TinyExpert(num_layers=3),
            "spatial": _TinyExpert(num_layers=3),
            "action": _TinyExpert(num_layers=3),
        },
        False,
    )
    upgrade_mot_to_action_spatial_middle_copy(
        mot,
        middle_layers=(1,),
        video_grid_hw=(3, 2),
        head_grid_hw=(2, 2),
        omega_grid_hw=(4, 4),
    )
    mot.eval()
    mot.set_as_copy_layout(
        video_len=6,
        spatial_curr_len=4,
        spatial_future_len=4,
        action_len=2,
        first_frame_len=6,
        latent_to_patch=None,
    )
    total = 16
    q = torch.randn(1, total, 8)
    k = torch.randn(1, total, 8)
    v = torch.randn(1, total, 8)
    mask = torch.zeros(total, total, dtype=torch.bool)
    mask[-2:, :6] = True
    mask[-2:, 6:10] = True
    mask[-2:, -2:] = True
    mask[:-2, :] = True

    native = MoT._mixed_attention(mot, q, k, v, mask, layer_idx=0)
    outside = mot._mixed_attention(q, k, v, mask, layer_idx=0)
    torch.testing.assert_close(outside, native)

    middle = mot._mixed_attention(q, k, v, mask, layer_idx=1)
    assert not torch.allclose(middle[:, -2:], native[:, -2:])
    torch.testing.assert_close(middle[:, :-2], native[:, :-2])

    cached_native = MoT._mixed_attention(
        mot, q[:, -2:], k, v, mask[-2:], layer_idx=1
    )
    cached_middle = mot._mixed_attention(
        q[:, -2:], k, v, mask[-2:], layer_idx=1
    )
    assert not torch.allclose(cached_middle, cached_native)


def test_middle_copy_rejects_invalid_layers():
    mot = MoT(
        {"video": _TinyExpert(), "spatial": _TinyExpert(), "action": _TinyExpert()},
        False,
    )
    try:
        upgrade_mot_to_action_spatial_middle_copy(
            mot,
            middle_layers=(1,),
            video_grid_hw=(3, 2),
            head_grid_hw=(2, 2),
            omega_grid_hw=(4, 4),
        )
    except ValueError as exc:
        assert "invalid indices" in str(exc)
    else:
        raise AssertionError("Expected an out-of-range middle layer to fail loudly")
