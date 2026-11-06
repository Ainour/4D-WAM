"""Layer-only AS Copy ablation: configuration and joint/cached math checks."""

from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch import nn

from fastwam.models.wan22.yrc_action_spatial_attn_middle_copy import (
    upgrade_mot_to_action_spatial_middle_copy,
)
from fastwam.models.wan22.yrc_mot import MoT


TASK_PREFIX = "robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_"
CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def test_all_preserve_mass_config_changes_only_layer_coverage():
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        middle = compose("train", overrides=[f"task={TASK_PREFIX}as_copy_grid_middle"])
        all_layers = compose(
            "train", overrides=[f"task={TASK_PREFIX}as_copy_grid_all_preserve_mass"]
        )
    middle = OmegaConf.to_container(middle, resolve=False)
    all_layers = OmegaConf.to_container(all_layers, resolve=False)
    assert all_layers["model"].pop("as_copy_middle_layers") == list(range(30))
    middle["model"].pop("as_copy_middle_layers")
    assert middle == all_layers


class _TinyExpert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(30))
        self.num_heads = 2
        self.attn_head_dim = 4


def test_every_layer_preserves_mass_and_matches_cached_output():
    _check_all_layer_attention(copy_scale=1.0)


def test_zero_scale_keeps_native_attention_and_gradients():
    _check_all_layer_attention(copy_scale=0.0)


def _check_all_layer_attention(copy_scale: float):
    torch.manual_seed(72)
    mot = MoT({name: _TinyExpert() for name in ("video", "spatial", "action")}, False)
    upgrade_mot_to_action_spatial_middle_copy(
        mot,
        middle_layers=range(30),
        video_grid_hw=(3, 2),
        head_grid_hw=(2, 2),
        omega_grid_hw=(4, 4),
        copy_scale=copy_scale,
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
    q, k, v = [torch.randn(1, 16, 8, requires_grad=True) for _ in range(3)]
    mask = torch.ones(16, 16, dtype=torch.bool)
    mask[-2:, 10:14] = False  # Action cannot read spatial future.
    qh, kh, vh = [x.view(1, 16, 2, 4).transpose(1, 2) for x in (q, k, v)]
    native_weights = ((qh @ kh.transpose(-1, -2)) / 2).masked_fill(
        ~mask, float("-inf")
    ).softmax(-1)
    native_spatial = native_weights[:, :, -2:, 6:10]
    head = native_weights[:, :, -2:, :4]
    target = head / head.sum(-1, keepdim=True) * native_spatial.sum(-1, keepdim=True)
    effective = native_spatial + copy_scale * (target - native_spatial)
    torch.testing.assert_close(effective.sum(-1), native_spatial.sum(-1))
    expected_weights = native_weights.clone()
    expected_weights[:, :, -2:, 6:10] = effective
    expected = (expected_weights @ vh).transpose(1, 2).reshape(1, 16, 8)
    native = (native_weights @ vh).transpose(1, 2).reshape(1, 16, 8)
    if copy_scale:
        assert not torch.allclose(expected[:, -2:], native[:, -2:])

    for layer in range(30):
        joint = mot._mixed_attention(q, k, v, mask, layer_idx=layer)
        cached = mot._mixed_attention(q[:, -2:], k, v, mask[-2:], layer_idx=layer)
        torch.testing.assert_close(joint, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(cached, joint[:, -2:], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(joint[:, :-2], native[:, :-2], atol=1e-6, rtol=1e-5)

    # The oracle also checks the training gradient, not just forward agreement.
    actual_grads = torch.autograd.grad(joint.square().sum(), (q, k, v), retain_graph=True)
    expected_grads = torch.autograd.grad(expected.square().sum(), (q, k, v))
    for actual, reference in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-4)
