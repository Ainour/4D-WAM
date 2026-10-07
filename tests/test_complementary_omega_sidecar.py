import torch
import torch.nn as nn

from fastwam.models.wan22.yrc_complementary_omega_sidecar import (
    BRANCH_NAMES,
    CameraAwareOmegaSidecar,
    RawOmegaCoarseToFine,
    upgrade_mot_to_complementary_omega_sidecar,
)
from fastwam.models.wan22.yrc_mot import MoT


def _small_sidecar(enabled=(True, True, True, True, True)):
    return CameraAwareOmegaSidecar(
        omega_dim=6,
        num_layers=1,
        num_heads=2,
        head_dim=4,
        omega_input_hw=(4, 4),
        omega_coarse_hw=(2, 2),
        video_grid_hw=(3, 2),
        video_head_rows=2,
        video_wrist_split_col=1,
        dropout_p=0.0,
        enabled_branches=enabled,
    )


def test_raw_omega_routes_coarse_and_reads_normalized_raw_weights():
    module = RawOmegaCoarseToFine(
        omega_dim=6,
        inner_dim=8,
        num_heads=2,
        input_grid_hw=(4, 4),
        coarse_grid_hw=(2, 2),
    )
    encoded = module.encode(torch.randn(2, 16, 6))
    q = torch.randn(2, 2, 3, 4)
    out, coarse, raw = module.read(q, encoded)
    assert out.shape == (2, 2, 3, 4)
    assert coarse.shape == (2, 2, 3, 4)
    assert raw.shape == (2, 2, 3, 16)
    torch.testing.assert_close(coarse.sum(dim=-1), torch.ones(2, 2, 3))
    torch.testing.assert_close(raw.sum(dim=-1), torch.ones(2, 2, 3))


def test_camera_partition_and_all_sidecar_diagnostics():
    module = _small_sidecar().eval()
    assert module.head_indices.tolist() == [0, 1, 2, 3]
    assert module.left_indices.tolist() == [4]
    assert module.right_indices.tolist() == [5]

    q = torch.randn(2, 2, 3, 4)
    video_k = torch.randn(2, 2, 6, 4)
    video_v = torch.randn(2, 2, 6, 4)
    omega = module.encode_omega(torch.randn(2, 16, 6))
    correction, info = module(
        layer_idx=0,
        q=q,
        first_frame_k=video_k,
        first_frame_v=video_v,
        omega_encoded=omega,
    )
    torch.testing.assert_close(correction, torch.zeros_like(correction))
    assert info["gates"].shape == (2, 2, 3, len(BRANCH_NAMES))
    assert info["attn_video_head"].shape[-1] == 4
    assert info["attn_video_left"].shape[-1] == 1
    assert info["attn_video_right"].shape[-1] == 1
    assert info["attn_omega_coarse"].shape[-1] == 4
    assert info["attn_omega_raw"].shape[-1] == 16
    assert torch.all((info["agreement"] >= 0) & (info["agreement"] <= 1.00001))


def test_branch_switches_zero_disabled_gates():
    module = _small_sidecar(enabled=(True, False, False, True, False)).eval()
    correction, info = module(
        layer_idx=0,
        q=torch.randn(1, 2, 2, 4),
        first_frame_k=torch.randn(1, 2, 6, 4),
        first_frame_v=torch.randn(1, 2, 6, 4),
        omega_encoded=module.encode_omega(torch.randn(1, 16, 6)),
    )
    assert correction.shape == (1, 2, 2, 4)
    torch.testing.assert_close(info["gates"][..., 1], torch.zeros_like(info["gates"][..., 1]))
    torch.testing.assert_close(info["gates"][..., 2], torch.zeros_like(info["gates"][..., 2]))
    torch.testing.assert_close(info["gates"][..., 4], torch.zeros_like(info["gates"][..., 4]))


class _TinyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity()])
        self.num_heads = 2
        self.attn_head_dim = 4


def _upgraded_mot():
    mot = MoT(
        {"video": _TinyExpert(), "spatial": _TinyExpert(), "action": _TinyExpert()},
        mot_checkpoint_mixed_attn=False,
    )
    upgrade_mot_to_complementary_omega_sidecar(
        mot,
        omega_dim=6,
        omega_input_hw=(4, 4),
        omega_coarse_hw=(2, 2),
        video_grid_hw=(3, 2),
        video_head_rows=2,
        video_wrist_split_col=1,
        dropout_p=0.0,
        enabled_branches=(True, True, True, True, True),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    mot.set_complementary_sidecar_layout(
        video_len=6,
        spatial_curr_len=2,
        spatial_future_len=2,
        action_len=2,
        first_frame_len=6,
    )
    mot.set_raw_omega_sidecar(torch.randn(1, 16, 6))
    return mot


def test_zero_init_sidecar_preserves_stock_joint_and_cached_outputs():
    mot = _upgraded_mot().eval()
    q = torch.randn(1, 12, 8)
    k = torch.randn(1, 12, 8)
    v = torch.randn(1, 12, 8)
    mask = torch.ones(12, 12, dtype=torch.bool)

    expected_joint = MoT._mixed_attention(mot, q, k, v, mask, layer_idx=0)
    actual_joint = mot._mixed_attention(q, k, v, mask, layer_idx=0)
    torch.testing.assert_close(actual_joint, expected_joint, rtol=0, atol=0)

    expected_cached = MoT._mixed_attention(mot, q[:, -2:], k, v, mask[-2:], layer_idx=0)
    actual_cached = mot._mixed_attention(q[:, -2:], k, v, mask[-2:], layer_idx=0)
    torch.testing.assert_close(actual_cached, expected_cached, rtol=0, atol=0)
    assert mot._cos_last_metrics["metric_cos_correction_rms"] == 0.0


def test_zero_init_projection_receives_first_step_gradient():
    module = _small_sidecar().train()
    correction, _ = module(
        layer_idx=0,
        q=torch.randn(1, 2, 2, 4),
        first_frame_k=torch.randn(1, 2, 6, 4),
        first_frame_v=torch.randn(1, 2, 6, 4),
        omega_encoded=module.encode_omega(torch.randn(1, 16, 6)),
    )
    correction.sum().backward()
    grads = [module.layers[0].out_proj[name].weight.grad for name in BRANCH_NAMES]
    assert all(grad is not None for grad in grads)
    assert any(torch.count_nonzero(grad).item() > 0 for grad in grads)


def test_sidecar_maps_are_attached_to_stock_attention_record():
    mot = _upgraded_mot().eval()
    mot.enable_record(layers=[0])
    q = torch.randn(1, 12, 8)
    k = torch.randn(1, 12, 8)
    v = torch.randn(1, 12, 8)
    mot._mixed_attention(
        q,
        k,
        v,
        torch.ones(12, 12, dtype=torch.bool),
        layer_idx=0,
        expert_order=["video", "spatial", "action"],
        seq_lens=[6, 4, 2],
    )
    records = mot.get_and_reset_attention_weights()
    assert len(records) == 1
    record = records[0]
    assert tuple(record["cos_branch_names"]) == BRANCH_NAMES
    assert record["cos_gates"].shape == (1, 2, 2, 5)
    assert record["cos_omega_raw_attn"].shape == (1, 2, 2, 16)
    assert record["cos_video_head_attn"].shape == (1, 2, 2, 4)
