import torch
import torch.nn as nn

from fastwam.models.wan22.yrc_mot import MoT
from fastwam.models.wan22.yrc_video_guided_raw_omega import (
    VideoGuidedRawOmegaReadout,
    head_to_raw_attention,
    upgrade_mot_to_video_guided_raw_omega,
)


class _TinyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity()])
        self.num_heads = 2
        self.attn_head_dim = 4


def _make_mot(*, with_spatial: bool, preserve_spatial_mass: bool):
    mixtures = {"video": _TinyExpert()}
    if with_spatial:
        mixtures["spatial"] = _TinyExpert()
    mixtures["action"] = _TinyExpert()
    mot = MoT(mixtures, mot_checkpoint_mixed_attn=False)
    upgrade_mot_to_video_guided_raw_omega(
        mot,
        omega_dim=6,
        omega_grid_hw=(4, 4),
        video_grid_hw=(3, 2),
        head_grid_hw=(2, 2),
        active_layers=(0,),
        preserve_spatial_mass=preserve_spatial_mass,
        detach_video_attention=True,
        detach_routing_mass=True,
        gate_init=0.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    mot.set_raw_omega(torch.randn(1, 16, 6))
    return mot.eval()


def test_head_attention_is_transported_to_normalized_raw_grid():
    module = VideoGuidedRawOmegaReadout(
        omega_dim=6,
        num_heads=2,
        head_dim=4,
        num_layers=1,
        active_layers=(0,),
        omega_grid_hw=(4, 4),
        head_grid_hw=(2, 2),
    )
    head = torch.zeros(1, 2, 3, 4)
    head[..., 0] = 2.0
    raw = head_to_raw_attention(head, module.head_to_raw)
    assert raw.shape == (1, 2, 3, 16)
    torch.testing.assert_close(raw.sum(dim=-1), torch.ones(1, 2, 3))
    # Top-left coarse cell maps only to its corresponding 2x2 raw patch block.
    expected_nonzero = torch.tensor([0, 1, 4, 5])
    assert torch.equal(torch.nonzero(raw[0, 0, 0]).flatten(), expected_nonzero)


def test_zero_gate_is_exact_noop_for_joint_and_cached_attention():
    mot = _make_mot(with_spatial=True, preserve_spatial_mass=True)
    q = torch.randn(1, 10, 8)
    k = torch.randn(1, 10, 8)
    v = torch.randn(1, 10, 8)
    mask = torch.ones(10, 10, dtype=torch.bool)
    expected = MoT._mixed_attention(mot, q, k, v, mask, layer_idx=0)
    actual = mot._mixed_attention(
        q,
        k,
        v,
        mask,
        layer_idx=0,
        expert_order=["video", "spatial", "action"],
        seq_lens=[6, 2, 2],
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    expected_cached = MoT._mixed_attention(
        mot, q[:, -2:], k, v, mask[-2:], layer_idx=0
    )
    actual_cached = mot._mixed_attention(
        q[:, -2:],
        k,
        v,
        mask[-2:],
        layer_idx=0,
        expert_order=["action"],
        seq_lens=[2],
        query_mode="action_only",
        key_expert_order=["video", "spatial", "action"],
        key_seq_lens=[6, 2, 2],
    )
    torch.testing.assert_close(actual_cached, expected_cached, rtol=0, atol=0)


def test_direct_variant_changes_only_action_slice_after_gate_opens():
    mot = _make_mot(with_spatial=False, preserve_spatial_mass=False)
    q = torch.randn(1, 8, 8)
    k = torch.randn(1, 8, 8)
    v = torch.randn(1, 8, 8)
    mask = torch.ones(8, 8, dtype=torch.bool)
    baseline = MoT._mixed_attention(mot, q, k, v, mask, layer_idx=0)
    with torch.no_grad():
        mot.video_guided_raw_omega.layer_gate["0"].fill_(0.5)
    actual = mot._mixed_attention(
        q,
        k,
        v,
        mask,
        layer_idx=0,
        expert_order=["video", "action"],
        seq_lens=[6, 2],
    )
    torch.testing.assert_close(actual[:, :6], baseline[:, :6], rtol=0, atol=0)
    assert not torch.equal(actual[:, 6:], baseline[:, 6:])


def test_zero_gate_receives_first_step_gradient():
    module = VideoGuidedRawOmegaReadout(
        omega_dim=6,
        num_heads=2,
        head_dim=4,
        num_layers=1,
        active_layers=(0,),
        omega_grid_hw=(4, 4),
        head_grid_hw=(2, 2),
    )
    correction, _ = module.read(
        layer_idx=0,
        head_attention=torch.rand(1, 2, 3, 4),
        raw_value=module.encode(torch.randn(1, 16, 6)),
        routing_mass=torch.ones(1, 2, 3, 1),
    )
    correction.sum().backward()
    gate_grad = module.layer_gate["0"].grad
    assert gate_grad is not None
    assert torch.count_nonzero(gate_grad).item() > 0


def test_raw_attention_is_attached_to_standard_attention_record():
    mot = _make_mot(with_spatial=False, preserve_spatial_mass=False)
    mot.enable_record(layers=[0])
    q = torch.randn(1, 8, 8)
    k = torch.randn(1, 8, 8)
    v = torch.randn(1, 8, 8)
    mot._mixed_attention(
        q,
        k,
        v,
        torch.ones(8, 8, dtype=torch.bool),
        layer_idx=0,
        expert_order=["video", "action"],
        seq_lens=[6, 2],
    )
    records = mot.get_and_reset_attention_weights()
    assert len(records) == 1
    assert records[0]["vgro_attn_video_head"].shape[-1] == 4
    assert records[0]["vgro_attn_omega_raw"].shape[-1] == 16
