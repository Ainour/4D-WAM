import torch
import torch.nn as nn

from fastwam.models.wan22.yrc_mot import MoT
from fastwam.models.wan22.yrc_video_spatial_key_alignment import (
    make_local_correspondence_target,
    upgrade_mot_to_video_spatial_key_alignment,
)


class _TinyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Identity()])
        self.num_heads = 2
        self.attn_head_dim = 4


def _make_mot():
    mot = MoT(
        {
            "video": _TinyExpert(),
            "spatial": _TinyExpert(),
            "action": _TinyExpert(),
        },
        mot_checkpoint_mixed_attn=False,
    )
    upgrade_mot_to_video_spatial_key_alignment(
        mot,
        active_layers=(0,),
        head_grid_hw=(2, 2),
        video_grid_hw=(3, 2),
        temperature=0.1,
        target_sigma=0.75,
        detach_video_key=True,
        gate_init=0.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    mot.set_vs_key_alignment_layout(
        video_len=6,
        spatial_curr_len=4,
        spatial_future_len=2,
        action_len=2,
        first_frame_len=6,
    )
    return mot


def test_local_target_is_normalized_and_centered_on_matching_position():
    target = make_local_correspondence_target((2, 3), sigma=0.75)
    assert target.shape == (6, 6)
    torch.testing.assert_close(target.sum(dim=-1), torch.ones(6))
    assert torch.equal(target.argmax(dim=-1), torch.arange(6))


def test_zero_gate_exactly_preserves_joint_and_cached_attention():
    mot = _make_mot().eval()
    q = torch.randn(1, 14, 8)
    k = torch.randn(1, 14, 8)
    v = torch.randn(1, 14, 8)
    mask = torch.ones(14, 14, dtype=torch.bool)
    expected = MoT._mixed_attention(mot, q, k, v, mask, layer_idx=0)
    actual = mot._mixed_attention(
        q,
        k,
        v,
        mask,
        layer_idx=0,
        expert_order=["video", "spatial", "action"],
        seq_lens=[6, 6, 2],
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
        key_seq_lens=[6, 6, 2],
    )
    torch.testing.assert_close(actual_cached, expected_cached, rtol=0, atol=0)


def test_open_gate_changes_action_only_and_preserves_spatial_values():
    mot = _make_mot().eval()
    q = torch.randn(1, 14, 8)
    k = torch.randn(1, 14, 8)
    v = torch.randn(1, 14, 8)
    mask = torch.ones(14, 14, dtype=torch.bool)
    baseline = MoT._mixed_attention(mot, q, k, v, mask, layer_idx=0)
    with torch.no_grad():
        mot.vska_layer_gate["0"].fill_(0.5)
    actual = mot._mixed_attention(
        q,
        k,
        v,
        mask,
        layer_idx=0,
        expert_order=["video", "spatial", "action"],
        seq_lens=[6, 6, 2],
    )
    torch.testing.assert_close(actual[:, :12], baseline[:, :12], rtol=0, atol=0)
    assert not torch.equal(actual[:, 12:], baseline[:, 12:])


def test_alignment_loss_trains_spatial_keys_but_not_detached_video_keys():
    mot = _make_mot().train()
    q = torch.randn(1, 14, 8, requires_grad=True)
    k = torch.randn(1, 14, 8, requires_grad=True)
    v = torch.randn(1, 14, 8, requires_grad=True)
    mot._mixed_attention(
        q,
        k,
        v,
        torch.ones(14, 14, dtype=torch.bool),
        layer_idx=0,
        expert_order=["video", "spatial", "action"],
        seq_lens=[6, 6, 2],
    )
    loss = mot.pop_vs_key_alignment_loss()
    assert loss is not None and loss.item() > 0
    loss.backward()
    assert torch.count_nonzero(k.grad[:, 6:10]).item() > 0
    assert torch.count_nonzero(k.grad[:, :4]).item() == 0


def test_recorder_contains_correspondence_and_effective_spatial_attention():
    mot = _make_mot().eval()
    mot.enable_record(layers=[0])
    q = torch.randn(1, 14, 8)
    k = torch.randn(1, 14, 8)
    v = torch.randn(1, 14, 8)
    mot._mixed_attention(
        q,
        k,
        v,
        torch.ones(14, 14, dtype=torch.bool),
        layer_idx=0,
        expert_order=["video", "spatial", "action"],
        seq_lens=[6, 6, 2],
    )
    record = mot.get_and_reset_attention_weights()[0]
    assert record["vska_correspondence"].shape == (1, 2, 4, 4)
    assert record["vska_attn_spatial_native"].shape == (1, 2, 2, 4)
    assert record["vska_attn_spatial_effective"].shape == (1, 2, 2, 4)
