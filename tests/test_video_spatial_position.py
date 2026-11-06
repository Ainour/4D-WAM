"""Behavioral tests using real MoT loops and unequal expert hidden widths."""

import copy
from pathlib import Path

import pytest
import torch
from torch import nn

from fastwam.models.wan22.yrc_mot import MoT
from fastwam.models.wan22.yrc_video_spatial_position import upgrade_mot_position_interaction
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_vs_position_mask import FastWAMVSPositionMask
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_vs_position_pair import FastWAMVSPositionPair


class TinyAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(width, 8)
        self.k = nn.Linear(width, 8)
        self.v = nn.Linear(width, 8)
        self.o = nn.Linear(8, width)
        self.norm_q = nn.LayerNorm(8)
        self.norm_k = nn.LayerNorm(8)


class TinyBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.num_heads = 2
        self.self_attn = TinyAttention(width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Linear(width, width)
        modulation = torch.zeros(1, 6, width)
        modulation[:, 2] = 1.0
        modulation[:, 5] = 0.2
        self.modulation = nn.Parameter(modulation)

    @staticmethod
    def gate(x, gate, update):
        return x + gate * update


class TinyExpert(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock(width) for _ in range(3)])
        self.num_heads = 2
        self.attn_head_dim = 4
        self.use_gradient_checkpointing = False


def plain_mot():
    return MoT(
        {"video": TinyExpert(12), "spatial": TinyExpert(8), "action": TinyExpert(6)},
        mot_checkpoint_mixed_attn=False,
    )


def make_mot(mode="pair", gate=0.0, **kwargs):
    mot = plain_mot()
    upgrade_mot_position_interaction(
        mot, mode=mode, video_grid_hw=(3, 2), head_grid_hw=(2, 2),
        gate_init=gate, **kwargs,
    )
    set_layout(mot)
    return mot


def set_layout(mot):
    mot.set_position_layout(
        video_len=6, spatial_curr_len=4, spatial_future_len=4,
        action_len=2, first_frame_len=6,
    )
    mot.set_vis_cache_meta(video_seq_len=6, spatial_seq_len=8)


def inputs():
    torch.manual_seed(23)
    tokens = {
        "video": torch.randn(2, 6, 12),
        "spatial": torch.randn(2, 8, 8),
        "action": torch.randn(2, 2, 6),
    }
    freqs = {
        name: torch.polar(torch.ones(x.shape[1], 1, 2), torch.randn(x.shape[1], 1, 2))
        for name, x in tokens.items()
    }
    mods = {name: torch.zeros(2, 6, x.shape[-1]) for name, x in tokens.items()}
    mask = torch.zeros(16, 16, dtype=torch.bool)
    mask[:6, :6] = True
    mask[6:10, 6:10] = True
    mask[10:14, :14] = True
    mask[14:, :10] = True
    mask[14:, 14:] = True
    return tokens, freqs, mods, mask


def joint(mot, data):
    tokens, freqs, mods, mask = data
    return mot(tokens, mask, freqs, {}, mods)


def cached(mot, data):
    tokens, freqs, mods, mask = data
    cache = mot.prefill_video_spatial_cache(
        video_tokens=tokens["video"], video_freqs=freqs["video"],
        video_t_mod=mods["video"], video_context_payload=None,
        spatial_tokens=tokens["spatial"], spatial_freqs=freqs["spatial"],
        spatial_t_mod=mods["spatial"], spatial_context_payload=None,
        video_spatial_attention_mask=mask[:14, :14],
    )
    return mot.forward_action_with_video_cache(
        action_tokens=tokens["action"], action_freqs=freqs["action"],
        action_t_mod=mods["action"], action_context_payload=None,
        video_kv_cache=cache, attention_mask=mask, video_seq_len=14,
    )


def test_mask_adds_only_matching_edges_and_does_not_mutate_baseline():
    mot = make_mot("mask")
    mask = inputs()[-1]
    before = mask.clone()
    effective = mot.position_mask(mask, slice(0, 4), slice(6, 10))
    expected = mask.clone()
    ids = torch.arange(4)
    expected[ids, 6 + ids] = True
    expected[6 + ids, ids] = True
    assert torch.equal(effective, expected)
    assert torch.equal(mask, before)
    assert type(plain_mot()) is MoT
    assert len(mot.vsp_gates) == 0


def test_pair_zero_gates_preserve_entire_multilayer_model_exactly():
    baseline = plain_mot().eval()
    mot = copy.deepcopy(baseline)
    upgrade_mot_position_interaction(
        mot, mode="pair", video_grid_hw=(3, 2), head_grid_hw=(2, 2)
    )
    set_layout(mot)
    data = inputs()
    actual, expected = joint(mot, data), joint(baseline, data)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    for gate in mot.vsp_gates.values():
        assert gate.shape == (2,)


@pytest.mark.parametrize("mode,gate", [("mask", 0.0), ("pair", 0.4)])
def test_joint_equals_prefill_plus_repeated_cached_denoising(mode, gate):
    mot = make_mot(mode, gate).eval()
    data = inputs()
    expected = joint(mot, data)["action"]
    torch.testing.assert_close(cached(mot, data), expected, rtol=1e-5, atol=1e-6)
    changed = copy.deepcopy(data)
    changed[0]["action"] += 0.3
    expected_changed = joint(mot, changed)["action"]
    torch.testing.assert_close(cached(mot, changed), expected_changed, rtol=1e-5, atol=1e-6)


def test_pair_one_layer_updates_only_current_head_and_spatial_rows():
    mot = make_mot(gate=0.5, active_layers=[0]).eval()
    q, k, v = [torch.randn(2, 16, 8) for _ in range(3)]
    mask = inputs()[-1]
    baseline = MoT._mixed_attention(mot, q, k, v, mask)
    actual = mot._mixed_attention(
        q, k, v, mask, expert_order=["video", "spatial", "action"], seq_lens=[6, 8, 2]
    )
    torch.testing.assert_close(actual[:, 4:6], baseline[:, 4:6], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 10:], baseline[:, 10:], rtol=0, atol=0)
    assert not torch.equal(actual[:, :4], baseline[:, :4])
    assert not torch.equal(actual[:, 6:10], baseline[:, 6:10])
    inactive = mot._mixed_attention(q, k, v, mask, layer_idx=1)
    torch.testing.assert_close(inactive, baseline, rtol=0, atol=0)


def test_pair_uniform_logits_exchange_only_matching_values():
    mot = make_mot(gate=0.5).eval()
    q = torch.zeros(1, 16, 8)
    k = torch.zeros_like(q)
    v = torch.arange(16, dtype=torch.float32).view(1, 16, 1).expand(1, 16, 8)
    mask = inputs()[-1]
    baseline = MoT._mixed_attention(mot, q, k, v, mask)
    actual = mot._mixed_attention(
        q, k, v, mask, expert_order=["video", "spatial", "action"], seq_lens=[6, 8, 2]
    )
    # With uniform two-token probabilities the pair correction must be exactly
    # half the matching cross-value difference, scaled by the directional gate.
    expected = baseline.clone()
    delta = torch.tanh(torch.tensor(0.5)) * 0.5 * (v[:, 6:10] - v[:, :4])
    expected[:, :4] += delta
    expected[:, 6:10] -= delta
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("mode,gate", [("mask", 0.0), ("pair", 0.5)])
def test_no_future_or_action_leakage_into_current_features(mode, gate):
    mot = make_mot(mode, gate).eval()
    data = inputs()
    expected = joint(mot, data)
    changed = copy.deepcopy(data)
    changed[0]["spatial"][:, 4:] += 100 * torch.randn_like(changed[0]["spatial"][:, 4:])
    changed[0]["action"] += 100 * torch.randn_like(changed[0]["action"])
    actual = joint(mot, changed)
    torch.testing.assert_close(actual["video"], expected["video"], rtol=0, atol=0)
    torch.testing.assert_close(actual["spatial"][:, :4], expected["spatial"][:, :4], rtol=0, atol=0)


@pytest.mark.parametrize("mode,gate", [("mask", 0.0), ("pair", 0.5)])
def test_full_video_training_matches_first_frame_only_prefill(mode, gate):
    mot = make_mot(mode, gate).eval()
    data = inputs()
    short_action = cached(mot, data)
    tokens, freqs, mods, _ = copy.deepcopy(data)
    tokens["video"] = torch.cat((tokens["video"], torch.randn(2, 6, 12)), dim=1)
    freqs["video"] = torch.cat((freqs["video"], freqs["video"]), dim=0)
    mask = torch.zeros(22, 22, dtype=torch.bool)
    mask[:12, :12] = True
    mask[:6, 6:12] = False  # Real first-frame-causal video semantics.
    mask[12:16, 12:16] = True
    mask[16:20, :20] = True
    mask[20:, :6] = True
    mask[20:, 12:16] = True
    mask[20:, 20:] = True
    mot.set_position_layout(
        video_len=12, spatial_curr_len=4, spatial_future_len=4,
        action_len=2, first_frame_len=6,
    )
    full_action = joint(mot, (tokens, freqs, mods, mask))["action"]
    torch.testing.assert_close(full_action, short_action, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode,gate", [("mask", 0.0), ("pair", 0.0), ("pair", 0.5)])
def test_action_loss_backpropagates_through_real_mot_with_checkpointing(mode, gate):
    mot = make_mot(mode, gate).train()
    mot.mot_checkpoint_mixed_attn = True
    for expert in mot.mixtures.values():
        expert.use_gradient_checkpointing = True
    output = joint(mot, inputs())["action"]
    output.square().mean().backward()
    for name in ("video", "spatial"):
        grad = mot.mixtures[name].blocks[0].self_attn.v.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    if mode == "pair":
        for direction in ("video", "spatial"):
            grad = mot.vsp_gates[f"0_{direction}"].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["mask", "pair"])
def test_disabled_direction_and_wrong_geometry(mode):
    mot = make_mot(mode, spatial_from_video=False)
    if mode == "pair":
        assert "0_spatial" not in mot.vsp_gates
    else:
        mask = inputs()[-1]
        opened = mot.position_mask(mask, slice(0, 4), slice(6, 10))
        assert not opened[6:10, :4].any()
    with pytest.raises(ValueError, match="token count"):
        mot.set_position_layout(
            video_len=6, spatial_curr_len=5, spatial_future_len=4, action_len=2, first_frame_len=6
        )
    with pytest.raises(ValueError, match="active_layers"):
        make_mot(mode, active_layers=[3])
    with pytest.raises(ValueError, match="Head camera"):
        upgrade_mot_position_interaction(plain_mot(), mode=mode, head_grid_hw=(9, 11))


@pytest.mark.parametrize("mode,gate", [("mask", 0.0), ("pair", 0.5)])
def test_prefill_maps_are_available_to_action_only_recorder_and_reset(mode, gate):
    mot = make_mot(mode, gate).eval()
    cached(mot, inputs())  # Normal prefill runs with recorder disabled.
    assert len(mot._vsp_records) == 3
    mot.enable_record([0])
    cached(mot, inputs())
    records = mot.get_and_reset_attention_weights()
    action = [record for record in records if record["query_mode"] == "action_only"][0]
    assert action["vsp_attention"].shape == (2, 2, 4, 2, 2)
    if mode == "pair":
        torch.testing.assert_close(action["vsp_attention"].sum(-1), torch.ones(2, 2, 4, 2))
    else:
        assert (action["vsp_attention"].sum(-1) <= 1 + 1e-6).all()
    set_layout(mot)
    assert mot._vsp_records == {} and mot._vsp_metrics == {}


def lightweight_model(mode):
    cls = FastWAMVSPositionMask if mode == "mask" else FastWAMVSPositionPair
    model = object.__new__(cls)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.torch_dtype = torch.float32
    model.mot = make_mot(mode)
    model.spatial_perceiver = nn.LayerNorm(8)
    model.proprio_encoder = None
    model.vsp_gate_init = 0.0
    return model


@pytest.mark.parametrize("mode", ["mask", "pair"])
def test_checkpoint_exact_resume_warm_start_and_incompatible_rejection(tmp_path, mode):
    model = lightweight_model(mode)
    optimizer = torch.optim.AdamW(model.parameters())
    sum(p.square().sum() for p in model.parameters()).backward()
    optimizer.step()
    path = tmp_path / "checkpoint.pt"
    model.save_checkpoint(path, optimizer=optimizer, step=123)
    restored = lightweight_model(mode)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    result = restored.load_checkpoint(path, optimizer=restored_optimizer)
    assert result["step"] == 123 and restored_optimizer.state
    for name, tensor in model.mot.state_dict().items():
        torch.testing.assert_close(restored.mot.state_dict()[name], tensor)
    other = lightweight_model("pair" if mode == "mask" else "mask")
    with pytest.raises(ValueError, match="mismatch"):
        other.load_checkpoint(path)
    with pytest.raises(ValueError, match="mismatch"):
        other.mot.load_state_dict(model.mot.state_dict(), strict=False)

    baseline = torch.load(path, weights_only=False)
    baseline["mot"] = {
        key: value for key, value in baseline["mot"].items() if not key.startswith("vsp_")
    }
    torch.save(baseline, tmp_path / "baseline.pt")
    fresh_optimizer = torch.optim.AdamW(restored.parameters())
    restored.load_checkpoint(tmp_path / "baseline.pt", optimizer=fresh_optimizer)
    assert not fresh_optimizer.state
    assert all(torch.count_nonzero(g) == 0 for g in restored.mot.vsp_gates.values())
    baseline["spatial_perceiver"] = {"latents": torch.randn(128, 8)}
    torch.save(baseline, tmp_path / "perceiver.pt")
    with pytest.raises(ValueError, match="GridPool"):
        restored.load_checkpoint(tmp_path / "perceiver.pt")


@pytest.mark.parametrize("mode", ["mask", "pair"])
def test_hydra_composes_new_tasks_with_future_anti_enabled(mode):
    from hydra import compose, initialize_config_dir
    from hydra.utils import get_method

    root = Path(__file__).resolve().parents[1]
    task = f"robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_vs_position_{mode}"
    with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = compose(config_name="train", overrides=[f"task={task}"])
    assert callable(get_method(cfg.model._target_))
    assert list(cfg.model.spatial_pool_output_hw) == [8, 10]
    assert cfg.model.loss.lambda_spatial_future_diversity == 0.1
    assert cfg.model.loss.lambda_spatial_future_variance == 0.05
    assert not cfg.model.loss.use_spatial_future_cosine
    assert cfg.model.vsp_layers is None


@pytest.mark.parametrize("mode", ["mask", "pair"])
def test_factory_passes_geometry_and_future_losses_to_constructor(monkeypatch, mode):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    cls = FastWAMVSPositionMask if mode == "mask" else FastWAMVSPositionPair
    seen = {}

    def capture(cls, **kwargs):
        seen.update(kwargs)
        return "constructor-called"

    monkeypatch.setattr(cls, "from_wan22_pretrained", classmethod(capture))
    root = Path(__file__).resolve().parents[1]
    task = f"robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_vs_position_{mode}"
    with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = compose(config_name="train", overrides=[
            f"task={task}", "model.vsp_layers=[6,7]", "model.vsp_video_from_spatial=false"
        ])
    assert instantiate(cfg.model, device="cpu") == "constructor-called"
    assert list(seen["vsp_layers"]) == [6, 7]
    assert not seen["vsp_video_from_spatial"]
    assert seen["loss_lambda_spatial_future_diversity"] == 0.1
    assert seen["loss_lambda_spatial_future_variance"] == 0.05
    assert list(seen["spatial_pool_output_hw"]) == [8, 10]
