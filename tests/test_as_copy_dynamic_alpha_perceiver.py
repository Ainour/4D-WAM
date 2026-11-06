"""Perceiver transport: unequal head/latent counts, cache and loading contracts."""

import copy
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch import nn

from fastwam.models.wan22.yrc_action_spatial_dynamic_alpha import conditional
from fastwam.models.wan22.yrc_fastwam_as_bridge_base import FastWAMFutureASBridgeBase
from fastwam.models.wan22.yrc_fastwam_as_copy_dynamic_alpha_perceiver import (
    FastWAMASCopyDynamicAlphaPerceiver, use_perceiver_transport,
)
from fastwam.models.wan22.yrc_mot import MoT
from test_as_copy_dynamic_alpha import tiny as grid_tiny, activate, model as grid_model
from test_spatial_readout import inputs, joint, cached

ROOT = Path(__file__).resolve().parents[1]
TASK = "robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_dynamic_alpha_perceiver"


def layout(mot, l2p, future=3):
    mot.set_as_copy_layout(
        video_len=6, spatial_curr_len=3, spatial_future_len=future,
        action_len=2, first_frame_len=6, latent_to_patch=l2p,
    )
    mot.set_vis_cache_meta(video_seq_len=6, spatial_seq_len=3 + future)


def tiny():
    mot = grid_tiny()
    use_perceiver_transport(mot)
    layout(mot, torch.rand(2, 3, 16).softmax(-1))
    return mot


def data():
    tokens, freqs, mods, mask = inputs()
    tokens["spatial"] = tokens["spatial"][:, [0, 1, 2, 4, 5, 6]]
    freqs["spatial"] = freqs["spatial"][[0, 1, 2, 4, 5, 6]]
    ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15]
    return tokens, freqs, mods, mask[ids][:, ids]


def test_perceiver_oracle_mask_mass_and_gradients():
    mot = tiny().eval()
    activate(mot)
    l2p = torch.rand(2, 3, 16, requires_grad=True)
    layout(mot, l2p)
    q, k, v = [torch.randn(2, 14, 8, requires_grad=True) for _ in range(3)]
    mask = data()[-1]
    mask[12:, 7] = False
    mot.enable_record([0])
    result = mot._mixed_attention(q, k, v, mask)
    record = mot.get_and_reset_attention_weights()[0]
    qh, kh, vh = [t.reshape(2, 14, 2, 4).transpose(1, 2) for t in (q, k, v)]
    weights = ((qh @ kh.transpose(-1, -2)) / 2).masked_fill(~mask, -torch.inf).softmax(-1)
    native, head = weights[..., 12:, 6:9], weights[..., 12:, :4]
    # Independent 2x2 -> 4x4 transport oracle, then column-normalized L2P.
    patch = torch.nn.functional.interpolate(
        head.reshape(-1, 1, 2, 2), size=(4, 4), mode="bilinear", align_corners=False,
    ).reshape(2, 2, 2, 16)
    transport = l2p / l2p.sum(1, keepdim=True)
    copied = torch.einsum("bhap,bmp->bham", patch, transport)
    copied = copied * mask[12:, 6:9]
    alpha = record["as_dynamic_alpha"]
    effective = (1 - alpha) * native + alpha * conditional(copied) * native.sum(-1, keepdim=True)
    expected = weights.clone()
    expected[..., 12:, 6:9] = effective
    torch.testing.assert_close(result, (expected @ vh).transpose(1, 2).flatten(2), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(record["as_alpha_effective_spatial"].sum(-1), native.sum(-1))
    assert torch.count_nonzero(record["as_alpha_effective_spatial"][..., 1]) == 0
    torch.testing.assert_close(record["attn_weights"], expected.detach(), atol=1e-6, rtol=1e-5)
    result.square().mean().backward()
    for tensor in (q, k, v, l2p, mot.as_dynamic_alpha_gates[0].output_linear.weight):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0


def test_joint_cache_replan_future_omission_and_reset():
    mot = tiny().eval()
    activate(mot)
    batch = data()
    for _ in range(2):
        layout(mot, torch.rand(2, 3, 16).softmax(-1))
        torch.testing.assert_close(cached(mot, batch), joint(mot, batch)["action"], atol=1e-6, rtol=1e-5)
        batch[0]["action"] += 0.2
    expected = joint(mot, batch)["action"]
    tokens, freqs, mods, mask = copy.deepcopy(batch)
    tokens["spatial"], freqs["spatial"] = tokens["spatial"][:, :3], freqs["spatial"][:3]
    ids = list(range(9)) + [12, 13]
    layout(mot, mot._as_copy_l2p, future=0)
    torch.testing.assert_close(cached(mot, (tokens, freqs, mods, mask[ids][:, ids])), expected, atol=1e-6, rtol=1e-5)
    mot.reset_layer_alpha()
    assert mot._as_copy_l2p is None and mot._as_copy_layout is None


def test_checkpointed_backward_reaches_l2p():
    mot = tiny().train()
    mot.mot_checkpoint_mixed_attn = True
    for expert in mot.mixtures.values():
        expert.use_gradient_checkpointing = True
    l2p = torch.rand(2, 3, 16, requires_grad=True)
    layout(mot, l2p)
    joint(mot, data())["action"].square().mean().backward()
    assert l2p.grad is not None and l2p.grad.abs().sum() > 0
    assert all(g.output_linear.weight.grad.abs().sum() > 0 for g in mot.as_dynamic_alpha_gates)


@pytest.mark.parametrize("mapping", [None, torch.rand(2, 2, 16), torch.rand(2, 3, 15)])
def test_invalid_mapping_rejected(mapping):
    mot = tiny()
    layout(mot, mapping)
    with pytest.raises(ValueError):
        joint(mot, data())


@pytest.mark.parametrize("missing", ["head", "spatial", "both"])
def test_empty_candidates_fall_back_to_native(missing):
    mot = tiny().eval()
    q, k, v = [torch.randn(2, 14, 8) for _ in range(3)]
    mask = data()[-1]
    if missing in {"head", "both"}:
        mask[12:, :4] = False
    if missing in {"spatial", "both"}:
        mask[12:, 6:9] = False
    torch.testing.assert_close(mot._mixed_attention(q, k, v, mask), MoT._mixed_attention(mot, q, k, v, mask))


def test_exact_checkpoint_and_grid_rejection(tmp_path):
    original, restored = grid_model(), grid_model()
    for obj in (original, restored):
        obj.__class__ = FastWAMASCopyDynamicAlphaPerceiver
        use_perceiver_transport(obj.mot)
    path = tmp_path / "perceiver.pt"
    optimizer = torch.optim.AdamW(original.parameters())
    sum(p.square().sum() for p in original.parameters()).backward()
    optimizer.step()
    original.save_checkpoint(path, optimizer, step=3)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    payload = restored.load_checkpoint(path, restored_optimizer)
    assert payload["step"] == 3 and restored_optimizer.state
    for key, value in original.mot.state_dict().items():
        torch.testing.assert_close(value, restored.mot.state_dict()[key])
    with pytest.raises(ValueError, match="signature"):
        grid_model().load_checkpoint(path)


def test_encode_requests_mapping_with_native_mask(monkeypatch):
    obj = object.__new__(FastWAMASCopyDynamicAlphaPerceiver)
    nn.Module.__init__(obj)
    obj.as_mode, obj._as_l2p = "none", None
    # Patch the encoder immediately below the bridge, retaining its current/future lock.
    parent = FastWAMFutureASBridgeBase.__bases__[0]
    def encode(self, images, return_attn=False):
        assert return_attn
        return images, images + 1, 16
    monkeypatch.setattr(parent, "_encode_vggt_spatial", encode)
    current = torch.randn(2, 3, 16)
    torch.testing.assert_close(obj._encode_vggt_spatial(current), current)
    obj._encode_vggt_spatial(current + 5, return_attn=True)
    torch.testing.assert_close(obj._as_l2p, current + 1)


def test_real_variant_builder_keeps_perceiver_and_native_mask(monkeypatch):
    from fastwam.models.wan22.yrc_fastwam_as_bridge_base_layout import FastWAMFutureASBridgeBaseLayout
    from test_spatial_readout import plain

    sentinel = nn.Linear(8, 8)
    def base(cls, **kwargs):
        obj = object.__new__(cls)
        nn.Module.__init__(obj)
        obj.mot = plain()
        obj.dit = obj.mot
        obj.spatial_perceiver = sentinel
        obj.device, obj.torch_dtype = torch.device("cpu"), torch.float32
        return obj
    monkeypatch.setattr(FastWAMFutureASBridgeBaseLayout, "from_wan22_pretrained", classmethod(base))
    obj = FastWAMASCopyDynamicAlphaPerceiver.from_wan22_pretrained(
        as_copy_middle_layers=[0, 1, 2], as_dynamic_alpha_hidden_dim=16,
    )
    assert obj.spatial_perceiver is sentinel
    assert obj.as_copy_mode == obj.mot.as_copy_mode == "perceiver"
    assert obj.as_mode == "none" and obj.dit is obj.mot
    with pytest.raises(ValueError, match="perceiver"):
        FastWAMASCopyDynamicAlphaPerceiver.from_wan22_pretrained(as_copy_mode="grid")


@pytest.mark.parametrize("name", ["train", "sim_robotwin"])
def test_factory_and_config(monkeypatch, name):
    seen = {}
    def factory(cls, **kwargs):
        seen.update(kwargs)
        return "captured"
    monkeypatch.setattr(FastWAMASCopyDynamicAlphaPerceiver, "from_wan22_pretrained", classmethod(factory))
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(name, overrides=[f"task={TASK}"])
        old = compose(name, overrides=[f"task={TASK.removesuffix('_perceiver')}"])
    assert instantiate(cfg.model, device="cpu") == "captured"
    assert seen["as_copy_mode"] == "perceiver"
    assert seen["spatial_perceiver_num_latents"] == 128
    assert seen["spatial_perceiver_depth"] == 6
    assert list(seen["as_copy_middle_layers"]) == list(range(30))
    assert cfg.model.loss == old.model.loss
    assert "as_copy_mode" not in old.model
