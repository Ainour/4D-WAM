"""Mechanism oracles and lifecycle tests for both fusion orders."""

import copy
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
from torch import nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from fastwam.models.wan22.yrc_video_spatial_moe import ModalityExperts, upgrade_video_spatial_moe
from fastwam.models.wan22.yrc_fastwam_video_spatial_moe import (
    FastWAMPixelVideoSpatialMoE, FastWAMAttentionVideoSpatialMoE,
)
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import FastWAMFutureASCopyGridMiddle
from test_as_copy_head_moe import preserve, data
from test_as_copy_layer_alpha import layout
from test_spatial_readout import joint, cached

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {"pixel": FastWAMPixelVideoSpatialMoE, "attention": FastWAMAttentionVideoSpatialMoE}


def tiny(mode, **kwargs):
    mot = preserve()
    upgrade_video_spatial_moe(mot, mode=mode, **kwargs)
    layout(mot)
    return mot


def model(mode):
    obj = object.__new__(CLASSES[mode])
    nn.Module.__init__(obj)
    obj.device, obj.torch_dtype = torch.device("cpu"), torch.float32
    obj.mot = tiny(mode)
    obj.dit = obj.mot
    obj.spatial_perceiver, obj.proprio_encoder = nn.LayerNorm(8), None
    return obj


@pytest.mark.parametrize("mode", CLASSES)
def test_spatial_can_choose_location_that_video_rejects(mode):
    module = ModalityExperts(1, 2, mode=mode, init_std=0)
    q = torch.tensor([[[[1., 0.]]]])
    kv = torch.tensor([[[[10., 0.], [-10., 0.]]]])
    ks = -kv
    values = torch.eye(2).reshape(1, 1, 2, 2)
    allowed = torch.ones(1, 2, dtype=torch.bool)
    for spatial, expected in [(False, 0), (True, 1)]:
        with torch.no_grad():
            module.router_bias.fill_(-30)
            module.router_bias[:, 2 if spatial else 0] = 30
        if mode == "attention":
            p, gates = module.attention(q, kv, ks, values, values, allowed, allowed)
            fused = torch.einsum("bhae,bhean->bhan", gates, p)
            assert p[0, 0, 0, 0].argmax() == 0 and p[0, 0, 2, 0].argmax() == 1
        else:
            keys, _, gates, _ = module.pixel(kv, ks, values, values)
            fused = (q @ keys.transpose(-1, -2) / 2 ** 0.5).softmax(-1)
        assert fused[0, 0, 0, expected] > .999


@pytest.mark.parametrize("mode", CLASSES)
def test_explicit_output_oracle_and_recorder(mode):
    torch.manual_seed(3)
    mot = tiny(mode).eval()
    q, k, v = [torch.randn(2, 16, 8, requires_grad=True) for _ in range(3)]
    mask = data()[-1]
    mask[14:, 1] = mask[14:, 7] = False
    mot.enable_record([0])
    actual = mot._mixed_attention(q, k, v, mask)
    info = mot.get_and_reset_attention_weights()[0]
    qh, kh, vh = [x.reshape(2, 16, 4, 2).transpose(1, 2) for x in (q, k, v)]
    native = (qh @ kh.transpose(-1, -2) / 2 ** .5).masked_fill(~mask, -torch.inf).softmax(-1)
    base = native @ vh
    # Recorder stores actual expert reads; they must reconstruct the changed output.
    old = native[..., 14:, 6:10] @ vh[..., 6:10, :]
    if mode == "pixel":
        old = old + native[..., 14:, :4] @ vh[..., :4, :]
    expected = base.clone()
    expected[..., 14:, :] += info["vs_moe_expert_reads"].sum(2) - old
    torch.testing.assert_close(actual, expected.transpose(1, 2).flatten(2), atol=2e-6, rtol=1e-5)
    recorded = info["attn_weights"]
    torch.testing.assert_close(recorded.sum(-1), torch.ones_like(recorded.sum(-1)))
    assert recorded[..., 14:, 1].count_nonzero() == 0
    assert recorded[..., 14:, 7].count_nonzero() == 0
    assert recorded[..., 14:, 10:14].count_nonzero() == 0
    torch.testing.assert_close(recorded[..., 14:, 4:6], native[..., 14:, 4:6])
    actual.square().mean().backward()
    for parameter in (q, k, v, mot.as_refiners[0].router_weight, mot.as_refiners[0].projection):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    if mode == "attention":
        # This variant must really read original spatial values with recorded weights.
        torch.testing.assert_close(actual, (recorded @ vh).transpose(1, 2).flatten(2), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("mode", CLASSES)
def test_joint_cache_replan_future_and_checkpointed_backward(mode):
    mot = tiny(mode).eval()
    values = data()
    for _ in range(2):
        torch.testing.assert_close(cached(mot, values), joint(mot, values)["action"], atol=2e-6, rtol=1e-5)
        values[0]["action"] += .1
    expected = joint(mot, values)["action"]
    tokens, freqs, mods, mask = copy.deepcopy(values)
    tokens["spatial"], freqs["spatial"] = tokens["spatial"][:, :4], freqs["spatial"][:4]
    ids = list(range(10)) + [14, 15]
    layout(mot, future=0)
    torch.testing.assert_close(cached(mot, (tokens, freqs, mods, mask[ids][:, ids])), expected, atol=2e-6, rtol=1e-5)
    mot.train()
    mot.mot_checkpoint_mixed_attn = True
    for expert in mot.mixtures.values():
        expert.use_gradient_checkpointing = True
    for _ in range(2):
        mot.zero_grad()
        mot.reset_refinement()
        layout(mot)
        joint(mot, values)["action"].square().mean().backward()
        for expert in mot.as_refiners:
            for parameter in expert.parameters():
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
                assert parameter.grad.abs().sum() > 0
        assert mot.mixtures["spatial"].blocks[0].self_attn.k.weight.grad.abs().sum() > 0
    mot.reset_refinement()
    assert not mot._as_spatial_reads and not mot._as_refinement_metrics and mot._as_copy_layout is None


@pytest.mark.parametrize("mode", CLASSES)
@pytest.mark.parametrize("autocast", [False, True])
def test_bf16_and_empty_rows(mode, autocast):
    mot = tiny(mode).to(torch.bfloat16)
    q, k, v = [torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    mask = data()[-1]
    mask[14, :4] = mask[14, 6:10] = False
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        out = mot._mixed_attention(q, k, v, mask)
    out.float().square().mean().backward()
    assert torch.isfinite(out).all()
    for parameter in mot.as_refiners[0].parameters():
        assert torch.isfinite(parameter.grad).all()


def test_pixel_fails_loudly_for_unpaired_visibility_and_bad_geometry():
    mot = tiny("pixel")
    q, k, v = [torch.randn(2, 16, 8) for _ in range(3)]
    mask = data()[-1]
    mask[14:, 0] = False
    with pytest.raises(ValueError, match="matching"):
        mot._mixed_attention(q, k, v, mask)
    mot.as_copy_head_grid_hw = (1, 2)
    with pytest.raises(ValueError, match="one spatial token"):
        mot._mixed_attention(q, k, v, mask)


@pytest.mark.parametrize("mode", CLASSES)
def test_checkpoint_optimizer_and_warm_start(mode, tmp_path):
    obj = model(mode)
    optimizer = torch.optim.AdamW(obj.parameters())
    joint(obj.mot, data())["action"].square().mean().backward()
    optimizer.step()
    path = tmp_path / "same.pt"
    obj.save_checkpoint(path, optimizer, step=9)
    restored = model(mode)
    opt = torch.optim.AdamW(restored.parameters())
    payload = restored.load_checkpoint(path, opt)
    assert payload["step"] == 9 and opt.state
    layout(restored.mot)
    torch.testing.assert_close(joint(restored.mot, data())["action"], joint(obj.mot, data())["action"])
    broken = copy.deepcopy(payload)
    broken["mot"].pop("as_refinement_signature")
    with pytest.raises(ValueError, match="exactly match"):
        restored._load_refinement_payload(broken)
    with pytest.raises(ValueError):
        model("attention" if mode == "pixel" else "pixel").load_checkpoint(path)
    altered = model(mode)
    altered.mot = tiny(mode, temperature=2)
    with pytest.raises(ValueError, match="settings mismatch"):
        altered.load_checkpoint(path)
    source = tmp_path / "checkpoints/weights/preserve.pt"
    source.parent.mkdir(parents=True)
    base = preserve()
    torch.save({"mot": base.state_dict(), "spatial_perceiver": obj.spatial_perceiver.state_dict()}, source)
    cfg = {"model": {
        "_target_": "fastwam.runtime.create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle",
        "as_copy_middle_layers": [0, 1, 2], "as_copy_scale": 1,
        "as_copy_video_grid_hw": [3, 2], "as_copy_head_grid_hw": [2, 2],
        "as_copy_omega_grid_hw": [4, 4], "as_copy_grid_output_hw": [2, 2],
    }}
    OmegaConf.save(OmegaConf.create(cfg), tmp_path / "config.yaml")
    restored.warm_start_preserve_mass(str(source))
    for name, value in base.state_dict().items():
        torch.testing.assert_close(restored.mot.state_dict()[name], value)
    cfg["model"]["as_copy_middle_layers"] = [1]
    OmegaConf.save(OmegaConf.create(cfg), tmp_path / "config.yaml")
    with pytest.raises(ValueError, match="all-layer"):
        restored.warm_start_preserve_mass(str(source))


@pytest.mark.parametrize("mode", CLASSES)
@pytest.mark.parametrize("config_name", ["train", "sim_robotwin"])
def test_config_factory(mode, config_name, monkeypatch):
    seen = {}
    def build(cls, **kwargs):
        seen.update(kwargs)
        return "built"
    monkeypatch.setattr(CLASSES[mode], "from_wan22_pretrained", classmethod(build))
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name, overrides=[f"task=robotwin_uncond_3cam_384_1e-4_select_yrc_vs_{mode}_moe"])
        base = compose(config_name, overrides=["task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid_all_preserve_mass"])
    assert instantiate(cfg.model, device="cpu") == "built"
    assert seen["vs_moe_experts_per_modality"] == 2 and seen["vs_moe_temperature"] == 1
    assert seen["vs_moe_init_std"] == .01 and seen["vs_moe_init_checkpoint"] is None
    assert cfg.data == base.data and cfg.model.loss == base.model.loss


@pytest.mark.parametrize("mode", CLASSES)
def test_model_factory_training_loss_and_infer_cleanup(mode, monkeypatch):
    def build(cls, **kwargs):
        obj = object.__new__(cls)
        nn.Module.__init__(obj)
        obj.mot = preserve()
        obj.dit = obj.mot
        return obj
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "from_wan22_pretrained", classmethod(build))
    obj = CLASSES[mode].from_wan22_pretrained()
    assert obj.dit is obj.mot
    assert all(id(p) in {id(x) for x in obj.dit.parameters()} for p in obj.mot.as_refiners.parameters())
    def loss(self, sample, tiled=False):
        layout(self.mot)
        return joint(self.mot, data())["action"].square().mean(), {}
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "training_loss", loss)
    value, metrics = obj.training_loss(None)
    value.backward()
    assert any("spatial_gate" in name for name in metrics)
    def fail(self, *args, **kwargs):
        layout(self.mot)
        raise RuntimeError("test failure")
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "infer_action", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        obj.infer_action()
    assert obj.mot._as_copy_layout is None and not obj.mot._as_spatial_reads


@pytest.mark.parametrize("collector", ["legacy", "v2"])
@pytest.mark.parametrize("mode", CLASSES)
def test_collectors_export_actual_experts(mode, collector, tmp_path):
    from test_attention_projection_v2 import _fixture
    from fastwam.models.wan22.yrc_attention_projection_v2 import save_attention_projection_v2
    from fastwam.models.wan22.yrc_mot_attn_vis import save_action_attention_visualizations
    info, image, vggt_image, l2p = _fixture()
    info["attn_weights"] = info["attn_weights_avg"].unsqueeze(1).repeat(1, 4, 1, 1)
    gates = torch.rand(2, 4, 6, 4)
    info.update({"vs_moe_mode": mode, "vs_moe_gates": gates,
                 "vs_moe_expert_reads": torch.rand(2, 4, 4, 6, 2),
                 "attention_semantics": f"{mode}_moe"})
    kwargs = dict(attn_info=info, save_dir=str(tmp_path), step_idx=0, layer_idx=0,
                  input_image=image, vggt_image=vggt_image, video_grid_hw=(6, 4),
                  video_tokens_per_frame=24, spatial_latent_to_patch_attn=l2p,
                  skip_image=True, head_idx=1)
    if collector == "v2":
        save_attention_projection_v2(**kwargs, spatial_patch_size=14)
    else:
        save_action_attention_visualizations(**kwargs)
    paths = list(tmp_path.rglob("*.npz"))
    assert len(paths) == 1
    with np.load(paths[0]) as saved:
        np.testing.assert_allclose(saved["vs_moe_gates"], gates.numpy())
        assert "projected values" in str(saved["note"])


@pytest.mark.parametrize("mode", CLASSES)
def test_launcher(mode, tmp_path):
    result = subprocess.run(["bash", str(ROOT / "scripts/train_video_spatial_moe.sh"), mode, "8", "43", "model.vs_moe_temperature=2"],
                            cwd=tmp_path, env={**os.environ, "VS_MOE_DRY_RUN": "1"},
                            capture_output=True, text=True, check=True)
    assert f"vs_{mode}_moe" in result.stdout and "seed=43" in result.stdout
    assert "model.vs_moe_temperature=2" in result.stdout


@pytest.mark.parametrize("kwargs", [{"mode": "bad"}, {"experts_per_modality": 0},
    {"experts_per_modality": True}, {"temperature": 0}, {"temperature": float("nan")}, {"init_std": -1}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        ModalityExperts(4, 2, **{"mode": "pixel", **kwargs})


@pytest.mark.parametrize("mode", CLASSES)
def test_independent_loop_oracle_forward_and_gradient(mode):
    torch.manual_seed(13)
    module = ModalityExperts(2, 4, mode=mode, init_std=.2, temperature=.7)
    q = torch.randn(1, 2, 3, 4, requires_grad=True)
    kv, ks, vv, vs = [torch.randn(1, 2, 5, 4, requires_grad=True) for _ in range(4)]
    allowed = torch.ones(3, 5, dtype=torch.bool)
    if mode == "pixel":
        keys, values, _, _ = module.pixel(kv, ks, vv, vs)
        actual = (q @ keys.transpose(-1, -2) / 2).softmax(-1) @ values
    else:
        distributions, gates = module.attention(q, kv, ks, vv, vs, allowed, allowed)
        actual = torch.einsum("bhae,bhean->bhan", gates, distributions) @ vs
    outputs = []
    for h in range(2):
        query = q[0, h]
        video_key, spatial_key = kv[0, h], ks[0, h]
        video_value, spatial_value = vv[0, h], vs[0, h]
        features = [video_key, spatial_key] if mode == "pixel" else [
            query, (query @ video_key.T / 2).softmax(-1) @ video_value,
            (query @ spatial_key.T / 2).softmax(-1) @ spatial_value,
        ]
        features = torch.cat([torch.nn.functional.layer_norm(x, (4,)) for x in features], -1)
        routing = ((features @ module.router_weight[h] + module.router_bias[h]) / .7).softmax(-1)
        expert_outputs, keys, values = [], [], []
        for e in range(4):
            key = video_key if e < 2 else spatial_key
            if mode == "pixel":
                value = video_value if e < 2 else spatial_value
                keys.append(routing[:, e:e+1] * (key + key @ module.projection[h, e]))
                values.append(routing[:, e:e+1] * (value + value @ module.value_projection[h, e]))
            else:
                expert_query = query + query @ module.projection[h, e]
                p = (expert_query @ key.T / 2).softmax(-1)
                expert_outputs.append(routing[:, e:e+1] * (p @ spatial_value))
        outputs.append((query @ sum(keys).T / 2).softmax(-1) @ sum(values)
                       if mode == "pixel" else sum(expert_outputs))
    expected = torch.stack(outputs).unsqueeze(0)
    torch.testing.assert_close(actual, expected)
    parameters = (q, kv, ks, vv, vs, *module.parameters())
    actual_grad = torch.autograd.grad(actual.square().sum(), parameters, retain_graph=True)
    oracle_grad = torch.autograd.grad(expected.square().sum(), parameters)
    for got, wanted in zip(actual_grad, oracle_grad):
        torch.testing.assert_close(got, wanted, atol=2e-6, rtol=1e-4)


def test_attention_empty_video_falls_back_to_autonomous_spatial():
    mot = tiny("attention").eval()
    q, k, v = [torch.randn(2, 16, 8) for _ in range(3)]
    mask = data()[-1]
    mask[14:, :4] = False
    mot.enable_record([0])
    output = mot._mixed_attention(q, k, v, mask)
    info = mot.get_and_reset_attention_weights()[0]
    assert torch.isfinite(output).all()
    torch.testing.assert_close(info["vs_moe_expert_distributions"].sum(-1), torch.ones(2, 4, 4, 2))
    assert (info["attn_weights"][..., 14:, 6:10].sum(-1) > 0).all()


@pytest.mark.parametrize("mode", CLASSES)
def test_full_future_video_training_matches_first_frame_cache(mode):
    mot = tiny(mode).eval()
    values = data()
    expected = cached(mot, values)
    tokens, freqs, mods, _ = copy.deepcopy(values)
    tokens["video"] = torch.cat((tokens["video"], torch.randn(2, 6, 12)), dim=1)
    freqs["video"] = torch.cat((freqs["video"], freqs["video"]), dim=0)
    mask = torch.zeros(22, 22, dtype=torch.bool)
    mask[:12, :12] = True
    mask[:6, 6:12] = False
    mask[12:16, 12:16] = True
    mask[16:20, :20] = True
    mask[20:, :6] = True
    mask[20:, 12:16] = True
    mask[20:, 20:] = True
    layout(mot, video=12)
    torch.testing.assert_close(joint(mot, (tokens, freqs, mods, mask))["action"], expected, atol=2e-6, rtol=1e-5)
