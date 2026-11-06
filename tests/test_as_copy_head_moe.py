"""Actual MoT head routing: explicit oracle, cache, lifecycle and checkpoints."""

import copy
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import nn

from fastwam.models.wan22.yrc_action_spatial_attn_middle_copy import (
    upgrade_mot_to_action_spatial_middle_copy,
)
from fastwam.models.wan22.yrc_as_copy_head_moe import ActionHeadRouter, upgrade_head_moe
from fastwam.models.wan22.yrc_fastwam_as_copy_head_moe import FastWAMASCopyHeadMoE
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import (
    FastWAMFutureASCopyGridMiddle,
)
from test_as_copy_layer_alpha import layout
from test_spatial_readout import plain, inputs, joint, cached

ROOT = Path(__file__).resolve().parents[1]
TASK = "robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_head_moe"


def preserve():
    mot = plain()
    # Four actual heads, each width two; keep existing 8-wide Q/K/V/O matrices.
    mot.num_heads, mot.attn_head_dim = 4, 2
    for expert in mot.mixtures.values():
        expert.num_heads, expert.attn_head_dim = 4, 2
        for block in expert.blocks:
            block.num_heads = 4
    upgrade_mot_to_action_spatial_middle_copy(
        mot, middle_layers=range(3), video_grid_hw=(3, 2),
        head_grid_hw=(2, 2), omega_grid_hw=(4, 4),
    )
    layout(mot)
    return mot


def tiny(base=None, **kwargs):
    mot = copy.deepcopy(base) if base is not None else preserve()
    upgrade_head_moe(mot, shared_heads=1, top_k=kwargs.pop("top_k", 2), **kwargs)
    layout(mot)
    return mot


def data(dtype=torch.float32):
    tokens, freqs, mods, mask = inputs(dtype)
    freqs = {name: value[..., :1] for name, value in freqs.items()}
    return tokens, freqs, mods, mask


def model(**kwargs):
    obj = object.__new__(FastWAMASCopyHeadMoE)
    nn.Module.__init__(obj)
    obj.device, obj.torch_dtype = torch.device("cpu"), torch.float32
    obj.mot = tiny(**kwargs)
    obj.dit = obj.mot
    obj.spatial_perceiver, obj.proprio_encoder = nn.LayerNorm(8), None
    obj.as_head_balance_weight = kwargs.get("balance_weight", 0.01)
    return obj


def test_router_selects_real_heads_per_token_and_learns_top_one():
    router = ActionHeadRouter(4, 4, 1, 1)
    with torch.no_grad():
        router.score.weight.copy_(torch.eye(4))
        router.score.bias.zero_()
    queries = torch.tensor([[[0., 4., 0., 0.], [0., 0., 4., 0.]]])
    gains, balance, info = router(queries)
    assert gains.shape == (1, 4, 2, 1)
    assert info["selected"][0, 0].all()
    assert info["selected"][0, 1, 0] and info["selected"][0, 2, 1]
    assert torch.equal((gains > 0).sum(1), torch.full((1, 2, 1), 2))
    torch.testing.assert_close(gains.sum(1), torch.full((1, 2, 1), 4.))
    (gains[:, 0].sum() + 0.01 * balance).backward()
    assert router.score.weight.grad.abs().sum() > 0


def test_all_heads_zero_logits_recover_preserve_and_sparse_init_does_not():
    base = preserve().eval()
    dense = tiny(base, top_k=3, init_std=0).eval()
    sparse = tiny(base, init_std=0).eval()
    expected, actual = joint(base, data()), joint(dense, data())
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(joint(sparse, data())["action"], expected["action"])
    assert not hasattr(base, "as_refiners")


def test_explicit_head_oracle_mask_mass_recorder_and_qkv_router_gradients():
    torch.manual_seed(12)
    mot = tiny().eval()
    q, k, v = [torch.randn(2, 16, 8, requires_grad=True) for _ in range(3)]
    mask = data()[-1]
    mask[14:, 7] = False
    mot.enable_record([1])
    actual = mot._mixed_attention(q, k, v, mask, layer_idx=1)
    record = mot.get_and_reset_attention_weights()[0]
    qh, kh, vh = [x.reshape(2, 16, 4, 2).transpose(1, 2) for x in (q, k, v)]
    native = (qh @ kh.transpose(-1, -2) / (2 ** 0.5)).masked_fill(~mask, -torch.inf).softmax(-1)
    original_s = native[..., 14:, 6:10]
    prior = native[..., 14:, :4] * mask[14:, 6:10]
    effective = prior / prior.sum(-1, keepdim=True) * original_s.sum(-1, keepdim=True)
    preserve_weights = native.clone()
    preserve_weights[..., 14:, 6:10] = effective
    router = mot.as_refiners[1]
    logits = torch.nn.functional.linear(
        torch.nn.functional.layer_norm(q[:, 14:], (8,)),
        router.score.weight, router.score.bias,
    )
    selected = torch.zeros_like(logits, dtype=torch.bool)
    selected[..., 0] = True
    selected.scatter_(-1, logits[..., 1:].topk(2, -1).indices + 1, True)
    gains = (4 * logits.masked_fill(~selected, -torch.inf).softmax(-1)).transpose(1, 2).unsqueeze(-1)
    weighted = preserve_weights.clone()
    weighted[..., 14:, :] *= gains
    expected = (weighted @ vh).transpose(1, 2).flatten(2)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(record["attn_weights"], weighted.detach(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(record["head_moe_preserve_attention"].sum(-1), torch.ones(2, 4, 2))
    torch.testing.assert_close(record["attn_weights"][..., 14:, :].sum(-1), gains[..., 0])
    torch.testing.assert_close(record["as_refinement_effective"].sum(-1), original_s.sum(-1))
    assert weighted[..., 14:, 7].count_nonzero() == 0
    assert weighted[..., 14:, 10:14].count_nonzero() == 0
    assert record["attention_semantics"] == "head_moe_gate_scaled_weights_rows_sum_to_gain"
    params = (q, k, v, router.score.weight)
    got = torch.autograd.grad(actual.square().mean(), params, retain_graph=True)
    wanted = torch.autograd.grad(expected.square().mean(), params)
    for actual_grad, oracle_grad in zip(got, wanted):
        torch.testing.assert_close(actual_grad, oracle_grad, atol=1e-6, rtol=1e-4)
        assert torch.isfinite(actual_grad).all() and actual_grad.abs().sum() > 0
    # Routing before O equals sum of projected expert heads, with O bias once.
    block = mot.mixtures["action"].blocks[1]
    head_outputs = (preserve_weights @ vh)[..., 14:, :]
    projected = sum(torch.nn.functional.linear(
        head_outputs[:, h] * gains[:, h], block.self_attn.o.weight[:, 2*h:2*h+2],
    ) for h in range(4)) + block.self_attn.o.bias
    torch.testing.assert_close(block.self_attn.o(actual[:, 14:]), projected, atol=1e-6, rtol=1e-5)


def test_real_joint_cache_replan_future_exclusion_and_reset():
    mot = tiny().eval()
    values = data()
    for _ in range(2):
        torch.testing.assert_close(cached(mot, values), joint(mot, values)["action"], atol=1e-6, rtol=1e-5)
        values[0]["action"] += 0.2
    expected = joint(mot, values)["action"]
    tokens, freqs, mods, mask = copy.deepcopy(values)
    tokens["spatial"], freqs["spatial"] = tokens["spatial"][:, :4], freqs["spatial"][:4]
    ids = list(range(10)) + [14, 15]
    layout(mot, future=0)
    torch.testing.assert_close(cached(mot, (tokens, freqs, mods, mask[ids][:, ids])), expected, atol=1e-6, rtol=1e-5)
    assert not mot._head_moe_balance
    assert len([k for k in mot._as_refinement_metrics if "/head_route_entropy/" in k]) == 3
    mot.reset_refinement()
    assert mot._as_copy_layout is None and not mot._as_spatial_reads and not mot._as_refinement_metrics
    with pytest.raises(ValueError, match="layout"):
        joint(mot, values)


def test_full_video_training_and_current_cache_agree():
    mot = tiny().eval()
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
    torch.testing.assert_close(joint(mot, (tokens, freqs, mods, mask))["action"], expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("missing", ["head", "spatial", "both"])
def test_empty_source_rows_are_finite_and_mass_is_preserved_before_gate(missing):
    mot = tiny().eval()
    q, k, v = [torch.randn(2, 16, 8) for _ in range(3)]
    mask = data()[-1]
    if missing in {"head", "both"}:
        mask[14:, :4] = False
    if missing in {"spatial", "both"}:
        mask[14:, 6:10] = False
    mot.enable_record([0])
    result = mot._mixed_attention(q, k, v, mask)
    info = mot.get_and_reset_attention_weights()[0]
    assert torch.isfinite(result).all()
    torch.testing.assert_close(info["as_refinement_effective"].sum(-1), info["as_refinement_native"].sum(-1))


def test_checkpointed_training_has_router_and_spatial_gradients():
    mot = tiny().train()
    mot.mot_checkpoint_mixed_attn = True
    for expert in mot.mixtures.values():
        expert.use_gradient_checkpointing = True
    optimizer = torch.optim.AdamW(mot.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        mot.reset_refinement()
        layout(mot)
        prediction = joint(mot, data())["action"]
        balance = torch.stack(list(mot._head_moe_balance.values())).mean()
        (prediction.square().mean() + 0.01 * balance).backward()
        for router in mot.as_refiners:
            grad = router.score.weight.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
        assert mot.mixtures["spatial"].blocks[0].self_attn.v.weight.grad.abs().sum() > 0
        optimizer.step()


@pytest.mark.parametrize("autocast", [False, True])
def test_bfloat16_router_attention_backward(autocast):
    mot = tiny().to(torch.bfloat16).train()
    q, k, v = [torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        output = mot._mixed_attention(q, k, v, data()[-1])
    output.float().square().mean().backward()
    assert torch.isfinite(output).all()
    assert torch.isfinite(mot.as_refiners[0].score.weight.grad).all()
    assert mot.as_refiners[0].score.weight.grad.abs().sum() > 0


def test_exact_checkpoint_and_optimizer_roundtrip_reject_missing_or_mismatch(tmp_path):
    obj = model()
    optimizer = torch.optim.AdamW(obj.parameters())
    joint(obj.mot, data())["action"].square().mean().backward()
    optimizer.step()
    path = tmp_path / "weights.pt"
    obj.save_checkpoint(path, optimizer, step=7)
    restored = model()
    opt = torch.optim.AdamW(restored.parameters())
    payload = restored.load_checkpoint(path, opt)
    assert payload["step"] == 7 and opt.state
    layout(restored.mot)
    torch.testing.assert_close(joint(restored.mot, data())["action"], joint(obj.mot, data())["action"])
    broken = copy.deepcopy(payload)
    broken["mot"].pop("as_refinement_signature")
    with pytest.raises(ValueError, match="exactly match"):
        restored._load_head_payload(broken)
    with pytest.raises(ValueError, match="settings mismatch"):
        model(top_k=1).load_checkpoint(path)
    unexpected_component = {**payload, "proprio_encoder": {"weight": torch.ones(1)}}
    with pytest.raises(ValueError, match="proprio weights"):
        restored._load_head_payload(unexpected_component)


def test_verified_legacy_warm_start_and_config_rejection(tmp_path):
    obj = model(top_k=3, init_std=0)
    base = preserve()
    path = tmp_path / "checkpoints/weights/step_7.pt"
    path.parent.mkdir(parents=True)
    payload = {"mot": base.state_dict(), "spatial_perceiver": obj.spatial_perceiver.state_dict()}
    torch.save(payload, path)
    cfg = {"model": {
        "_target_": "fastwam.runtime.create_yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle",
        "as_copy_middle_layers": [0, 1, 2], "as_copy_scale": 1,
        "as_copy_video_grid_hw": [3, 2], "as_copy_head_grid_hw": [2, 2],
        "as_copy_omega_grid_hw": [4, 4], "as_copy_grid_output_hw": [2, 2],
    }}
    OmegaConf.save(OmegaConf.create(cfg), tmp_path / "config.yaml")
    obj.warm_start_preserve_mass(str(path))
    layout(obj.mot)
    torch.testing.assert_close(joint(obj.mot, data())["action"], joint(base, data())["action"], atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="old optimizer"):
        obj._load_head_payload(payload, warm_start=True, optimizer=torch.optim.AdamW(obj.parameters()))
    cfg["model"]["as_copy_middle_layers"] = [1]
    OmegaConf.save(OmegaConf.create(cfg), tmp_path / "config.yaml")
    with pytest.raises(ValueError, match="all-layer"):
        obj.warm_start_preserve_mass(str(path))
    bad = copy.deepcopy(payload)
    bad.pop("spatial_perceiver")
    with pytest.raises(ValueError, match="spatial_perceiver"):
        obj._load_head_payload(bad, warm_start=True)


@pytest.mark.parametrize("config_name", ["train", "sim_robotwin"])
def test_config_compose_and_factory_forward_every_parameter(monkeypatch, config_name):
    seen = {}
    def factory(cls, **kwargs):
        seen.update(kwargs)
        return "captured"
    monkeypatch.setattr(FastWAMASCopyHeadMoE, "from_wan22_pretrained", classmethod(factory))
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name, overrides=[f"task={TASK}"])
        base = compose(config_name, overrides=["task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid_all_preserve_mass"])
    assert instantiate(cfg.model, device="cpu") == "captured"
    assert cfg.model.loss == base.model.loss and cfg.data == base.data
    assert seen["as_head_shared"] == 6 and seen["as_head_top_k"] == 12
    assert seen["as_head_temperature"] == 1 and seen["as_head_init_std"] == 0.01
    assert seen["as_head_balance_weight"] == 0.01 and seen["as_head_init_checkpoint"] is None
    assert list(seen["as_copy_middle_layers"]) == list(range(30))


def test_model_factory_loss_hook_and_inference_cleanup(monkeypatch):
    def build(cls, **kwargs):
        obj = object.__new__(cls)
        nn.Module.__init__(obj)
        obj.mot, obj.as_head_balance_weight = preserve(), 0.01
        obj.dit = obj.mot
        return obj
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "from_wan22_pretrained", classmethod(build))
    obj = FastWAMASCopyHeadMoE.from_wan22_pretrained(as_head_shared=1, as_head_top_k=2)
    assert obj.dit is obj.mot
    parameter_ids = {id(p) for p in obj.dit.parameters()}
    assert all(id(p) in parameter_ids for p in obj.mot.as_refiners.parameters())
    def loss(self, sample, tiled=False):
        layout(self.mot)
        prediction = joint(self.mot, data())["action"]
        return prediction.square().mean(), {}
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "training_loss", loss)
    value, metrics = obj.training_loss(None)
    value.backward()
    assert "loss_head_moe_balance" in metrics and not obj.mot._head_moe_balance
    obj.eval()
    with torch.no_grad():
        validation, validation_metrics = obj.training_loss(None)
    assert torch.isfinite(validation) and "loss_head_moe_balance" in validation_metrics
    def fail(self, *args, **kwargs):
        layout(self.mot)
        raise RuntimeError("test failure")
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "infer_action", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        obj.infer_action()
    assert obj.mot._as_copy_layout is None and not obj.mot._as_spatial_reads


@pytest.mark.parametrize("mode", ["legacy", "v2"])
def test_numeric_collectors_persist_gains_selection_and_probability_semantics(mode, tmp_path):
    from test_attention_projection_v2 import _fixture
    from fastwam.models.wan22.yrc_attention_projection_v2 import save_attention_projection_v2
    from fastwam.models.wan22.yrc_mot_attn_vis import save_action_attention_visualizations
    info, image, vggt_image, l2p = _fixture()
    preserve = info["attn_weights_avg"].unsqueeze(1).repeat(1, 4, 1, 1)
    gains = torch.full((1, 4, 6, 1), 4 / 3)
    gains[:, -1] = 0
    info.update({
        "attn_weights": preserve * gains,
        "attn_weights_avg": (preserve * gains).mean(1),
        "head_moe_gains": gains, "head_moe_selected": gains > 0,
        "head_moe_preserve_attention": preserve,
        "attention_semantics": "head_moe_gate_scaled_weights_rows_sum_to_gain",
    })
    kwargs = dict(attn_info=info, save_dir=str(tmp_path), step_idx=0, layer_idx=0,
                  input_image=image, vggt_image=vggt_image, video_grid_hw=(6, 4),
                  video_tokens_per_frame=24, spatial_latent_to_patch_attn=l2p,
                  skip_image=True, head_idx=1)
    if mode == "v2":
        save_attention_projection_v2(**kwargs, spatial_patch_size=14)
    else:
        save_action_attention_visualizations(**kwargs)
    paths = list(tmp_path.rglob("*.npz"))
    assert len(paths) == 1
    with np.load(paths[0]) as saved:
        np.testing.assert_array_equal(saved["head_moe_selected"], (gains > 0).numpy())
        np.testing.assert_allclose(saved["head_moe_gains"], gains.numpy())
        np.testing.assert_allclose(saved["head_moe_preserve_attention"].sum(-1), 1, atol=1e-6)
        assert "rows_sum_to_gain" in str(saved["attention_semantics"])
        assert "not necessarily 1" in str(saved["note"])


def test_launcher_dry_run_from_other_directory(tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/train_as_copy_head_moe.sh"), "8", "43", "model.as_head_top_k=10"],
        cwd=tmp_path, env={**os.environ, "AS_HEAD_MOE_DRY_RUN": "1"},
        capture_output=True, text=True, check=True,
    )
    assert f"task={TASK}" in result.stdout
    assert "seed=43" in result.stdout and "model.as_head_top_k=10" in result.stdout


@pytest.mark.parametrize("overrides", [
    {"shared_heads": 0}, {"shared_heads": 4}, {"shared_heads": True},
    {"top_k": 0}, {"top_k": 4}, {"top_k": 1.5},
    {"temperature": 0}, {"temperature": float("nan")}, {"init_std": -1},
])
def test_invalid_router_settings_fail(overrides):
    options = dict(width=8, num_heads=4, shared_heads=1, top_k=2)
    options.update(overrides)
    with pytest.raises(ValueError):
        ActionHeadRouter(**options)
