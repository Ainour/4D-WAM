"""Isolated head-wise, attention-aware and bounded-correction gate ablations."""

import copy
import os
from pathlib import Path
import shlex
import subprocess

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch import nn

from fastwam.models.wan22.yrc_action_spatial_attn_middle_copy import upgrade_mot_to_action_spatial_middle_copy
from fastwam.models.wan22.yrc_action_spatial_dynamic_alpha import conditional
from fastwam.models.wan22.yrc_dynamic_alpha_variants import (
    VARIANTS, AttentionAwareAlphaGate, BoundedCorrectionAlphaGate,
    HeadwiseAlphaGate, attention_evidence, upgrade_dynamic_alpha_variant,
)
from fastwam.models.wan22.yrc_fastwam_as_copy_alpha_headwise import FastWAMAlphaHeadwise
from fastwam.models.wan22.yrc_fastwam_as_copy_alpha_aware import FastWAMAlphaAware
from fastwam.models.wan22.yrc_fastwam_as_copy_alpha_bounded import FastWAMAlphaBounded
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import FastWAMFutureASCopyGridMiddle
from fastwam.models.wan22.yrc_mot import MoT
from test_spatial_readout import plain, inputs, joint, cached
from test_as_copy_layer_alpha import layout
from test_as_copy_dynamic_alpha import tiny as original_tiny

ROOT = Path(__file__).resolve().parents[1]
CLASSES = dict(headwise=FastWAMAlphaHeadwise, aware=FastWAMAlphaAware, bounded=FastWAMAlphaBounded)
PREFIX = "robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_alpha_"


def tiny(variant, **kwargs):
    mot = plain()
    upgrade_mot_to_action_spatial_middle_copy(
        mot, middle_layers=range(3), video_grid_hw=(3, 2),
        head_grid_hw=(2, 2), omega_grid_hw=(4, 4),
    )
    upgrade_dynamic_alpha_variant(mot, variant=variant, hidden_dim=16, **kwargs)
    layout(mot)
    return mot


def activate(mot):
    with torch.no_grad():
        for gate in mot.as_dynamic_alpha_gates:
            gate.output_linear.weight.normal_(std=0.2)


def model(variant, **kwargs):
    obj = object.__new__(CLASSES[variant])
    nn.Module.__init__(obj)
    obj.device, obj.torch_dtype = torch.device("cpu"), torch.float32
    obj.mot = tiny(variant, **kwargs)
    obj.dit = obj.mot
    obj.spatial_perceiver, obj.proprio_encoder = nn.LayerNorm(8), None
    return obj


@pytest.mark.parametrize("variant", VARIANTS)
def test_initial_outputs_match_original_and_full_inputs(variant):
    mot, original = tiny(variant).eval(), original_tiny().eval()
    backbone_keys = plain().state_dict().keys()
    original.load_state_dict({k: v for k, v in mot.state_dict().items() if k in backbone_keys}, strict=False)
    actual, expected = joint(mot, inputs()), joint(original, inputs())
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], atol=1e-6, rtol=1e-5)
    gate = mot.as_dynamic_alpha_gates[0]
    expected_input = 4 * 8 + (2 * 2 * 4 + 2 * 2 if variant == "aware" else 0)
    assert gate.input_linear.in_features == expected_input
    assert gate.output_linear.out_features == (2 if variant == "headwise" else 1)
    assert type(plain()) is MoT


@pytest.mark.parametrize("variant", VARIANTS)
def test_cache_replan_future_mask_and_actual_recorded_readout(variant):
    mot = tiny(variant).eval()
    activate(mot)
    data = inputs()
    data[-1][14:, 7] = False
    for _ in range(2):
        torch.testing.assert_close(cached(mot, data), joint(mot, data)["action"], atol=1e-6, rtol=1e-5)
        data[0]["action"] += 0.2
    expected = joint(mot, data)["action"]
    tokens, freqs, mods, mask = copy.deepcopy(data)
    tokens["spatial"], freqs["spatial"] = tokens["spatial"][:, :4], freqs["spatial"][:4]
    ids = list(range(10)) + [14, 15]
    mask = mask[ids][:, ids]
    layout(mot, future=0)
    torch.testing.assert_close(cached(mot, (tokens, freqs, mods, mask)), expected, atol=1e-6, rtol=1e-5)
    mot.enable_record([0, 1, 2])
    cached(mot, (tokens, freqs, mods, mask))
    records = [r for r in mot.get_and_reset_attention_weights() if "as_dynamic_alpha" in r]
    assert len(records) == 3
    for record in records:
        alpha = record["as_dynamic_alpha"]
        assert alpha.shape == (2, 2 if variant == "headwise" else 1, 2, 1)
        assert alpha.min() >= 0.05 and alpha.max() <= 0.95
        native = record["as_alpha_native_spatial"]
        copied = record["as_alpha_guided_spatial"]
        effective = (1 - alpha) * native + alpha * copied
        torch.testing.assert_close(effective, record["attn_weights"][..., 6:10])
        torch.testing.assert_close(effective.sum(-1), native.sum(-1))
        assert torch.count_nonzero(effective[..., 1]) == 0
        assert record["as_dynamic_alpha_variant"] == variant
        torch.testing.assert_close(record["attn_weights"].sum(-1), torch.ones_like(record["attn_weights"].sum(-1)))
    assert all(not value.requires_grad for value in mot._as_alpha_metrics.values())
    if variant == "bounded":
        assert mot._as_alpha_metrics["metric_as_dynamic_alpha/delta_logit_abs_max/layer_00"] <= 1
    if variant == "headwise":
        assert "metric_as_dynamic_alpha/head_01_alpha_mean/layer_00" in mot._as_alpha_metrics
    mot.reset_layer_alpha()
    assert not mot._as_alpha_metrics and mot._as_copy_layout is None
    with pytest.raises(ValueError, match="layout"):
        joint(mot, data)


@pytest.mark.parametrize("variant", VARIANTS)
def test_full_video_training_equals_current_frame_inference(variant):
    mot = tiny(variant).eval()
    activate(mot)
    data = inputs()
    expected = cached(mot, data)
    tokens, freqs, mods, _ = copy.deepcopy(data)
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


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("missing", ["head", "spatial", "both"])
def test_missing_modality_is_finite_and_falls_back(variant, missing):
    mot = tiny(variant).eval()
    activate(mot)
    q, k, v = [torch.randn(2, 16, 8) for _ in range(3)]
    mask = inputs()[-1]
    if missing in {"head", "both"}:
        mask[14:, :4] = False
    if missing in {"spatial", "both"}:
        mask[14:, 6:10] = False
    actual = mot._mixed_attention(q, k, v, mask)
    expected = MoT._mixed_attention(mot, q, k, v, mask)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_zero_init_gate_learns_with_checkpointed_backward(variant):
    mot = tiny(variant).train()
    mot.mot_checkpoint_mixed_attn = True
    for expert in mot.mixtures.values():
        expert.use_gradient_checkpointing = True
    optimizer = torch.optim.AdamW(mot.parameters(), lr=0.01)
    for step in range(2):
        optimizer.zero_grad()
        joint(mot, inputs())["action"].square().mean().backward()
        for gate in mot.as_dynamic_alpha_gates:
            assert gate.output_linear.weight.grad.abs().sum() > 0
            if step:
                assert gate.input_linear.weight.grad.abs().sum() > 0
            if variant == "bounded":
                assert gate.prior_logit.grad.abs().sum() > 0
        grad = mot.mixtures["spatial"].blocks[0].self_attn.v.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        optimizer.step()


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("detach", [True, False])
def test_gate_feature_detach_including_attention_evidence(variant, detach):
    mot = tiny(variant, detach_inputs=detach)
    activate(mot)
    q = torch.randn(2, 2, 8, requires_grad=True)
    vh, vs = [torch.randn(2, 2, 4, 4, requires_grad=True) for _ in range(2)]
    head, native, guided = [torch.rand(2, 2, 2, 4, requires_grad=True) for _ in range(3)]
    mot._predict_alpha(q, vh, vs, head, native, guided, 0).sum().backward()
    for tensor in (q, vh, vs, head, native, guided):
        if detach:
            assert tensor.grad is None
        else:
            assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


@pytest.mark.parametrize("variant", VARIANTS)
def test_bfloat16_autocast_backward(variant):
    mot = tiny(variant).to(torch.bfloat16).train()
    q, k, v = [torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = mot._mixed_attention(q, k, v, inputs()[-1])
    result.float().square().mean().backward()
    assert torch.isfinite(result).all() and torch.isfinite(q.grad).all()
    assert mot.as_dynamic_alpha_gates[0].output_linear.weight.grad.abs().sum() > 0


def test_headwise_outputs_can_disagree():
    gate = HeadwiseAlphaGate(8, num_heads=2, hidden_dim=16)
    with torch.no_grad():
        gate.output_linear.bias.copy_(torch.tensor([-2.0, 2.0]))
    result = gate(*[torch.randn(2, 3, 8) for _ in range(4)])
    assert result.shape == (2, 2, 3, 1)
    assert (result[:, 0] < result[:, 1]).all()


def test_aware_uses_full_maps_and_pre_norm_magnitudes():
    gate = AttentionAwareAlphaGate(8, num_heads=2, spatial_tokens=4, hidden_dim=16)
    native, copied = [torch.rand(2, 2, 3, 4) for _ in range(2)]
    nr, cr = [torch.randn(2, 2, 3, 4) for _ in range(2)]
    evidence = attention_evidence(native, copied, nr, cr)
    assert evidence.shape == (2, 3, 20)
    torch.testing.assert_close(evidence[..., :8], conditional(native).transpose(1, 2).flatten(2))
    torch.testing.assert_close(evidence[..., 8:16], conditional(copied).transpose(1, 2).flatten(2))
    features = [torch.randn(2, 3, 8) for _ in range(4)]
    for feature_index in (0, 8, 16, 18):
        with torch.no_grad():
            gate.input_linear.weight.zero_()
            gate.input_linear.bias.zero_()
            gate.input_linear.weight[0, 32 + feature_index] = 1
            gate.output_linear.weight.zero_()
            gate.output_linear.weight[0, 0] = 1
        before = gate(*features, evidence=evidence)
        changed = evidence.clone()
        changed[..., feature_index] += 0.5
        assert (gate(*features, evidence=changed) - before).abs().max() > 1e-5
    scaled = attention_evidence(native, copied, nr * 10, cr * 10)
    torch.testing.assert_close(evidence[..., :16], scaled[..., :16])
    assert (scaled[..., 16:] > evidence[..., 16:]).all()


def test_bounded_delta_limit_and_trainable_prior():
    gate = BoundedCorrectionAlphaGate(8, hidden_dim=16, max_delta=0.4)
    features = [torch.randn(2, 3, 8) for _ in range(4)]
    alpha, delta, prior = gate.forward_with_details(*features)
    torch.testing.assert_close(alpha, torch.full_like(alpha, 0.9))
    assert torch.count_nonzero(delta) == 0
    with torch.no_grad():
        gate.output_linear.weight.fill_(1000)
    alpha, delta, prior = gate.forward_with_details(*features)
    assert delta.abs().max() <= 0.4
    lower = 0.05 + 0.9 * (gate.prior_logit - 0.4).sigmoid()
    upper = 0.05 + 0.9 * (gate.prior_logit + 0.4).sigmoid()
    assert alpha.min() >= lower.item() - 1e-6 and alpha.max() <= upper.item() + 1e-6
    with torch.no_grad():
        gate.prior_logit.add_(-1)
    _, _, new_prior = gate.forward_with_details(*features)
    assert new_prior < prior
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            BoundedCorrectionAlphaGate(8, max_delta=invalid)


@pytest.mark.parametrize("variant", VARIANTS)
def test_exact_checkpoint_and_cross_variant_rejection(tmp_path, variant):
    obj = model(variant)
    optimizer = torch.optim.AdamW(obj.parameters())
    sum(p.square().sum() for p in obj.parameters()).backward()
    optimizer.step()
    path = tmp_path / "weights.pt"
    obj.save_checkpoint(path, optimizer, step=118005)
    restored = model(variant)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    payload = restored.load_checkpoint(path, restored_optimizer)
    assert payload["step"] == 118005 and restored_optimizer.state
    for key, tensor in obj.mot.state_dict().items():
        torch.testing.assert_close(restored.mot.state_dict()[key], tensor)
    for other in VARIANTS:
        if other != variant:
            with pytest.raises(ValueError):
                model(other)._load_payload(payload)
    with pytest.raises(ValueError):
        restored._load_payload(dict(payload, mot=original_tiny().state_dict()))
    with pytest.raises(ValueError, match="mismatch"):
        tiny(variant, detach_inputs=False).load_state_dict(obj.mot.state_dict())
    if variant == "bounded":
        with pytest.raises(ValueError, match="mismatch"):
            tiny(variant, max_delta=0.5).load_state_dict(obj.mot.state_dict())


@pytest.mark.parametrize("variant", VARIANTS)
def test_model_factory_alias_reset_and_losses(monkeypatch, variant):
    def base(cls, **kwargs):
        result = object.__new__(cls)
        nn.Module.__init__(result)
        result.mot = plain()
        upgrade_mot_to_action_spatial_middle_copy(
            result.mot, middle_layers=range(3), video_grid_hw=(3, 2),
            head_grid_hw=(2, 2), omega_grid_hw=(4, 4),
        )
        result.dit = result.mot
        return result
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "from_wan22_pretrained", classmethod(base))
    obj = CLASSES[variant].from_wan22_pretrained(as_dynamic_alpha_hidden_dim=16)
    assert obj.dit is obj.mot and obj.mot.as_dynamic_alpha_variant == variant
    params = {id(p) for p in obj.dit.parameters()}
    assert all(id(p) in params for p in obj.mot.as_dynamic_alpha_gates.parameters())
    def fake_loss(self, sample, tiled=False):
        assert self.mot._as_copy_layout is None
        self.mot._as_alpha_metrics["test"] = torch.tensor(0.9)
        return torch.tensor(3.0), {"old": 2.0}
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "training_loss", fake_loss)
    loss, metrics = obj.training_loss({})
    assert loss == 3 and metrics["old"] == 2 and metrics["test"] == pytest.approx(0.9)
    def fail(self, *args, **kwargs):
        layout(self.mot)
        raise RuntimeError("test failure")
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "infer_action", fail)
    with pytest.raises(RuntimeError):
        obj.infer_action()
    assert obj.mot._as_copy_layout is None and not obj.mot._attn_weights_buffer


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("config_name", ["train", "sim_robotwin"])
def test_hydra_factory_and_unchanged_loss(monkeypatch, variant, config_name):
    seen = {}
    def factory(cls, **kwargs):
        seen.update(kwargs)
        return cls.alpha_variant
    monkeypatch.setattr(CLASSES[variant], "from_wan22_pretrained", classmethod(factory))
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name, overrides=[f"task={PREFIX}{variant}"])
        base = compose(config_name, overrides=["task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_dynamic_alpha"])
    assert instantiate(cfg.model, device="cpu") == variant
    assert cfg.model.loss == base.model.loss
    assert seen["as_dynamic_alpha_hidden_dim"] == 128
    assert seen["as_dynamic_alpha_init"] == 0.9
    assert seen["as_dynamic_alpha_detach_inputs"] is True
    assert ("as_dynamic_alpha_max_delta" in seen) == (variant == "bounded")


def test_launcher_all_variants_compose_from_another_directory(tmp_path):
    script = ROOT / "scripts/train_dynamic_alpha_variants.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    for variant in VARIANTS:
        result = subprocess.run(
            ["bash", str(script), variant, "8", "43"],
            env=dict(os.environ, DYNAMIC_ALPHA_DRY_RUN="1"), cwd=tmp_path,
            check=True, capture_output=True, text=True,
        )
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
            cfg = compose("train", overrides=shlex.split(result.stdout)[3:])
        assert cfg.seed == 43 and cfg.batch_size == 4 and cfg.num_epochs == 5
        assert variant in cfg.model._target_
    for args in ([], ["unknown"], ["headwise", "0"]):
        result = subprocess.run(["bash", str(script), *args], capture_output=True)
        assert result.returncode == 2
