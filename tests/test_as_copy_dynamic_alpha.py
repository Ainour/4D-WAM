"""Full-feature dynamic gate, real MoT paths, gradients and checkpoint contracts."""

import copy
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch import nn

from fastwam.models.wan22.yrc_action_spatial_attn_middle_copy import (
    upgrade_mot_to_action_spatial_middle_copy,
)
from fastwam.models.wan22.yrc_action_spatial_dynamic_alpha import (
    FullFeatureAlphaGate, conditional, upgrade_to_dynamic_alpha,
)
from fastwam.models.wan22.yrc_fastwam_as_copy_dynamic_alpha import FastWAMASCopyDynamicAlpha
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import (
    FastWAMFutureASCopyGridMiddle,
)
from fastwam.models.wan22.yrc_mot import MoT
from test_as_copy_layer_alpha import layout, tiny as static_tiny
from test_spatial_readout import plain, inputs, joint, cached

ROOT = Path(__file__).resolve().parents[1]
TASK = "robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_dynamic_alpha"


def tiny(**kwargs):
    mot = plain()
    upgrade_mot_to_action_spatial_middle_copy(
        mot, middle_layers=range(3), video_grid_hw=(3, 2),
        head_grid_hw=(2, 2), omega_grid_hw=(4, 4),
    )
    upgrade_to_dynamic_alpha(mot, hidden_dim=16, **kwargs)
    layout(mot)
    return mot


def activate(mot):
    with torch.no_grad():
        for gate in mot.as_dynamic_alpha_gates:
            gate.output_linear.weight.normal_(std=0.15)


def model(**kwargs):
    obj = object.__new__(FastWAMASCopyDynamicAlpha)
    nn.Module.__init__(obj)
    obj.device, obj.torch_dtype = torch.device("cpu"), torch.float32
    obj.mot = tiny(**kwargs)
    obj.dit = obj.mot
    obj.spatial_perceiver, obj.proprio_encoder = nn.LayerNorm(8), None
    return obj


def test_full_width_initialization_and_input_conditioning():
    torch.manual_seed(7)
    gate = FullFeatureAlphaGate(8, hidden_dim=16)
    values = [torch.randn(2, 3, 8) for _ in range(4)]
    assert gate.input_linear.in_features == 32
    initial = gate(*values)
    assert initial.shape == (2, 1, 3, 1)
    torch.testing.assert_close(initial, torch.full_like(initial, 0.9))
    with torch.no_grad():
        gate.output_linear.weight.normal_(std=0.2)
    reference = gate(*values)
    for index in range(4):
        changed = list(values)
        changed[index] = torch.randn_like(changed[index])
        assert (gate(*changed) - reference).abs().max() > 1e-6
    assert reference.min() >= 0.05 and reference.max() <= 0.95
    assert reference.std() > 0


@pytest.mark.parametrize("detach", [True, False])
def test_gate_detach_and_gradient_flow(detach):
    gate = FullFeatureAlphaGate(8, detach_inputs=detach)
    with torch.no_grad():
        gate.output_linear.weight.normal_(std=0.1)
    features = [torch.randn(2, 3, 8, requires_grad=True) for _ in range(4)]
    gate(*features).square().mean().backward()
    for feature in features:
        if detach:
            assert feature.grad is None
        else:
            assert feature.grad.abs().sum() > 0
    for parameter in gate.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_initial_model_matches_static_alpha_without_touching_baseline():
    torch.manual_seed(17)
    mot = tiny().eval()
    static = static_tiny().eval()
    base_keys = plain().state_dict().keys()
    static.load_state_dict({k: v for k, v in mot.state_dict().items() if k in base_keys}, strict=False)
    expected, actual = joint(static, inputs()), joint(mot, inputs())
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], atol=1e-6, rtol=1e-5)
    assert type(plain()) is MoT and not hasattr(static, "as_dynamic_alpha_gates")


def test_attention_oracle_gradients_masks_and_recorder():
    torch.manual_seed(4)
    mot = tiny().eval()
    activate(mot)
    q, k, v = [torch.randn(2, 16, 8, requires_grad=True) for _ in range(3)]
    mask = inputs()[-1]
    mask[14:, 7] = False
    native_output = MoT._mixed_attention(mot, q, k, v, mask)
    mot.enable_record([1])
    actual = mot._mixed_attention(q, k, v, mask, layer_idx=1)
    record = mot.get_and_reset_attention_weights()[0]
    qh, kh, vh = [x.reshape(2, 16, 2, 4).transpose(1, 2) for x in (q, k, v)]
    weights = ((qh @ kh.transpose(-1, -2)) / 2).masked_fill(~mask, -torch.inf).softmax(-1)
    spatial, head = weights[..., 14:, 6:10], weights[..., 14:, :4]
    allowed_head = head * mask[14:, 6:10]

    def read(attn, values):
        return (conditional(attn) @ values).transpose(1, 2).flatten(2)

    alpha = mot.as_dynamic_alpha_gates[1](
        q[:, 14:], read(head, vh[..., :4, :]),
        read(spatial, vh[..., 6:10, :]), read(allowed_head, vh[..., 6:10, :]),
    )
    expected_weights = weights.clone()
    expected_weights[..., 14:, 6:10] = (
        (1 - alpha) * spatial + alpha * conditional(allowed_head) * spatial.sum(-1, keepdim=True)
    )
    expected = (expected_weights @ vh).transpose(1, 2).flatten(2)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual[:, :14], native_output[:, :14], rtol=0, atol=0)
    torch.testing.assert_close(record["as_dynamic_alpha"], alpha)
    torch.testing.assert_close(record["attn_weights"], expected_weights.detach(), atol=1e-6, rtol=1e-5)
    assert torch.count_nonzero(record["as_alpha_effective_spatial"][..., 1]) == 0
    torch.testing.assert_close(record["attn_weights"].sum(-1), torch.ones_like(weights.sum(-1)))
    gate_weight = mot.as_dynamic_alpha_gates[1].input_linear.weight
    parameters = (q, k, v, gate_weight)
    actual_grad = torch.autograd.grad(actual.square().mean(), parameters, retain_graph=True)
    expected_grad = torch.autograd.grad(expected.square().mean(), parameters)
    for got, wanted in zip(actual_grad, expected_grad):
        torch.testing.assert_close(got, wanted, atol=1e-6, rtol=1e-4)
        assert torch.isfinite(got).all() and got.abs().sum() > 0


def test_joint_cached_replan_future_omission_and_reset():
    mot = tiny().eval()
    activate(mot)
    data = inputs()
    for _ in range(2):
        torch.testing.assert_close(cached(mot, data), joint(mot, data)["action"], atol=1e-6, rtol=1e-5)
        data[0]["action"] += 0.2
    expected = joint(mot, data)["action"]
    tokens, freqs, mods, mask = copy.deepcopy(data)
    tokens["spatial"], freqs["spatial"] = tokens["spatial"][:, :4], freqs["spatial"][:4]
    ids = list(range(10)) + [14, 15]
    layout(mot, future=0)
    torch.testing.assert_close(cached(mot, (tokens, freqs, mods, mask[ids][:, ids])), expected, atol=1e-6, rtol=1e-5)
    assert len(mot._as_alpha_metrics) == 3 * 14
    assert all(not value.requires_grad for value in mot._as_alpha_metrics.values())
    mot.reset_layer_alpha()
    assert mot._as_copy_layout is None and not mot._as_alpha_metrics
    with pytest.raises(ValueError, match="layout"):
        joint(mot, data)


def test_full_video_training_matches_first_frame_cache():
    mot = tiny().eval()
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


def test_gate_features_exclude_wrist_future_and_other_action_values():
    mot = tiny().eval()
    activate(mot)
    q, k, v = [torch.randn(2, 16, 8) for _ in range(3)]
    mask = inputs()[-1]
    mot.enable_record([0])
    mot._mixed_attention(q, k, v, mask)
    expected = mot.get_and_reset_attention_weights()[0]["as_dynamic_alpha"]
    # Wrist attention changes joint masses, but not conditional head/S distributions.
    k[:, 4:6] *= 2
    v[:, 4:6] *= 20
    k[:, 10:] *= 3
    v[:, 10:] *= 20
    mot._mixed_attention(q, k, v, mask)
    actual = mot.get_and_reset_attention_weights()[0]["as_dynamic_alpha"]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("missing", ["head", "spatial", "both"])
def test_all_masked_candidates_are_finite_and_preserve_mass(missing):
    mot = tiny().eval()
    q, k, v = [torch.randn(2, 16, 8) for _ in range(3)]
    mask = inputs()[-1]
    if missing in {"head", "both"}:
        mask[14:, :4] = False
    if missing in {"spatial", "both"}:
        mask[14:, 6:10] = False
    actual = mot._mixed_attention(q, k, v, mask)
    expected = MoT._mixed_attention(mot, q, k, v, mask)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_checkpointed_backward_zero_init_then_gate_learns():
    mot = tiny().train()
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
        grad = mot.mixtures["spatial"].blocks[0].self_attn.v.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        optimizer.step()


def test_bfloat16_autocast_and_explicit_dtype():
    mot = tiny().to(torch.bfloat16).train()
    q, k, v = [torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    for autocast in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            result = mot._mixed_attention(q, k, v, inputs()[-1])
        result.float().square().mean().backward()
        assert torch.isfinite(result).all()
    assert mot.as_dynamic_alpha_gates[0].output_linear.weight.grad.abs().sum() > 0


def test_checkpoint_exact_resume_and_reject_incompatible(tmp_path):
    original = model()
    optimizer = torch.optim.AdamW(original.parameters())
    sum(p.square().sum() for p in original.parameters()).backward()
    optimizer.step()
    path = tmp_path / "weights.pt"
    original.save_checkpoint(path, optimizer, step=118005)
    restored = model()
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    payload = restored.load_checkpoint(path, restored_optimizer)
    assert payload["step"] == 118005 and restored_optimizer.state
    for key, tensor in original.mot.state_dict().items():
        torch.testing.assert_close(restored.mot.state_dict()[key], tensor)
    with pytest.raises(ValueError, match="mismatch"):
        model(alpha_min=0.02)._load_payload(payload)
    with pytest.raises(ValueError, match="mismatch"):
        tiny(detach_inputs=False).load_state_dict(original.mot.state_dict())
    bad = dict(payload, mot=static_tiny().state_dict())
    with pytest.raises(ValueError, match="exactly"):
        restored._load_payload(bad)
    with pytest.raises(ValueError, match="warm-start"):
        restored.warm_start_preserve_mass(path)
    bad = dict(payload, spatial_perceiver={"bad": torch.zeros(1)})
    with pytest.raises(ValueError, match="spatial_perceiver"):
        restored._load_payload(bad)


def test_lifecycle_keeps_loss_and_clears_failed_inference(monkeypatch):
    obj = model()
    def loss(self, sample, tiled=False):
        assert self.mot._as_copy_layout is None
        self.mot._as_alpha_metrics["test_metric"] = torch.tensor(0.9)
        return torch.tensor(3.0), {"old": 2.0}
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "training_loss", loss)
    value, metrics = obj.training_loss({})
    assert value == 3 and metrics == {"old": 2.0, "test_metric": pytest.approx(0.9)}
    def fail(self, *args, **kwargs):
        layout(self.mot)
        raise RuntimeError("deliberate failure")
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "infer_action", fail)
    with pytest.raises(RuntimeError):
        obj.infer_action()
    assert obj.mot._as_copy_layout is None and not obj.mot._attn_weights_buffer


@pytest.mark.parametrize("config_name", ["train", "sim_robotwin"])
def test_hydra_factory_full_width_settings_and_loss(monkeypatch, config_name):
    seen = {}
    def factory(cls, **kwargs):
        seen.update(kwargs)
        return "captured"
    monkeypatch.setattr(FastWAMASCopyDynamicAlpha, "from_wan22_pretrained", classmethod(factory))
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name, overrides=[f"task={TASK}"])
        base = compose(config_name, overrides=[
            "task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid_all_preserve_mass",
        ])
    assert instantiate(cfg.model, device="cpu") == "captured"
    assert seen["as_dynamic_alpha_hidden_dim"] == 128
    assert seen["as_dynamic_alpha_init"] == 0.9 and seen["as_dynamic_alpha_min"] == 0.05
    assert seen["as_dynamic_alpha_detach_inputs"] is True
    assert "as_alpha_init" not in seen and list(seen["as_copy_middle_layers"]) == list(range(30))
    assert cfg.model.loss == base.model.loss
    assert seen["loss_lambda_spatial_future_diversity"] == 0


def test_model_factory_really_upgrades_mot_alias(monkeypatch):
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
    obj = FastWAMASCopyDynamicAlpha.from_wan22_pretrained(as_dynamic_alpha_hidden_dim=16)
    assert obj.dit is obj.mot and len(obj.mot.as_dynamic_alpha_gates) == 3
    parameter_ids = {id(p) for p in obj.dit.parameters()}
    assert all(id(p) in parameter_ids for p in obj.mot.as_dynamic_alpha_gates.parameters())


@pytest.mark.parametrize("settings", [
    {"alpha_init": 0.95}, {"alpha_init": float("nan")},
    {"alpha_min": -0.1}, {"alpha_min": 0.5}, {"hidden_dim": 0},
    {"hidden_dim": 1.2}, {"detach_inputs": "false"},
])
def test_invalid_gate_configuration(settings):
    with pytest.raises((TypeError, ValueError)):
        FullFeatureAlphaGate(8, **settings)
