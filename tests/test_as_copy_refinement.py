"""Spatial rescore / local transport: independent math and real MoT paths."""

import copy
import os
from pathlib import Path
import subprocess

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch import nn

from fastwam.models.wan22.yrc_action_spatial_attn_middle_copy import (
    upgrade_mot_to_action_spatial_middle_copy,
)
from fastwam.models.wan22.yrc_as_copy_refinement import conditional, copied_prior
from fastwam.models.wan22.yrc_as_copy_spatial_rescore import (
    SpatialContentRescore, upgrade_spatial_rescore,
)
from fastwam.models.wan22.yrc_as_copy_local_transport import (
    LocalAttentionTransport, upgrade_local_transport,
)
from fastwam.models.wan22.yrc_fastwam_as_copy_spatial_rescore import FastWAMASCopySpatialRescore
from fastwam.models.wan22.yrc_fastwam_as_copy_local_transport import FastWAMASCopyLocalTransport
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import (
    FastWAMFutureASCopyGridMiddle,
)
from fastwam.models.wan22.yrc_mot import MoT
from test_as_copy_layer_alpha import layout
from test_spatial_readout import plain, inputs, joint, cached

ROOT = Path(__file__).resolve().parents[1]
MODES = ("spatial_rescore", "local_transport")
CLASSES = {"spatial_rescore": FastWAMASCopySpatialRescore,
           "local_transport": FastWAMASCopyLocalTransport}


def preserve():
    mot = plain()
    upgrade_mot_to_action_spatial_middle_copy(
        mot, middle_layers=range(3), video_grid_hw=(3, 2),
        head_grid_hw=(2, 2), omega_grid_hw=(4, 4),
    )
    layout(mot)
    return mot


def tiny(mode, base=None):
    mot = copy.deepcopy(base) if base is not None else preserve()
    if mode == "spatial_rescore":
        upgrade_spatial_rescore(mot)
    else:
        upgrade_local_transport(mot)
    layout(mot)
    return mot


def activate(mot):
    with torch.no_grad():
        for module in mot.as_refiners:
            next(module.parameters()).normal_(std=0.4)


def model(mode):
    obj = object.__new__(CLASSES[mode])
    nn.Module.__init__(obj)
    obj.device, obj.torch_dtype = torch.device("cpu"), torch.float32
    obj.mot = tiny(mode)
    obj.dit = obj.mot
    obj.spatial_perceiver, obj.proprio_encoder = nn.LayerNorm(8), None
    return obj


def test_rescore_zero_init_preserves_entire_preserve_mass_model():
    base = preserve().eval()
    mot = tiny("spatial_rescore", base).eval()
    expected, actual = joint(base, inputs()), joint(mot, inputs())
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], atol=1e-6, rtol=1e-5)
    assert not hasattr(base, "as_refiners") and type(plain()) is MoT


def test_rescore_is_bounded_and_depends_on_both_action_and_spatial():
    module = SpatialContentRescore(4, 1.0)
    with torch.no_grad():
        module.query_map.weight.normal_(std=0.2)
    prior = torch.rand(2, 2, 3, 6).softmax(-1)
    q, k = torch.randn(2, 2, 3, 4), torch.randn(2, 2, 6, 4)
    p, info = module(prior, q, k)
    assert info["delta"].abs().max() <= 1.0
    assert not torch.allclose(module(prior, q.flip(-1), k)[0], p)
    assert not torch.allclose(module(prior, q, k.flip(-1))[0], p)
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p.sum(-1)))


def test_local_transport_geometry_boundary_identity_prior_and_gradients():
    module = LocalAttentionTransport(4, (3, 4))
    v, s = torch.randn(2, 2, 12, 4), torch.randn(2, 2, 12, 4)
    initial = module(v, s)
    torch.testing.assert_close(initial.diagonal(dim1=-2, dim2=-1), torch.full((2, 2, 12), 0.95))
    torch.testing.assert_close(initial.sum(-1), torch.ones(2, 2, 12))
    assert torch.count_nonzero(initial[..., ~module.neighbor]) == 0
    # Corner has only three neighbors; never wrap the right edge to next row.
    assert initial[0, 0, 0, 1].item() == pytest.approx(0.05 / 3)
    assert initial[0, 0, 3, 4] == 0
    (initial * torch.randn_like(initial)).sum().backward()
    assert module.video_map.weight.grad.abs().sum() > 0
    with torch.no_grad():
        module.video_map.weight.normal_(std=0.3)
    changed = module(v, s)
    assert not torch.allclose(changed, initial)
    assert not torch.allclose(module(v.flip(-1), s), changed)
    assert not torch.allclose(module(v, s.flip(-1)), changed)
    torch.testing.assert_close(changed.sum(-1), torch.ones(2, 2, 12))
    assert torch.count_nonzero(changed[..., ~module.neighbor]) == 0


@pytest.mark.parametrize("mode", MODES)
def test_attention_oracle_mask_mass_and_recorded_effective_weights(mode):
    torch.manual_seed(4)
    mot = tiny(mode).eval()
    activate(mot)
    q, k, v = [torch.randn(2, 16, 8, requires_grad=True) for _ in range(3)]
    mask = inputs()[-1]
    mask[14:, 7] = False
    mot.enable_record([1])
    result = mot._mixed_attention(q, k, v, mask, layer_idx=1)
    record = mot.get_and_reset_attention_weights()[0]
    qh, kh, vh = [x.reshape(2, 16, 2, 4).transpose(1, 2) for x in (q, k, v)]
    weights = (qh @ kh.transpose(-1, -2) / 2).masked_fill(~mask, -torch.inf).softmax(-1)
    native, head = weights[..., 14:, 6:10], weights[..., 14:, :4]
    module = mot.as_refiners[1]
    if mode == "spatial_rescore":
        prior = copied_prior(head, native, mask[14:, 6:10])
        qa = torch.nn.functional.layer_norm(qh[..., 14:, :], (4,))
        ks = torch.nn.functional.layer_norm(kh[..., 6:10, :], (4,))
        delta = torch.tanh((qa @ module.query_map.weight.T) @ ks.transpose(-1, -2) / 2)
        effective = prior * delta.exp()
    else:
        vv = torch.nn.functional.layer_norm(vh[..., :4, :], (4,))
        vs = torch.nn.functional.layer_norm(vh[..., 6:10, :], (4,))
        delta = 2 * torch.tanh((vv @ module.video_map.weight.T) @ vs.transpose(-1, -2) / 2)
        positional = torch.full((4, 4), 0.05 / 3)
        positional.fill_diagonal_(0.95)
        transport = (positional.log() + delta).softmax(-1)
        effective = conditional(head) @ transport
        effective = effective * mask[14:, 6:10]
    effective = conditional(effective) * native.sum(-1, keepdim=True)
    expected_weights = weights.clone()
    expected_weights[..., 14:, 6:10] = effective
    expected = (expected_weights @ vh).transpose(1, 2).flatten(2)
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(record["attn_weights"], expected_weights.detach(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(effective.sum(-1), native.sum(-1))
    torch.testing.assert_close(expected_weights.sum(-1), torch.ones_like(weights.sum(-1)))
    assert effective[..., 1].count_nonzero() == 0
    params = (q, k, v, next(module.parameters()))
    got = torch.autograd.grad(result.square().mean(), params, retain_graph=True)
    wanted = torch.autograd.grad(expected.square().mean(), params)
    for actual, oracle in zip(got, wanted):
        torch.testing.assert_close(actual, oracle, atol=1e-6, rtol=1e-4)
        assert torch.isfinite(actual).all() and actual.abs().sum() > 0


@pytest.mark.parametrize("mode", MODES)
def test_joint_cached_replanning_future_exclusion_and_post_output_metrics(mode):
    mot = tiny(mode).eval()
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
    post = [v for k, v in mot._as_refinement_metrics.items() if "/spatial_post_o_gate_rms/" in k]
    assert len(post) == 3 and all(v > 0 for v in post)
    assert all(not v.requires_grad for v in mot._as_refinement_metrics.values())
    mot.reset_refinement()
    assert mot._as_copy_layout is None and not mot._as_spatial_reads
    with pytest.raises(ValueError, match="layout"):
        joint(mot, data)


@pytest.mark.parametrize("mode", MODES)
def test_full_video_train_and_current_frame_cache_match(mode):
    mot = tiny(mode).eval()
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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("missing", ["head", "spatial", "both"])
def test_masked_sources_and_destinations_fallback_without_nan(mode, missing):
    mot = tiny(mode).eval()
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


def test_negligible_video_mass_does_not_destroy_spatial_mass():
    native = torch.tensor([[[[0.05, 0.05]]]])
    head = torch.tensor([[[[5e-11, 5e-11]]]])
    p = copied_prior(head, native, torch.ones(1, 2, dtype=torch.bool))
    torch.testing.assert_close(p * native.sum(-1, keepdim=True), native)


@pytest.mark.parametrize("mode", MODES)
def test_post_projection_metric_excludes_common_bias_and_detects_zero_spatial(mode):
    mot = tiny(mode).eval()
    block = mot.mixtures["action"].blocks[0]
    spatial = torch.randn(2, 2, 8)
    mixed = torch.randn_like(spatial)
    residual = torch.randn(2, 2, 6)
    gate = torch.randn(2, 1, 6)
    zeros = torch.zeros_like(gate)
    with torch.no_grad():
        block.self_attn.o.bias.fill_(20)
    mot._as_spatial_reads[0] = spatial
    mot._apply_post_with_optional_checkpoint(
        block, residual, gate, zeros, zeros, zeros, False, mixed, None,
    )
    expected = (gate * torch.nn.functional.linear(spatial, block.self_attn.o.weight)).square().mean().sqrt()
    key = f"metric_as_copy_{mode}/spatial_post_o_gate_rms/layer_00"
    torch.testing.assert_close(mot._as_refinement_metrics[key], expected)
    mot._as_spatial_reads[0] = torch.zeros_like(spatial)
    mot._apply_post_with_optional_checkpoint(
        block, residual, gate, zeros, zeros, zeros, False, mixed, None,
    )
    assert mot._as_refinement_metrics[key] == 0


@pytest.mark.parametrize("mode", MODES)
def test_launcher_dry_run_from_other_directory(mode, tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/train_as_copy_refinement.sh"), mode, "8", "42"],
        cwd=tmp_path, env={**os.environ, "AS_REFINEMENT_DRY_RUN": "1"},
        text=True, capture_output=True, check=True,
    )
    assert f"task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_{mode}" in result.stdout
    assert "seed=42" in result.stdout and "wandb.mode=offline" in result.stdout


@pytest.mark.parametrize("mode", MODES)
def test_checkpointed_training_learns_from_first_step_and_keeps_spatial_gradient(mode):
    mot = tiny(mode).train()
    mot.mot_checkpoint_mixed_attn = True
    for expert in mot.mixtures.values():
        expert.use_gradient_checkpointing = True
    optimizer = torch.optim.AdamW(mot.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        joint(mot, inputs())["action"].square().mean().backward()
        for module in mot.as_refiners:
            grad = next(module.parameters()).grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
        grad = mot.mixtures["spatial"].blocks[0].self_attn.v.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        optimizer.step()


@pytest.mark.parametrize("mode", MODES)
def test_bfloat16_explicit_and_autocast(mode):
    mot = tiny(mode).to(torch.bfloat16).train()
    q, k, v = [torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    for autocast in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            result = mot._mixed_attention(q, k, v, inputs()[-1])
        result.float().square().mean().backward()
        assert torch.isfinite(result).all()
    assert next(mot.as_refiners[0].parameters()).grad.abs().sum() > 0


@pytest.mark.parametrize("mode", MODES)
def test_exact_checkpoint_optimizer_resume_and_reject_legacy(tmp_path, mode):
    obj = model(mode)
    optimizer = torch.optim.AdamW(obj.parameters())
    joint(obj.mot, inputs())["action"].square().mean().backward()
    optimizer.step()
    path = tmp_path / "weights.pt"
    obj.save_checkpoint(path, optimizer, step=7)
    restored = model(mode)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    payload = restored.load_checkpoint(path, restored_optimizer)
    assert payload["step"] == 7 and restored_optimizer.state
    layout(restored.mot)
    torch.testing.assert_close(joint(restored.mot, inputs())["action"], joint(obj.mot, inputs())["action"])
    broken = copy.deepcopy(payload)
    broken["mot"].pop("as_refinement_signature")
    with pytest.raises(ValueError, match="exactly match"):
        restored._load_refinement_payload(broken)
    broken = copy.deepcopy(payload)
    broken["mot"]["as_refinement_signature"][0] = 0
    with pytest.raises(ValueError, match="settings mismatch"):
        restored._load_refinement_payload(broken)
    other = model(MODES[1 - MODES.index(mode)])
    with pytest.raises(ValueError):
        other.load_checkpoint(path)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("config_name", ["train", "sim_robotwin"])
def test_config_factory_forwards_settings_and_preserves_losses(monkeypatch, mode, config_name):
    seen = {}
    def factory(cls, **kwargs):
        seen.update(kwargs)
        return "captured"
    monkeypatch.setattr(CLASSES[mode], "from_wan22_pretrained", classmethod(factory))
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name, overrides=[f"task=robotwin_uncond_3cam_384_1e-4_select_yrc_as_copy_{mode}"])
        base = compose(config_name, overrides=["task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_perceiver_future_as_copy_grid_all_preserve_mass"])
    assert instantiate(cfg.model, device="cpu") == "captured"
    assert cfg.model.loss == base.model.loss and cfg.data == base.data
    assert list(seen["as_copy_middle_layers"]) == list(range(30))
    assert seen["as_copy_scale"] == 1.0 and seen["loss_lambda_spatial_future_diversity"] == 0
    if mode == "spatial_rescore":
        assert seen["as_rescore_logit_bound"] == 1
    else:
        assert seen["as_transport_radius"] == 1 and seen["as_transport_center_probability"] == 0.95


@pytest.mark.parametrize("mode", MODES)
def test_real_factory_installs_trainable_modules_and_infer_cleans_on_failure(monkeypatch, mode):
    def base(cls, **kwargs):
        obj = object.__new__(cls)
        nn.Module.__init__(obj)
        obj.mot = preserve()
        obj.dit = obj.mot
        return obj
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "from_wan22_pretrained", classmethod(base))
    obj = CLASSES[mode].from_wan22_pretrained()
    assert obj.dit is obj.mot
    ids = {id(p) for p in obj.dit.parameters()}
    assert all(id(p) in ids for p in obj.mot.as_refiners.parameters())
    def fail(self, *args, **kwargs):
        layout(self.mot)
        raise RuntimeError("test failure")
    monkeypatch.setattr(FastWAMFutureASCopyGridMiddle, "infer_action", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        obj.infer_action()
    assert obj.mot._as_copy_layout is None and not obj.mot._as_spatial_reads


@pytest.mark.parametrize("settings", [{"radius": 0}, {"radius": 1.5},
    {"center_probability": 1}, {"center_probability": float("nan")}, {"logit_bound": -1}])
def test_invalid_local_settings_fail(settings):
    with pytest.raises(ValueError):
        LocalAttentionTransport(4, (2, 2), **settings)


@pytest.mark.parametrize("bound", [0, -1, float("inf"), float("nan"), 10])
def test_invalid_rescore_settings_fail(bound):
    with pytest.raises(ValueError):
        SpatialContentRescore(4, bound)
