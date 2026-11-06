"""Real MoT loops: isolated readout, masks, cache, gradients and checkpoints."""

import copy
import os
from pathlib import Path
import shlex
import subprocess

import pytest
import torch
from torch import nn

from fastwam.models.wan22.yrc_mot import MoT
from fastwam.models.wan22.yrc_spatial_readout import upgrade_spatial_readout
from fastwam.models.wan22.yrc_fastwam_spatial_soft_video_prior import FastWAMSpatialSoftVideoPrior
from fastwam.models.wan22.yrc_fastwam_spatial_query import FastWAMSpatialQuery
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti import (
    FastWAMFutureAntiCollapseGridPoolFutureAnti,
)


MODES = ("soft_video_prior", "spatial_query")
ROOT = Path(__file__).resolve().parents[1]


class TinyAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(width, 8) for _ in range(3))
        self.o = nn.Linear(8, width)
        self.norm_q, self.norm_k = nn.LayerNorm(8), nn.LayerNorm(8)


class TinyBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.num_heads = 2
        self.self_attn = TinyAttention(width)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ffn = nn.Linear(width, width)
        modulation = torch.zeros(1, 6, width)
        modulation[:, 2] = 1
        modulation[:, 5] = 0.2
        self.modulation = nn.Parameter(modulation)

    @staticmethod
    def gate(x, gate, update):
        return x + gate * update


class TinyExpert(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock(width) for _ in range(3)])
        self.num_heads, self.attn_head_dim = 2, 4
        self.use_gradient_checkpointing = False


def plain():
    return MoT({"video": TinyExpert(12), "spatial": TinyExpert(8), "action": TinyExpert(6)},
               mot_checkpoint_mixed_attn=False)


def set_layout(mot, video=6, future=4):
    mot.set_spatial_readout_layout(video_len=video, spatial_curr_len=4,
                                   spatial_future_len=future, action_len=2, first_frame_len=6)
    mot.set_vis_cache_meta(video_seq_len=video, spatial_seq_len=4 + future)


def upgraded(mode, baseline=None, **kwargs):
    mot = copy.deepcopy(baseline) if baseline is not None else plain()
    upgrade_spatial_readout(mot, mode=mode, layers=kwargs.pop("layers", (0, 1, 2)),
                           video_grid_hw=(3, 2), head_grid_hw=(2, 2), query_rank=2, **kwargs)
    set_layout(mot)
    return mot


def activate(mot):
    with torch.no_grad():
        for alpha in mot.sr_strength.values():
            alpha.fill_(0.4)
        for adapter in mot.sr_adapters.values():
            adapter.up.weight.normal_(std=0.3)


def inputs(dtype=torch.float32):
    torch.manual_seed(23)
    tokens = {"video": torch.randn(2, 6, 12).to(dtype),
              "spatial": torch.randn(2, 8, 8).to(dtype), "action": torch.randn(2, 2, 6).to(dtype)}
    freqs = {name: torch.polar(torch.ones(x.shape[1], 1, 2), torch.randn(x.shape[1], 1, 2))
             for name, x in tokens.items()}
    mods = {name: torch.zeros(2, 6, x.shape[-1], dtype=dtype) for name, x in tokens.items()}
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
    prefix = tokens["video"].shape[1] + tokens["spatial"].shape[1]
    cache = mot.prefill_video_spatial_cache(
        video_tokens=tokens["video"], video_freqs=freqs["video"], video_t_mod=mods["video"],
        video_context_payload=None, spatial_tokens=tokens["spatial"], spatial_freqs=freqs["spatial"],
        spatial_t_mod=mods["spatial"], spatial_context_payload=None,
        video_spatial_attention_mask=mask[:prefix, :prefix],
    )
    return mot.forward_action_with_video_cache(
        action_tokens=tokens["action"], action_freqs=freqs["action"], action_t_mod=mods["action"],
        action_context_payload=None, video_kv_cache=cache, attention_mask=mask, video_seq_len=prefix,
    )


def mixed(mot, q, k, v, mask, layer=0):
    return mot._mixed_attention(q, k, v, mask, layer_idx=layer,
                                expert_order=["video", "spatial", "action"], seq_lens=[6, 8, 2])


@pytest.mark.parametrize("mode", MODES)
def test_zero_init_preserves_entire_multilayer_baseline(mode):
    baseline = plain().eval()
    mot = upgraded(mode, baseline).eval()
    expected, actual = joint(baseline, inputs()), joint(mot, inputs())
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    assert type(baseline) is MoT


@pytest.mark.parametrize("mode", MODES)
def test_joint_cached_repeated_denoising_and_no_future_in_inference(mode):
    mot = upgraded(mode).eval()
    activate(mot)
    data = inputs()
    expected = joint(mot, data)["action"]
    torch.testing.assert_close(cached(mot, data), expected, rtol=1e-5, atol=1e-6)
    data[0]["action"] += 0.3
    torch.testing.assert_close(cached(mot, data), joint(mot, data)["action"], rtol=1e-5, atol=1e-6)
    # Actual inference omits future S entirely; action must still match.
    full = joint(mot, data)["action"]
    tokens, freqs, mods, mask = copy.deepcopy(data)
    tokens["spatial"], freqs["spatial"] = tokens["spatial"][:, :4], freqs["spatial"][:4]
    ids = list(range(10)) + [14, 15]
    mask = mask[ids][:, ids]
    set_layout(mot, future=0)
    torch.testing.assert_close(cached(mot, (tokens, freqs, mods, mask)), full, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_full_video_training_matches_current_frame_cache(mode):
    mot = upgraded(mode).eval()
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
    set_layout(mot, video=12)
    torch.testing.assert_close(joint(mot, (tokens, freqs, mods, mask))["action"], expected,
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", MODES)
def test_only_action_rows_change_mass_masks_and_recorder_are_correct(mode):
    mot = upgraded(mode, layers=(0,)).eval()
    activate(mot)
    q, k, v = [torch.randn(2, 16, 8) for _ in range(3)]
    mask = inputs()[-1]
    mask[14:, 7] = False  # One spatial token is not readable.
    native = MoT._mixed_attention(mot, q, k, v, mask)
    mot.enable_record([0])
    actual = mixed(mot, q, k, v, mask)
    torch.testing.assert_close(actual[:, :14], native[:, :14], rtol=0, atol=0)
    assert not torch.equal(actual[:, 14:], native[:, 14:])
    record = mot.get_and_reset_attention_weights()[0]
    effective = record["attn_weights"][:, :, 14:]
    original = record["sr_native_action_attention"]
    torch.testing.assert_close(effective[..., 6:10].sum(-1), original[..., 6:10].sum(-1))
    torch.testing.assert_close(effective[..., :6], original[..., :6], rtol=0, atol=0)
    torch.testing.assert_close(effective[..., 10:], original[..., 10:], rtol=0, atol=0)
    torch.testing.assert_close(effective.sum(-1), torch.ones_like(effective.sum(-1)))
    assert torch.count_nonzero(effective[..., 7]) == 0
    assert torch.count_nonzero(effective[..., 10:14]) == 0
    vh = mot._heads(v)
    reference = (effective @ vh).transpose(1, 2).flatten(2)
    torch.testing.assert_close(actual[:, 14:], reference, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(record["attn_weights_avg"], record["attn_weights"].mean(1))
    mot.disable_record()
    torch.testing.assert_close(mixed(mot, q, k, v, mask, layer=1), native, rtol=0, atol=0)


@pytest.mark.parametrize("mode", MODES)
def test_no_spatial_keys_or_no_head_keys_are_finite(mode):
    mot = upgraded(mode).eval()
    activate(mot)
    q, k, v = [torch.randn(2, 16, 8) for _ in range(3)]
    mask = inputs()[-1]
    mask[14:, 6:10] = False
    expected = MoT._mixed_attention(mot, q, k, v, mask)
    actual = mixed(mot, q, k, v, mask)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    mask = inputs()[-1]
    mask[14:, :4] = False
    actual = mixed(mot, q, k, v, mask)
    assert torch.isfinite(actual).all()
    if mode == "soft_video_prior":
        torch.testing.assert_close(actual, MoT._mixed_attention(mot, q, k, v, mask), rtol=0, atol=0)


def test_prior_uses_head_only_and_is_detached():
    mot = upgraded("soft_video_prior").eval()
    activate(mot)
    query = torch.randn(2, 2, 2, 4, requires_grad=True)
    keys = torch.randn(2, 2, 16, 4, requires_grad=True)
    values = torch.randn_like(keys)
    allowed = inputs()[-1][14:][None, None]
    correction, info = mot._readout(query, keys, values, allowed, slice(6, 10), slice(0, 4), 0)
    assert not info["prior"].requires_grad
    changed = keys.detach().clone()
    changed[..., 4:6, :] *= 20  # wrist camera affects mass, but not head prior.
    _, other = mot._readout(query, changed, values, allowed, slice(6, 10), slice(0, 4), 0)
    torch.testing.assert_close(info["prior"], other["prior"], rtol=0, atol=0)
    torch.testing.assert_close(info["effective"], other["effective"], rtol=0, atol=0)
    correction.square().mean().backward()
    assert query.grad is not None and keys.grad is not None


@pytest.mark.parametrize("mode", MODES)
def test_checkpointed_backward_reaches_new_parameters_and_spatial_values(mode):
    mot = upgraded(mode).train()
    mot.mot_checkpoint_mixed_attn = True
    for expert in mot.mixtures.values():
        expert.use_gradient_checkpointing = True
    joint(mot, inputs())["action"].square().mean().backward()
    for layer in (0, 1, 2):
        parameter = (mot.sr_strength[str(layer)] if mode == "soft_video_prior"
                     else mot.sr_adapters[str(layer)].up.weight)
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    spatial_grad = mot.mixtures["spatial"].blocks[0].self_attn.v.weight.grad
    assert spatial_grad is not None and spatial_grad.abs().sum() > 0


@pytest.mark.parametrize("mode", MODES)
def test_bfloat16_autocast_zero_init_and_nonzero_backward(mode):
    mot = upgraded(mode).to(torch.bfloat16).train()
    q, k, v = [torch.randn(2, 16, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    mask = inputs()[-1]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        native = MoT._mixed_attention(mot, q, k, v, mask)
        actual = mixed(mot, q, k, v, mask)
    torch.testing.assert_close(actual, native, rtol=0, atol=0)
    activate(mot)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = mixed(mot, q, k, v, mask)
    actual.float().square().mean().backward()
    assert torch.isfinite(actual).all() and torch.isfinite(q.grad).all()


@pytest.mark.parametrize("mode", MODES)
def test_all_layer_metrics_and_reset(mode):
    mot = upgraded(mode).eval()
    activate(mot)
    mot.enable_record([0, 1, 2])
    cached(mot, inputs())
    records = mot.get_and_reset_attention_weights()
    assert sum("sr_effective_spatial_conditional" in row for row in records) == 3
    for layer in range(3):
        assert f"metric_sr_l{layer}_correction_rms" in mot._sr_metrics
    set_layout(mot)
    assert mot._sr_metrics == {}
    mot.reset_spatial_readout()
    assert mot._sr_layout is None
    with pytest.raises(RuntimeError, match="layout"):
        joint(mot, inputs())


@pytest.mark.parametrize("mode", MODES)
def test_invalid_configuration_and_layout_fail_loudly(mode):
    for kwargs in (dict(layers=(3,)), dict(layers=()), dict(prior_smoothing=0),
                   dict(prior_smoothing=float("nan")), dict(prior_max_strength=-1)):
        with pytest.raises(ValueError):
            upgraded(mode, **kwargs)
    mot = upgraded(mode)
    with pytest.raises(ValueError, match="token count"):
        mot.set_spatial_readout_layout(video_len=6, spatial_curr_len=5,
                                       spatial_future_len=4, action_len=2, first_frame_len=6)
    with pytest.raises(ValueError, match="Head camera"):
        upgrade_spatial_readout(plain(), mode=mode, layers=(0,), head_grid_hw=(8, 11))


def lightweight_model(mode):
    cls = FastWAMSpatialSoftVideoPrior if mode == "soft_video_prior" else FastWAMSpatialQuery
    model = object.__new__(cls)
    nn.Module.__init__(model)
    model.device, model.torch_dtype = torch.device("cpu"), torch.float32
    model.mot = upgraded(mode)
    model.spatial_perceiver, model.proprio_encoder = nn.LayerNorm(8), None
    return model


@pytest.mark.parametrize("mode", MODES)
def test_exact_resume_native_warmstart_and_checkpoint_mismatch(tmp_path, mode):
    model = lightweight_model(mode)
    optimizer = torch.optim.AdamW(model.parameters())
    sum(p.square().sum() for p in model.parameters()).backward()
    optimizer.step()
    path = tmp_path / "checkpoint.pt"
    model.save_checkpoint(path, optimizer=optimizer, step=123)
    restored = lightweight_model(mode)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    payload = restored.load_checkpoint(path, optimizer=restored_optimizer)
    assert payload["step"] == 123 and restored_optimizer.state
    for name, tensor in model.mot.state_dict().items():
        torch.testing.assert_close(restored.mot.state_dict()[name], tensor)
    changed = upgraded(mode, layers=(0, 1))
    with pytest.raises(ValueError, match="mismatch"):
        changed.load_state_dict(model.mot.state_dict(), strict=False)
    other = lightweight_model(MODES[1] if mode == MODES[0] else MODES[0])
    with pytest.raises(ValueError, match="mismatch"):
        other.load_checkpoint(path)
    baseline = copy.deepcopy(payload)
    baseline["mot"] = {k: v for k, v in baseline["mot"].items() if not k.startswith("sr_")}
    torch.save(baseline, tmp_path / "baseline.pt")
    fresh_optimizer = torch.optim.AdamW(restored.parameters())
    restored.load_checkpoint(tmp_path / "baseline.pt", optimizer=fresh_optimizer)
    assert not fresh_optimizer.state
    assert all(torch.count_nonzero(p) == 0 for p in restored.mot.sr_strength.values())
    assert all(torch.count_nonzero(a.up.weight) == 0 for a in restored.mot.sr_adapters.values())
    baseline["spatial_perceiver"] = {"latents": torch.randn(128, 8)}
    torch.save(baseline, tmp_path / "perceiver.pt")
    with pytest.raises(ValueError, match="GridPool"):
        restored.load_checkpoint(tmp_path / "perceiver.pt")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("config_name", ["train", "sim_robotwin"])
def test_hydra_and_factory_forwarding(monkeypatch, mode, config_name):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    cls = FastWAMSpatialSoftVideoPrior if mode == "soft_video_prior" else FastWAMSpatialQuery
    seen = {}
    def capture(cls, **kwargs):
        seen.update(kwargs)
        return "captured"
    monkeypatch.setattr(cls, "from_wan22_pretrained", classmethod(capture))
    task = f"robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_{mode}"
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name=config_name, overrides=[f"task={task}", "model.sr_query_rank=8"])
    assert instantiate(cfg.model, device="cpu") == "captured"
    assert list(seen["sr_layers"]) == [6, 7, 8, 11, 12]
    assert seen["sr_query_rank"] == 8 and seen["sr_detach_video_prior"]
    assert list(seen["spatial_pool_output_hw"]) == [8, 10]
    assert seen["loss_lambda_spatial_future"] == 1
    assert seen["loss_lambda_spatial_future_diversity"] == 0.1
    assert seen["loss_lambda_spatial_future_variance"] == 0.05
    assert not seen["use_spatial_future_cosine"]


def test_shell_scripts_syntax_and_reject_invalid_arguments():
    for name in ("train_spatial_readout.sh", "eval_spatial_readout.sh"):
        script = ROOT / "scripts" / name
        subprocess.run(["bash", "-n", str(script)], check=True)
        result = subprocess.run(["bash", str(script)], capture_output=True, text=True)
        assert result.returncode == 2 and "Usage:" in result.stderr


@pytest.mark.parametrize("mode", (*MODES, "baseline"))
def test_eval_script_dryrun_full_command_composes(tmp_path, mode):
    from hydra import compose, initialize_config_dir

    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"dryrun only, never loaded")
    environment = dict(os.environ, READOUT_EVAL_DRY_RUN="1")
    environment.pop("READOUT_EVAL_TASKS", None)
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/eval_spatial_readout.sh"), mode,
         str(checkpoint), "0", "unit_test_only"],
        env=environment, capture_output=True, text=True, check=True, cwd=tmp_path,
    )
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert len(commands) == 10
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name="sim_robotwin", overrides=commands[0][2:])
    assert cfg.EVALUATION.policy_name == "fastwam_policy_yrc"
    assert cfg.EVALUATION.eval_num_episodes == 100 and cfg.seed == 42
    assert cfg.EVALUATION.num_inference_steps == 10 and cfg.EVALUATION.replan_steps == 24
    assert cfg.EVALUATION.results_root == "/mnt/data/oss/data/evaluate_results/robotwin"
    assert cfg.model.loss.lambda_spatial_future_diversity == 0.1
    assert cfg.model.loss.lambda_spatial_future_variance == 0.05


@pytest.mark.parametrize("mode", MODES)
def test_model_lifecycle_preserves_losses_and_resets_on_failed_inference(monkeypatch, mode):
    model = lightweight_model(mode)
    parent = FastWAMFutureAntiCollapseGridPoolFutureAnti
    assert type(model)._spatial_future_anti_loss is parent._spatial_future_anti_loss
    expected_loss = torch.tensor(3.0, requires_grad=True)

    def fake_loss(self, sample, tiled=False):
        assert self.mot._sr_layout is None and not self.mot._sr_metrics
        self.mot._sr_metrics["metric_sr_l0_correction_rms"] = torch.tensor(0.25)
        return expected_loss, {"loss_original": 3.0}

    monkeypatch.setattr(parent, "training_loss", fake_loss)
    actual_loss, metrics = model.training_loss({})
    assert actual_loss is expected_loss
    assert metrics == {"loss_original": 3.0, "metric_sr_l0_correction_rms": 0.25}

    def fake_infer(self, *args, **kwargs):
        assert self.mot._sr_layout is None and not self.mot._sr_metrics
        set_layout(self.mot)
        raise RuntimeError("deliberate inference failure")

    monkeypatch.setattr(parent, "infer_action", fake_infer)
    with pytest.raises(RuntimeError, match="deliberate"):
        model.infer_action()
    assert model.mot._sr_layout is None
