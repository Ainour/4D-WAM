"""Spatial-expert Wan init and head-aligned RoPE (CPU, small real modules)."""

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fastwam.models.wan22.wan_video_dit import precompute_freqs_cis_3d, rope_apply
from fastwam.models.wan22.yrc_fastwam_spatial_future_anti import (
    FastWAMSpatialFutureAnti,
    check_variant_meta,
)
from fastwam.models.wan22.yrc_spatial_dit import SpatialDiT
from fastwam.models.wan22.yrc_spatial_expert_init_rope import (
    SPATIAL_BACKBONE_PAYLOAD_KIND,
    HeadAlignedRoPESpatialDiT,
    build_spatial_backbone_state,
    expected_variant_meta,
    head_aligned_spatial_freqs,
    install_head_aligned_rope,
    load_spatial_backbone,
    resize_tensor_like_action_backbone,
    spatial_expert_meta,
)

ROOT = Path(__file__).resolve().parents[1]
HEAD_DIM = 8


def tiny_spatial(hidden=16, layers=2, text_dim=6):
    torch.manual_seed(0)
    return SpatialDiT(
        hidden_dim=hidden, ffn_dim=2 * hidden, eps=1e-6, num_heads=2,
        attn_head_dim=HEAD_DIM, num_layers=layers, text_dim=text_dim,
    )


def fake_video_expert(head_dim=HEAD_DIM):
    return SimpleNamespace(freqs=precompute_freqs_cis_3d(head_dim), attn_head_dim=head_dim)


def wan_video_freqs(freqs_3d, f, h, w):
    """Exact copy of the layout in WanModel.pre_dit."""
    return torch.cat([
        freqs_3d[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        freqs_3d[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        freqs_3d[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, -1)


# --------------------------------------------------------------------------- RoPE


def test_head_freqs_equal_video_freqs_at_matching_positions():
    freqs_3d = precompute_freqs_cis_3d(128)
    video = wan_video_freqs(freqs_3d, f=9, h=12, w=10)
    head_ids = torch.tensor([r * 10 + c for r in range(8) for c in range(10)])
    curr = head_aligned_spatial_freqs(freqs_3d, head_grid_hw=(8, 10), latent_frame=0)
    future = head_aligned_spatial_freqs(freqs_3d, head_grid_hw=(8, 10), latent_frame=8)
    assert curr.shape == (80, 1, 64) and curr.is_complex()
    assert torch.equal(curr, video[head_ids])
    assert torch.equal(future, video[8 * 120 + head_ids])
    # Rotated queries are identical for a spatial token and its head-video token.
    q = torch.randn(1, 80, 2 * 128)
    assert torch.allclose(rope_apply(q, curr, 2), rope_apply(q, video[head_ids], 2))


def test_installed_pre_dit_replaces_only_freqs_and_keeps_complex_dtype():
    stock = tiny_spatial()
    expert = tiny_spatial()
    install_head_aligned_rope(
        expert, fake_video_expert(), video_grid_hw=(3, 2), head_grid_hw=(2, 2),
        future_latent_frame=4,
    )
    assert type(expert) is HeadAlignedRoPESpatialDiT and type(stock) is SpatialDiT
    tokens = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    ctx, ctx_mask = torch.randn(2, 3, 6), torch.ones(2, 3, dtype=torch.bool)
    out = expert.pre_dit(tokens, context=ctx, context_mask=ctx_mask)
    ref = stock.pre_dit(tokens, context=ctx, context_mask=ctx_mask)
    assert out["freqs"].is_complex()
    assert torch.equal(out["freqs"], expert.head_rope_full_freqs)
    assert torch.equal(out["t_mod"], ref["t_mod"])
    assert set(out) == set(ref)
    # Stock table really is position 0 for every token.
    assert torch.all(ref["freqs"] == 1)
    curr_only = expert.pre_dit(tokens[:, :4])
    assert torch.equal(curr_only["freqs"], expert.head_rope_curr_freqs)
    assert torch.equal(curr_only["freqs"], out["freqs"][:4])
    with pytest.raises(ValueError, match="expects 4 or 8"):
        expert.pre_dit(tokens[:, :5])
    # No new parameters or buffers.
    assert set(expert.state_dict()) == set(stock.state_dict())


def test_training_and_prefill_layouts_share_current_freqs():
    expert = tiny_spatial()
    install_head_aligned_rope(
        expert, fake_video_expert(), video_grid_hw=(3, 2), head_grid_hw=(2, 2),
        future_latent_frame=4,
    )
    curr = torch.randn(1, 4, 16)
    train = expert.pre_dit(torch.cat([curr, torch.randn(1, 4, 16)], 1))["freqs"]
    prefill = expert.pre_dit(torch.cat([curr, torch.zeros(1, 4, 16)], 1))["freqs"]
    assert torch.equal(train, prefill)
    assert not torch.equal(train[:4], train[4:])  # future frame differs


@pytest.mark.parametrize("kwargs, match", [
    (dict(video_grid_hw=(3, 2), head_grid_hw=(2, 1), future_latent_frame=4), "full-width"),
    (dict(video_grid_hw=(3, 2), head_grid_hw=(4, 2), future_latent_frame=4), "full-width"),
    (dict(video_grid_hw=(3, 2), head_grid_hw=(2, 2), future_latent_frame=0), "future_latent_frame"),
    (dict(video_grid_hw=(3,), head_grid_hw=(2, 2), future_latent_frame=4), "two positive"),
])
def test_install_rejects_bad_geometry(kwargs, match):
    with pytest.raises(ValueError, match=match):
        install_head_aligned_rope(tiny_spatial(), fake_video_expert(), **kwargs)


def test_install_rejects_double_upgrade_and_head_dim_mismatch():
    expert = tiny_spatial()
    kwargs = dict(video_grid_hw=(3, 2), head_grid_hw=(2, 2), future_latent_frame=4)
    install_head_aligned_rope(expert, fake_video_expert(), **kwargs)
    with pytest.raises(ValueError, match="plain SpatialDiT"):
        install_head_aligned_rope(expert, fake_video_expert(), **kwargs)
    with pytest.raises(ValueError, match="attn_head_dim"):
        install_head_aligned_rope(tiny_spatial(), fake_video_expert(head_dim=16), **kwargs)


def test_survives_module_dtype_cast():
    expert = tiny_spatial()
    install_head_aligned_rope(
        expert, fake_video_expert(), video_grid_hw=(3, 2), head_grid_hw=(2, 2),
        future_latent_frame=4,
    )
    expert.to(torch.bfloat16)
    assert expert.head_rope_full_freqs.is_complex()


# ------------------------------------------------------------------ Wan init


def _action_script_resize():
    spec = importlib.util.spec_from_file_location(
        "preprocess_action", ROOT / "scripts" / "preprocess_action_dit_backbone.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._resize_tensor_to_shape


@pytest.mark.parametrize("src_shape, dst_shape", [
    ((12, 16), (8, 16)), ((12, 16), (12, 8)), ((12, 16), (6, 10)), ((1, 6, 16), (1, 6, 8)),
    ((16,), (8,)),
])
def test_resize_matches_action_backbone_recipe(src_shape, dst_shape):
    src = torch.randn(*src_shape)
    ours = resize_tensor_like_action_backbone(src, dst_shape)
    theirs = _action_script_resize()(src, dst_shape)
    assert torch.allclose(ours, theirs.float(), atol=1e-6)


def _block_forward(block, x, ctx, t_mod, freqs):
    return block(x, ctx, t_mod, freqs)


def test_equal_width_copy_with_folded_t_mod_reproduces_wan_block():
    source = tiny_spatial()  # stands in for the Wan DiT: identical block/key layout
    target = tiny_spatial()
    for param in target.parameters():
        nn.init.zeros_(param)
    wan_t_mod = torch.randn(1, 6, 16)
    state, stats = build_spatial_backbone_state(source.state_dict(), target.state_dict(), wan_t_mod)
    assert stats["interpolated"] == 0 and stats["modulation_folded"] == 2
    target.load_state_dict(state, strict=True)

    x, ctx = torch.randn(2, 5, 16), torch.randn(2, 3, 16)
    freqs = head_aligned_spatial_freqs(precompute_freqs_cis_3d(HEAD_DIM), head_grid_hw=(1, 5), latent_frame=0)
    for src_block, dst_block in zip(source.blocks, target.blocks):
        wan_out = _block_forward(src_block, x, ctx, wan_t_mod, freqs)
        spatial_out = _block_forward(dst_block, x, ctx, torch.zeros(1, 6, 16), freqs)
        assert torch.allclose(wan_out, spatial_out, atol=1e-5)


def test_width_change_interpolates_and_alpha_scales_last_dim():
    source = tiny_spatial(hidden=16)
    target = tiny_spatial(hidden=8)
    wan_t_mod = torch.zeros(1, 6, 16)
    state, stats = build_spatial_backbone_state(source.state_dict(), target.state_dict(), wan_t_mod)
    assert set(state) == set(target.state_dict())
    for key, value in target.state_dict().items():
        assert state[key].shape == value.shape and state[key].dtype == value.dtype
    assert stats["interpolated"] > 0
    key = "blocks.0.ffn.0.weight"  # [32,16] -> [16,8]: last dim resized -> alpha
    expected = resize_tensor_like_action_backbone(source.state_dict()[key], (16, 8)) * (2 ** 0.5)
    assert torch.allclose(state[key], expected)
    key = "blocks.0.self_attn.o.weight"  # [16,16]->[8,16]: last dim kept -> no alpha
    assert torch.allclose(
        state[key], resize_tensor_like_action_backbone(source.state_dict()[key], (8, 16))
    )


def test_build_state_rejects_missing_source_keys():
    source = tiny_spatial().state_dict()
    source.pop("blocks.0.ffn.0.weight")
    with pytest.raises(ValueError, match="no Wan counterpart"):
        build_spatial_backbone_state(source, tiny_spatial().state_dict(), torch.zeros(1, 6, 16))


def _payload(expert, **overrides):
    payload = {
        "kind": SPATIAL_BACKBONE_PAYLOAD_KIND,
        "state_dict": {k: v.clone() for k, v in expert.state_dict().items()},
        "meta": spatial_expert_meta(expert),
    }
    payload.update(overrides)
    return payload


def test_load_backbone_strict_checks(tmp_path):
    source, target = tiny_spatial(), tiny_spatial()
    for param in target.parameters():
        nn.init.zeros_(param)
    path = tmp_path / "spatial.pt"
    torch.save(_payload(source), path)
    load_spatial_backbone(target, str(path))
    for (name, a), b in zip(source.state_dict().items(), target.state_dict().values()):
        assert torch.equal(a, b), name

    bad = tmp_path / "bad.pt"
    torch.save(_payload(source, kind="action"), bad)
    with pytest.raises(ValueError, match="not a SpatialDiT backbone"):
        load_spatial_backbone(target, str(bad))
    meta = dict(spatial_expert_meta(source), num_layers=3)
    torch.save(_payload(source, meta=meta), bad)
    with pytest.raises(ValueError, match="meta mismatch"):
        load_spatial_backbone(target, str(bad))
    state = _payload(source)["state_dict"]
    state.pop("blocks.1.modulation")
    torch.save(_payload(source, state_dict=state), bad)
    with pytest.raises(ValueError, match="keys differ"):
        load_spatial_backbone(target, str(bad))
    with pytest.raises(FileNotFoundError):
        load_spatial_backbone(target, str(tmp_path / "missing.pt"))


# ------------------------------------------------------------- model wiring


class _FakeVideo(nn.Module):
    def build_video_to_video_mask(self, video_seq_len, video_tokens_per_frame, device):
        return torch.ones(video_seq_len, video_seq_len, dtype=torch.bool, device=device)


def _bare_model(rope_mode):
    model = FastWAMSpatialFutureAnti.__new__(FastWAMSpatialFutureAnti)
    nn.Module.__init__(model)
    model.video_expert = _FakeVideo()
    head = (8, 10) if rope_mode == "head_aligned" else None
    model.spatial_variant_meta = expected_variant_meta(
        spatial_init="random", rope_mode=rope_mode,
        video_grid_hw=(12, 10) if head else None, head_grid_hw=head,
        future_latent_frame=8 if head else None,
    )
    return model


def test_mask_unchanged_and_layout_checked():
    from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future import FastWAMFuture

    model = _bare_model("head_aligned")
    args = (9 * 120, 80, 80, 32, 120, torch.device("cpu"))
    mask = model.build_attention_mask(*args)
    assert torch.equal(mask, FastWAMFuture.build_attention_mask(model, *args))
    model.build_attention_mask(120, 80, 80, 32, 120, torch.device("cpu"))  # action prefill
    with pytest.raises(ValueError, match="latent frames"):
        model.build_attention_mask(5 * 120, 80, 80, 32, 120, torch.device("cpu"))
    with pytest.raises(ValueError, match="tokens per frame"):
        model.build_attention_mask(9 * 100, 80, 80, 32, 100, torch.device("cpu"))
    _bare_model("none").build_attention_mask(5 * 100, 80, 80, 32, 100, torch.device("cpu"))


def test_checkpoint_meta_roundtrip_and_rejection(tmp_path, caplog):
    rope = expected_variant_meta(spatial_init="random", rope_mode="head_aligned",
                                 video_grid_hw=(12, 10), head_grid_hw=(8, 10), future_latent_frame=8)
    none = expected_variant_meta(spatial_init="wan_interp", rope_mode="none",
                                 video_grid_hw=None, head_grid_hw=None, future_latent_frame=None)
    check_variant_meta(dict(rope), rope, "same")
    with pytest.raises(ValueError, match="different spatial RoPE"):
        check_variant_meta(dict(rope), none, "other")
    with caplog.at_level(logging.WARNING):
        check_variant_meta(None, rope, "legacy")
        check_variant_meta(dict(rope, spatial_init="wan_interp"), rope, "init")
    # save_checkpoint writes the meta that load_checkpoint reads (via mmap).
    model = _bare_model("head_aligned")
    model.mot = nn.Linear(2, 2)
    model.spatial_perceiver = nn.LayerNorm(2)
    model.proprio_encoder = None
    model.torch_dtype = torch.float32
    path = tmp_path / "ckpt.pt"
    model.save_checkpoint(str(path), step=3)
    saved = torch.load(path, map_location="cpu", mmap=True)
    assert saved["spatial_variant_meta"] == model.spatial_variant_meta
    assert saved["step"] == 3


# -------------------------------------------------------------------- Hydra


@pytest.mark.parametrize("variant, init_path, rope", [
    ("wan_init", "checkpoints/SpatialDiT_linear_interp_Wan22_alphascale_2048hdim_t0mod.pt", "none"),
    ("head_rope", None, "head_aligned"),
])
def test_hydra_forwards_variant_switches(monkeypatch, variant, init_path, rope):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    seen = {}

    def capture(cls, **kwargs):
        seen.update(kwargs)
        return "constructor-called"

    monkeypatch.setattr(FastWAMSpatialFutureAnti, "from_wan22_pretrained", classmethod(capture))
    task = f"robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_{variant}"
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name="train", overrides=[f"task={task}"])
    assert instantiate(cfg.model, device="cpu") == "constructor-called"
    assert seen["spatial_dit_pretrained_path"] == init_path
    assert seen["spatial_rope_mode"] == rope
    assert list(seen["spatial_rope_video_grid_hw"]) == [12, 10]
    assert seen["spatial_rope_future_latent_frame"] == (2 if variant == "head_rope" else 8)
    assert list(seen["spatial_pool_output_hw"]) == [8, 10]
    assert seen["loss_lambda_spatial_future_diversity"] == 0.1
    assert seen["loss_lambda_spatial_future_variance"] == 0.05
    assert seen["spatial_perceiver_num_latents"] == 80
    assert cfg.batch_size == 4 and cfg.num_epochs == 5 and cfg.resume is None


def test_head_rope_task_matches_sampled_video_horizon():
    """33 action-rate observations -> 9 video frames -> 3 VAE latent frames."""
    from hydra import compose, initialize_config_dir
    from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future import FastWAMFuture

    task = "robotwin_uncond_3cam_384_1e-4_select_yrc_spatial_future_anti_head_rope"
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(config_name="train", overrides=[f"task={task}"])
    future_index = int(cfg.model.spatial_rope_future_latent_frame)
    for split in (cfg.data.train, cfg.data.val):
        video_frames = len(range(0, split.num_frames, split.action_video_freq_ratio))
        latent_frames = 1 + (video_frames - 1) // 4  # Wan VAE temporal stride.
        assert video_frames == 9 and latent_frames == 3
        assert future_index == latent_frames - 1

    model = _bare_model("head_aligned")
    model.spatial_variant_meta["spatial_rope_future_latent_frame"] = future_index
    args = (latent_frames * 120, 80, 80, 32, 120, torch.device("cpu"))
    assert torch.equal(model.build_attention_mask(*args), FastWAMFuture.build_attention_mask(model, *args))
    model.build_attention_mask(120, 80, 80, 32, 120, torch.device("cpu"))

    expert = tiny_spatial()
    video = fake_video_expert()
    install_head_aligned_rope(expert, video, video_grid_hw=(12, 10),
                              head_grid_hw=(8, 10), future_latent_frame=future_index)
    freqs = expert.pre_dit(torch.randn(1, 160, 16))["freqs"]
    video_freqs = wan_video_freqs(video.freqs, f=latent_frames, h=12, w=10)
    # Current/future spatial keys use the first/last head-video positions.
    assert torch.equal(freqs[:80], video_freqs[:80])
    assert torch.equal(freqs[80:], video_freqs[future_index * 120:future_index * 120 + 80])
    model.spatial_variant_meta["spatial_rope_future_latent_frame"] = 8
    with pytest.raises(ValueError, match="video has 3 latent frames"):
        model.build_attention_mask(*args)
