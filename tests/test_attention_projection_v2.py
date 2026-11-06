import json

import numpy as np
import pytest
import torch

from fastwam.models.wan22.yrc_attention_projection_v2 import (
    RoboTwinMosaicGeometry,
    build_projection_v2,
    save_attention_projection_v2,
)
from fastwam.models.wan22.yrc_mot import MoT


def _fixture():
    # Small exact analogue of the 384x320 / 24x20 production mosaic.
    image = torch.zeros(1, 3, 12, 8)
    vggt_image = torch.zeros(1, 1, 3, 28, 28)
    sa, sv, ss = 6, 24, 6
    raw = torch.arange(1, sa * (sv + ss + sa) + 1, dtype=torch.float32).reshape(sa, -1)
    weights = raw / raw.sum(dim=-1, keepdim=True)
    info = {
        "attn_weights_avg": weights.unsqueeze(0),
        "expert_order": ["action"],
        "seq_lens": [sa],
        "query_mode": "action_only",
        "key_expert_order": ["video", "spatial", "action"],
        "key_seq_lens": [sv, ss, sa],
    }
    l2p = torch.softmax(torch.arange(ss * 4, dtype=torch.float32).reshape(1, ss, 4), dim=-1)
    return info, image, vggt_image, l2p


def test_geometry_uses_exact_camera_boundaries():
    geo = RoboTwinMosaicGeometry.build((384, 320), (24, 20))
    assert geo.head_height_px == 256
    assert geo.wrist_split_x_px == 160
    assert geo.head_rows == 16
    assert geo.wrist_split_col == 10
    assert geo.grid_slices()["left_wrist"] == (slice(16, 24), slice(0, 10))


def test_geometry_rejects_token_grid_that_crosses_camera_boundary():
    with pytest.raises(ValueError, match="do not align"):
        RoboTwinMosaicGeometry.build((384, 320), (23, 20))


def test_projection_preserves_modality_mass_and_action_groups():
    info, image, vggt_image, l2p = _fixture()
    result = build_projection_v2(
        info, image, vggt_image, (6, 4), 24, l2p, spatial_patch_size=14
    )
    assert list(result["groups"]) == ["all", "early", "middle", "late"]
    assert result["groups"]["all"]["video_raw"].shape == (6, 4)
    assert result["groups"]["all"]["spatial_raw"].shape == (2, 2)
    assert np.isclose(result["groups"]["all"]["video_conditional"].sum(), 1.0)
    assert np.isclose(result["groups"]["all"]["spatial_conditional"].sum(), 1.0)

    action_to_key = result["action_to_key"]
    expected_video_mass = action_to_key[:, :24].mean(axis=0).sum()
    expected_spatial_mass = action_to_key[:, 24:30].mean(axis=0).sum()
    metrics = result["metrics"]["all"]
    assert np.isclose(metrics["video"]["mass"], expected_video_mass)
    assert np.isclose(metrics["spatial_projected"]["mass"], expected_spatial_mass)
    assert np.isclose(sum(metrics["video_region_mass"].values()), expected_video_mass)


def test_projection_writes_numeric_metadata_and_png(tmp_path):
    pytest.importorskip("matplotlib")
    info, image, vggt_image, l2p = _fixture()
    metadata = save_attention_projection_v2(
        attn_info=info,
        save_dir=str(tmp_path),
        step_idx=0,
        layer_idx=2,
        input_image=image,
        vggt_image=vggt_image,
        video_grid_hw=(6, 4),
        video_tokens_per_frame=24,
        spatial_latent_to_patch_attn=l2p,
        spatial_patch_size=14,
        tag="unit",
    )
    npz_path = tmp_path / "projection_v2/numeric/unit_step00_layer02_avg.npz"
    json_path = tmp_path / "projection_v2/numeric/unit_step00_layer02_avg.json"
    png_path = tmp_path / "projection_v2/image/unit_step00_layer02_avg.png"
    assert npz_path.is_file() and json_path.is_file() and png_path.is_file()
    assert metadata["camera_layout"]["head_rows"] == 4
    with json_path.open(encoding="utf-8") as f:
        assert json.load(f)["version"] == 2


def test_yrc_mot_recorder_captures_exact_probabilities_and_metadata():
    mot = MoT.__new__(MoT)
    torch.nn.Module.__init__(mot)
    mot.num_heads = 2
    mot.mot_checkpoint_mixed_attn = False
    mot.expert_order = ["video", "spatial", "action"]
    mot._record_enabled = True
    mot._record_layers = {3}
    mot._attn_weights_buffer = []
    mot._attention_intervention = None
    mot.eval()

    q = torch.randn(1, 2, 8)
    k = torch.randn(1, 5, 8)
    v = torch.randn(1, 5, 8)
    mask = torch.ones(2, 5, dtype=torch.bool)
    out = mot._mixed_attention(
        q, k, v, mask, layer_idx=3, expert_order=["action"], seq_lens=[2],
        query_mode="action_only", key_expert_order=["video", "spatial", "action"],
        key_seq_lens=[2, 1, 2],
    )
    assert out.shape == (1, 2, 8)
    recorded = mot.get_and_reset_attention_weights()
    assert len(recorded) == 1
    assert recorded[0]["key_expert_order"] == ["video", "spatial", "action"]
    assert recorded[0]["key_seq_lens"] == [2, 1, 2]
    assert torch.allclose(recorded[0]["attn_weights"].sum(dim=-1), torch.ones(1, 2, 2))


def test_omega_floor_grid_tracks_uncovered_image_remainder():
    info, image, _, _ = _fixture()
    vggt_image = torch.zeros(1, 1, 3, 392, 518)
    l2p = torch.full((1, 6, 24 * 32), 1.0 / (24 * 32))
    result = build_projection_v2(
        info, image, vggt_image, (6, 4), 24, l2p, spatial_patch_size=16
    )
    assert result["patch_grid_hw"] == (24, 32)
    assert result["spatial_effective_hw"] == (384, 512)
    assert result["head_effective_image"].shape[:2] == (384, 512)
