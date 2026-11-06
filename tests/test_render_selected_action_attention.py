"""Regression checks for attention-map mass semantics."""

from __future__ import annotations

import numpy as np

from scripts.render_selected_action_attention import _legacy_maps, _npz_spatial, _select


def test_copy_projection_restores_absolute_mass(tmp_path):
    path = tmp_path / "copy.npz"
    np.savez(path, as_copy_all_projected=np.full((2, 2), 0.25),
             as_copy_all_copied_keys=np.full(4, 0.05),
             all_spatial_raw=np.zeros((2, 2)))
    with np.load(path) as z:
        values, field = _npz_spatial(z)
    assert field == "as_copy_projected_x_copied_mass"
    assert np.isclose(values.sum(), 0.2)


def test_direct_projection_uses_routing_mass(tmp_path):
    path = tmp_path / "step09_layer08_action_to_key.npz"
    np.savez(path, video_first_frame_attn=np.full(120, 0.5 / 120),
             direct_all_raw_omega_grid=np.full((24, 32), 1 / 768),
             effective_raw_omega_routing_mass=np.full((32, 1), 0.3))
    video, spatial, field = _legacy_maps(path)
    assert np.isclose(video.sum(), 0.5)
    assert spatial is not None and np.isclose(spatial.sum(), 0.3)
    assert field == "direct_raw_omega_conditional_x_routing_mass"


def test_layer_selection_covers_depth_bands():
    assert _select({0: 0.1, 5: 0.3, 10: 0.2, 14: 0.5, 20: 0.6, 29: 0.1}) == [5, 14, 20]
