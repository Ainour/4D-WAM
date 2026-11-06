"""Analytic cost of direct spatial attention versus preserve-mass."""

from fastwam.models.wan22.yrc_spatial_compute_cost import (
    attention_gemm_cost,
    direct_spatial_cost,
    gemm_flops,
    one_inference_cost,
    preserve_mass_extra_cost,
    robotwin_mix5_layouts,
    scale_cost,
    spatial_key_marginal_cost,
)


def test_gemm_counts_a_multiply_add_as_two_flops():
    assert gemm_flops(1, 2, 3, 4, 5) == 2 * 1 * 2 * 3 * 4 * 5


def test_preserve_mass_extra_is_action_qk_plus_spatial_correction():
    layout = robotwin_mix5_layouts()["infer_action"]
    extra = preserve_mass_extra_cost(layout, batch=1, heads=24, dim=128)
    qk = gemm_flops(1, 24, layout.action_queries, layout.keys, 128)
    av = gemm_flops(1, 24, layout.action_queries, layout.spatial_current_keys, 128)
    assert extra.qk_flops == qk
    assert extra.av_flops == av
    direct = direct_spatial_cost(layout, batch=1, heads=24, dim=128)
    assert extra.gemm_flops < direct.gemm_flops
    assert extra.qk_flops == direct.qk_flops


def test_spatial_marginal_is_the_appended_key_gemm():
    layout = robotwin_mix5_layouts(spatial_tokens=80)["infer_action"]
    marginal = spatial_key_marginal_cost(layout, batch=1, heads=24, dim=128)
    spatial_keys = layout.spatial_current_keys + layout.spatial_future_keys
    expected = attention_gemm_cost(1, 24, layout.queries, spatial_keys, 128)
    assert marginal.gemm_flops == expected.gemm_flops


def test_robotwin_infer_lengths_match_first_frame_plus_future_placeholder():
    layouts = robotwin_mix5_layouts()
    infer = layouts["infer_action"]
    assert infer.video_keys == 120
    assert infer.spatial_current_keys == 80
    assert infer.spatial_future_keys == 80
    assert infer.action_queries == 32
    assert infer.keys == 312
    train = layouts["train_joint"]
    assert train.video_keys == 9 * 120
    assert train.queries == train.keys
    assert layouts["infer_prefill"].action_queries == 0


def test_one_inference_is_prefill_plus_ten_denoise_steps():
    layouts = robotwin_mix5_layouts()
    prefill = scale_cost(
        direct_spatial_cost(layouts["infer_prefill"], batch=1, heads=24, dim=128), 30
    )
    action = scale_cost(
        direct_spatial_cost(layouts["infer_action"], batch=1, heads=24, dim=128), 30 * 10
    )
    extra = scale_cost(
        preserve_mass_extra_cost(layouts["infer_action"], batch=1, heads=24, dim=128), 30 * 10
    )
    cost = one_inference_cost()
    assert cost["direct"].gemm_flops == prefill.gemm_flops + action.gemm_flops
    assert cost["extra"].gemm_flops == extra.gemm_flops
    assert cost["preserve"].gemm_flops == cost["direct"].gemm_flops + cost["extra"].gemm_flops


def test_prefill_has_no_preserve_mass_extra_and_action_steps_scale():
    layouts = robotwin_mix5_layouts()
    prefill = preserve_mass_extra_cost(layouts["infer_prefill"], batch=1, heads=24, dim=128)
    assert prefill.gemm_flops == 0
    one_layer = preserve_mass_extra_cost(layouts["infer_action"], batch=1, heads=24, dim=128)
    infer_steps = 10
    layers = 30
    assert scale_cost(one_layer, layers * infer_steps).gemm_flops == (
        one_layer.gemm_flops * layers * infer_steps
    )
    train_direct = direct_spatial_cost(layouts["train_joint"], batch=1, heads=24, dim=128)
    train_extra = preserve_mass_extra_cost(layouts["train_joint"], batch=1, heads=24, dim=128)
    assert train_extra.gemm_flops < train_direct.gemm_flops
