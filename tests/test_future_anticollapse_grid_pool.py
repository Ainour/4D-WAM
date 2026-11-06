import torch

from fastwam.models.wan22.yrc_complementary_omega import (
    SpatialGridPoolResampler,
)
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool import (
    _grid_hw,
)


def test_grid_pool_preserves_2d_layout_and_returns_projection():
    module = SpatialGridPoolResampler(
        dim=4,
        input_grid_hw=(4, 6),
        output_grid_hw=(2, 3),
        use_norm=False,
    )
    raw = torch.arange(24, dtype=torch.float32).reshape(1, 24, 1).repeat(1, 1, 4)
    pooled, coarse_to_raw = module(raw, return_attn=True)

    assert pooled.shape == (1, 6, 4)
    assert coarse_to_raw.shape == (1, 6, 24)
    torch.testing.assert_close(coarse_to_raw.sum(dim=-1), torch.ones(1, 6))
    expected = torch.tensor([3.5, 5.5, 7.5, 15.5, 17.5, 19.5])
    torch.testing.assert_close(pooled[0, :, 0], expected)


def test_grid_hw_validation_fails_loudly():
    assert _grid_hw([24, 32], name="input") == (24, 32)
    for invalid in ((24,), (24, 0), (24, 32, 1)):
        try:
            _grid_hw(invalid, name="input")
        except ValueError as exc:
            assert "two positive integers" in str(exc)
        else:
            raise AssertionError(f"Expected invalid grid to fail: {invalid}")
