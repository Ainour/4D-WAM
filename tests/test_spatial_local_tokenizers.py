import torch
import torch.nn.functional as F

from fastwam.models.wan22.yrc_spatial_local_tokenizers import (
    SpatialConv3dTokenizer,
    SpatialRawOmegaTokenizer,
)


def test_raw_omega_tokenizer_preserves_all_tokens_and_identity_mapping():
    module = SpatialRawOmegaTokenizer(
        dim=4, input_grid_hw=(3, 5), use_norm=False
    )
    raw = torch.randn(2, 15, 4)
    tokens, mapping = module(raw, return_attn=True)

    torch.testing.assert_close(tokens, raw)
    assert tokens.shape == (2, 15, 4)
    assert mapping.shape == (2, 15, 15)
    torch.testing.assert_close(mapping[0], torch.eye(15))


def test_conv3d_tokenizer_average_identity_init_matches_local_pooling():
    module = SpatialConv3dTokenizer(
        dim=3,
        input_grid_hw=(4, 6),
        kernel_size=(1, 2, 2),
        stride=(1, 2, 2),
        use_norm=False,
        average_identity_init=True,
    )
    raw = torch.randn(2, 24, 3)
    tokens, mapping = module(raw, return_attn=True)

    grid = raw.transpose(1, 2).reshape(2, 3, 4, 6)
    expected = F.avg_pool2d(grid, kernel_size=2, stride=2)
    expected = expected.flatten(2).transpose(1, 2)
    torch.testing.assert_close(tokens, expected)
    assert tokens.shape == (2, 6, 3)
    assert mapping.shape == (2, 6, 24)
    torch.testing.assert_close(mapping.sum(dim=-1), torch.ones(2, 6))


def test_spatial_tokenizers_reject_wrong_grid_length():
    modules = [
        SpatialRawOmegaTokenizer(dim=4, input_grid_hw=(3, 5)),
        SpatialConv3dTokenizer(dim=4, input_grid_hw=(4, 6)),
    ]
    for module in modules:
        try:
            module(torch.randn(1, 7, 4))
        except ValueError as exc:
            assert "token count" in str(exc)
        else:
            raise AssertionError("Expected wrong raw-Omega grid length to fail")


def test_conv3d_tokenizer_requires_single_frame_temporal_kernel():
    for kernel, stride in [((2, 2, 2), (1, 2, 2)), ((1, 2, 2), (2, 2, 2))]:
        try:
            SpatialConv3dTokenizer(
                dim=4,
                input_grid_hw=(4, 6),
                kernel_size=kernel,
                stride=stride,
            )
        except ValueError as exc:
            assert "temporal" in str(exc)
        else:
            raise AssertionError("Expected temporal compression to fail")
