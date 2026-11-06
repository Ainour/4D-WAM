"""Geometry-preserving tokenizers for raw VGGT-Omega patch features.

These modules expose the same ``forward(..., return_attn=...)`` interface as
the existing SpatialPerceiver.  They therefore work in both future training
and cached action inference without changing the shared model paths.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from einops import rearrange


def _grid_hw(value, *, name: str) -> tuple[int, int]:
    grid = tuple(int(v) for v in value)
    if len(grid) != 2 or min(grid) <= 0:
        raise ValueError(f"{name} must contain two positive integers, got {value!r}.")
    return grid


class SpatialRawOmegaTokenizer(nn.Module):
    """Keep all raw Omega patches as spatial tokens, without compression."""

    def __init__(
        self,
        *,
        dim: int = 2048,
        input_grid_hw: tuple[int, int] = (24, 32),
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.input_grid_hw = _grid_hw(input_grid_hw, name="input_grid_hw")
        self.num_latents = math.prod(self.input_grid_hw)
        self.norm = nn.LayerNorm(self.dim) if use_norm else nn.Identity()

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        """Return raw tokens ``[B,H*W,D]`` and optional identity projection."""
        if x.ndim != 3:
            raise ValueError(f"Expected raw Omega [B,N,D], got {tuple(x.shape)}.")
        expected_tokens = math.prod(self.input_grid_hw)
        if x.shape[1] != expected_tokens:
            raise ValueError(
                "Raw Omega token count does not match configured grid: "
                f"N={x.shape[1]} vs {self.input_grid_hw}={expected_tokens}."
            )
        if x.shape[2] != self.dim:
            raise ValueError(
                f"Raw Omega feature dim is {x.shape[2]}, expected {self.dim}."
            )
        if isinstance(self.norm, nn.LayerNorm):
            x = x.to(device=self.norm.weight.device, dtype=self.norm.weight.dtype)
        tokens = self.norm(x)
        if not return_attn:
            return tokens
        mapping = torch.eye(
            expected_tokens, device=tokens.device, dtype=tokens.dtype
        )
        return tokens, mapping.unsqueeze(0).expand(tokens.shape[0], -1, -1)


class SpatialConv3dTokenizer(nn.Module):
    """Locally patchify a single-frame Omega grid with a spatial Conv3D.

    The temporal kernel and stride are fixed to one.  With the default spatial
    kernel/stride, ``24x32`` raw patches become ``12x16`` spatial tokens.  The
    convolution starts as a channel-wise local average but remains a fully
    learnable dense convolution after initialization.
    """

    def __init__(
        self,
        *,
        dim: int = 2048,
        input_grid_hw: tuple[int, int] = (24, 32),
        kernel_size: tuple[int, int, int] = (1, 2, 2),
        stride: tuple[int, int, int] = (1, 2, 2),
        use_norm: bool = True,
        average_identity_init: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.input_grid_hw = _grid_hw(input_grid_hw, name="input_grid_hw")
        self.kernel_size = tuple(int(v) for v in kernel_size)
        self.stride = tuple(int(v) for v in stride)
        if len(self.kernel_size) != 3 or min(self.kernel_size) <= 0:
            raise ValueError(
                "kernel_size must contain three positive integers, got "
                f"{kernel_size!r}."
            )
        if len(self.stride) != 3 or min(self.stride) <= 0:
            raise ValueError(
                f"stride must contain three positive integers, got {stride!r}."
            )
        if self.kernel_size[0] != 1 or self.stride[0] != 1:
            raise ValueError(
                "Current/future Omega are encoded one frame at a time; temporal "
                "kernel and stride must both be 1."
            )
        height, width = self.input_grid_hw
        kh, kw = self.kernel_size[1:]
        sh, sw = self.stride[1:]
        if kh > height or kw > width:
            raise ValueError(
                f"Spatial kernel {(kh, kw)} exceeds input grid {(height, width)}."
            )
        self.output_grid_hw = (
            (height - kh) // sh + 1,
            (width - kw) // sw + 1,
        )
        self.num_latents = math.prod(self.output_grid_hw)
        self.proj = nn.Conv3d(
            self.dim,
            self.dim,
            kernel_size=self.kernel_size,
            stride=self.stride,
            bias=True,
        )
        self.norm = nn.LayerNorm(self.dim) if use_norm else nn.Identity()
        if average_identity_init:
            self._init_average_identity()
        self.register_buffer(
            "_coarse_to_raw",
            self._make_geometric_assignment(),
            persistent=False,
        )

    @torch.no_grad()
    def _init_average_identity(self) -> None:
        """Initialize each channel as the average of its own local patch."""
        self.proj.weight.zero_()
        self.proj.bias.zero_()
        channels = torch.arange(self.dim)
        area = float(self.kernel_size[1] * self.kernel_size[2])
        self.proj.weight[channels, channels, 0, :, :] = 1.0 / area

    def _make_geometric_assignment(self) -> torch.Tensor:
        """Return output-to-input receptive-field weights for visualization."""
        height, width = self.input_grid_hw
        out_h, out_w = self.output_grid_hw
        kh, kw = self.kernel_size[1:]
        sh, sw = self.stride[1:]
        assignment = torch.zeros(out_h * out_w, height * width)
        weight = 1.0 / float(kh * kw)
        for out_y in range(out_h):
            for out_x in range(out_w):
                row = out_y * out_w + out_x
                start_y, start_x = out_y * sh, out_x * sw
                for in_y in range(start_y, start_y + kh):
                    assignment[
                        row,
                        in_y * width + start_x : in_y * width + start_x + kw,
                    ] = weight
        return assignment

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        """Patchify raw Omega ``[B,H*W,D]`` into local learned tokens."""
        if x.ndim != 3:
            raise ValueError(f"Expected raw Omega [B,N,D], got {tuple(x.shape)}.")
        height, width = self.input_grid_hw
        if x.shape[1] != height * width:
            raise ValueError(
                "Raw Omega token count does not match configured grid: "
                f"N={x.shape[1]} vs {height}x{width}={height * width}."
            )
        if x.shape[2] != self.dim:
            raise ValueError(
                f"Raw Omega feature dim is {x.shape[2]}, expected {self.dim}."
            )
        x = x.to(device=self.proj.weight.device, dtype=self.proj.weight.dtype)
        grid = rearrange(x, "b (h w) d -> b d 1 h w", h=height, w=width)
        tokens = rearrange(self.proj(grid), "b d 1 h w -> b (h w) d")
        tokens = self.norm(tokens)
        if not return_attn:
            return tokens
        mapping = self._coarse_to_raw.to(device=tokens.device, dtype=tokens.dtype)
        return tokens, mapping.unsqueeze(0).expand(tokens.shape[0], -1, -1)
