"""Camera-aware complementary video/raw-Omega sidecar for action attention.

The stock MoT output remains the base path.  This module adds five independent
action readouts (head video, left wrist, right wrist, raw Omega, agreement) via
zero-initialized residual projections.  It is installed only on the dedicated
``future_complementary_omega_sidecar`` model instance.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange

from .yrc_complementary_omega import SpatialGridPoolResampler
from .yrc_mot import MoT


BRANCH_NAMES = ("video_head", "video_left", "video_right", "omega", "common")


def _normalized_entropy(p: torch.Tensor) -> torch.Tensor:
    n = max(int(p.shape[-1]), 2)
    return -(p.float().clamp_min(1e-8).log() * p.float()).sum(dim=-1) / math.log(n)


def _read_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = q.shape[-1] ** -0.5
    logits = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) * scale
    attn = torch.softmax(logits, dim=-1)
    out = torch.einsum("bhqk,bhkd->bhqd", attn.to(dtype=v.dtype), v)
    return out, attn


class RawOmegaCoarseToFine(nn.Module):
    """Route on a small 2-D grid, then read values from all raw Omega patches."""

    def __init__(
        self,
        *,
        omega_dim: int,
        inner_dim: int,
        num_heads: int,
        input_grid_hw: tuple[int, int] = (24, 32),
        coarse_grid_hw: tuple[int, int] = (8, 10),
    ) -> None:
        super().__init__()
        self.omega_dim = int(omega_dim)
        self.inner_dim = int(inner_dim)
        self.num_heads = int(num_heads)
        if self.inner_dim % self.num_heads != 0:
            raise ValueError("inner_dim must be divisible by num_heads.")
        self.head_dim = self.inner_dim // self.num_heads
        self.input_grid_hw = tuple(int(v) for v in input_grid_hw)
        self.coarse_grid_hw = tuple(int(v) for v in coarse_grid_hw)
        if len(self.input_grid_hw) != 2 or len(self.coarse_grid_hw) != 2:
            raise ValueError("Omega grid sizes must be 2-D.")
        if any(o > i for o, i in zip(self.coarse_grid_hw, self.input_grid_hw)):
            raise ValueError("coarse_grid_hw must not upsample input_grid_hw.")

        mapping = SpatialGridPoolResampler._make_assignment(
            self.input_grid_hw, self.coarse_grid_hw
        )
        self.register_buffer("coarse_to_raw", mapping, persistent=False)
        self.raw_norm = nn.LayerNorm(self.omega_dim)
        self.to_k = nn.Linear(self.omega_dim, self.inner_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.inner_dim)
        self.to_v = nn.Linear(self.omega_dim, self.inner_dim, bias=False)

    @property
    def num_raw_tokens(self) -> int:
        return self.input_grid_hw[0] * self.input_grid_hw[1]

    @property
    def num_coarse_tokens(self) -> int:
        return self.coarse_grid_hw[0] * self.coarse_grid_hw[1]

    def encode(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        if raw.ndim != 3:
            raise ValueError(f"raw Omega must be [B,N,D], got {tuple(raw.shape)}")
        if raw.shape[1] != self.num_raw_tokens or raw.shape[2] != self.omega_dim:
            raise ValueError(
                "raw Omega shape mismatch: "
                f"got {tuple(raw.shape)}, expected [B,{self.num_raw_tokens},{self.omega_dim}]"
            )
        raw = self.raw_norm(raw.to(dtype=self.raw_norm.weight.dtype))
        mapping = self.coarse_to_raw.to(device=raw.device, dtype=raw.dtype)
        coarse = torch.einsum("mn,bnd->bmd", mapping, raw)
        k = self.k_norm(self.to_k(coarse))
        v_raw = self.to_v(raw)
        return {
            "k_coarse": rearrange(k, "b n (h d) -> b h n d", h=self.num_heads),
            "v_raw": rearrange(v_raw, "b n (h d) -> b h n d", h=self.num_heads),
            "mapping": mapping,
        }

    def read(
        self, q: torch.Tensor, encoded: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_coarse = encoded["k_coarse"]
        scale = q.shape[-1] ** -0.5
        logits = torch.einsum("bhqd,bhkd->bhqk", q.float(), k_coarse.float()) * scale
        attn_coarse = torch.softmax(logits, dim=-1)
        mapping = encoded["mapping"].float()
        attn_raw = torch.einsum("bhqm,mn->bhqn", attn_coarse, mapping)
        attn_raw = attn_raw / attn_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        out = torch.einsum(
            "bhqn,bhnd->bhqd", attn_raw.to(dtype=encoded["v_raw"].dtype), encoded["v_raw"]
        )
        return out, attn_coarse, attn_raw


class CameraAwareComplementaryLayer(nn.Module):
    """One layer of independent camera/Omega readouts and reliability gating."""

    def __init__(
        self,
        *,
        head_dim: int,
        dropout_p: float,
        enabled_branches: tuple[bool, bool, bool, bool, bool],
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.dropout_p = float(dropout_p)
        if not 0.0 <= self.dropout_p < 1.0:
            raise ValueError(f"dropout_p must be in [0,1), got {dropout_p}")
        if len(enabled_branches) != len(BRANCH_NAMES):
            raise ValueError("enabled_branches must have five entries.")
        self.enabled_branches = tuple(bool(v) for v in enabled_branches)

        # q + four private readouts; reliability adds entropy/peak for each
        # private branch plus head/Omega Bhattacharyya agreement.
        reliability_dim = 2 * 4 + 1
        gate_in_dim = 5 * self.head_dim + reliability_dim
        self.gate = nn.Sequential(
            nn.LayerNorm(gate_in_dim),
            nn.Linear(gate_in_dim, len(BRANCH_NAMES)),
        )
        self.out_proj = nn.ModuleDict(
            {name: nn.Linear(self.head_dim, self.head_dim, bias=False) for name in BRANCH_NAMES}
        )
        for proj in self.out_proj.values():
            nn.init.zeros_(proj.weight)

    def forward(
        self,
        *,
        q: torch.Tensor,
        video_k: dict[str, torch.Tensor],
        video_v: dict[str, torch.Tensor],
        omega_encoder: RawOmegaCoarseToFine,
        omega_encoded: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out_head, attn_head = _read_attention(q, video_k["head"], video_v["head"])
        out_left, attn_left = _read_attention(q, video_k["left"], video_v["left"])
        out_right, attn_right = _read_attention(q, video_k["right"], video_v["right"])
        out_omega, attn_omega_coarse, attn_omega_raw = omega_encoder.read(q, omega_encoded)

        if attn_head.shape[-1] != attn_omega_coarse.shape[-1]:
            raise ValueError(
                "Head-video and coarse-Omega grids must contain the same number of cells for agreement: "
                f"{attn_head.shape[-1]} vs {attn_omega_coarse.shape[-1]}"
            )
        common_coarse = torch.sqrt(
            attn_head.clamp_min(1e-8) * attn_omega_coarse.clamp_min(1e-8)
        )
        agreement = common_coarse.sum(dim=-1)
        common_coarse = common_coarse / common_coarse.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        out_common_video = torch.einsum(
            "bhqk,bhkd->bhqd", common_coarse.to(video_v["head"].dtype), video_v["head"]
        )
        common_raw = torch.einsum(
            "bhqm,mn->bhqn", common_coarse, omega_encoded["mapping"].float()
        )
        common_raw = common_raw / common_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        out_common_omega = torch.einsum(
            "bhqn,bhnd->bhqd",
            common_raw.to(omega_encoded["v_raw"].dtype),
            omega_encoded["v_raw"],
        )
        out_common = 0.5 * (out_common_video + out_common_omega)

        private_outs = (out_head, out_left, out_right, out_omega)
        private_attn = (attn_head, attn_left, attn_right, attn_omega_coarse)
        reliability = []
        for attn in private_attn:
            reliability.extend([_normalized_entropy(attn), attn.max(dim=-1).values])
        reliability.append(agreement)
        reliability_tensor = torch.stack(reliability, dim=-1).to(dtype=q.dtype)
        gates = torch.sigmoid(
            self.gate(torch.cat([q, *private_outs, reliability_tensor], dim=-1))
        )

        enabled = torch.tensor(
            self.enabled_branches, device=q.device, dtype=gates.dtype
        ).view(1, 1, 1, -1)
        gates = gates * enabled
        if self.training and self.dropout_p > 0.0:
            keep_private = (
                torch.rand((q.shape[0], 1, 1, 4), device=q.device) >= self.dropout_p
            ).to(gates.dtype)
            # Agreement is usable only if both head-video and Omega survive.
            keep_common = keep_private[..., 0:1] * keep_private[..., 3:4]
            gates = gates * torch.cat([keep_private, keep_common], dim=-1)

        branch_outs = {
            "video_head": out_head,
            "video_left": out_left,
            "video_right": out_right,
            "omega": out_omega,
            "common": out_common,
        }
        contributions = {
            name: gates[..., idx : idx + 1] * self.out_proj[name](branch_outs[name])
            for idx, name in enumerate(BRANCH_NAMES)
        }
        correction = torch.stack(tuple(contributions.values()), dim=0).sum(dim=0)
        return correction, {
            "gates": gates,
            "attn_video_head": attn_head,
            "attn_video_left": attn_left,
            "attn_video_right": attn_right,
            "attn_omega_coarse": attn_omega_coarse,
            "attn_omega_raw": attn_omega_raw,
            "attn_common_coarse": common_coarse,
            "agreement": agreement,
            **{f"contribution_{name}": value for name, value in contributions.items()},
        }


class CameraAwareOmegaSidecar(nn.Module):
    """Shared raw-Omega encoder plus layer-specific gates/residual projections."""

    def __init__(
        self,
        *,
        omega_dim: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        omega_input_hw: tuple[int, int],
        omega_coarse_hw: tuple[int, int],
        video_grid_hw: tuple[int, int],
        video_head_rows: int,
        video_wrist_split_col: int,
        dropout_p: float,
        enabled_branches: tuple[bool, bool, bool, bool, bool],
    ) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.video_grid_hw = tuple(int(v) for v in video_grid_hw)
        self.video_head_rows = int(video_head_rows)
        self.video_wrist_split_col = int(video_wrist_split_col)
        vh, vw = self.video_grid_hw
        if not (0 < self.video_head_rows < vh):
            raise ValueError("video_head_rows must split head and wrist rows.")
        if not (0 < self.video_wrist_split_col < vw):
            raise ValueError("video_wrist_split_col must split left and right wrists.")
        if tuple(omega_coarse_hw) != (self.video_head_rows, vw):
            raise ValueError(
                "omega_coarse_hw must match the head-video grid for agreement; "
                f"expected {(self.video_head_rows, vw)}, got {tuple(omega_coarse_hw)}"
            )

        self.omega = RawOmegaCoarseToFine(
            omega_dim=omega_dim,
            inner_dim=self.num_heads * self.head_dim,
            num_heads=self.num_heads,
            input_grid_hw=omega_input_hw,
            coarse_grid_hw=omega_coarse_hw,
        )
        self.layers = nn.ModuleList(
            [
                CameraAwareComplementaryLayer(
                    head_dim=self.head_dim,
                    dropout_p=dropout_p,
                    enabled_branches=enabled_branches,
                )
                for _ in range(int(num_layers))
            ]
        )
        indices = self._camera_indices()
        for name, value in indices.items():
            self.register_buffer(f"{name}_indices", value, persistent=False)

    @property
    def video_tokens_per_frame(self) -> int:
        return self.video_grid_hw[0] * self.video_grid_hw[1]

    def _camera_indices(self) -> dict[str, torch.Tensor]:
        h, w = self.video_grid_hw
        head, left, right = [], [], []
        for row in range(h):
            for col in range(w):
                idx = row * w + col
                if row < self.video_head_rows:
                    head.append(idx)
                elif col < self.video_wrist_split_col:
                    left.append(idx)
                else:
                    right.append(idx)
        return {
            "head": torch.tensor(head, dtype=torch.long),
            "left": torch.tensor(left, dtype=torch.long),
            "right": torch.tensor(right, dtype=torch.long),
        }

    def encode_omega(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.omega.encode(raw)

    def forward(
        self,
        *,
        layer_idx: int,
        q: torch.Tensor,
        first_frame_k: torch.Tensor,
        first_frame_v: torch.Tensor,
        omega_encoded: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if first_frame_k.shape[2] != self.video_tokens_per_frame:
            raise ValueError(
                "Unexpected first-frame video grid: "
                f"got {first_frame_k.shape[2]} tokens, expected {self.video_tokens_per_frame}"
            )
        video_k = {
            name: first_frame_k.index_select(2, getattr(self, f"{name}_indices"))
            for name in ("head", "left", "right")
        }
        video_v = {
            name: first_frame_v.index_select(2, getattr(self, f"{name}_indices"))
            for name in ("head", "left", "right")
        }
        return self.layers[layer_idx](
            q=q,
            video_k=video_k,
            video_v=video_v,
            omega_encoder=self.omega,
            omega_encoded=omega_encoded,
        )


def upgrade_mot_to_complementary_omega_sidecar(
    mot: MoT,
    *,
    omega_dim: int,
    omega_input_hw: tuple[int, int],
    omega_coarse_hw: tuple[int, int],
    video_grid_hw: tuple[int, int],
    video_head_rows: int,
    video_wrist_split_col: int,
    dropout_p: float,
    enabled_branches: tuple[bool, bool, bool, bool, bool],
    device: torch.device,
    dtype: torch.dtype,
) -> MoT:
    """Upgrade one MoT instance without changing the stock class globally."""
    mot.__class__ = MoTComplementaryOmegaSidecar
    mot.complementary_sidecar = CameraAwareOmegaSidecar(
        omega_dim=omega_dim,
        num_layers=mot.num_layers,
        num_heads=mot.num_heads,
        head_dim=mot.attn_head_dim,
        omega_input_hw=omega_input_hw,
        omega_coarse_hw=omega_coarse_hw,
        video_grid_hw=video_grid_hw,
        video_head_rows=video_head_rows,
        video_wrist_split_col=video_wrist_split_col,
        dropout_p=dropout_p,
        enabled_branches=enabled_branches,
    ).to(device=device, dtype=dtype)
    mot._cos_layout = None
    mot._cos_raw_omega = None
    mot._cos_omega_encoded = None
    mot._cos_layer_counter = 0
    mot._cos_last_metrics = {}
    return mot


class MoTComplementaryOmegaSidecar(MoT):
    """Stock MoT plus a zero-init camera-aware raw-Omega action sidecar."""

    complementary_sidecar: CameraAwareOmegaSidecar

    def set_complementary_sidecar_layout(
        self,
        *,
        video_len: int,
        spatial_curr_len: int,
        spatial_future_len: int,
        action_len: int,
        first_frame_len: int,
    ) -> None:
        expected_ff = self.complementary_sidecar.video_tokens_per_frame
        if int(first_frame_len) != expected_ff:
            raise ValueError(
                f"first_frame_len={first_frame_len} does not match configured video grid "
                f"{self.complementary_sidecar.video_grid_hw} ({expected_ff} tokens)."
            )
        self._cos_layout = {
            "Sv": int(video_len),
            "Sc": int(spatial_curr_len),
            "Sf": int(spatial_future_len),
            "Sa": int(action_len),
            "Ff": int(first_frame_len),
        }

    def set_raw_omega_sidecar(self, raw: torch.Tensor) -> None:
        if self._cos_raw_omega is raw and self._cos_omega_encoded is not None:
            return
        self._cos_raw_omega = raw
        self._cos_omega_encoded = None

    def clear_raw_omega_sidecar(self) -> None:
        self._cos_raw_omega = None
        self._cos_omega_encoded = None

    def _encoded_omega(self) -> Optional[dict[str, torch.Tensor]]:
        if self._cos_raw_omega is None:
            return None
        if self._cos_omega_encoded is None:
            self._cos_omega_encoded = self.complementary_sidecar.encode_omega(
                self._cos_raw_omega
            )
        return self._cos_omega_encoded

    def _reset_cos_counter(self) -> None:
        self._cos_layer_counter = 0

    def forward(self, *args, **kwargs):
        self._reset_cos_counter()
        return MoT.forward(self, *args, **kwargs)

    def prefill_video_spatial_cache(self, *args, **kwargs):
        self._reset_cos_counter()
        return MoT.prefill_video_spatial_cache(self, *args, **kwargs)

    def forward_action_with_video_cache(self, *args, **kwargs):
        self._reset_cos_counter()
        return MoT.forward_action_with_video_cache(self, *args, **kwargs)

    def _resolve_action_slices(
        self, q_len: int, k_len: int
    ) -> Optional[tuple[slice, slice]]:
        layout = self._cos_layout
        if layout is None:
            return None
        sv, sc, sf, sa, ff = (
            layout["Sv"], layout["Sc"], layout["Sf"], layout["Sa"], layout["Ff"]
        )
        total = sv + sc + sf + sa
        if q_len == total and k_len == total:
            return slice(sv + sc + sf, total), slice(0, ff)
        if q_len == sa and k_len == total:
            return slice(0, sa), slice(0, ff)
        return None

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        del args
        layer_arg = kwargs.get("layer_idx")
        if layer_arg is None:
            layer_idx = int(self._cos_layer_counter)
            self._cos_layer_counter = layer_idx + 1
        else:
            layer_idx = int(layer_arg)

        base = MoT._mixed_attention(self, q_cat, k_cat, v_cat, attention_mask, **kwargs)
        slices = self._resolve_action_slices(q_cat.shape[1], k_cat.shape[1])
        omega_encoded = self._encoded_omega()
        if (
            slices is None
            or omega_encoded is None
            or not (0 <= layer_idx < len(self.complementary_sidecar.layers))
        ):
            return base

        action_q, first_video = slices
        q_h = rearrange(q_cat[:, action_q], "b s (h d) -> b h s d", h=self.num_heads)
        k_h = rearrange(k_cat[:, first_video], "b s (h d) -> b h s d", h=self.num_heads)
        v_h = rearrange(v_cat[:, first_video], "b s (h d) -> b h s d", h=self.num_heads)
        correction_h, info = self.complementary_sidecar(
            layer_idx=layer_idx,
            q=q_h,
            first_frame_k=k_h,
            first_frame_v=v_h,
            omega_encoded=omega_encoded,
        )
        correction = rearrange(correction_h, "b h s d -> b s (h d)")
        out = base.clone()
        out[:, action_q] = out[:, action_q] + correction

        with torch.no_grad():
            if layer_idx == len(self.complementary_sidecar.layers) - 1:
                metric_names = [f"metric_cos_gate_{name}" for name in BRANCH_NAMES]
                metric_values = [
                    info["gates"][..., idx].float().mean()
                    for idx, _name in enumerate(BRANCH_NAMES)
                ]
                metric_names.append("metric_cos_agreement")
                metric_values.append(info["agreement"].float().mean())
                for name in BRANCH_NAMES:
                    contribution = info[f"contribution_{name}"].float()
                    metric_names.append(f"metric_cos_contribution_rms_{name}")
                    metric_values.append(contribution.square().mean().sqrt())
                metric_names.append("metric_cos_correction_rms")
                metric_values.append(correction.float().square().mean().sqrt())
                # One host sync instead of one .item() sync per diagnostic.
                values = torch.stack(metric_values).cpu().tolist()
                self._cos_last_metrics = dict(zip(metric_names, (float(v) for v in values)))

            selected_layers = getattr(self, "_record_layers", None)
            should_record = (
                bool(getattr(self, "_record_enabled", False))
                and not self.training
                and (selected_layers is None or layer_idx in selected_layers)
            )
            if should_record:
                buffer = getattr(self, "_attn_weights_buffer", None)
                if buffer and int(buffer[-1].get("layer_idx", -1)) == layer_idx:
                    buffer[-1].update(
                        {
                            "cos_branch_names": BRANCH_NAMES,
                            "cos_gates": info["gates"].detach(),
                            "cos_video_head_attn": info["attn_video_head"].detach(),
                            "cos_video_left_attn": info["attn_video_left"].detach(),
                            "cos_video_right_attn": info["attn_video_right"].detach(),
                            "cos_omega_coarse_attn": info["attn_omega_coarse"].detach(),
                            "cos_omega_raw_attn": info["attn_omega_raw"].detach(),
                            "cos_common_coarse_attn": info["attn_common_coarse"].detach(),
                            "cos_agreement": info["agreement"].detach(),
                            **{
                                f"cos_contribution_{name}": info[f"contribution_{name}"].detach()
                                for name in BRANCH_NAMES
                            },
                        }
                    )
        return out
