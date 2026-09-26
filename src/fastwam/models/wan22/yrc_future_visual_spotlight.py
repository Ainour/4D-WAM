"""Future-visual spotlight: future−current image change → reweight first-frame video tokens.

Approximates GASAM-style A→V focusing without touching MoT's 2D attention mask:
scaling first-frame tokens boosts their Key/Value energy where the scene will change.

Teacher (train / joint infer): ||latent_future − latent_curr|| on the VAE grid,
pooled to the video token grid (stop-grad).

Student (action-only infer): small MLP on first-frame tokens, distilled to match teacher.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _border_mask(h: int, w: int, device, dtype) -> torch.Tensor:
    """True on the outermost ring of an H×W grid. Returns [H*W]."""
    yy = torch.arange(h, device=device)
    xx = torch.arange(w, device=device)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    border = (gy == 0) | (gy == h - 1) | (gx == 0) | (gx == w - 1)
    return border.reshape(-1).to(dtype=dtype)


def scores_to_weights(
    scores: torch.Tensor,
    *,
    tau: float = 0.5,
    topk: int = 0,
    grid_hw: Optional[Tuple[int, int]] = None,
    border_dampen: float = 0.1,
) -> torch.Tensor:
    """scores [B,N] → sparse-ish softmax weights [B,N]."""
    u = scores.float()
    if grid_hw is not None and border_dampen < 1.0:
        h, w = int(grid_hw[0]), int(grid_hw[1])
        if h * w == u.shape[-1]:
            damp = _border_mask(h, w, u.device, u.dtype)
            # Interior keeps 1; border multiplied by border_dampen.
            scale = 1.0 - (1.0 - float(border_dampen)) * damp
            u = u * scale.unsqueeze(0)

    if topk is not None and int(topk) > 0 and int(topk) < u.shape[-1]:
        k = int(topk)
        vals, idx = torch.topk(u, k=k, dim=-1)
        mask = torch.zeros_like(u)
        mask.scatter_(-1, idx, 1.0)
        u = u.masked_fill(mask == 0, float("-inf"))

    tau = max(float(tau), 1e-4)
    return F.softmax(u / tau, dim=-1)


class FutureVisualSpotlight(nn.Module):
    """Teacher from future-image latent diff; optional student for action-only infer."""

    def __init__(
        self,
        video_dim: int,
        hidden: int = 256,
        lambda_scale: float = 0.5,
        tau: float = 0.5,
        topk: int = 32,
        border_dampen: float = 0.1,
        use_student: bool = True,
    ):
        super().__init__()
        self.video_dim = int(video_dim)
        self.hidden = int(hidden)
        self.lambda_scale = float(lambda_scale)
        self.tau = float(tau)
        self.topk = int(topk)
        self.border_dampen = float(border_dampen)
        self.use_student = bool(use_student)

        if self.use_student:
            self.student = nn.Sequential(
                nn.Linear(self.video_dim, self.hidden),
                nn.GELU(),
                nn.Linear(self.hidden, 1),
            )
            # Near-uniform at init so warm-start stays mild.
            nn.init.zeros_(self.student[-1].weight)
            nn.init.zeros_(self.student[-1].bias)
        else:
            self.student = None

    def teacher_from_latents(
        self,
        latents: torch.Tensor,
        grid_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Clean (or current) video latents [B,C,T,H,W] → weights [B,N], N=H_g*W_g."""
        if latents.ndim != 5:
            raise ValueError(f"latents must be [B,C,T,H,W], got {tuple(latents.shape)}")
        if latents.shape[2] < 2:
            # No future frame: uniform.
            n = int(grid_hw[0]) * int(grid_hw[1])
            return latents.new_full((latents.shape[0], n), 1.0 / max(n, 1))

        diff = (latents[:, :, -1] - latents[:, :, 0]).float().norm(dim=1, keepdim=True)  # [B,1,H,W]
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
        pooled = F.interpolate(diff, size=(gh, gw), mode="bilinear", align_corners=False)
        scores = pooled.flatten(1)  # [B,N]
        return scores_to_weights(
            scores,
            tau=self.tau,
            topk=self.topk,
            grid_hw=(gh, gw),
            border_dampen=self.border_dampen,
        )

    def teacher_from_token_diff(
        self,
        video_tokens: torch.Tensor,
        tokens_per_frame: int,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Fallback: ||last_frame_tokens − first_frame_tokens||."""
        tpf = min(int(tokens_per_frame), int(video_tokens.shape[1]))
        if video_tokens.shape[1] < 2 * tpf:
            n = tpf
            return video_tokens.new_full((video_tokens.shape[0], n), 1.0 / max(n, 1))
        first = video_tokens[:, :tpf]
        last = video_tokens[:, -tpf:]
        scores = (last.float() - first.float()).norm(dim=-1)
        return scores_to_weights(
            scores,
            tau=self.tau,
            topk=self.topk,
            grid_hw=grid_hw,
            border_dampen=self.border_dampen,
        )

    def predict_from_first_frame(
        self,
        first_tokens: torch.Tensor,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Student weights from first-frame tokens [B,N,D]."""
        if self.student is None:
            n = first_tokens.shape[1]
            return first_tokens.new_full((first_tokens.shape[0], n), 1.0 / max(n, 1))
        scores = self.student(first_tokens.float()).squeeze(-1)  # [B,N]
        return scores_to_weights(
            scores,
            tau=self.tau,
            topk=self.topk,
            grid_hw=grid_hw,
            border_dampen=self.border_dampen,
        )

    def reweight_tokens(
        self,
        video_tokens: torch.Tensor,
        weights: torch.Tensor,
        tokens_per_frame: int,
        lambda_scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Reweight first-frame tokens: x ← x * (1 + λ (N w − 1)), mean scale ≈ 1.

        Named ``reweight_tokens`` (not ``apply``) so we do not shadow
        ``nn.Module.apply``, which DeepSpeed ZeRO-3 calls during init.
        """
        lam = self.lambda_scale if lambda_scale is None else float(lambda_scale)
        if lam == 0.0:
            return video_tokens
        tpf = min(int(tokens_per_frame), int(video_tokens.shape[1]))
        w = weights
        if w.shape[-1] != tpf:
            w = F.interpolate(
                w.unsqueeze(1).float(), size=tpf, mode="linear", align_corners=False
            ).squeeze(1)
        w = w.to(dtype=video_tokens.dtype, device=video_tokens.device)
        n = float(tpf)
        # Centered: uniform w=1/N → scale 1; peaked w → amplify those tokens.
        scale = 1.0 + lam * (n * w - 1.0)  # [B,N]
        scale = scale.unsqueeze(-1)  # [B,N,1]
        out = video_tokens.clone()
        out[:, :tpf] = out[:, :tpf] * scale
        return out

    @staticmethod
    def distillation_loss(student_w: torch.Tensor, teacher_w: torch.Tensor) -> torch.Tensor:
        """KL(teacher || student) on token weights."""
        t = teacher_w.float().clamp_min(1e-8)
        s = student_w.float().clamp_min(1e-8)
        t = t / t.sum(dim=-1, keepdim=True)
        s = s / s.sum(dim=-1, keepdim=True)
        return (t * (t.log() - s.log())).sum(dim=-1).mean()
