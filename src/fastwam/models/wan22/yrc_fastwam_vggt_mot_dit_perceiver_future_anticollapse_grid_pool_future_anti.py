"""GridPool future model with anti-collapse on the predicted clean future.

The spatial denoiser predicts flow velocity ``v = noise - clean``.  Applying
token diversity directly to that velocity would regularize the wrong object,
so this variant first reconstructs ``clean_hat = noisy - sigma * v_hat`` and
then applies diversity and VICReg-style variance losses to ``clean_hat``.
"""

from __future__ import annotations

import torch

from fastwam.utils.logging_config import get_logger

from .yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool import (
    FastWAMFutureAntiCollapseGridPool,
)

logger = get_logger(__name__)


class FastWAMFutureAntiCollapseGridPoolFutureAnti(
    FastWAMFutureAntiCollapseGridPool
):
    """Add configurable anti-collapse losses to predicted clean future tokens."""

    def __init__(
        self,
        *args,
        loss_lambda_spatial_future_diversity: float = 0.0,
        loss_lambda_spatial_future_variance: float = 0.0,
        spatial_future_variance_target: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._set_spatial_future_anti_config(
            diversity_weight=loss_lambda_spatial_future_diversity,
            variance_weight=loss_lambda_spatial_future_variance,
            variance_target=spatial_future_variance_target,
        )

    @classmethod
    def from_wan22_pretrained(cls, **kwargs):
        diversity_weight = float(
            kwargs.pop("loss_lambda_spatial_future_diversity", 0.0)
        )
        variance_weight = float(
            kwargs.pop("loss_lambda_spatial_future_variance", 0.0)
        )
        variance_target = float(kwargs.pop("spatial_future_variance_target", 1.0))

        model = super().from_wan22_pretrained(**kwargs)
        model.__class__ = cls
        model._set_spatial_future_anti_config(
            diversity_weight=diversity_weight,
            variance_weight=variance_weight,
            variance_target=variance_target,
        )
        logger.info(
            "FastWAMFutureAntiCollapseGridPoolFutureAnti: "
            "future_diversity_λ=%.4f future_variance_λ=%.4f "
            "future_variance_target=%.4f",
            model.loss_lambda_spatial_future_diversity,
            model.loss_lambda_spatial_future_variance,
            model.spatial_future_variance_target,
        )
        return model

    def _set_spatial_future_anti_config(
        self,
        *,
        diversity_weight: float,
        variance_weight: float,
        variance_target: float,
    ) -> None:
        if diversity_weight < 0.0:
            raise ValueError(
                "lambda_spatial_future_diversity must be non-negative, got "
                f"{diversity_weight}."
            )
        if variance_weight < 0.0:
            raise ValueError(
                "lambda_spatial_future_variance must be non-negative, got "
                f"{variance_weight}."
            )
        if variance_target <= 0.0:
            raise ValueError(
                "spatial_future_variance_target must be positive, got "
                f"{variance_target}."
            )
        self.loss_lambda_spatial_future_diversity = float(diversity_weight)
        self.loss_lambda_spatial_future_variance = float(variance_weight)
        self.spatial_future_variance_target = float(variance_target)

    @staticmethod
    def reconstruct_clean_spatial_future(
        *,
        noisy_spatial_future: torch.Tensor,
        pred_spatial_future_velocity: torch.Tensor,
        timestep_spatial: torch.Tensor,
        num_train_timesteps: int,
    ) -> torch.Tensor:
        """Recover clean tokens ``[B,N,D]`` from flow velocity predictions."""
        if noisy_spatial_future.shape != pred_spatial_future_velocity.shape:
            raise ValueError(
                "noisy future and predicted velocity must have identical shapes, got "
                f"{tuple(noisy_spatial_future.shape)} and "
                f"{tuple(pred_spatial_future_velocity.shape)}."
            )
        if noisy_spatial_future.ndim != 3:
            raise ValueError(
                "Expected spatial future tensors [B,N,D], got "
                f"{tuple(noisy_spatial_future.shape)}."
            )
        if timestep_spatial.numel() not in {1, noisy_spatial_future.shape[0]}:
            raise ValueError(
                "timestep_spatial must be scalar or contain one value per batch item."
            )
        if num_train_timesteps <= 0:
            raise ValueError("num_train_timesteps must be positive.")

        sigma = timestep_spatial.float() / float(num_train_timesteps)
        if sigma.numel() == 1:
            sigma = sigma.reshape(1, 1, 1)
        else:
            sigma = sigma.reshape(-1, 1, 1)

        # The noisy input is treated as fixed; gradients should shape the future
        # predictor, not create a shortcut through the future target encoder.
        return noisy_spatial_future.detach().float() - sigma * (
            pred_spatial_future_velocity.float()
        )

    def _spatial_future_anti_loss(
        self,
        *,
        noisy_spatial_future: torch.Tensor,
        pred_spatial_future_velocity: torch.Tensor,
        timestep_spatial: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        diversity_weight = self.loss_lambda_spatial_future_diversity
        variance_weight = self.loss_lambda_spatial_future_variance
        if diversity_weight == 0.0 and variance_weight == 0.0:
            return pred_spatial_future_velocity.new_zeros((), dtype=torch.float32), {}

        pred_clean = self.reconstruct_clean_spatial_future(
            noisy_spatial_future=noisy_spatial_future,
            pred_spatial_future_velocity=pred_spatial_future_velocity,
            timestep_spatial=timestep_spatial,
            num_train_timesteps=self.train_spatial_scheduler.num_train_timesteps,
        )
        diversity = self._offdiag_cosine_mean(pred_clean)
        variance = self._latent_variance_hinge(
            pred_clean,
            target_std=self.spatial_future_variance_target,
        )
        weighted_diversity = diversity_weight * diversity
        weighted_variance = variance_weight * variance
        total = weighted_diversity + weighted_variance

        with torch.no_grad():
            feature_std = pred_clean.std(dim=1, unbiased=False).mean()
        metrics = {
            "loss_spatial_future_diversity": float(
                weighted_diversity.detach().item()
            ),
            "loss_spatial_future_variance": float(
                weighted_variance.detach().item()
            ),
            "metric_spatial_future_pred_offdiag_cos": float(diversity.detach().item()),
            "metric_spatial_future_pred_feat_std": float(feature_std.item()),
        }
        return total, metrics
