from types import SimpleNamespace
import unittest

import torch

from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse_grid_pool_future_anti import (
    FastWAMFutureAntiCollapseGridPoolFutureAnti,
)
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_perceiver_future_anticollapse import (
    FastWAMFutureAntiCollapse,
)


def _loss_only_model(
    *, diversity_weight: float, variance_weight: float
) -> FastWAMFutureAntiCollapseGridPoolFutureAnti:
    model = object.__new__(FastWAMFutureAntiCollapseGridPoolFutureAnti)
    torch.nn.Module.__init__(model)
    model._set_spatial_future_anti_config(
        diversity_weight=diversity_weight,
        variance_weight=variance_weight,
        variance_target=1.0,
    )
    model.train_spatial_scheduler = SimpleNamespace(num_train_timesteps=1000)
    return model


class TestFutureGridPoolFutureAnti(unittest.TestCase):
    def test_existing_anticollapse_baseline_keeps_future_anti_disabled(self):
        model = object.__new__(FastWAMFutureAntiCollapse)
        torch.nn.Module.__init__(model)
        zero, metrics = model._spatial_future_anti_loss(
            noisy_spatial_future=torch.randn(2, 6, 8),
            pred_spatial_future_velocity=torch.randn(2, 6, 8),
            timestep_spatial=torch.tensor([500.0, 750.0]),
        )

        self.assertEqual(zero.item(), 0.0)
        self.assertEqual(metrics, {})

    def test_reconstruct_clean_future_matches_flow_parameterization(self):
        torch.manual_seed(0)
        clean = torch.randn(2, 5, 7)
        noise = torch.randn_like(clean)
        timestep = torch.tensor([250.0, 750.0])
        sigma = (timestep / 1000.0).view(2, 1, 1)
        noisy = (1.0 - sigma) * clean + sigma * noise
        velocity = noise - clean

        reconstructed = FastWAMFutureAntiCollapseGridPoolFutureAnti.reconstruct_clean_spatial_future(
            noisy_spatial_future=noisy,
            pred_spatial_future_velocity=velocity,
            timestep_spatial=timestep,
            num_train_timesteps=1000,
        )
        torch.testing.assert_close(reconstructed, clean)

    def test_future_anti_can_be_enabled_and_backpropagates_to_prediction(self):
        model = _loss_only_model(diversity_weight=0.1, variance_weight=0.05)
        noisy = torch.randn(2, 6, 8)
        pred_velocity = torch.randn(2, 6, 8, requires_grad=True)

        loss, metrics = model._spatial_future_anti_loss(
            noisy_spatial_future=noisy,
            pred_spatial_future_velocity=pred_velocity,
            timestep_spatial=torch.tensor([500.0, 750.0]),
        )
        loss.backward()

        self.assertIsNotNone(pred_velocity.grad)
        self.assertTrue(torch.isfinite(pred_velocity.grad).all())
        self.assertGreater(pred_velocity.grad.abs().sum(), 0)
        self.assertIn("loss_spatial_future_diversity", metrics)
        self.assertIn("loss_spatial_future_variance", metrics)
        self.assertIn("metric_spatial_future_pred_offdiag_cos", metrics)
        self.assertIn("metric_spatial_future_pred_feat_std", metrics)

    def test_future_anti_zero_weights_disable_the_mechanism(self):
        model = _loss_only_model(diversity_weight=0.0, variance_weight=0.0)
        loss, metrics = model._spatial_future_anti_loss(
            noisy_spatial_future=torch.randn(2, 6, 8),
            pred_spatial_future_velocity=torch.randn(2, 6, 8),
            timestep_spatial=torch.tensor([500.0, 750.0]),
        )

        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(metrics, {})

    def test_future_anti_rejects_invalid_configuration(self):
        invalid_configs = [
            (-0.1, 0.0, 1.0),
            (0.0, -0.1, 1.0),
            (0.0, 0.0, 0.0),
        ]
        for diversity_weight, variance_weight, variance_target in invalid_configs:
            model = object.__new__(FastWAMFutureAntiCollapseGridPoolFutureAnti)
            torch.nn.Module.__init__(model)
            with self.assertRaises(ValueError):
                model._set_spatial_future_anti_config(
                    diversity_weight=diversity_weight,
                    variance_weight=variance_weight,
                    variance_target=variance_target,
                )


if __name__ == "__main__":
    unittest.main()
