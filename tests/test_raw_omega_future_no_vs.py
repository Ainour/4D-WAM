"""Attention contract and configuration for raw Omega future without V/S links."""

from pathlib import Path
import unittest
from types import SimpleNamespace

import torch
from torch import nn
from hydra import compose, initialize_config_dir

from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_raw_omega_future import (
    FastWAMRawOmegaFuture,
)
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_raw_omega_future_no_vs import (
    FastWAMRawOmegaFutureNoVS as Model,
)


class TestRawOmegaFutureNoVS(unittest.TestCase):
    def test_mask_has_future_spatial_prediction_without_video_spatial_links(self):
        model = Model.__new__(Model)
        nn.Module.__init__(model)
        model.video_expert = SimpleNamespace(
            build_video_to_video_mask=lambda **kwargs: torch.ones(
                kwargs["video_seq_len"], kwargs["video_seq_len"], dtype=torch.bool
            )
        )
        # Layout: video [0:8], current spatial [8:24], future [24:40], action [40:42].
        mask = model.build_attention_mask(8, 16, 16, 2, 4, torch.device("cpu"))
        self.assertFalse(mask[:8, 8:40].any())  # video cannot read either spatial stream
        self.assertFalse(mask[8:40, :8].any())  # neither spatial stream reads video
        self.assertTrue(mask[8:24, 8:24].all())
        self.assertTrue(mask[24:40, 8:40].all())  # future reads current + future spatial
        self.assertFalse(mask[40:, 24:40].any())  # action cannot read future spatial
        self.assertTrue(mask[40:, :4].all())
        self.assertFalse(mask[40:, 4:8].any())
        self.assertTrue(mask[40:, 8:24].all())
        self.assertTrue(issubclass(Model, FastWAMRawOmegaFuture))
        self.assertEqual(Model.SPATIAL_TOKENIZER_KIND, "raw_omega_future_no_video_spatial")

    def test_hydra_config_keeps_future_anti_and_disables_current_anti(self):
        config_dir = str(Path(__file__).resolve().parents[1] / "configs")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="train", overrides=[
                "task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_raw_omega_future_no_vs"
            ])
        self.assertEqual(cfg.model.loss.lambda_spatial_future, 1.0)
        self.assertEqual(cfg.model.loss.lambda_spatial_future_diversity, 0.1)
        self.assertEqual(cfg.model.loss.lambda_spatial_future_variance, 0.05)
        self.assertEqual(cfg.model.loss.lambda_spatial_diversity, 0.0)
        self.assertEqual(cfg.model.loss.lambda_spatial_variance, 0.0)
        self.assertEqual(cfg.model.spatial_raw_input_hw, [24, 32])
        self.assertEqual(cfg.resume, None)


if __name__ == "__main__":
    unittest.main()
