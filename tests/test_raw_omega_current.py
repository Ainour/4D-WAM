"""Current-only raw Omega: native masks, real MoT train/cache paths and resume."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.yrc_fastwam_vggt_mot_dit_raw_omega_current import (
    FastWAMRawOmegaCurrent as Model,
    CurrentMoT,
)
from fastwam.models.wan22.yrc_mot import MoT
from fastwam.models.wan22.yrc_spatial_dit import SpatialDiT
from fastwam.models.wan22.yrc_spatial_local_tokenizers import SpatialRawOmegaTokenizer


class TinyVideo(SpatialDiT):
    video_attention_mask_mode = "first_frame_causal"
    fuse_vae_embedding_in_latents = True

    def pre_dit(self, x, timestep, context, context_mask, **kwargs):
        tokens = x.flatten(2).transpose(1, 2)
        result = super().pre_dit(tokens, context=context, context_mask=context_mask)
        result.update(tokens=tokens, shape=x.shape,
                      meta={"grid_size": tuple(x.shape[2:]), "tokens_per_frame": x.shape[3] * x.shape[4]})
        return result

    def post_dit(self, tokens, pre):
        return tokens.transpose(1, 2).reshape(pre["shape"])

    def build_video_to_video_mask(self, video_seq_len, video_tokens_per_frame, device):
        mask = torch.ones(video_seq_len, video_seq_len, dtype=torch.bool, device=device)
        mask[:video_tokens_per_frame, video_tokens_per_frame:] = False
        return mask


class TinyOmega(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()), requires_grad=False)
        self.calls = []

    def aggregator(self, images):
        assert images.ndim == 5 and images.shape[1] == 1
        self.calls.append(images.detach().clone())
        features = torch.sin(torch.arange(16 * 8).reshape(1, 1, 16, 8).float())
        magnitude = 1 + images.mean(dim=(2, 3, 4), keepdim=True)
        return [features * magnitude.reshape(images.shape[0], 1, 1, 1) * self.scale], 0


class TinyVAE(nn.Module):
    temporal_downsample_factor = 4
    upsampling_factor = 8
    model = SimpleNamespace(z_dim=8)

    def encode(self, images, **kwargs):
        return torch.zeros(1, 8, 1, 2, 2)


def make_model():
    expert_args = dict(hidden_dim=8, ffn_dim=16, eps=1e-6,
                       num_heads=2, attn_head_dim=4, num_layers=2)
    video = TinyVideo(**expert_args, text_dim=8)
    spatial = SpatialDiT(**expert_args)
    action = ActionDiT(**expert_args, action_dim=3, text_dim=8, freq_dim=8,
                      use_gradient_checkpointing=True)
    mot = MoT({"video": video, "spatial": spatial, "action": action},
              mot_checkpoint_mixed_attn=True)
    model = Model(
        video_expert=video, action_expert=action, spatial_expert=spatial,
        vggt=TinyOmega(), mot=mot, vae=TinyVAE(), text_dim=8,
        spatial_perceiver=SpatialRawOmegaTokenizer(dim=8, input_grid_hw=(4, 4), use_norm=False),
        device="cpu", torch_dtype=torch.float32,
    )
    model.spatial_raw_input_hw = (4, 4)
    model.spatial_raw_use_norm = False
    return model


class TestRawOmegaCurrent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_native_mask_and_no_future_or_readout(self):
        model = make_model()
        mask = model._build_mot_attention_mask_decouple(8, 2, 16, 4, model.device)
        self.assertFalse(mask[:8, 8:].any())
        self.assertFalse(mask[8:24, :8].any())
        self.assertFalse(mask[8:24, 24:].any())
        self.assertTrue(mask[8:24, 8:24].all())
        self.assertTrue(mask[24:, :4].all())
        self.assertFalse(mask[24:, 4:8].any())
        self.assertTrue(mask[24:, 8:].all())
        self.assertIs(type(model.mot), MoT)
        self.assertFalse(hasattr(model.mot, "video_guided_raw_omega"))
        self.assertFalse(hasattr(model, "train_spatial_scheduler"))
        with self.assertRaisesRegex(ValueError, "every current"):
            model._build_mot_attention_mask_decouple(8, 2, 4, 4, model.device)

    def test_uncompressed_identity_and_image_validation(self):
        model = make_model()
        raw = torch.randn(1, 16, 8)
        tokens, identity = model.spatial_perceiver(raw, return_attn=True)
        torch.testing.assert_close(tokens, raw, rtol=0, atol=0)
        torch.testing.assert_close(identity[0], torch.eye(16))
        for shape in ((3, 16, 16), (2, 3, 16, 16), (1, 2, 3, 16, 16)):
            self.assertEqual(model._current_images(torch.zeros(shape), training=False).shape,
                             (1, 3, 16, 16))
        with self.assertRaisesRegex(ValueError, "requires"):
            model.infer_action(vggt_image_is_pad=None)
        with self.assertRaisesRegex(ValueError, "Inference"):
            model._current_images(torch.zeros(2, 1, 3, 16, 16), training=False)
        with self.assertRaisesRegex(ValueError, "RGB"):
            model._current_images(torch.zeros(1, 0, 3, 16, 16), training=True)

    def test_actual_training_loss_backward_only_encodes_current(self):
        torch.manual_seed(9)
        model = make_model().train()
        inputs = dict(
            input_latents=torch.randn(1, 8, 2, 2, 2),
            first_frame_latents=torch.zeros(1, 8, 1, 2, 2),
            context=torch.randn(1, 2, 8), context_mask=torch.ones(1, 2, dtype=torch.bool),
            action=torch.randn(1, 2, 3), action_is_pad=None, image_is_pad=None,
            fuse_vae_embedding_in_latents=True,
        )
        images = torch.cat((torch.ones(1, 1, 3, 16, 16), torch.full((1, 1, 3, 16, 16), 7.0)), dim=1)
        with patch.object(model, "build_inputs", return_value=inputs):
            total, metrics = model.training_loss({"vggt_image_is_pad": images})
        total.backward()
        self.assertEqual(set(metrics), {"loss_video", "loss_action", "loss_spatial"})
        self.assertAlmostEqual(total.item(), sum(metrics.values()), places=5)
        self.assertEqual(len(model.vggt.calls), 1)
        torch.testing.assert_close(model.vggt.calls[0], images[:, :1])
        self.assertIsNone(model.vggt.scale.grad)
        self.assertGreater(model.spatial_expert.blocks[0].self_attn.v.weight.grad.abs().sum(), 0)
        self.assertGreater(model.action_expert.head.weight.grad.abs().sum(), 0)

    def test_actual_joint_and_cached_inference_match_and_replan_reencodes(self):
        torch.manual_seed(4)
        model = make_model().eval()
        common = dict(
            prompt=None, input_image=torch.zeros(3, 16, 16), action_horizon=2,
            context=torch.randn(1, 2, 8), context_mask=torch.ones(1, 2, dtype=torch.bool),
            seed=12, num_inference_steps=2,
        )
        images = torch.randn(1, 1, 3, 16, 16)
        cached = model.infer_action(**common, vggt_image_is_pad=images, enable_attn_vis=False)
        with patch.object(model, "_decode_latents", side_effect=lambda x, **kw: x):
            joint = model.infer_joint(**common, vggt_image_is_pad=images,
                                      num_video_frames=5, test_action_with_infer_action=True)
        torch.testing.assert_close(cached["action"], joint["action"], atol=1e-5, rtol=1e-5)
        self.assertNotIn("spatial_future", joint)
        count = len(model.vggt.calls)
        new_images = images + 2
        model.infer_action(**common, vggt_image_is_pad=new_images, enable_attn_vis=False)
        self.assertEqual(len(model.vggt.calls), count + 1)
        torch.testing.assert_close(model.vggt.calls[-1], new_images)

    def test_attention_record_contains_native_spatial_keys(self):
        model = make_model().eval()
        model.mot.enable_record(layers=[0])
        q, k, v = [torch.randn(1, 26, 8) for _ in range(3)]
        model.mot._mixed_attention(
            q, k, v, model._build_mot_attention_mask_decouple(8, 2, 16, 4, model.device),
            layer_idx=0, expert_order=["video", "spatial", "action"], seq_lens=[8, 16, 2],
        )
        record = model.mot.get_and_reset_attention_weights()[0]
        self.assertFalse(any(key.startswith("vgro_") for key in record))
        self.assertIn("spatial", record["expert_order"])

    def test_strict_checkpoint_roundtrip_and_wrong_variant_rejected(self):
        model = make_model()
        optimizer = torch.optim.Adam(model.mot.parameters())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            model.save_checkpoint(path, optimizer=optimizer, step=123)
            restored = make_model()
            payload = restored.load_checkpoint(path, optimizer=torch.optim.Adam(restored.mot.parameters()))
            self.assertEqual(payload["step"], 123)
            for name, value in model.mot.state_dict().items():
                torch.testing.assert_close(value, restored.mot.state_dict()[name])
            payload.pop("raw_current_meta")
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "matching raw_omega_current"):
                restored.load_checkpoint(path)

    def test_hydra_and_real_factory_do_not_create_guided_or_future_modules(self):
        config_dir = str(Path(__file__).resolve().parents[1] / "configs")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="train", overrides=[
                "task=robotwin_uncond_3cam_384_1e-4_select_yrc_mot_dit_raw_omega_current"
            ])
        self.assertEqual(cfg.batch_size * cfg.gradient_accumulation_steps, 4)
        self.assertFalse(any(k.startswith("vgro_") for k in cfg.model))
        self.assertNotIn("spatial_scheduler", cfg.model)
        # Keep real new constructor/factory; substitute only heavyweight parent loading.
        with patch.object(CurrentMoT, "from_wan22_pretrained",
                          classmethod(lambda cls, **kwargs: make_model())):
            model = instantiate(cfg.model, device="cpu")
        self.assertEqual(model.spatial_perceiver.num_latents, 768)
        self.assertEqual(list(model.spatial_perceiver.parameters()), [])
        self.assertIs(type(model.mot), MoT)
        self.assertFalse(hasattr(model, "train_spatial_scheduler"))
        with self.assertRaisesRegex(ValueError, "no learned Perceiver"):
            Model.from_wan22_pretrained(spatial_perceiver_pretrained_path="bad.pt")
        with self.assertRaisesRegex(ValueError, "video-guided"):
            Model.from_wan22_pretrained(vgro_layers=[1])


if __name__ == "__main__":
    unittest.main()
