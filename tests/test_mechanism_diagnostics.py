from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from fastwam.diagnostics.mechanism import MechanismRecorder
from fastwam.models.wan22.yrc_image_spatial_experiments import (
    CommonPrivateLayer, PredictionLevelFusion, RawOmegaRelationEncoder,
)
from fastwam.models.wan22.yrc_complementary_omega_sidecar import CameraAwareOmegaSidecar
from fastwam.models.wan22.yrc_mot import MoT


class _TinyExpert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        self.num_heads = 1
        self.attn_head_dim = 2


def test_observational_hook_preserves_outputs_and_removes_itself():
    module = CommonPrivateLayer(8).eval()
    with torch.no_grad():
        module.out[-1].weight.normal_()
    q, v, s = [torch.randn(1, 2, 3, 8) for _ in range(3)]
    expected = module(q, v, s)[0]
    with MechanismRecorder(module) as diag:
        actual = module(q, v, s)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert diag.rows[0]["metrics"]["residual_rms"] > 0
    assert not module._forward_hooks
    with pytest.raises(RuntimeError):
        with MechanismRecorder(module):
            raise RuntimeError("inference failed")
    assert not module._forward_hooks


def test_zero_residual_intervention_restores_prediction_base():
    module = PredictionLevelFusion(8, 3, 16).eval()
    with torch.no_grad():
        module.video_expert[-1].weight.normal_()
        module.spatial_expert[-1].weight.normal_()
    q, v, s = [torch.randn(1, 5, 8) for _ in range(3)]
    base = torch.randn(1, 5, 3)
    assert not torch.equal(module(q, v, s, base)[0], base)
    with MechanismRecorder(module, intervention="zero_residual", layers=[0]) as diag:
        actual = module(q, v, s, base)[0]
    assert torch.equal(actual, base)
    assert "weighted_contribution/video" in diag.rows[0]["metrics"]


def test_raw_relation_ablation_and_unsupported_model():
    module = RawOmegaRelationEncoder(8, (2, 3), 12).eval()
    raw = torch.randn(1, 6, 8)
    with torch.no_grad():
        module.relation[-1].weight.normal_()
    with MechanismRecorder(module, intervention="zero_residual"):
        actual = module(raw)[0]
    torch.testing.assert_close(actual, raw, rtol=0, atol=0)
    with pytest.raises(ValueError, match="no supported"):
        with MechanismRecorder(torch.nn.Linear(2, 2).eval(), intervention="zero_residual"):
            pass


def test_layer_selection_does_not_limit_ablation():
    root = torch.nn.ModuleList([CommonPrivateLayer(8), CommonPrivateLayer(8)]).eval()
    x = torch.randn(1, 2, 3, 8)
    with torch.no_grad():
        for m in root:
            m.out[-1].weight.normal_()
    with MechanismRecorder(root, intervention="zero_residual", layers=[0]) as diag:
        for m in root:
            assert torch.count_nonzero(m(x, x, x)[0]) == 0
    assert len(diag.rows) == 1


def test_feature_collapse_rank_and_training_guard():
    perceiver = torch.nn.Identity().eval()
    model = SimpleNamespace(mot=torch.nn.Identity().eval(), spatial_perceiver=perceiver)
    with MechanismRecorder(model) as diag:
        perceiver(torch.ones(1, 8, 4))
    m = diag.rows[0]["metrics"]
    assert m["token_effective_rank"] == pytest.approx(1., abs=1e-4)
    assert m["token_offdiag_cosine"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="evaluation-only"):
        with MechanismRecorder(CommonPrivateLayer(8)):
            pass


def test_sidecar_keyword_hooks_capture_maps_and_actual_contributions():
    module = CameraAwareOmegaSidecar(
        omega_dim=6, num_layers=1, num_heads=2, head_dim=4,
        omega_input_hw=(4, 4), omega_coarse_hw=(2, 2),
        video_grid_hw=(3, 2), video_head_rows=2, video_wrist_split_col=1,
        dropout_p=0., enabled_branches=(True,) * 5,
    ).eval()
    with torch.no_grad():
        for projection in module.layers[0].out_proj.values():
            projection.weight.normal_()
    args = dict(layer_idx=0, q=torch.randn(1, 2, 3, 4),
                first_frame_k=torch.randn(1, 2, 6, 4), first_frame_v=torch.randn(1, 2, 6, 4),
                omega_encoded=module.encode_omega(torch.randn(1, 16, 6)))
    expected = module(**args)[0]
    with MechanismRecorder(module) as diag:
        actual = module(**args)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    row = diag.rows[0]
    assert row["metrics"]["contribution_omega/rms"] > 0
    assert sum(row["profiles"]["attn_omega_raw"]) == pytest.approx(1.)
    assert 0 <= row["metrics"]["attn_omega_raw/entropy_norm"] <= 1.00001
    with MechanismRecorder(module, intervention="zero_residual"):
        assert torch.count_nonzero(module(**args)[0]) == 0


def test_attention_top_removal_changes_output_and_is_cleared():
    mot = MoT({"action": _TinyExpert()}, mot_checkpoint_mixed_attn=False).eval()
    q = torch.tensor([[[3.0, 0.0], [0.0, 3.0]]])
    k = torch.tensor([[[3.0, 0.0], [0.0, 3.0], [1.0, 1.0], [-1.0, -1.0]]])
    v = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
    mask = torch.ones(2, 4, dtype=torch.bool)
    kwargs = dict(attention_mask=mask, layer_idx=0, query_mode="action_only",
                  key_expert_order=["video", "spatial", "action"], key_seq_lens=[2, 1, 1])
    baseline = mot._mixed_attention(q, k, v, **kwargs)
    mot.enable_record([0])
    with MechanismRecorder(
        mot, intervention="attn_remove_top_video", layers=[0], attention_fraction=.5
    ) as diag:
        changed = mot._mixed_attention(q, k, v, **kwargs)
        recorded = mot.get_and_reset_attention_weights()[0]["attn_weights"]
        assert torch.count_nonzero(recorded[..., :2] == 0) == 2
        assert not torch.equal(changed, baseline)
        assert diag.matched == ["mot.action_attention"]
    assert mot._attention_intervention is None
    restored = mot._mixed_attention(q, k, v, **kwargs)
    torch.testing.assert_close(restored, baseline)


def test_attention_intervention_clears_on_exception_and_random_is_reproducible():
    mot = MoT({"action": _TinyExpert()}, mot_checkpoint_mixed_attn=False).eval()
    q = torch.randn(1, 3, 2)
    k = torch.randn(1, 6, 2)
    v = torch.randn(1, 6, 2)
    kwargs = dict(attention_mask=torch.ones(3, 6, dtype=torch.bool), layer_idx=0,
                  query_mode="action_only", key_expert_order=["video", "spatial", "action"],
                  key_seq_lens=[4, 1, 1])
    outputs = []
    for _ in range(2):
        with MechanismRecorder(
            mot, intervention="attn_remove_random_video", layers=[0],
            attention_fraction=.5, attention_seed=17,
        ):
            outputs.append(mot._mixed_attention(q, k, v, **kwargs))
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        with MechanismRecorder(mot, intervention="attn_remove_top_spatial"):
            raise RuntimeError("inference failed")
    assert mot._attention_intervention is None


def test_attention_identity_uses_explicit_path_without_changing_mask():
    mot = MoT({"action": _TinyExpert()}, mot_checkpoint_mixed_attn=False).eval()
    q, k, v = torch.randn(1, 3, 2), torch.randn(1, 6, 2), torch.randn(1, 6, 2)
    kwargs = dict(attention_mask=torch.ones(3, 6, dtype=torch.bool), layer_idx=0,
                  query_mode="action_only", key_expert_order=["video", "spatial", "action"],
                  key_seq_lens=[4, 1, 1])
    baseline = mot._mixed_attention(q, k, v, **kwargs)
    with MechanismRecorder(mot, intervention="attn_identity", layers=[0]):
        identity = mot._mixed_attention(q, k, v, **kwargs)
    torch.testing.assert_close(identity, baseline, rtol=1e-5, atol=1e-6)


def test_spatial_raw_shift_moves_patch_features_before_resampler_and_restores_hook():
    class Aggregator(torch.nn.Module):
        def forward(self):
            # Two non-patch tokens followed by a 2x2 feature grid.
            tokens = torch.tensor([[[[90.0], [91.0], [1.0], [2.0], [3.0], [4.0]]]])
            return [tokens], 2

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vggt = torch.nn.Module()
            self.vggt.aggregator = Aggregator()

    model = Model().eval()
    with patch.dict("os.environ", {
        "FASTWAM_RAW_POSITION_SHIFT": "0,1",
        "FASTWAM_RAW_POSITION_GRID": "2,2",
    }):
        with MechanismRecorder(model, intervention="spatial_raw_shift") as diag:
            shifted, patch_start = model.vggt.aggregator()
            assert patch_start == 2
            torch.testing.assert_close(
                shifted[-1][0, 0, :, 0], torch.tensor([90.0, 91.0, 2.0, 1.0, 4.0, 3.0])
            )
        payload = diag.payload(step=3)
        assert payload["raw_position_shift_dy_dx"] == [0, 1]
        assert payload["raw_position_grid_hw"] == [2, 2]
        assert payload["raw_position_shift_aggregator_calls"] == 1

        # Context exit removes the hook, so subsequent inference is baseline.
        unchanged, _ = model.vggt.aggregator()
        torch.testing.assert_close(
            unchanged[-1][0, 0, :, 0], torch.tensor([90.0, 91.0, 1.0, 2.0, 3.0, 4.0])
        )


def test_spatial_raw_shift_rejects_incorrect_patch_grid():
    class Aggregator(torch.nn.Module):
        def forward(self):
            return [torch.zeros(1, 1, 7, 2)], 2

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vggt = torch.nn.Module()
            self.vggt.aggregator = Aggregator()

    model = Model().eval()
    with patch.dict("os.environ", {
        "FASTWAM_RAW_POSITION_SHIFT": "0,1",
        "FASTWAM_RAW_POSITION_GRID": "2,2",
    }):
        with MechanismRecorder(model, intervention="spatial_raw_shift"):
            with pytest.raises(ValueError, match="does not match diagnostic grid"):
                model.vggt.aggregator()
