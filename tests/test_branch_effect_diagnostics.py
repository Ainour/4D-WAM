import torch

from fastwam.models.wan22.yrc_branch_effect_diagnostics import (
    clear_branch_effect_records,
    record_branch_effect,
    stop_branch_effect_capture,
)


class _Module:
    pass


def test_branch_effect_ratio_and_opt_in() -> None:
    module = _Module()
    base = torch.full((1, 2, 3), 2.0)
    correction = torch.full_like(base, 0.5)

    record_branch_effect(
        module,
        mechanism="test",
        layer_idx=3,
        receiver="action",
        base=base,
        correction=correction,
        query_mode="action_only",
    )
    assert not hasattr(module, "_branch_effect_records")

    clear_branch_effect_records(module)
    record_branch_effect(
        module,
        mechanism="test",
        layer_idx=3,
        receiver="action",
        base=base,
        correction=correction,
        query_mode="action_only",
    )
    record = module._branch_effect_records[0]
    assert record["base_rms"] == 2.0
    assert record["correction_rms"] == 0.5
    assert record["correction_to_base_rms"] == 0.25
    assert record["base_correction_cosine"] == 1.0

    stop_branch_effect_capture(module)
    record_branch_effect(
        module,
        mechanism="ignored",
        layer_idx=4,
        receiver="action",
        base=base,
        correction=correction,
        query_mode="action_only",
    )
    assert len(module._branch_effect_records) == 1
