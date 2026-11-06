"""Construction shared by three independent dynamic-alpha ablation tasks."""

from fastwam.utils.logging_config import get_logger
from .yrc_dynamic_alpha_variants import upgrade_dynamic_alpha_variant
from .yrc_fastwam_as_copy_dynamic_alpha import FastWAMASCopyDynamicAlpha
from .yrc_fastwam_vggt_mot_dit_perceiver_future_as_copy_grid_middle import (
    FastWAMFutureASCopyGridMiddle,
)

logger = get_logger(__name__)


class FastWAMDynamicAlphaVariantBase(FastWAMASCopyDynamicAlpha):
    """Inherit strict checkpoint loading and state lifecycle, not the old gate."""

    alpha_variant: str

    @classmethod
    def from_wan22_pretrained(
        cls, *, as_dynamic_alpha_hidden_dim: int = 128,
        as_dynamic_alpha_init: float = 0.9, as_dynamic_alpha_min: float = 0.05,
        as_dynamic_alpha_detach_inputs: bool = True,
        as_dynamic_alpha_max_delta: float | None = None, **kwargs,
    ):
        if "as_alpha_init" in kwargs or "as_alpha_init_checkpoint" in kwargs:
            raise ValueError("Static-alpha configuration is incompatible with this variant")
        if cls.alpha_variant != "bounded" and as_dynamic_alpha_max_delta is not None:
            raise ValueError("as_dynamic_alpha_max_delta is only valid for bounded")
        model = FastWAMFutureASCopyGridMiddle.from_wan22_pretrained.__func__(cls, **kwargs)
        upgrade_dynamic_alpha_variant(
            model.mot, variant=cls.alpha_variant,
            hidden_dim=as_dynamic_alpha_hidden_dim, alpha_init=float(as_dynamic_alpha_init),
            alpha_min=float(as_dynamic_alpha_min), detach_inputs=as_dynamic_alpha_detach_inputs,
            max_delta=as_dynamic_alpha_max_delta,
        )
        logger.info(
            "Dynamic alpha variant=%s full_width=%d gate_parameters=%d init=%s min=%s max_delta=%s",
            cls.alpha_variant, model.mot.num_heads * model.mot.attn_head_dim,
            sum(p.numel() for p in model.mot.as_dynamic_alpha_gates.parameters()),
            as_dynamic_alpha_init, as_dynamic_alpha_min, as_dynamic_alpha_max_delta,
        )
        return model
