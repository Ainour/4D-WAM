"""Independent full-training experiment: local content-dependent V->S mapping."""

from fastwam.utils.logging_config import get_logger
from .yrc_as_copy_local_transport import upgrade_local_transport
from .yrc_fastwam_as_copy_refinement_base import FastWAMASCopyRefinementBase

logger = get_logger(__name__)


class FastWAMASCopyLocalTransport(FastWAMASCopyRefinementBase):
    @classmethod
    def from_wan22_pretrained(
        cls, *, as_transport_radius: int = 1,
        as_transport_center_probability: float = 0.95,
        as_transport_logit_bound: float = 2.0, **kwargs,
    ):
        model = super().from_wan22_pretrained(**kwargs)
        upgrade_local_transport(
            model.mot, radius=as_transport_radius,
            center_probability=as_transport_center_probability,
            logit_bound=as_transport_logit_bound,
        )
        logger.info(
            "Local transport: radius=%s grid cells, initial center=%s, |delta|<=%s; original losses",
            as_transport_radius, as_transport_center_probability, as_transport_logit_bound,
        )
        return model


def create_as_copy_local_transport(
    *, as_transport_radius: int = 1, as_transport_center_probability: float = 0.95,
    as_transport_logit_bound: float = 2.0, **kwargs,
):
    """Standalone factory; old runtime targets are unchanged."""
    from fastwam.yrc_runtime import _create_yrc_mot_dit_variant
    return _create_yrc_mot_dit_variant(
        "yrc_fastwam_as_copy_local_transport", class_name="FastWAMASCopyLocalTransport",
        as_transport_radius=as_transport_radius,
        as_transport_center_probability=as_transport_center_probability,
        as_transport_logit_bound=as_transport_logit_bound, **kwargs,
    )
