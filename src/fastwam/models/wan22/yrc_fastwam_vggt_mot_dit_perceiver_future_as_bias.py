"""v2: Soft prior — logits_AS += τ log(A→V→S); free A→S masked off."""

from .yrc_fastwam_as_bridge_base_layout import FastWAMFutureASBridgeBaseLayout


class FastWAMFutureASBias(FastWAMFutureASBridgeBaseLayout):
    as_mode = "bias"
