"""v1: KL-align A→S to A→V (projected via L2P)."""

from .yrc_fastwam_as_bridge_base_layout import FastWAMFutureASBridgeBaseLayout


class FastWAMFutureASAlign(FastWAMFutureASBridgeBaseLayout):
    as_mode = "align"
