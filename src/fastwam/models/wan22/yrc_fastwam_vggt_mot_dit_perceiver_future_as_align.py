"""v1: KL-align A→S to A→V (projected via L2P)."""

from .yrc_fastwam_as_bridge_base import FastWAMFutureASBridgeBase


class FastWAMFutureASAlign(FastWAMFutureASBridgeBase):
    as_mode = "align"
