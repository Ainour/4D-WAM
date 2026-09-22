"""v5: Shared key space — Linear(eye) maps spatial_curr K toward video-comparable space."""

from .yrc_fastwam_as_bridge_base_layout import FastWAMFutureASBridgeBaseLayout


class FastWAMFutureASSharedK(FastWAMFutureASBridgeBaseLayout):
    as_mode = "shared_k"
