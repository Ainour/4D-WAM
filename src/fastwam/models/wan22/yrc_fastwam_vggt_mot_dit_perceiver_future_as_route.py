"""v3: Route — A→V→S weights read spatial V directly (where follows video)."""

from .yrc_fastwam_as_bridge_base_layout import FastWAMFutureASBridgeBaseLayout


class FastWAMFutureASRoute(FastWAMFutureASBridgeBaseLayout):
    as_mode = "route"
