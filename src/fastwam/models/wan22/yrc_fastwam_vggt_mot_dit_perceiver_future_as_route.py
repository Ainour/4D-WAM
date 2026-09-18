"""v3: Route — A→V→S weights read spatial V directly (where follows video)."""

from .yrc_fastwam_as_bridge_base import FastWAMFutureASBridgeBase


class FastWAMFutureASRoute(FastWAMFutureASBridgeBase):
    as_mode = "route"
