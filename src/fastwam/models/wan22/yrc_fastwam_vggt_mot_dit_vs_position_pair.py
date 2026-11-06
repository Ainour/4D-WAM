"""Separately normalized same-position V/S exchange using native MoT Q/K/V."""

from .yrc_fastwam_vs_position_base import FastWAMVSPositionBase


class FastWAMVSPositionPair(FastWAMVSPositionBase):
    POSITION_MODE = "pair"
